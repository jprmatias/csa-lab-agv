#!/usr/bin/env python3
"""Run bounded obstacle tests in a fresh, instrumented Gazebo factory."""

import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import time

from gz.msgs.contacts_pb2 import Contacts
from gz.transport import Node as GazeboNode
from nav2_msgs.action import DriveOnHeading
from nav2_msgs.msg import CollisionMonitorState, Costmap
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformException
import yaml

from physical_docking import PhysicalDocking
from test_substation_nav2 import await_future

ROBOTS = ('agv_01', 'agv_02')
# Each command is (distance, speed); None leaves that AGV stationary.
CASES = {
    'opposing': (((0.0, -1.55, math.pi / 2), (0.0, 1.55, -math.pi / 2)),
                 ((2.25, 0.20), (2.25, 0.20))),
    'crossing': (((-1.35, 0.0, 0.0), (0.0, -1.35, math.pi / 2)),
                 ((2.4, 0.18), (2.4, 0.18))),
    'following': (((0.0, -2.10, math.pi / 2), (0.0, -1.20, math.pi / 2)),
                  ((2.60, 0.22), (1.40, 0.09))),
    'wall': (((1.1, 0.0, 0.0), (-1.5, -2.9, 0.0)),
             ((2.2, 0.15), None)),
}


class Observations:
    """Collect sensor, costmap, monitor and contact evidence independently of goal results."""

    def __init__(self, node, docking):
        self.docking = docking
        self.gz = GazeboNode()
        self.scan_hits = Counter()
        self.costmap_hits = Counter()
        self.monitor = Counter()
        self.contacts = Counter()
        self.min_separation = math.inf
        self.subscriptions = []
        for name in ROBOTS:
            for topic, message, callback in (
                ('scan', LaserScan, self.scan),
                ('local_costmap/costmap_raw', Costmap, self.costmap),
                ('collision_monitor_state', CollisionMonitorState, self.state),
            ):
                self.subscriptions.append(node.create_subscription(
                    message, f'/{name}/{topic}',
                    lambda msg, name=name, callback=callback: callback(name, msg),
                    qos_profile_sensor_data,
                ))
        self.contact_topics = [
            topic for topic in self.gz.topic_list()
            if any(topic.startswith(f'/{name}/contacts/') for name in ROBOTS)
        ]
        for topic in self.contact_topics:
            self.gz.subscribe(Contacts, topic, self.contact)

    def contact(self, message):
        """Ignore contacts with the ground and record every other collision pair."""
        for contact in message.contact:
            pair = tuple(sorted((contact.collision1.name, contact.collision2.name)))
            if not any('factory_ground' in item for item in pair):
                self.contacts[pair] += 1

    def state(self, name, message):
        """Count nontrivial interventions emitted by the real Collision Monitor."""
        if message.action_type:
            self.monitor[(name, message.polygon_name, message.action_type)] += 1

    def positions(self, name):
        other = ROBOTS[1] if name == ROBOTS[0] else ROBOTS[0]
        return self.docking.position(name), self.docking.position(other)

    def scan(self, name, scan):
        """Find measured rays around the other AGV's localized position."""
        try:
            (x, y, yaw), (other_x, other_y, _) = self.positions(name)
        except RuntimeError:
            return
        self.min_separation = min(self.min_separation, math.hypot(other_x - x, other_y - y))
        x -= 0.064 * math.cos(yaw)
        y -= 0.064 * math.sin(yaw)
        for index, distance in enumerate(scan.ranges):
            if not math.isfinite(distance) or not 0.12 < distance < 2.5:
                continue
            angle = yaw + scan.angle_min + index * scan.angle_increment
            if math.hypot(x + distance * math.cos(angle) - other_x,
                          y + distance * math.sin(angle) - other_y) < 0.18:
                self.scan_hits[name] += 1
                return

    def costmap(self, name, grid):
        """Look for a lethal cell near the other AGV in the local odom grid."""
        try:
            _, (x, y, _) = self.positions(name)
            tf = self.docking.buffers[name].lookup_transform(grid.header.frame_id, 'map', Time())
        except (RuntimeError, TransformException):
            return
        q, p = tf.transform.rotation, tf.transform.translation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        ox = math.cos(yaw) * x - math.sin(yaw) * y + p.x
        oy = math.sin(yaw) * x + math.cos(yaw) * y + p.y
        info = grid.metadata
        col = math.floor((ox - info.origin.position.x) / info.resolution)
        row = math.floor((oy - info.origin.position.y) / info.resolution)
        for i in range(max(0, col - 3), min(info.size_x, col + 4)):
            for j in range(max(0, row - 3), min(info.size_y, row + 4)):
                if grid.data[j * info.size_x + i] == 254:
                    self.costmap_hits[name] += 1
                    return


def prepare(layout, output, poses):
    """Generate a test fixture with measured aisle starts and unchanged geometry."""
    output.mkdir(parents=True, exist_ok=False)
    for file in ('world.sdf', 'map.yaml', 'map.pgm', 'docks.yaml'):
        shutil.copyfile(layout / file, output / file)
    (output / 'spawns.yaml').write_text(yaml.safe_dump({'robots': [
        {'x': x, 'y': y, 'yaw': yaw, 'z': 0.15} for x, y, yaw in poses
    ]}))


def run(case, poses, commands):
    """Send collision-checked behaviors and record how the robots respond."""
    rclpy.init()
    node = Node('csa_safety_fixture', parameter_overrides=[Parameter('use_sim_time', value=True)])
    docking = PhysicalDocking(node, ROBOTS)
    obs = Observations(node, docking)
    handles = []
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.15)
            try:
                for name, expected in zip(ROBOTS, poses):
                    actual = docking.position(name)
                    if (math.dist(actual[:2], expected[:2]) > 0.20
                            or abs(math.remainder(actual[2] - expected[2], math.tau)) > 0.15):
                        raise RuntimeError(f'{name} does not match the {case} start')
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError('Fresh, matching fixture poses unavailable')
        print(f'[CONTACT TOPICS] {len(obs.contact_topics)}')
        if not all(any(topic.startswith(f'/{name}/contacts/') for topic in obs.contact_topics)
                   for name in ROBOTS):
            raise RuntimeError('AGV contact instrumentation is unavailable')
        sent = []
        for name, command in zip(ROBOTS, commands):
            if command is None:
                continue
            client = docking.clients[name]['ENTER']
            if not client.wait_for_server(timeout_sec=20):
                raise RuntimeError(f'{name}: behavior server unavailable')
            goal = DriveOnHeading.Goal()
            goal.target.x, goal.speed = command
            goal.time_allowance.sec = 23
            goal.disable_collision_checks = False
            sent.append((name, client.send_goal_async(goal)))
        results = []
        for name, future in sent:
            if not await_future(node, future, 10) or not future.result().accepted:
                raise RuntimeError(f'{name}: command rejected')
            handle = future.result()
            handles.append(handle)
            results.append((name, handle.get_result_async()))
        interrupted = False
        for name, future in results:
            if not await_future(node, future, 55):
                raise RuntimeError(f'{name}: no terminal result')
            reply = future.result()
            interrupted |= reply.result.error_code == DriveOnHeading.Result.COLLISION_AHEAD
            print(f'[RESULT] {name} {reply.status} {reply.result.error_code}')
        print(f'[OBSERVED] scan={dict(obs.scan_hits)}, costmap={dict(obs.costmap_hits)}, '
              f'monitor={dict(obs.monitor)}, contacts={dict(obs.contacts)}, '
              f'min_map_separation={obs.min_separation:.3f}')
        if obs.contacts:
            raise RuntimeError('Contact with a robot or obstacle was observed')
        if not interrupted and not any(key[2] == CollisionMonitorState.STOP for key in obs.monitor):
            raise RuntimeError('Neither Nav2 nor the Collision Monitor stopped a command')
        if case != 'wall' and not all(obs.scan_hits[name] and obs.costmap_hits[name] for name in ROBOTS):
            raise RuntimeError('Mutual LiDAR and local costmap observations are incomplete')
    finally:
        for handle in handles:
            await_future(node, handle.cancel_goal_async(), 2)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', choices=CASES)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--layout-dir', type=Path)
    args = parser.parse_args()
    poses, commands = CASES[args.scenario]
    if args.prepare:
        if args.layout_dir is None:
            parser.error('--prepare requires --layout-dir')
        prepare(args.layout_dir, args.prepare, poses)
    else:
        run(args.scenario, poses, commands)
