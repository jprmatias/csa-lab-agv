#!/usr/bin/env python3
"""Interrupt live docking, LiDAR or the clock in an isolated Gazebo instance."""

import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from physical_docking import coordinates
from run_factory_v2 import FactoryFleetV2, NAVIGATING


class InterruptedDockingFleet(FactoryFleetV2):
    """Inject one real action cancellation after the Waffle reaches the mouth."""

    def __init__(self, args, interrupted_phase, fault):
        super().__init__(args)
        self.interrupted_phase = interrupted_phase
        self.fault = fault
        self.interrupted = False
        self.reverse_sent = False
        self.forward_scans = True
        self.motion_seen = False
        self.safety_stop_seen = False
        self.frozen_ns = None
        if fault == 'LIDAR':
            self.relay = self.create_publisher(LaserScan, '/agv_01/scan', qos_profile_sensor_data)
            self.create_subscription(LaserScan, '/agv_01/scan_raw', self.relay_scan,
                                     qos_profile_sensor_data)
            self.create_subscription(TwistStamped, '/agv_01/cmd_vel_safe', self.observe_velocity,
                                     qos_profile_sensor_data)
        if fault == 'CLOCK':
            from gz.transport import Node
            self.gz = Node()

    def relay_scan(self, message):
        if self.forward_scans:
            self.relay.publish(message)

    def observe_velocity(self, message):
        if abs(message.twist.linear.x) > 0.01:
            self.motion_seen = True
        elif not self.forward_scans and self.robots['agv_01'].stage in NAVIGATING:
            self.safety_stop_seen = True

    def pause_world(self, pause):
        from gz.msgs.boolean_pb2 import Boolean
        from gz.msgs.world_control_pb2 import WorldControl
        ok, response = self.gz.request('/world/csa_factory/control', WorldControl(pause=pause),
                                       WorldControl, Boolean, 2000)
        if not (ok and response.data):
            raise RuntimeError(f'Gazebo rejected WorldControl pause={pause}')

    def ready(self):
        if self.fault == 'LIDAR':
            self.starting = True
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.2)
                if all(client.server_is_ready() for client in self.action_clients.values()):
                    break
            self.starting = False
        return super().ready()

    def send_phase(self, robot, phase, retry=False):
        super().send_phase(robot, phase, retry)
        if phase in ('RETREAT', 'RESUME_EXIT') and robot.awaiting_acceptance:
            self.reverse_sent = True

    def check_navigation(self):
        super().check_navigation()
        if (self.fault == 'LIDAR' and not self.forward_scans
                and any(event['category'] == 'sensor' for event in self.recovery_log)):
            if not self.safety_stop_seen:
                raise RuntimeError('No zero command from Collision Monitor during LiDAR loss')
            self.forward_scans = True
            print('[INJECT] Restored real Gazebo LiDAR stream')
        if self.failed or self.done or self.interrupted:
            return
        robot = self.robots['agv_01']
        if (robot.stage not in NAVIGATING or robot.maneuver != self.interrupted_phase
                or robot.handle is None):
            return
        try:
            position = self.physical.position(robot.name)
        except RuntimeError:
            return
        entering = self.interrupted_phase == 'ENTER'
        bay = robot.target if entering else robot.inside
        depth, _, _ = coordinates(position, self.docks.get(bay)['mouth'])
        if not 0.04 <= depth <= 0.20:
            return
        task = self.manager.tasks[robot.task_id]
        if entering and (task.state != 'ASSIGNED' or self.docks.held.get(bay) != task.task_id):
            raise RuntimeError('Pickup or reservation changed before entry verification')
        if not entering and (task.state != 'IN_TRANSIT' or self.docks.occupied.get(bay) != robot.name):
            raise RuntimeError('Task or occupancy changed before exit verification')
        if self.fault == 'LIDAR' and not self.motion_seen:
            raise RuntimeError('No motion observed before LiDAR fault')
        print(f'[INJECT] {self.fault} during {self.interrupted_phase} at depth {depth:.3f} m '
              f'with {task.task_id} still {task.state}')
        self.interrupted = True
        if self.fault == 'LIDAR':
            self.forward_scans = False
        elif self.fault == 'CLOCK':
            self.pause_world(True)
            self.frozen_ns = self.get_clock().now().nanoseconds
        else:
            self.request_cancel(robot, 'controlled test cancellation during docking', 'cancelled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=Path)
    parser.add_argument('--phase', choices=('ENTER', 'EXIT'), default='ENTER')
    parser.add_argument('--fault', choices=('CANCEL', 'LIDAR', 'CLOCK'), default='CANCEL')
    args = parser.parse_args()
    config = SimpleNamespace(
        layout_dir=args.layout, agvs=2, products=1, duration=0, interval=10,
        max_in_system=25, max_moving=1, retries=4, goal_timeout=240,
        retry_backoff=2, recovery_timeout=240, ack_timeout=15,
        feedback_timeout=30, clock_timeout=3 if args.fault == 'CLOCK' else 25,
    )
    rclpy.init()
    node = InterruptedDockingFleet(config, args.phase, args.fault)
    try:
        if not node.ready():
            raise RuntimeError(node.fail_reason)
        deadline = time.monotonic() + 600.0
        while rclpy.ok() and not node.done and not node.failed and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            node.check_navigation()
        if not node.done and not node.failed:
            node.abort('Physical recovery test deadline expired')
        if args.fault == 'CLOCK':
            robot = node.robots['agv_01']
            task = node.manager.tasks[robot.task_id]
            assert node.interrupted and node.fail_reason == 'Gazebo clock interrupted'
            assert 0 <= node.get_clock().now().nanoseconds - node.frozen_ns < 500_000_000
            if args.phase == 'ENTER':
                assert task.state == 'ASSIGNED' and node.docks.held[robot.target] == task.task_id
            else:
                assert task.state == 'IN_TRANSIT' and node.docks.occupied[robot.inside] == robot.name
            assert len(node.manager.tasks) == 1 and not node.done and not node.reverse_sent
            print('[PASS] Stalled clock detected in wall time. Task and dock claims retained.')
        elif not (node.interrupted and node.reverse_sent and node.done and not node.failed):
            raise RuntimeError(f'Expected cancellation, verified reverse and complete production. '
                               f'Observed {node.interrupted=}, {node.reverse_sent=}: {node.fail_reason}')
        else:
            assert len(node.manager.tasks) == 3 and not node.docks.held
            assert all(task.state == 'COMPLETED' for task in node.manager.tasks.values())
            print(f'[PASS] {args.fault} during {args.phase} recovered. All three transports completed.')
    finally:
        node.save_report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
