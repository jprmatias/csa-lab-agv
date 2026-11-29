#!/usr/bin/env python3
"""Exercise physical bay approaches, entry and reverse exit in a fresh simulation."""

import argparse
import math
from pathlib import Path
import shutil
import time

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from nav2_msgs.msg import CollisionMonitorState, Costmap
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
import yaml

from physical_docking import PhysicalDocking, SETTLE_NS, navigation_goal, target_reached
from test_substation_nav2 import await_future


def move(node, docking, robot, bay_id, bay, phase):
    """Run one action and check the localized endpoint."""
    client = docking.clients[robot][phase]
    if not client.wait_for_server(timeout_sec=30):
        raise RuntimeError(f'{robot} {phase}: action server unavailable')
    deadline = time.monotonic() + 10
    while True:
        try:
            docking.position(robot)
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            rclpy.spin_once(node, timeout_sec=0.1)
    if phase != 'APPROACH':
        settle = node.get_clock().now().nanoseconds + SETTLE_NS
        deadline = time.monotonic() + 10
        while node.get_clock().now().nanoseconds < settle:
            if time.monotonic() >= deadline:
                raise RuntimeError('Simulation clock stalled before docking maneuver')
            rclpy.spin_once(node, timeout_sec=0.1)
    goal = (navigation_goal(bay['approach'], node.get_clock().now().to_msg())
            if phase == 'APPROACH' else docking.goal(robot, bay, phase))
    print(f'[START] {robot} {phase} {bay_id}', flush=True)
    sent = client.send_goal_async(goal)
    if not await_future(node, sent, 15) or not sent.result().accepted:
        raise RuntimeError(f'{robot} {phase}: acceptance failed')
    handle = sent.result()
    result = handle.get_result_async()
    if not await_future(node, result, 100):
        await_future(node, handle.cancel_goal_async(), 10)
        raise RuntimeError(f'{robot} {phase}: result timeout')
    reply = result.result()
    if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code != 0:
        raise RuntimeError(f'{robot} {phase} at {docking.position(robot)}: {reply.result}')
    position = docking.position(robot)
    if phase != 'APPROACH' and not target_reached(position, bay, phase):
        raise RuntimeError(f'{robot} {phase}: localization check failed at {position}')
    print(f'[ARRIVAL] {robot} {phase} {bay_id} {tuple(round(p, 3) for p in position)}', flush=True)


def main():
    """Run sequential neighboring access, then exercise any remaining bays."""
    parser = argparse.ArgumentParser()
    parser.add_argument('layout', type=Path)
    parser.add_argument('bays', nargs='+')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--neighbor', action='store_true')
    modes.add_argument('--already-aligned', action='store_true',
                       help='Start from the first approach pose in an isolated test fixture')
    modes.add_argument('--aligned-fleet', action='store_true',
                       help='Use one prealigned AGV per bay')
    modes.add_argument('--occupied-neighbors', action='store_true',
                       help='Use three prealigned AGVs, entering the central bay last')
    modes.add_argument('--prepare-aligned', type=Path,
                       help='Generate a separate test layout with one AGV at each approach')
    args = parser.parse_args()
    stations = yaml.safe_load((args.layout / 'docks.yaml').read_text())['stations']
    if args.neighbor and len(args.bays) < 2:
        parser.error('--neighbor requires at least two bays')
    if args.occupied_neighbors and (len(args.bays) != 3 or len(set(args.bays)) != 3):
        parser.error('--occupied-neighbors requires the two distinct neighbors, then the central bay')
    for bay in args.bays:
        if 'approach' not in stations.get(bay, {}):
            parser.error(f'{bay} has no physical bay')
    if (args.aligned_fleet or args.prepare_aligned) and (
            len(args.bays) > 20 or len(set(args.bays)) != len(args.bays)):
        parser.error('Aligned fixtures require 1–20 distinct bays')
    if args.prepare_aligned:
        args.prepare_aligned.mkdir(parents=True, exist_ok=False)
        for asset in ('world.sdf', 'map.yaml', 'map.pgm', 'docks.yaml'):
            shutil.copyfile(args.layout / asset, args.prepare_aligned / asset)
        spawns = [dict(stations[bay]['approach'], z=0.15) for bay in args.bays]
        (args.prepare_aligned / 'spawns.yaml').write_text(yaml.safe_dump({'robots': spawns}))
        return

    count = len(args.bays) if args.aligned_fleet or args.occupied_neighbors else 2 if args.neighbor else 1
    names = [f'agv_{index:02d}' for index in range(1, count + 1)]
    rclpy.init()
    node = Node('csa_physical_bay_test', parameter_overrides=[Parameter('use_sim_time', value=True)])
    docking = PhysicalDocking(node, names)
    scans = {}
    grids = {}

    def safety_state(name, message):
        if message.action_type not in (message.STOP, message.SLOWDOWN):
            return
        scan = scans.get(name)
        if scan is None:
            return
        hits = []
        for index, distance in enumerate(scan.ranges):
            if not math.isfinite(distance):
                continue
            angle = scan.angle_min + index * scan.angle_increment
            x = distance * math.cos(angle) - 0.064
            y = distance * math.sin(angle)
            if abs(x) <= 0.42 and abs(y) <= 0.28:
                hits.append((round(x, 3), round(y, 3)))
        print(f'[SAFETY] {name} {message.polygon_name} near hits={hits[:12]}', flush=True)

    for name in names:
        node.create_subscription(
            LaserScan, f'/{name}/scan',
            lambda msg, name=name: scans.update({name: msg}), qos_profile_sensor_data,
        )
        node.create_subscription(
            Costmap, f'/{name}/local_costmap/costmap_raw',
            lambda msg, name=name: grids.update({name: msg}), qos_profile_sensor_data,
        )
        node.create_subscription(
            CollisionMonitorState, f'/{name}/collision_monitor_state',
            lambda msg, name=name: safety_state(name, msg), 10,
        )

    def visit(robot, bay, phases):
        for phase in phases:
            try:
                move(node, docking, robot, bay, stations[bay], phase)
            except RuntimeError:
                grid = grids.get(robot)
                if grid:
                    tf = docking.buffers[robot].lookup_transform(grid.header.frame_id,
                                                                'base_footprint', Time())
                    p = tf.transform.translation
                    meta = grid.metadata
                    x = math.floor((p.x - meta.origin.position.x) / meta.resolution)
                    y = math.floor((p.y - meta.origin.position.y) / meta.resolution)
                    for row in range(y + 10, y - 11, -1):
                        print(''.join(
                            'R' if (col, row) == (x, y) else
                            '#' if grid.data[row * meta.size_x + col] >= 254 else
                            '+' if grid.data[row * meta.size_x + col] == 253 else '.'
                            for col in range(x - 10, x + 11)
                        ))
                raise

    try:
        bays = args.bays
        if args.occupied_neighbors:
            left, right, center = bays
            visit('agv_01', left, ('ENTER',))
            visit('agv_02', right, ('ENTER',))
            visit('agv_03', center, ('ENTER', 'EXIT'))
            for robot, bay in (('agv_01', left), ('agv_02', right)):
                if not target_reached(docking.position(robot), stations[bay], 'ENTER'):
                    raise RuntimeError(f'{robot} no longer occupies {bay}')
            bays = ()
        if args.aligned_fleet:
            failures = []
            for robot, bay in zip(names, bays):
                try:
                    visit(robot, bay, ('ENTER', 'EXIT'))
                except RuntimeError as exc:
                    failures.append(bay)
                    print(f'[FAILED] {robot} {bay}: {exc}', flush=True)
            if failures:
                raise RuntimeError(f'Incomplete bay maneuvers: {", ".join(failures)}')
            bays = ()
        if args.already_aligned:
            first, *bays = bays
            visit('agv_01', first, ('ENTER', 'EXIT'))
        if args.neighbor:
            left, right, *other_bays = bays
            for bay in other_bays:
                visit('agv_01', bay, ('APPROACH', 'ENTER', 'EXIT'))
            visit('agv_01', left, ('APPROACH', 'ENTER'))
            visit('agv_02', right, ('APPROACH', 'ENTER', 'EXIT'))
            visit('agv_01', left, ('EXIT',))
            bays = ()
        for bay in bays:
            visit('agv_01', bay, ('APPROACH', 'ENTER', 'EXIT'))
        print('[PASS] All requested physical maneuvers reached verified map poses')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
