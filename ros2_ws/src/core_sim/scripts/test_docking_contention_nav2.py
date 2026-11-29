#!/usr/bin/env python3
"""Drive two Gazebo AGVs to conflicting neighbors of a unique pickup."""

import math
import time
from types import SimpleNamespace

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose

from run_factory_v2 import FactoryFleetV2, Stage
from test_substation_nav2 import await_future


def occupy_with_nav2(node, agv, bay, unused_pickup):
    """Establish an occupied dock through an actual navigation action."""
    robot = node.robots[agv]
    probe = SimpleNamespace(task_id=f'fixture-{agv}', pickup=unused_pickup, destination=bay)
    if node.docks.reserve(probe, robot.xy, agv) is None:
        raise RuntimeError(f'Fixture reservation refused for {agv} at {bay}')

    pose = node.docks.get(bay)
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = 'map'
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x, goal.pose.pose.position.y = node.docks.centers[bay]
    goal.pose.pose.orientation.z = math.sin(pose['yaw'] / 2)
    goal.pose.pose.orientation.w = math.cos(pose['yaw'] / 2)
    latest = None

    def feedback(msg):
        nonlocal latest
        observed = msg.feedback.current_pose
        if observed.header.frame_id == 'map':
            latest = observed

    print(f'[FIXTURE] {agv} -> {bay}')
    sent = node.action_clients[agv].send_goal_async(goal, feedback_callback=feedback)
    if not await_future(node, sent, 20) or not sent.result().accepted:
        raise RuntimeError(f'Fixture goal was not accepted for {agv}')

    robot.handle = sent.result()
    result = robot.handle.get_result_async()
    if not await_future(node, result, 120):
        raise RuntimeError(f'Fixture goal timed out for {agv}')
    robot.handle = None
    reply = result.result()
    if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code:
        raise RuntimeError(f'Fixture goal failed for {agv}: {reply}')
    if latest is None:
        raise RuntimeError(f'No map-frame pose observed for {agv}')
    stamp = latest.header.stamp
    age_ns = node.get_clock().now().nanoseconds - (stamp.sec * 10**9 + stamp.nanosec)
    position = latest.pose.position
    xy = (position.x, position.y)
    tolerance = node.docks.goal_tolerance + node.docks.localization_margin
    if not 0 <= age_ns <= 10**9 or not math.dist(xy, node.docks.centers[bay]) <= tolerance:
        raise RuntimeError(f'Fixture pose for {agv} outside {bay}: {xy}, age {age_ns} ns')

    node.docks.occupy(probe.task_id, bay, agv)
    node.docks.release(probe.task_id)
    robot.xy = xy
    robot.stage = Stage.WAITING
    print(f'[FIXTURE] {bay} occupied by {agv} at ({xy[0]:.3f}, {xy[1]:.3f})')


def main():
    """Run in a fresh two-robot simulation and expect a reported resource stall."""
    args = SimpleNamespace(agvs=2, products=1, duration=0, interval=10, max_in_system=25,
                           max_moving=2, retries=2, goal_timeout=420)
    rclpy.init()
    node = FactoryFleetV2(args)
    node.timer.cancel()
    try:
        if not node.ready():
            raise RuntimeError(node.fail_reason)
        occupy_with_nav2(node, 'agv_01', 'Assembly_01', 'Warehouse_08')
        occupy_with_nav2(node, 'agv_02', 'Assembly_03', 'Warehouse_08')

        product = node.factory.create_product('A')
        node.factory.reserve_destination(product)
        node.factory.move_destination_reservation(product, 'Assembly_02')
        node.factory.start_transport(product)
        node.factory.confirm_delivery(product)
        node.factory.advance_time(10)
        node.created = 1
        node.created_at[product] = 0.0
        node.timer.reset()

        deadline = time.monotonic() + 60
        while rclpy.ok() and not (node.failed or node.done) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
        expected = (
            node.failed and not node.done and 'Resource stall: P001 Assembly_02' in node.fail_reason
            and list(node.manager.pending) == ['T001'] and not node.docks.held
            and node.docks.occupied == {'Assembly_01': 'agv_01', 'Assembly_03': 'agv_02'}
            and node.manager.tasks['T001'].state == 'PENDING'
        )
        if not expected:
            raise RuntimeError('The production executor did not preserve the blocked pickup')
        print('[PASS] Both approaches completed physically; blocked pickup preserved and diagnosed')
        node.save_report()
    finally:
        for robot in node.robots.values():
            if robot.handle is not None:
                await_future(node, robot.handle.cancel_goal_async(), 5)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
