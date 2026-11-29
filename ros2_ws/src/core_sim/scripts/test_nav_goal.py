#!/usr/bin/env python3
"""Safely test a short Nav2 goal for one CSA AGV using /agv_XX/navigate_to_pose."""
import argparse
import math
from pathlib import Path

import yaml
import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot', type=int, default=1, choices=range(1, 21), metavar='1..20')
    parser.add_argument('--dx', type=float, default=0.55,
                        help='Goal offset in x (m); use a small value for first test')
    parser.add_argument('--dy', type=float, default=0.0)
    parser.add_argument('--poses', default=str(
        Path(__file__).resolve().parents[1] / 'config' / 'agv_poses.yaml'))
    args = parser.parse_args()
    if not (math.isfinite(args.dx) and math.isfinite(args.dy)):
        parser.error('dx and dy must be finite')
    if math.hypot(args.dx, args.dy) > 1.0:
        parser.error('First test goal must be within 1 m of start')
    poses = yaml.safe_load(Path(args.poses).read_text(encoding='utf-8'))['robots']
    if args.robot > len(poses):
        parser.error('Requested AGV has no configured starting pose')
    name = f'agv_{args.robot:02d}'
    start = poses[args.robot - 1]
    goal_x = float(start['x']) + args.dx
    goal_y = float(start['y']) + args.dy
    print(f'{name}: planned goal ({goal_x:.2f}, {goal_y:.2f}) in frame map')
    print('Check that the goal is in free space and path is clear before continuing.')

    rclpy.init()
    node = Node('csa_nav_goal_test', namespace=name)
    node.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
    client = ActionClient(node, NavigateToPose, f'/{name}/navigate_to_pose')
    try:
        if not client.wait_for_server(timeout_sec=30.0):
            print('ERROR: NavigateToPose server not available; check Nav2 lifecycle and TF.')
            return
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = node.get_clock().now().to_msg()
        goal.pose.pose.position.x = goal_x
        goal.pose.pose.position.y = goal_y
        yaw = float(start.get('yaw', 0.0))
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, future, timeout_sec=20.0)
        if not future.done() or future.result() is None:
            print('ERROR: No response to goal request.')
            return
        handle = future.result()
        if not handle.accepted:
            print('Goal rejected.')
            return
        print('Goal accepted, waiting for result (maximum 90 s of wall time)...')
        completed = handle.get_result_async()
        rclpy.spin_until_future_complete(node, completed, timeout_sec=90.0)
        if not completed.done() or completed.result() is None:
            print('Timed out. Cancelling goal.')
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=5.0)
            return
        result = completed.result()
        print('SUCCESS' if result.status == GoalStatus.STATUS_SUCCEEDED
              else f'Navigation finished with status {result.status}')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
