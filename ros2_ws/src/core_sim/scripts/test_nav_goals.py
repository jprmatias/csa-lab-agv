
#!/usr/bin/env python3
"""Send one non-conflicting test goal to each AGV (no task manager yet)."""
import argparse
from pathlib import Path
import yaml

import rclpy
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-agvs', type=int, default=5)
    parser.add_argument('--poses', default=str(Path(__file__).resolve().parents[1] / 'config/agv_poses.yaml'))
    args = parser.parse_args()
    poses = yaml.safe_load(Path(args.poses).read_text())['robots']
    if not 1 <= args.num_agvs <= min(5, len(poses)):
        parser.error('The first movement test supports 1 to 5 AGVs.')

    rclpy.init()
    node = rclpy.create_node('csa_multi_agv_test')
    node.declare_parameter('use_sim_time', True)
    results = []
    try:
        for i, pose in enumerate(poses[:args.num_agvs], 1):
            name = f'agv_{i:02d}'
            client = ActionClient(node, NavigateToPose, f'/{name}/navigate_to_pose')
            if not client.wait_for_server(timeout_sec=15.0):
                print(f'{name}: Nav2 action unavailable')
                continue
            request = NavigateToPose.Goal()
            request.pose.header.frame_id = 'map'
            request.pose.header.stamp = node.get_clock().now().to_msg()
            request.pose.pose.position.x = float(pose['x'])
            request.pose.pose.position.y = -1.65
            request.pose.pose.orientation.w = 1.0
            f = client.send_goal_async(request)
            rclpy.spin_until_future_complete(node, f, timeout_sec=15.0)
            if not f.done() or f.result() is None or not f.result().accepted:
                print(f'{name}: goal rejected / timeout')
                continue
            results.append((name, f.result().get_result_async()))
            print(f'{name}: goal accepted')
        for name, future in results:
            rclpy.spin_until_future_complete(node, future, timeout_sec=180.0)
            if not future.done() or future.result() is None:
                print(f'{name}: result timeout')
            else:
                status = future.result().status
                print(f'{name}: ' + ('SUCCEEDED' if status == GoalStatus.STATUS_SUCCEEDED else f'STATUS {status}'))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
