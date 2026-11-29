
#!/usr/bin/env python3
"""Check Nav2 plans to CSA substations without moving the robot."""

import argparse
import math
from pathlib import Path

import rclpy
import yaml

from action_msgs.msg import GoalStatus
from nav2_msgs.action import ComputePathToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter


ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT / "config/substation_nav_poses.yaml"


def await_future(node, future, seconds):
    rclpy.spin_until_future_complete(
        node, future, timeout_sec=seconds
    )
    return future.done()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--robot", type=int,
        default=1, choices=range(1, 21)
    )

    parser.add_argument(
        "--all", action="store_true",
        help="Check all 50 substations"
    )

    parser.add_argument(
        "--timeout", type=float, default=35.0
    )
    parser.add_argument("--layout-dir", type=Path)
    parser.add_argument("--inside", action="store_true",
                        help="Plan to dock positions instead of their external approaches")

    args = parser.parse_args()

    if (
        not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("--timeout must be positive")

    pose_file = args.layout_dir / "docks.yaml" if args.layout_dir else POSES
    stations = yaml.safe_load(pose_file.read_text(encoding="utf-8"))["stations"]

    if args.all:
        entries = list(stations.items())
    else:
        # Test one substation from each zone first.
        samples = {}

        for name, pose in stations.items():
            zone = name.split("_")[0]
            samples.setdefault(zone, (name, pose))

        entries = list(samples.values())

    rclpy.init()

    node = Node("csa_substation_planner_test")

    node.set_parameters([
        Parameter(
            "use_sim_time",
            Parameter.Type.BOOL,
            True
        )
    ])

    action_name = (
        f"/agv_{args.robot:02d}/compute_path_to_pose"
    )

    client = ActionClient(
        node,
        ComputePathToPose,
        action_name
    )

    failures = []
    tested = 0

    try:
        print(
            f"[SETUP] Waiting for {action_name}"
        )

        if not client.wait_for_server(
            timeout_sec=20.0
        ):
            raise RuntimeError(
                "Nav2 planner unavailable"
            )

        for station_name, pose in entries:
            if not args.inside:
                pose = pose.get("approach", pose)

            goal = ComputePathToPose.Goal()

            goal.goal.header.frame_id = "map"

            goal.goal.header.stamp = (
                node.get_clock().now().to_msg()
            )

            goal.goal.pose.position.x = float(
                pose["x"]
            )

            goal.goal.pose.position.y = float(
                pose["y"]
            )

            yaw = float(pose["yaw"])

            goal.goal.pose.orientation.z = math.sin(
                yaw / 2
            )

            goal.goal.pose.orientation.w = math.cos(
                yaw / 2
            )

            goal.planner_id = "GridBased"
            goal.use_start = False

            sent = client.send_goal_async(goal)

            if not await_future(
                node, sent, args.timeout
            ):
                failures.append(station_name)

                print(
                    f"[FAIL] {station_name}: "
                    "goal response timeout"
                )
                break

            handle = sent.result()

            if handle is None or not handle.accepted:
                failures.append(station_name)
                tested += 1

                print(
                    f"[FAIL] {station_name}: "
                    "goal rejected"
                )
                continue

            result_future = (
                handle.get_result_async()
            )

            if not await_future(
                node, result_future, args.timeout
            ):
                failures.append(station_name)

                print(
                    f"[FAIL] {station_name}: "
                    "planning timeout"
                )

                handle.cancel_goal_async()
                break

            result = result_future.result()
            tested += 1

            success = (
                result.status
                == GoalStatus.STATUS_SUCCEEDED
                and result.result.error_code == 0
            )

            if success:
                print(
                    f"[PASS] {station_name}: "
                    "route found"
                )
            else:
                failures.append(station_name)

                print(
                    f"[FAIL] {station_name}: "
                    f"status={result.status}, "
                    f"code={result.result.error_code}, "
                    f"message={result.result.error_msg}"
                )

        passed = tested - len(failures)

        print(
            f"\n[SUMMARY] {passed}/{len(entries)} "
            "routes confirmed"
        )

        if failures:
            print(
                "[FAILED BAYS]",
                ", ".join(failures)
            )
            raise SystemExit(1)

        print(
            "[PASS] Planning test completed"
        )
        print(
            "[INFO] No movement commands sent"
        )

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

