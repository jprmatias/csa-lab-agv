#!/usr/bin/env python3
"""Crash watchdog action for the Local Conflict Resolver (design 4.8).

Called by the run script when the resolver process died. Reads lcr_state.json (the robots the resolver was holding
or resuming), and for each cancels ALL goals of its NavigateToPose server (CancelGoal with zero uuid / zero stamp).
It NEVER calls conflict_resume: a held robot ends stopped with an explicit CANCELED outcome instead of being released
by an unsupervised process.
"""
import json
from pathlib import Path
import sys
import time

import rclpy
from action_msgs.srv import CancelGoal
from rclpy.node import Node


def main():
    state = Path(sys.argv[1])
    held = []
    try:
        held = sorted(json.loads(state.read_text()).get('robots', {}))
    except (OSError, ValueError) as exc:
        print(f'[FAILSAFE] cannot read {state}: {exc}')
    print(f'[FAILSAFE] resolver died; held robots: {held}', flush=True)
    if not held:
        return 0
    rclpy.init()
    node = Node('lcr_failsafe')
    code = 0
    for name in held:
        cli = node.create_client(CancelGoal, f'/{name}/navigate_to_pose/_action/cancel_goal')
        if not cli.wait_for_service(timeout_sec=5.0):
            print(f'[FAILSAFE] {name}: cancel service unavailable', flush=True)
            code = 1
            continue
        fut = cli.call_async(CancelGoal.Request())      # zero uuid + zero stamp = cancel every goal
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        res = fut.result() if fut.done() else None
        print(f'[FAILSAFE] {name}: cancel return_code={None if res is None else res.return_code} '
              f'goals_canceling={0 if res is None else len(res.goals_canceling)}', flush=True)
        if res is None:
            code = 1
    node.destroy_node()
    rclpy.shutdown()
    return code


if __name__ == '__main__':
    sys.exit(main())
