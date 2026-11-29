#!/usr/bin/env python3
"""Inject a cancellation of one accepted SERVICE action in an isolated Gazebo run."""

import os

import run_factory_v2
from run_factory_v2 import FactoryFleetV2, Stage


class FaultTrial(FactoryFleetV2):
    injected = False

    def check_navigation(self):
        super().check_navigation()
        if self.failed or self.done or self.injected:
            return
        robot = next(iter(self.robots.values()))
        if robot.handle is None or robot.stage != Stage.PICKUP or robot.maneuver != 'SERVICE':
            return
        task = self.manager.tasks[robot.task_id]
        if task.state != 'ASSIGNED' or self.docks.held.get(robot.target) != task.task_id:
            self.abort('Fault fixture did not find an assigned and reserved pickup')
            return
        self.injected = True
        self.injected_task = task.task_id
        print(f'[INJECT] {task.task_id} assigned to {robot.name}; cancel accepted SERVICE pickup')
        self.request_cancel(robot, 'WP08 controlled cancellation of accepted pickup', 'cancelled')

    def save_report(self):
        if not self.injected:
            self.failed = True
            self.fail_reason = 'Fault injection did not reach an accepted pickup'
        elif not any(event['task'] == self.injected_task and event['category'] == 'cancelled'
                     for event in self.recovery_log):
            self.failed = True
            self.fail_reason = 'Injected cancellation missing from recovery log'
        elif os.environ.get('CSA_WP08_EXPECT_EXHAUSTION') == '1':
            task = self.manager.tasks[self.injected_task]
            if not self.failed or task.state != 'ASSIGNED' or not self.docks.by_task.get(task.task_id):
                self.failed = True
                self.fail_reason = 'Expected exhaustion with pickup and dock claims retained'
            else:
                print('[FAULT CHECK] Exhausted recovery preserved the assigned task and dock claims')
        elif self.done and not self.failed:
            print('[FAULT CHECK] Cancellation recovered and the factory drained')
        super().save_report()


if __name__ == '__main__':
    run_factory_v2.FactoryFleetV2 = FaultTrial
    run_factory_v2.main()
