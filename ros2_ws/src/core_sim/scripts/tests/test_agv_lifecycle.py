#!/usr/bin/env python3
"""Exercise the V2 executor with real ROS messages and mocked Nav2 actions."""

import math
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.time import Time

from run_factory_v2 import FactoryFleetV2, Stage


class MockGoal:
    """Allow tests to control the acceptance, feedback and result separately."""

    def __init__(self, pose, feedback_callback, clock):
        self.pose = pose
        self.feedback_callback = feedback_callback
        self.clock = clock
        self.response = Future()
        self.result = Future()
        self.accepted = True
        self.cancel_requests = 0

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancel_requests += 1

    def feedback(self, *, xy=None, frame='map', stamp=None):
        msg = NavigateToPose.Feedback()
        pose = msg.current_pose
        pose.header.frame_id = frame
        pose.header.stamp = stamp if stamp is not None else self.clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = xy or (
            self.pose.pose.position.x, self.pose.pose.position.y,
        )
        self.feedback_callback(SimpleNamespace(feedback=msg))

    def finish(self, status=GoalStatus.STATUS_SUCCEEDED, error=0, feedback=True):
        if not self.response.done():
            self.response.set_result(self)
        if feedback:
            self.feedback()
        self.result.set_result(SimpleNamespace(
            status=status, result=NavigateToPose.Result(error_code=error),
        ))


class MockActionClient:
    """Record goals sent through the production dispatcher."""

    def __init__(self, node, action, name):
        self.node = node
        self.name = name
        self.goals = []

    def send_goal_async(self, goal, feedback_callback):
        sent = MockGoal(goal.pose, feedback_callback, lambda: self.node.get_clock())
        self.goals.append(sent)
        return sent.response


class TestAGVLifecycle(unittest.TestCase):
    """Cover factory work, physical reservations and action lifetime."""

    def setUp(self):
        self.now = 1.0

    def fleet(self, products=1, duration=0, interval=10, max_moving=1, retries=2, **settings):
        args = SimpleNamespace(
            agvs=2, products=products, duration=duration, interval=interval,
            max_in_system=25, max_moving=max_moving, retries=retries, goal_timeout=420,
        )
        vars(args).update(settings)
        with (
            patch('run_factory_v2.Node.__init__', return_value=None),
            patch('run_factory_v2.ActionClient', MockActionClient),
            patch.object(FactoryFleetV2, 'set_parameters'),
            patch.object(FactoryFleetV2, 'create_timer'),
            patch.object(FactoryFleetV2, 'get_clock',
                         return_value=SimpleNamespace(now=lambda: Time(seconds=self.now))),
        ):
            node = FactoryFleetV2(args)
            node.get_clock = lambda: SimpleNamespace(now=lambda: Time(seconds=self.now))
        node.tick()
        return node

    def tick(self, node, seconds=0.25):
        self.now += seconds
        node.tick()
        self.assertFalse(node.failed, node.fail_reason)

    def test_immediate_next_task(self):
        node = self.fleet(products=2, interval=1)
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        self.assertEqual(node.action_clients[first.name].name, '/agv_01/navigate_to_pose')
        goals[-1].finish()
        self.tick(node, 1)
        self.assertEqual(list(node.manager.pending), ['T002'])
        goals[-1].finish()
        self.assertEqual([t.state for t in node.manager.tasks.values()],
                         ['COMPLETED', 'ASSIGNED'])
        self.assertEqual((first.stage, first.task_id), (Stage.PICKUP, 'T002'))
        self.assertTrue(first.target.startswith('Warehouse_'))
        self.assertEqual(len(goals), 3)

    def test_wait_during_processing_then_pick_up_at_same_dock(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        goals[-1].finish()
        bay = first.target
        goals[-1].finish()
        self.tick(node, 5)
        self.assertEqual(node.factory.products['P001'].state, 'PROCESSING')
        self.assertTrue(node.generation_finished())
        self.assertFalse(node.production_finished())
        self.assertIsNone(node.manager.agvs[first.name])
        self.assertEqual(first.stage, Stage.WAITING)
        self.assertEqual(len(goals), 2)
        self.tick(node, 5)
        self.assertEqual((first.stage, first.target), (Stage.PICKUP, bay))
        self.assertEqual(len(goals), 3)

    def test_occupied_dock_requires_evidence_of_departure(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        goals[-1].finish()
        bay = first.target
        goals[-1].finish()
        self.assertEqual(node.docks.occupied, {bay: first.name})
        competing = SimpleNamespace(task_id='other', pickup=bay, destination='Quality')
        self.assertIsNone(node.docks.reserve(competing, first.xy, 'agv_02'))
        self.tick(node, 10)
        goals[-1].finish()
        departure = goals[-1]
        departure.feedback()
        self.assertIn(bay, node.docks.occupied)
        departure.feedback(xy=(math.nan, 0.0))
        departure.finish(feedback=False)
        self.assertNotIn(bay, node.docks.occupied)
        self.assertIsNotNone(node.docks.reserve(competing, first.xy, 'agv_02'))

    def test_missing_or_stale_position_keeps_dock_protected(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        pickup = first.target
        goals[-1].finish()
        goals[-1].feedback(frame='odom')
        goals[-1].feedback(stamp=Time(seconds=0.5).to_msg())
        goals[-1].feedback(stamp=Time(seconds=self.now + 1).to_msg())
        goals[-1].finish(feedback=False)
        self.assertEqual(node.docks.occupied[pickup], first.name)

    def test_delayed_result_cannot_clear_a_dock_using_old_feedback(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        pickup = first.target
        goals[-1].finish()
        goals[-1].feedback()
        self.now += 2
        goals[-1].finish(feedback=False)
        self.assertEqual(node.docks.occupied[pickup], first.name)
        self.assertEqual(first.stage, Stage.WAITING)

    def test_duration_mode_waits_for_future_generation_and_then_drains(self):
        node = self.fleet(products=0, duration=90, interval=60)
        self.tick(node)
        self.drain(node)
        self.assertEqual(node.created, 1)
        self.assertFalse(node.production_finished())
        self.assertFalse(node.done)
        self.tick(node, node.next_product_time - node.factory.time + 0.25)
        self.assertEqual(node.created, 2)
        self.tick(node, 40)
        self.assertTrue(node.generation_finished())
        self.assertFalse(node.production_finished())
        self.drain(node)
        self.assertTrue(node.done)
        self.assertEqual(len(node.manager.tasks), 8)

    def test_final_completion_with_occupied_dock(self):
        node = self.fleet()
        self.tick(node)
        self.drain(node)
        self.assertTrue(node.done)
        self.assertTrue(node.production_finished())
        self.assertEqual(len(node.manager.tasks), 3)
        self.assertFalse(node.docks.held)
        self.assertTrue(node.docks.occupied)
        self.assertEqual(sum(r.nav_success for r in node.robots.values()), 6)

    def test_failed_cancelled_and_stale_actions_keep_state_consistent(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        task = node.manager.tasks[first.task_id]
        old = first.epoch
        goals[-1].finish(GoalStatus.STATUS_ABORTED, error=9002)
        self.assertEqual((first.stage, task.state), (Stage.RETRY, 'ASSIGNED'))
        self.assertEqual(len(node.docks.held), 2)
        self.assertEqual(node.factory.products['P001'].state, 'READY_FOR_PICKUP')
        with patch('run_factory_v2.time.monotonic', return_value=first.retry_at):
            node.check_navigation()
        stale = Future()
        stale.set_result(SimpleNamespace(accepted=False))
        node.on_accepted(first.name, old, stale)
        self.assertEqual(first.stage, Stage.PICKUP)
        goals[-1].finish()
        self.assertEqual(task.state, 'IN_TRANSIT')
        delivery = goals[-1]
        delivery.response.set_result(delivery)
        with patch('run_factory_v2.time.monotonic',
                   return_value=first.started_wall + 421):
            node.check_navigation()
        self.assertEqual(first.stage, Stage.CANCELLING)
        self.assertEqual(delivery.cancel_requests, 1)
        delivery.finish(GoalStatus.STATUS_CANCELED, feedback=False)
        node.on_result(first.name, first.epoch - 1, delivery.result)
        self.assertEqual((first.stage, task.state), (Stage.RETRY, 'IN_TRANSIT'))
        self.assertEqual(node.factory.products['P001'].state, 'IN_TRANSPORT')
        self.assertEqual(node.docks.held[first.target], task.task_id)
        self.assertEqual(node.docks.occupied[first.docks[0]], first.name)
        self.assertNotIn('delivery', node.task_times[task.task_id])

    def test_success_status_with_nav2_error_does_not_confirm(self):
        node = self.fleet(retries=0)
        self.tick(node)
        first = node.robots['agv_01']
        node.action_clients[first.name].goals[-1].finish(error=9002)
        self.assertTrue(node.failed)
        self.assertFalse(node.production_finished())
        self.assertEqual(node.manager.tasks[first.task_id].state, 'ASSIGNED')
        self.assertEqual(len(node.docks.held), 2)

    def test_delayed_acceptance_waits_for_terminal_result_before_retry(self):
        node = self.fleet()
        self.tick(node)
        robot = node.robots['agv_01']
        goals = node.action_clients[robot.name].goals
        goal = goals[0]
        with patch('run_factory_v2.time.monotonic', return_value=robot.started_wall + 16):
            node.check_navigation()
            self.assertTrue(robot.acceptance_expired)
            goal.response.set_result(goal)
            self.assertEqual(goal.cancel_requests, 1)
            self.assertEqual(robot.stage, Stage.CANCELLING)
            node.check_navigation()
        self.assertEqual(len(goals), 1)
        goal.finish()
        self.assertEqual(robot.stage, Stage.RETRY)
        self.assertEqual(node.manager.tasks[robot.task_id].state, 'ASSIGNED')
        self.assertEqual(len(node.docks.held), 2)
        with patch('run_factory_v2.time.monotonic', return_value=robot.retry_at):
            node.check_navigation()
        self.assertEqual(len(goals), 2)

    def test_rejected_goal_keeps_both_reservations_for_retry(self):
        node = self.fleet()
        self.tick(node)
        first = node.robots['agv_01']
        rejected = node.action_clients[first.name].goals[-1]
        rejected.accepted = False
        rejected.response.set_result(rejected)
        self.assertEqual(first.stage, Stage.RETRY)
        self.assertEqual(node.docks.held, dict.fromkeys(first.docks, first.task_id))
        self.assertEqual(node.docks.occupied, {})
        self.assertEqual(node.manager.tasks[first.task_id].state, 'ASSIGNED')

    def test_waiting_agv_blocks_nearby_delivery_and_station_is_reassigned(self):
        node = self.fleet(products=2, interval=1)
        self.tick(node)
        first, second = node.robots.values()
        first_goals = node.action_clients[first.name].goals
        first_goals[-1].finish()
        first_goals[-1].finish()
        self.assertEqual(first.stage, Stage.WAITING)
        node.factory.advance_time(1)
        node.spawn_products()
        node.manager.discover_tasks()
        task = node.manager.tasks['T002']
        self.assertEqual(task.destination, 'Assembly_02')
        self.assertIsNone(node.docks.reserve(task, second.xy, second.name))
        node.dispatch(preferred=second)
        self.assertEqual(task.destination, 'Assembly_03')
        self.assertEqual(node.factory.products['P002'].reserved_station_id, 'Assembly_03')
        self.assertEqual(node.factory.stations['Assembly_02'].state, 'AVAILABLE')
        self.assertEqual(node.factory.stations['Assembly_01'].state, 'PROCESSING')
        self.assertEqual(node.docks.occupied['Assembly_01'], first.name)
        self.assertEqual(first.stage, Stage.WAITING)
        self.assertEqual(len(first_goals), 2)

    def test_allocation_failure_rolls_back_docks_and_keeps_work_queued(self):
        node = self.fleet()
        node.spawn_products()
        node.manager.discover_tasks()
        with patch.object(node.manager, 'assign_task', side_effect=RuntimeError('allocation failed')):
            with self.assertRaisesRegex(RuntimeError, 'allocation failed'):
                node.dispatch()
        self.assertEqual(node.docks.held, {})
        self.assertEqual(node.docks.by_task, {})
        self.assertEqual(node.docks.owners, {})
        self.assertEqual(list(node.manager.pending), ['T001'])
        self.assertEqual(node.factory.stations['Assembly_01'].state, 'RESERVED')

    def test_stale_delivery_cannot_change_a_new_reservation(self):
        node = self.fleet(products=2, interval=1)
        self.tick(node)
        first = node.robots['agv_01']
        goals = node.action_clients[first.name].goals
        goals[-1].finish()
        self.tick(node, 1)
        epoch, delivery = first.epoch, goals[-1]
        delivery.finish()
        self.assertEqual(first.task_id, 'T002')
        held = dict(node.docks.held)
        occupied = dict(node.docks.occupied)
        node.on_result(first.name, epoch, delivery.result)
        previous = node.manager.confirm_delivery(first.name, 'T001')
        self.assertEqual(previous.state, 'COMPLETED')
        self.assertEqual(node.manager.agvs[first.name], 'T002')
        self.assertEqual(node.docks.held, held)
        self.assertEqual(node.docks.occupied, occupied)

    def test_fifo_skips_temporarily_blocked_pickup_and_recovers(self):
        node = self.fleet(products=2)
        self.place_product_at_assembly(node, 'Assembly_01')
        node.factory.create_product('B', 'REWORK')
        node.created = 2
        first, second = node.robots.values()
        self.place_robot_at_dock(node, second.name, 'Assembly_01', 'Home_05')
        node.manager.discover_tasks()
        node.dispatch()
        self.assertEqual(first.task_id, 'T002')
        self.assertEqual(list(node.manager.pending), ['T001'])
        first_goals = node.action_clients[first.name].goals
        first_goals[-1].finish()
        first_goals[-1].finish()
        self.assertEqual(second.task_id, 'T001')
        self.assertEqual(second.target, 'Assembly_01')
        self.assertEqual(node.docks.occupied['Assembly_01'], second.name)

    def test_quiescent_dock_stall_reports_blockage_without_discarding_work(self):
        node = self.fleet()
        self.place_product_at_assembly(node, 'Assembly_02')
        node.created = 1
        self.place_robot_at_dock(node, 'agv_01', 'Assembly_01', 'Home_01')
        self.place_robot_at_dock(node, 'agv_02', 'Assembly_03', 'Home_05')
        self.tick(node)
        self.assertEqual(list(node.manager.pending), ['T001'])
        self.assertFalse(node.production_finished())
        self.now += 15
        node.tick()
        self.assertTrue(node.failed)
        self.assertIn('Resource stall: P001 Assembly_02 -> Quality', node.fail_reason)
        self.assertEqual(list(node.manager.pending), ['T001'])
        self.assertFalse(node.done)
        self.assertEqual(set(node.docks.occupied), {'Assembly_01', 'Assembly_03'})

    def test_two_agvs_can_complete_independently(self):
        node = self.fleet(products=2, interval=1, max_moving=2)
        self.tick(node)
        self.tick(node, 1)
        first, second = node.robots.values()
        first_goals = node.action_clients[first.name].goals
        second_goals = node.action_clients[second.name].goals
        self.assertNotEqual(first.task_id, second.task_id)
        self.assertTrue(set(first.docks).isdisjoint(second.docks))
        node.dispatch()
        self.assertEqual((len(first_goals), len(second_goals)), (1, 1))
        second_goals[-1].finish()
        second_goals[-1].finish()
        self.assertEqual((first.stage, second.stage), (Stage.PICKUP, Stage.WAITING))
        first_goals[-1].finish()
        first_goals[-1].finish()
        self.assertEqual((first.stage, second.stage), (Stage.WAITING, Stage.WAITING))
        self.assertEqual((len(first_goals), len(second_goals)), (2, 2))
        self.assertEqual([p.state for p in node.factory.products.values()], ['PROCESSING'] * 2)
        self.assertEqual([s.product_id for s in node.factory.stations.values()
                          if s.state == 'PROCESSING'], ['P001', 'P002'])
        self.drain(node)
        self.assertTrue(node.done)
        self.assertEqual(len(node.manager.tasks), 8)

    def test_five_product_workflow_still_completes_17_tasks(self):
        node = self.fleet(products=5, interval=1, max_moving=2)
        self.tick(node)
        self.drain(node)
        self.assertTrue(node.done)
        self.assertEqual(len(node.manager.tasks), 17)
        self.assertEqual([p.state for p in node.factory.products.values()],
                         ['COMPLETED', 'COMPLETED', 'REJECTED', 'COMPLETED', 'COMPLETED'])
        self.assertTrue(node.factory.products['P002'].reworked)
        self.assertEqual(sum(r.nav_success for r in node.robots.values()), 34)

    def place_product_at_assembly(self, node, bay):
        product_id = node.factory.create_product('A')
        node.factory.reserve_destination(product_id)
        if node.factory.products[product_id].reserved_station_id != bay:
            node.factory.move_destination_reservation(product_id, bay)
        node.factory.start_transport(product_id)
        node.factory.confirm_delivery(product_id)
        node.factory.advance_time(10)

    def place_robot_at_dock(self, node, agv, bay, pickup):
        probe = SimpleNamespace(task_id=f'probe-{agv}', pickup=pickup, destination=bay)
        self.assertIsNotNone(node.docks.reserve(probe, node.docks.centers[pickup], agv))
        self.assertTrue(node.docks.occupy(probe.task_id, bay, agv))
        node.docks.release(probe.task_id)
        node.robots[agv].stage = Stage.WAITING

    def drain(self, node):
        """Complete scripted goals until the current products are drained."""
        for _ in range(40):
            for robot in node.robots.values():
                if robot.stage in (Stage.PICKUP, Stage.DELIVERY):
                    self.assertNotIn(robot.target.split('_')[0], ('PARK', 'Home'))
                    node.action_clients[robot.name].goals[-1].finish()
            if node.done or (not node.generation_finished() and
                             all(p.state in ('COMPLETED', 'REJECTED')
                                 for p in node.factory.products.values())):
                return
            self.tick(node, 2)
        self.fail('Factory did not drain after 40 ticks')


if __name__ == '__main__':
    unittest.main()
