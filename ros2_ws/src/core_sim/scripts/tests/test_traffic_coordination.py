"""Verify WP08 traffic policy, spawn envelopes and movement budgets."""

import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from action_msgs.msg import GoalStatus

import yaml

import test_agv_lifecycle
from traffic_coordination import CorridorAccess, FreeMap, TrafficCoordinator, TrafficSample
from docking_manager import DockingManager

LAYOUT = Path(__file__).resolve().parents[4] / 'layouts/wp03'


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.grid = FreeMap(LAYOUT / 'map.yaml')
        self.traffic = TrafficCoordinator(self.grid, SimpleNamespace(
            traffic_window=5, traffic_peer_radius=0.9, traffic_hold_timeout=15,
        ))

    def sample(self, x, y, yaw, goal=None, safety=0, progress=0, speed=0):
        return TrafficSample((x, y, yaw), speed, goal, 'T001' if goal else '',
                             safety, goal is None, progress)

    def test_spawn_envelopes(self):
        spawns = yaml.safe_load((LAYOUT / 'spawns.yaml').read_text())['robots'][:5]
        points = [(p['x'], p['y']) for p in spawns]
        self.assertEqual(len(set(points)), 5)
        self.assertTrue(all(self.grid.free(xy, 0.30) for xy in points))
        self.assertGreaterEqual(min(math.dist(a, b) for a in points for b in points if a != b), 1.8)

    def test_persistent_mutual_conflict_and_temporary_clear(self):
        samples = {
            'agv_01': self.sample(-0.4, -3.3, 0, (1, -3.3), 1),
            'agv_02': self.sample(0.3, -3.3, math.pi, (-1, -3.3), 2),
        }
        self.assertFalse(self.traffic.observe(0, samples))
        self.assertFalse(self.traffic.observe(4.99, samples))
        conflict, event = self.traffic.observe(5, samples)[0]
        self.assertEqual(conflict, tuple(samples))
        self.assertEqual(event['kind'], 'mutual')
        samples['agv_02'] = self.sample(0.5, -3.3, math.pi, (-1, -3.3), 2, speed=0.2)
        self.assertFalse(self.traffic.observe(6, samples))
        self.assertEqual(event['duration_s'], 6)
        self.assertEqual(event['outcome'], 'cleared_without_intervention')

    def test_nav_action_ending_without_motion_does_not_show_clearance(self):
        samples = {
            'agv_01': self.sample(-0.4, -3.3, 0, (1, -3.3), 1),
            'agv_02': self.sample(0.3, -3.3, math.pi),
        }
        self.traffic.observe(0, samples)
        _, event = self.traffic.observe(5, samples)[0]
        event['decision'] = 'retain_nav2_recovery'
        samples['agv_01'] = self.sample(-0.4, -3.3, 0, safety=1, progress=1)
        self.assertFalse(self.traffic.observe(6, samples))
        self.assertEqual(event['outcome'], 'detection_ended_without_motion')

    def test_two_stationary_service_robots_are_not_a_conflict(self):
        samples = {name: self.sample(x, -3.3, 0, safety=1) for name, x in (('a', 0), ('b', .5))}
        self.traffic.observe(0, samples)
        self.assertFalse(self.traffic.observe(10, samples))
        self.assertFalse(self.traffic.events)

    def test_quality_frontage_fifo_with_independent_east_traffic(self):
        access = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        self.assertTrue(access.request('agv_02', (-1.79, -.64), (-1.73, -2.55), 'T014', 0))
        self.assertFalse(access.request('agv_03', (-1.72, -1.2), (-3.04, 5.44), 'T013', 1))
        self.assertFalse(access.request('agv_05', (-1.79, -1.81), (-1.73, -1.53), 'T012', 2))
        self.assertTrue(access.request('agv_01', (1.72, -2.55), (1.73, .51), 'T011', 2))
        access.release('agv_02')
        self.assertFalse(access.request('agv_05', (-1.79, -1.81), (-1.73, -1.53), 'T012', 3))
        self.assertTrue(access.request('agv_03', (-1.72, -1.2), (-3.04, 5.44), 'T013', 3))
        access.release('agv_03')
        self.assertTrue(access.request('agv_05', (-1.79, -1.81), (-1.73, -1.53), 'T012', 4))
        self.assertEqual(access.events[-1]['wait_s'], 2)

    def test_release_needs_observed_transit_and_verified_clearance(self):
        access = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        name = 'agv_03'
        goal = (-3.04, 5.44)
        self.assertTrue(access.request(name, (-1.72, -1.2), goal, 'T013', 0))
        access.observe_departure(name, (-2.7, 3.6), goal, 1)
        self.assertIn('quality_frontage', access.claims[name])
        access.observe_departure(name, (-1.71, -1.0), goal, 2)
        access.observe_departure(name, (-2.23, 3.2), goal, 8)
        self.assertIn('quality_frontage', access.claims[name])
        access.observe_departure(name, (-2.7, 3.6), goal, 9)
        self.assertNotIn(name, access.claims)
        self.assertEqual(access.events[0]['observed_departures'][0]['sim_s'], 9)

    def test_new_exits_cannot_starve_an_older_arrival(self):
        access = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        arrival = ('agv_02', (.47, -6.40), (1.73, 2.55), 'T007')
        inside = ('agv_04', (1.73, 1.53), (1.73, .51), 'T017')
        exit_request = ('agv_05', (1.73, 3.08), (-1.73, 2.55), 'T019')
        self.assertTrue(access.request('agv_01', (1.7, -.5), (1.73, 1.53), 'T004', 80))
        self.assertFalse(access.request(*arrival, 99))
        access.release('agv_01', 120)
        self.assertFalse(access.request(*inside, 120))
        self.assertFalse(access.request(*exit_request, 120))
        self.assertTrue(access.request(*arrival, 120))
        access.release('agv_02', 134)
        self.assertTrue(access.request(*exit_request, 134))
        access.release('agv_05', 142)
        self.assertTrue(access.request(*inside, 142))

    def test_exit_blocking_the_older_arrival_gets_the_strip_first(self):
        access = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        arrival = ('agv_05', (-4.95, -4.83), (-1.73, 1.53), 'T025')
        departure = ('agv_01', (-1.73, -.57), (-2.55, -6.44), 'T022')
        self.assertTrue(access.request('agv_02', (1.70, -2.51), (-1.73, -2.55), 'T023', 570))
        self.assertFalse(access.request(*arrival, 575))
        self.assertFalse(access.request(*departure, 604))
        access.release('agv_02', 627)
        self.assertFalse(access.request(*arrival, 628))
        self.assertEqual(access.waiting['agv_05']['blocking_exits'], ['agv_01'])
        self.assertTrue(access.request(*departure, 628))
        self.assertFalse(access.request(*arrival, 629))
        access.observe_departure('agv_01', departure[1], departure[2], 629)
        access.observe_departure('agv_01', (-2.55, -3.50), departure[2], 640)
        self.assertTrue(access.request(*arrival, 641))
        self.assertEqual(access.events[-1]['queued_s'], 575)

    def test_goal_epoch_change_does_not_close_yield_as_progress(self):
        samples = {
            'a': self.sample(-0.4, -3.3, 0, (1, -3.3), 1),
            'b': self.sample(0.3, -3.3, math.pi, (-1, -3.3), 2),
        }
        self.traffic.observe(0, samples)
        _, event = self.traffic.observe(5, samples)[0]
        event['decision'] = 'yield'
        samples['a'] = self.sample(-0.4, -3.3, 0, (1, -3.3), 1, progress=1)
        self.traffic.observe(6, samples)
        self.assertNotIn('outcome', event)
        self.assertNotIn('movement_observed_s', event)
        self.traffic.close(event, 9, 'holding_failed')
        self.assertEqual(event['outcome'], 'holding_failed')

    def test_queued_stationary_peer_yields_before_cancelling_strip_owner(self):
        fixture = test_agv_lifecycle.TestAGVLifecycle()
        fixture.setUp()
        fleet = fixture.fleet(products=2, interval=.25, max_moving=2, corridor_timeout=180)
        fixture.tick(fleet)
        fixture.tick(fleet)
        owner, queued = fleet.robots.values()
        fleet.traffic = self.traffic
        fleet.corridors = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        fleet.docks = DockingManager(LAYOUT / 'docks.yaml')
        owner.target, owner.maneuver, owner.handle = 'Dispatch_06', 'SERVICE', Mock()
        queued.stage = 'TRAFFIC_WAIT'
        positions = {owner.name: (-1.67, -1.98, -math.pi / 2),
                     queued.name: (-1.69, -2.54, math.pi)}
        fleet.physical = Mock()
        fleet.physical.position.side_effect = positions.__getitem__
        fleet.physical.holding_scan_clear.return_value = True
        fleet.corridors.claims[owner.name] = {'quality_frontage'}
        fleet.corridors.waiting[queued.name] = {
            'queued_s': 1, 'agv': queued.name, 'zones': ['quality_frontage'],
            'start': positions[queued.name][:2], 'goal': (-6.02, -4.80),
        }
        for robot in fleet.robots.values():
            fleet.metrics.robots[robot.name].odom = (10, *positions[robot.name][:2], 0)
        fleet.metrics.robots[owner.name].safety_state = 1
        fleet.factory.time = 3
        with patch.object(fleet, 'send_phase') as send:
            fleet.coordinate_traffic(10)
            fleet.factory.time = 9
            fleet.coordinate_traffic(10)
            send.assert_called_with(queued, 'YIELD')
        owner.handle.cancel_goal_async.assert_not_called()
        self.assertEqual(queued.yield_event['yielding_agv'], queued.name)
        self.assertTrue(queued.yield_event['yielding_from_corridor_wait'])
        original_task = queued.task_id
        queued.maneuver = 'YIELD'
        fleet.navigation_failed(queued, 'holding action cancelled', 'traffic')
        self.assertEqual(queued.task_id, original_task)
        self.assertEqual(queued.failures, 0)
        self.assertEqual(queued.stage, 'TRAFFIC_WAIT')
        self.assertEqual(fleet.corridors.waiting[queued.name]['queued_s'], 1)

    def test_blocked_service_keeps_task_and_sends_goal_after_release(self):
        fixture = test_agv_lifecycle.TestAGVLifecycle()
        fixture.setUp()
        fleet = fixture.fleet()
        fixture.tick(fleet)
        robot = fleet.robots['agv_01']
        fleet.docks = DockingManager(LAYOUT / 'docks.yaml')
        task = fleet.manager.tasks[robot.task_id]
        pair = fleet.docks.reserve(task, (-.9, -1.45), robot.name)
        robot.target = pair[0]
        fleet.simplified = True
        fleet.physical = Mock()
        fleet.physical.position.return_value = (-.9, -1.45, 0)
        fleet.corridors = CorridorAccess(LAYOUT / 'traffic_corridors.yaml')
        access = fleet.corridors
        access.zones = {'test_crossing': [-1.0, -5.5, 1.0, -3.5]}
        self.assertTrue(access.request('agv_02', (.5, -3), (.5, -6), 'T002', 0))
        count = len(fleet.action_clients[robot.name].goals)
        fleet.send_phase(robot, 'SERVICE')
        self.assertEqual(robot.stage, 'TRAFFIC_WAIT')
        self.assertEqual(task.state, 'ASSIGNED')
        self.assertEqual(fleet.docks.held[robot.target], task.task_id)
        self.assertEqual(len(fleet.action_clients[robot.name].goals), count)
        access.release('agv_02', 2)
        fleet.send_phase(robot, 'SERVICE')
        self.assertEqual(robot.stage, 'PICKUP')
        self.assertEqual(len(fleet.action_clients[robot.name].goals), count + 1)
        self.assertFalse(access.waiting)
        self.assertEqual(access.claims[robot.name], {'test_crossing'})

    def test_holding_needs_map_lidar_and_peer_clearance(self):
        samples = {'a': self.sample(0, -3.55, 0), 'b': self.sample(.6, -3.55, math.pi)}
        point = self.traffic.point('a', samples, lambda _p: False, lambda _p: True)
        self.assertIsNotNone(point)
        self.assertGreaterEqual(math.dist(point[:2], samples['b'].xy), .8)
        self.assertTrue(self.grid.free(point[:2], .30))
        self.assertIsNone(self.traffic.point('a', samples, lambda _p: True, lambda _p: True))
        self.assertIsNone(self.traffic.point('a', samples, lambda _p: False, lambda _p: False))

    def test_five_fleet_assigns_up_to_each_movement_limit(self):
        for limit in range(1, 6):
            with self.subTest(limit=limit):
                fixture = test_agv_lifecycle.TestAGVLifecycle()
                fixture.setUp()
                fleet = fixture.fleet(agvs=5, products=5, interval=0.25, max_moving=limit)
                fleet.docks = DockingManager(LAYOUT / 'docks.yaml')
                # Use the WP03 access regions; the legacy synthetic map has
                # only four mutually exclusive Warehouse reservation pairs.
                for _ in range(5):
                    fixture.tick(fleet)
                owners = [task.agv_id for task in fleet.manager.tasks.values() if task.agv_id]
                self.assertEqual(len(owners), limit)
                self.assertEqual(len(set(owners)), limit)
                self.assertEqual(len(fleet.manager.pending), 5 - limit)

    def test_traffic_cancel_then_verified_hold_preserves_active_pickup(self):
        fixture = test_agv_lifecycle.TestAGVLifecycle()
        fixture.setUp()
        fleet = fixture.fleet()
        fixture.tick(fleet)
        robot = fleet.robots['agv_01']
        robot.maneuver = 'SERVICE'
        goal = fleet.action_clients[robot.name].goals[-1]
        goal.response.set_result(goal)
        task = fleet.manager.tasks[robot.task_id]
        milestone = {'robots': [robot.name, 'agv_02'], 'start_s': 0}
        robot.yield_event = milestone
        robot.yield_deadline = 15
        fleet.traffic = self.traffic
        self.traffic.claims[robot.name] = (0.0, -3.55, 0.0)
        fleet.request_cancel(robot, 'local conflict', 'traffic')
        self.assertEqual(goal.cancel_requests, 1)
        with patch.object(fleet, 'send_phase') as send:
            # Even a racing success cannot confirm the cancelled pickup.
            goal.finish(GoalStatus.STATUS_SUCCEEDED, feedback=False)
            send.assert_called_once_with(robot, 'YIELD')
        self.assertEqual(task.state, 'ASSIGNED')
        self.assertEqual(fleet.docks.held[robot.target], task.task_id)
        fleet.simplified = True
        fleet.physical = Mock()
        fleet.physical.position.return_value = (0.0, -3.55, 0.0)
        robot.maneuver = 'YIELD'
        with patch('run_factory_v2.clear_service_occupancy'):
            fleet.verify_arrival(robot)
        self.assertTrue(robot.yield_hold)
        self.assertEqual(task.state, 'ASSIGNED')
        self.assertEqual(fleet.docks.held[robot.target], task.task_id)
        with patch.object(fleet, 'send_phase') as send:
            fleet.finish_yield(robot, 'peer_progressed', resume=True)
            send.assert_called_once_with(robot, 'SERVICE')
        self.assertFalse(self.traffic.claims)
        self.assertEqual(milestone['outcome'], 'peer_progressed')


if __name__ == '__main__':
    unittest.main()
