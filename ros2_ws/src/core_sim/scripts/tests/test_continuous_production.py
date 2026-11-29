"""Exercise continuous production through the V2 executor with scripted action results."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from statistics import median

from action_msgs.msg import GoalStatus

from experiment_metrics import AgvMetrics
import test_agv_lifecycle


class TestContinuousProduction(unittest.TestCase):
    def setUp(self):
        self.fixture = test_agv_lifecycle.TestAGVLifecycle()
        self.fixture.setUp()

    def fleet(self, **overrides):
        config = dict(production_mode='continuous', generation_duration=0, max_products=10,
                      max_moving=2, interval=2, max_in_system=25)
        config.update(overrides)
        return self.fixture.fleet(**config)

    def step(self, fleet, seconds=0.25, move=True):
        self.fixture.now += seconds
        fleet.tick()
        if move:
            for robot in fleet.robots.values():
                if robot.task_id and robot.stage in ('PICKUP', 'DELIVERY'):
                    fleet.action_clients[robot.name].goals[-1].finish()

    def drain(self, fleet):
        for _ in range(2000):
            self.assertFalse(fleet.failed, fleet.fail_reason)
            if fleet.done:
                break
            self.step(fleet)
        self.assertTrue(fleet.done)
        self.assertEqual(len(fleet.factory.products), fleet.created)
        self.assertFalse(fleet.manager.pending or fleet.docks.held or fleet.docks.by_task)
        self.assertTrue(all(t.state == 'COMPLETED' for t in fleet.manager.tasks.values()))
        self.assertTrue(all(not robot.task_id for robot in fleet.robots.values()))
        self.assertEqual(sum(s['completed_tasks'] for s in fleet.metrics.report(fleet)[3].values()),
                         len(fleet.manager.tasks))

    def test_ten_products_and_metrics(self):
        fleet = self.fleet()
        self.drain(fleet)
        production, stations, _, agvs, products = fleet.metrics.report(fleet)
        self.assertEqual((production['completed'], production['rejected'], production['tasks_completed']),
                         (8, 2, 34))
        self.assertEqual(production['completed_rework_cycles'], 2)
        self.assertAlmostEqual(production['terminal_per_sim_hour'], 36000 / fleet.factory.time)
        self.assertEqual({p['type'] for p in products}, {'A', 'B', 'C', 'D'})
        durations = [p.history[-1]['sim_time_s'] - p.history[0]['sim_time_s']
                     for p in fleet.factory.products.values()]
        cycle = production['cycle_time']
        self.assertAlmostEqual(cycle['mean_s'], sum(durations) / 10)
        self.assertEqual((cycle['median_s'], cycle['min_s'], cycle['max_s']),
                         (median(durations), min(durations), max(durations)))
        self.assertEqual(sum(s['processed'] for s in stations.values()), 24)
        for name, robot in agvs.items():
            measured = fleet.metrics.robots[name].times
            self.assertAlmostEqual(sum(measured[k] for k in
                                      ('idle', 'waiting', 'resource_wait', 'task_wait',
                                       'navigation', 'recovery', 'unresolved')), fleet.factory.time)
            self.assertLessEqual(robot['utilization_percent'], 100)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'src/core_sim'
            root.mkdir(parents=True)
            with patch('run_factory_v2.ROOT', root):
                fleet.save_report()
            reports = root.parents[1] / 'log/csa_core_runs'
            summary = json.loads(next(reports.glob('*_summary.json')).read_text())
            self.assertTrue(summary['consistency']['drained'])
            self.assertIsNone(summary['safety_metrics']['physical_contact_count'])
            current = summary['queue_metrics']['current']
            self.assertEqual(current, dict.fromkeys(
                ('pending_tasks', 'active_tasks', 'products_in_progress', 'waiting_for_dock'), 0))
            self.assertGreater(summary['queue_metrics']['peak']['active_tasks'], 0)
            self.assertTrue(all(row['total_time_s'] >= row['busy_s'] for row in stations.values()))
            for suffix, count in (('tasks', 34), ('products', 10), ('agvs', 2)):
                with next(reports.glob(f'*_{suffix}.csv')).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)

    def test_overload_backpressure_and_unique_tasks(self):
        fleet = self.fleet(interval=0.25, max_in_system=4, max_pending_tasks=1)
        for _ in range(20):
            self.step(fleet, move=False)
        self.assertLessEqual(fleet.created, 4)
        self.assertEqual(fleet.metrics.queue_peak['pending_tasks'], 1)
        self.assertGreater(fleet.metrics.admission_wait_s, 0)
        self.drain(fleet)
        self.assertEqual(list(fleet.manager.tasks), [f'T{i:03}' for i in range(1, 35)])

    def test_five_agv_continuous_workloads_drain(self):
        for size, expected in ((10, 34), (20, 68)):
            with self.subTest(products=size):
                self.fixture.setUp()
                fleet = self.fleet(agvs=5, max_products=size, max_moving=5,
                                   max_in_system=12, max_pending_tasks=20)
                self.drain(fleet)
                production = fleet.metrics.report(fleet)[0]
                self.assertEqual(production['generated'], size)
                self.assertEqual(production['tasks_completed'], expected)
                self.assertEqual(production['completed_rework_cycles'], size // 5)
                self.assertEqual(production['rejected'], size // 5)
                self.assertEqual(production['in_progress'], 0)

    def test_horizon_paused_clock_and_seed(self):
        generated = []
        for _ in range(2):
            self.fixture.setUp()
            fleet = self.fleet(max_products=0, generation_duration=5, interval=0.5, seed=311,
                               product_distribution={'A': 2, 'B': 1, 'C': 1, 'D': 1})
            self.step(fleet, 0.5, move=False)
            count = fleet.created
            for _ in range(8):
                fleet.tick()
            self.assertEqual(fleet.created, count)
            for _ in range(5):
                self.step(fleet, 0.5, move=False)
            self.assertEqual(fleet.created, 6)
            self.step(fleet, 2.25, move=False)
            self.assertEqual(fleet.production.stopped_at, 5.0)
            self.assertEqual(fleet.production.observed_stop_at, 5.25)
            self.assertFalse(fleet.done)
            self.drain(fleet)
            self.assertTrue(all(t < 5 for t in fleet.created_at.values()))
            generated.append([p.variant for p in fleet.factory.products.values()])
        self.assertEqual(generated[0], generated[1])

    def test_recovery_and_drain_timeout(self):
        fleet = self.fleet(max_products=1)
        self.step(fleet, move=False)
        robot = fleet.robots['agv_01']
        goals = fleet.action_clients[robot.name].goals
        goals[-1].finish(GoalStatus.STATUS_ABORTED, error=105)
        self.assertEqual(fleet.manager.tasks['T001'].state, 'ASSIGNED')
        with patch('run_factory_v2.time.monotonic', return_value=robot.retry_at):
            fleet.check_navigation()
        self.drain(fleet)
        self.assertEqual(fleet.metrics.robots[robot.name].recoveries, 1)
        self.assertEqual(fleet.metrics.robots[robot.name].retries, 1)
        self.fixture.setUp()
        fleet = self.fleet(max_products=1, drain_timeout=1)
        self.step(fleet, move=False)
        self.step(fleet, 1.25, move=False)
        self.assertIn('Drain timeout', fleet.fail_reason)
        self.assertFalse(fleet.done)
        self.assertTrue(fleet.docks.held)

    def test_odometry_and_congestion(self):
        robot = AgvMetrics()
        for stamp, x in ((1, 0), (1.1, .04), (1.1, 10), (1.2, .08)):
            robot.observe_odom(stamp, x, 0, 0.4)
        self.assertAlmostEqual(robot.distance_m, 0.08)
        robot.safety(1)
        robot.safety(1)
        robot.safety(2)
        self.assertEqual(robot.safety_counts, {'stop': 1, 'slow': 1})
        robot.observe_interval(0, 3, 'navigation', 0, True, threshold=.03, window=2)
        robot.observe_interval(3, 4, 'waiting', 0, True, threshold=.03, window=2)
        self.assertEqual((robot.congestion_count, robot.congestion_s, robot.peer_congestion_s), (1, 1, 1))

    def test_clock_regression_preserves_existing_work(self):
        fleet = self.fleet()
        self.step(fleet, move=False)
        self.fixture.now -= 0.1
        fleet.tick()
        self.assertEqual(fleet.fail_reason, 'Gazebo clock went backwards')
        self.assertEqual(list(fleet.factory.products), ['P001'])
        self.assertEqual(fleet.manager.tasks['T001'].state, 'ASSIGNED')
        self.assertTrue(fleet.docks.held)

    def test_full_workstation_records_unreserved_product_wait(self):
        fleet = self.fleet()
        for station in fleet.factory.stations.values():
            if station.area == 'Assembly':
                station.state = 'RESERVED'
        self.step(fleet, move=False)
        self.assertFalse(fleet.manager.tasks)
        self.step(fleet, 1, move=False)
        self.assertEqual(fleet.metrics.workstation_wait_s['Assembly'], 1)
        self.assertEqual(fleet.metrics.product_workstation_wait_s['P001'], 1)


if __name__ == '__main__':
    unittest.main()
