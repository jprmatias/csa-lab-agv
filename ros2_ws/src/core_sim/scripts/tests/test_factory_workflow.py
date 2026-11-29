"""Run the configured factory routes without ROS navigation."""

import unittest
from pathlib import Path

from factory_core import FactoryCore
from task_manager import TaskManager


CONFIG = Path(__file__).resolve().parents[2] / 'config/factory_core.yaml'


class TestFactoryWorkflow(unittest.TestCase):
    def test_production_routes_and_configured_durations(self):
        cases = (
            ('A', 'OK', ('Assembly', 'Quality', 'Dispatch'), (10, 6)),
            ('B', 'REWORK', ('Assembly', 'Quality', 'Rework', 'Quality', 'Dispatch'), (8, 4, 6, 4)),
            ('C', 'REJECTED', ('Assembly', 'Quality', 'Rejected'), (16, 10)),
            ('D', 'OK', ('Assembly', 'Quality', 'Dispatch'), (12, 6)),
        )
        for variant, outcome, route, durations in cases:
            with self.subTest(variant=variant):
                core = FactoryCore(CONFIG)
                manager = TaskManager(core, num_agvs=2)
                product = core.products[core.create_product(variant, outcome)]
                for index, destination in enumerate(route):
                    manager.discover_tasks()
                    manager.discover_tasks()
                    self.assertEqual(len(manager.tasks), index + 1)
                    agv = f'agv_{index % 2 + 1:02d}'
                    task = manager.assign_task(agv, manager.pending[0])
                    self.assertEqual(task.destination.split('_')[0], destination)
                    origin = product.station_id
                    if origin:
                        self.assertEqual(core.stations[origin].product_id, product.product_id)
                    manager.confirm_pickup(agv)
                    if origin:
                        self.assertEqual(core.stations[origin].state, 'AVAILABLE')
                    self.assertEqual(product.state, 'IN_TRANSPORT')
                    manager.confirm_delivery(agv, task.task_id)
                    manager.confirm_delivery(agv, task.task_id)
                    if index < len(durations):
                        self.assertEqual(product.state, 'PROCESSING')
                        core.advance_time(durations[index] - 0.25)
                        manager.discover_tasks()
                        self.assertEqual(len(manager.tasks), index + 1)
                        core.advance_time(0.25)
                        self.assertEqual(product.state, 'READY_FOR_PICKUP')
                        self.assertEqual(core.stations[product.station_id].product_id, product.product_id)
                self.assertEqual(product.state, 'REJECTED' if outcome == 'REJECTED' else 'COMPLETED')
                manager.discover_tasks()
                self.assertFalse(manager.pending or manager.active_products)
                self.assertTrue(all(s.state == 'AVAILABLE' for s in core.stations.values()))
                self.assertEqual([event['duration_s'] for event in product.history
                                  if event['event'] == 'processing_started'], list(durations))
                self.assertEqual(product.history[-1]['event'], 'terminal_delivery')

    def test_independent_processing_and_capacity(self):
        core = FactoryCore(CONFIG)
        manager = TaskManager(core, num_agvs=2)
        first, second = (core.products[core.create_product(variant)] for variant in ('C', 'B'))
        manager.discover_tasks()
        first_task, second_task = (task for _, task in manager.assign_available())
        self.assertNotEqual(first_task.destination, second_task.destination)
        for task in (first_task, second_task):
            manager.confirm_pickup(task.agv_id)
            manager.confirm_delivery(task.agv_id)
        core.advance_time(8)
        self.assertEqual((first.state, second.state), ('PROCESSING', 'READY_FOR_PICKUP'))
        self.assertEqual(core.stations[second.station_id].product_id, second.product_id)
        manager.discover_tasks()
        self.assertEqual([manager.tasks[key].product_id for key in manager.pending], [second.product_id])
        core.advance_time(8)
        self.assertEqual(first.state, 'READY_FOR_PICKUP')


if __name__ == '__main__':
    unittest.main()
