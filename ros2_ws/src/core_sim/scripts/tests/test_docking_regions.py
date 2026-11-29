#!/usr/bin/env python3
"""Check dock geometry and reservation invariants without ROS."""

import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import yaml

from docking_manager import DockingManager, EXPECTED
from validate_station_poses import read_pgm


ROOT = Path(__file__).resolve().parents[2]


class TestDockingRegions(unittest.TestCase):
    """Check the protected regions defined by the factory configuration."""

    def setUp(self):
        self.docks = DockingManager(ROOT / 'config/substation_nav_poses.yaml')

    def request(self, task_id, pickup, delivery, agv):
        task = SimpleNamespace(task_id=task_id, pickup=pickup, destination=delivery)
        return self.docks.reserve(task, self.docks.centers[pickup], agv)

    def test_exclusive_regions_and_atomic_pairs(self):
        first = self.request('T001', 'Warehouse_01', 'Assembly_01', 'agv_01')
        self.assertEqual(first, ('Warehouse_01', 'Assembly_01'))
        self.assertIsNone(self.request('T002', 'Warehouse_04', 'Assembly_01', 'agv_02'))
        self.assertIsNone(self.request('T002', 'Warehouse_04', 'Assembly_02', 'agv_02'))
        self.assertIsNone(self.request('T002', 'Warehouse_02', 'Assembly_04', 'agv_02'))
        self.assertEqual(self.docks.held, dict.fromkeys(first, 'T001'))
        self.assertEqual(self.docks.owners, {'T001': 'agv_01'})
        self.assertEqual(self.request('T002', 'Warehouse_03', 'Assembly_03', 'agv_02'),
                         ('Warehouse_03', 'Assembly_03'))

    def test_owner_can_reuse_its_dock_and_replayed_arrival_changes_nothing(self):
        first = self.request('T001', 'Warehouse_01', 'Assembly_01', 'agv_01')
        self.assertTrue(self.docks.occupy('T001', first[0], 'agv_01'))
        self.assertTrue(self.docks.occupy('T001', first[1], 'agv_01'))
        self.assertEqual(self.docks.by_task, {})
        self.assertEqual(self.docks.owners, {})
        self.assertEqual(self.request('T002', first[1], 'Quality_01', 'agv_01'),
                         ('Assembly_01', 'Quality_01'))
        self.assertFalse(self.docks.occupy('T001', first[1], 'agv_01'))
        self.docks.release('T001')
        self.docks.release('T001')
        self.assertEqual(self.docks.held[first[1]], 'T002')
        self.assertEqual(self.docks.occupied[first[1]], 'agv_01')
        self.docks.release('T002')
        self.assertEqual(self.docks.occupied[first[1]], 'agv_01')

    def test_exit_requires_position_and_a_nonoverlapping_arrival(self):
        self.request('T001', 'Warehouse_01', 'Assembly_01', 'agv_01')
        self.docks.occupy('T001', 'Warehouse_01', 'agv_01')
        old = self.docks.centers['Warehouse_01']
        nearby = self.docks.centers['Warehouse_02']
        new = self.docks.centers['Quality_01']
        self.assertEqual(self.docks.clear_departed('agv_01', None, 'Quality_01'), ())
        self.assertEqual(self.docks.clear_departed('agv_01', old, 'Quality_01'), ())
        self.assertGreater(math.dist(nearby, old), self.docks.exit_distance)
        self.assertEqual(self.docks.clear_departed('agv_01', nearby, 'Warehouse_02'), ())
        self.assertEqual(self.docks.clear_departed('agv_02', new, 'Quality_01'), ())
        self.assertEqual(self.docks.clear_departed('agv_01', new, 'Quality_01'),
                         ('Warehouse_01',))
        self.assertEqual(self.docks.clear_departed('agv_01', new, 'Quality_01'), ())

    def test_all_50_dock_definitions_headings_and_footprint_clearance(self):
        config = ROOT / 'config'
        definitions = yaml.safe_load((config / 'substations.yaml').read_text())['substations']
        expected_ids = {
            f'{area}_{index:02d}' for area, count in EXPECTED.items()
            for index in range(1, count + 1)
        }
        self.assertEqual(self.docks.poses.keys(), expected_ids)
        self.assertEqual(definitions.keys(), expected_ids)

        maps = ROOT / 'maps'
        spec = yaml.safe_load((maps / 'factory_map.yaml').read_text())
        width, height, pixels = read_pgm(maps / spec['image'])
        ox, oy = spec['origin'][:2]
        resolution = spec['resolution']
        clearance = 0.40

        for name, pose in self.docks.poses.items():
            with self.subTest(dock=name):
                x, y = self.docks.centers[name]
                definition = definitions[name]
                self.assertEqual(definition['zone'], name.rsplit('_', 1)[0])
                heading = definition['approach_heading']
                self.assertAlmostEqual(math.remainder(pose['yaw'] - heading, math.tau), 0, places=3)
                visual = definition['visual_center']
                offset = 0.0 if definition['zone'] == 'Home' else 0.60
                self.assertAlmostEqual(x + offset * math.cos(heading), visual['x'], places=3)
                self.assertAlmostEqual(y + offset * math.sin(heading), visual['y'], places=3)

                col_min = math.floor((x - ox - clearance) / resolution)
                col_max = math.floor((x - ox + clearance) / resolution)
                row_min = math.floor((y - oy - clearance) / resolution)
                row_max = math.floor((y - oy + clearance) / resolution)
                for row in range(row_min, row_max + 1):
                    for col in range(col_min, col_max + 1):
                        dx = max(0, abs(x - (ox + (col + 0.5) * resolution)) - resolution / 2)
                        dy = max(0, abs(y - (oy + (row + 0.5) * resolution)) - resolution / 2)
                        if math.hypot(dx, dy) <= clearance:
                            self.assertTrue(0 <= row < height and 0 <= col < width)
                            self.assertGreaterEqual(pixels[(height - 1 - row) * width + col], 230)


if __name__ == '__main__':
    unittest.main()
