#!/usr/bin/env python3
"""Standalone WP05 simplified docking safety / reservation regression tests.

Runs without ROS. Physical Gazebo & Nav2 remain a separate acceptance gate.
"""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import yaml

from docking_manager import DockingManager
from service_docking import (
    service_pose, service_distance, service_reached, clear_service_occupancy,
)
from validate_station_poses import read_pgm

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT.parents[1] / 'layouts' / 'wp03'


class TestServiceDocking(unittest.TestCase):
    def setUp(self):
        self.docks = DockingManager(LAYOUT / 'docks.yaml')

    def test_all_42_service_points_exist_and_have_static_free_space(self):
        config = yaml.safe_load((LAYOUT / 'map.yaml').read_text())
        width, height, pixels = read_pgm(LAYOUT / config['image'])
        ox, oy = config['origin'][:2]
        resolution = config['resolution']
        count = 0
        for name, bay in self.docks.poses.items():
            if 'approach' not in bay:
                continue  # 8 Home locations do not involve pickup/delivery
            count += 1
            point = service_pose(bay)
            self.assertTrue(all(math.isfinite(point[k]) for k in ('x', 'y', 'yaw')))
            # A 0.36m *static* footprint buffer must be free around each point.
            radius = 0.36
            x, y = point['x'], point['y']
            for dc in range(-8, 9):
                for dr in range(-8, 9):
                    if math.hypot(dc, dr) * resolution > radius:
                        continue
                    col = round((x - ox) / resolution) + dc
                    row = round((y - oy) / resolution) + dr
                    self.assertTrue(0 <= col < width and 0 <= row < height, name)
                    self.assertGreaterEqual(pixels[(height - 1 - row) * width + col], 230,
                                            f'{name} service point near static obstacle')
        self.assertEqual(count, 42)

    def test_xy_arrival_tolerates_heading_but_not_wrong_station(self):
        bay = self.docks.get('Rework_01')
        center = service_pose(bay)
        self.assertEqual((center['x'], center['y']), (-9.04, 5.44))
        self.assertTrue(service_reached((-9.00, 5.47, 2.2), bay))
        self.assertTrue(service_reached((-9.04, 5.44, -1.5), bay))
        self.assertFalse(service_reached((-8.24, 5.64, 1.6), bay))
        self.assertFalse(service_reached((-9.04, 6.50, 1.6), bay))
        self.assertFalse(service_reached((float('nan'), 5.44, 1.6), bay))
        self.assertAlmostEqual(service_distance((-8.24, 5.64, 0), bay),
                               math.hypot(.8, .2))

    def test_hold_ownership_then_release_only_on_movement(self):
        task = SimpleNamespace(task_id='T001', pickup='Warehouse_01',
                               destination='Assembly_01')
        self.assertEqual(self.docks.reserve(task, (0, -5), 'agv_01'),
                         ('Warehouse_01', 'Assembly_01'))
        self.assertTrue(self.docks.occupy('T001', 'Warehouse_01', 'agv_01'))
        warehouse = self.docks.get('Warehouse_01')['approach']
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01',
                         (warehouse['x']+.20, warehouse['y'])), ())
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_02',
                         (warehouse['x']+10, warehouse['y'])), ())
        self.assertEqual(self.docks.occupied['Warehouse_01'], 'agv_01')
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01',
                         (warehouse['x']+.75, warehouse['y'])), ('Warehouse_01',))
        self.assertTrue(self.docks.occupy('T001', 'Assembly_01', 'agv_01'))
        self.assertFalse(self.docks.held)
        self.assertFalse(self.docks.by_task)
        assembly = self.docks.get('Assembly_01')['approach']
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01',
                         (assembly['x'], assembly['y'])), ())
        self.assertEqual(self.docks.occupied['Assembly_01'], 'agv_01')
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01', None), ())
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01',
                         (float('nan'), 0)), ())

    def test_new_robot_cannot_take_occupied_service_point(self):
        a = SimpleNamespace(task_id='T001', pickup='Warehouse_01', destination='Assembly_01')
        self.assertIsNotNone(self.docks.reserve(a, (0, -5), 'agv_01'))
        self.assertTrue(self.docks.occupy('T001', 'Warehouse_01', 'agv_01'))
        b = SimpleNamespace(task_id='T002', pickup='Warehouse_01', destination='Quality_01')
        self.assertIsNone(self.docks.reserve(b, (0, -5), 'agv_02'))
        ap = self.docks.get('Warehouse_01')['approach']
        clear_service_occupancy(self.docks, 'agv_01', (ap['x'], ap['y']+0.8))
        self.assertEqual(self.docks.reserve(b, (0, -5), 'agv_02'),
                         ('Warehouse_01', 'Quality_01'))

    def test_owner_reuse_and_home_release(self):
        first = SimpleNamespace(task_id='T001', pickup='Warehouse_01', destination='Assembly_01')
        self.assertTrue(self.docks.reserve(first, (0,-5), 'agv_01'))
        self.docks.occupy('T001', 'Warehouse_01', 'agv_01')
        second = SimpleNamespace(task_id='T002', pickup='Warehouse_01', destination='Quality_01')
        self.assertEqual(self.docks.reserve(second, (0,-5), 'agv_01'),
                         ('Warehouse_01', 'Quality_01'))
        home = 'Home_01'
        self.docks.occupied[home] = 'agv_01'
        center = self.docks.centers[home]
        self.assertEqual(clear_service_occupancy(self.docks, 'agv_01', center), ('Warehouse_01',))
        moved = (center[0] + self.docks.exit_distance + 0.3, center[1])
        self.assertIn(home, clear_service_occupancy(self.docks, 'agv_01', moved))


if __name__ == '__main__':
    unittest.main()
