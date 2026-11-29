#!/usr/bin/env python3
"""Check WP03 dock pose acceptance after safe physical width correction."""

import ast
import math
from pathlib import Path
import unittest

import yaml

from generate_physical_docks import APPROACH_FROM_MOUTH, DEPTH, DOCK_FROM_REAR, WIDTH, pose
from validate_station_poses import read_pgm
from physical_docking import (
    STOP_FORWARD, STOP_HALF_WIDTH, alignment_pose, entry_preflight,
    entry_stop_clearance, heading_refinement_angle, target_reached,
)


class TestPhysicalPose(unittest.TestCase):
    """The arrival guard uses the same bay geometry as the generator."""

    @staticmethod
    def bay(rear, yaw):
        bay = pose(rear, yaw, -DOCK_FROM_REAR)
        bay.update(rear=pose(rear, yaw, 0), mouth=pose(rear, yaw, -DEPTH),
                   approach=pose(rear, yaw, -DEPTH - APPROACH_FROM_MOUTH), width=WIDTH)
        return bay

    def test_centered_entries_and_exits(self):
        for rear, yaw in (((3.5, -2.25), 0.0), ((-0.15, -8.0), -math.pi / 2)):
            bay = self.bay(rear, yaw)
            with self.subTest(rear=rear):
                self.assertTrue(target_reached((bay['x'], bay['y'], yaw), bay, 'ENTER'))
                approach = bay['approach']
                self.assertTrue(target_reached(
                    (approach['x'], approach['y'], yaw), bay, 'EXIT'))

    def test_small_localization_errors_fit_the_bay(self):
        bay = self.bay((3.5, -2.25), 0.0)
        self.assertTrue(target_reached((bay['x'] + 0.03, bay['y'] + 0.02, 0.02),
                                       bay, 'ENTER'))
        self.assertTrue(target_reached((bay['x'], bay['y'] - 0.10, 0.05),
                                      bay, 'ENTER'))

    def test_assembly_01_measured_offset_has_reverse_clearance(self):
        # Actual failure after successful DriveOnHeading, 2026-11-13:
        # target=(2.97,-2.25,0), measured=(2.965384,-2.393854,-0.084108).
        # Validate the *relative* longitudinal/lateral/yaw error so that this
        # regression remains meaningful after the facade centres are resized.
        bay = self.bay((3.5, -2.25), 0.0)
        measured = (bay['x'] - 0.004616,
                    bay['y'] - 0.143854,
                    -0.084108)
        self.assertTrue(target_reached(measured, bay, 'ENTER'))

    def test_genuinely_unsafe_offset_is_rejected(self):
        bay = self.bay((3.5, -2.25), 0.0)
        self.assertFalse(target_reached((bay['x'], bay['y'] - 0.21, -0.08),
                                        bay, 'ENTER'))
        self.assertFalse(target_reached((bay['x'], bay['y'] - 0.20, 0.05),
                                        bay, 'ENTER'))
        self.assertFalse(target_reached((bay['x'], bay['y'], 0.20), bay, 'ENTER'))
        # Regressions from the previous building size / centre do not qualify.
        self.assertFalse(target_reached((2.9667793, -1.5837972, -0.0903416),
                                        bay, 'ENTER'))

    def test_entry_envelope_matches_active_wp03_safety_config(self):
        config = Path(__file__).resolve().parents[2] / 'config/physical_dock_safety.yaml'
        params = yaml.safe_load(config.read_text(encoding='utf-8'))
        stop = params['collision_monitor']['ros__parameters']['SafetyStop']
        self.assertEqual(stop['type'], 'velocity_polygon')
        self.assertIn('default_stop', stop['velocity_polygons'])
        polygon = ast.literal_eval(stop['default_stop']['points'])
        self.assertAlmostEqual(max(abs(point[0]) for point in polygon), STOP_FORWARD)
        self.assertAlmostEqual(max(abs(point[1]) for point in polygon), STOP_HALF_WIDTH)

    def test_all_physical_bays_have_free_corrective_alignment_locations(self):
        # The derived ALIGN waypoint must not become an arbitrary staging spot.
        # The static map check complements Nav2 / Collision Monitor live checks.
        workspace = Path(__file__).resolve().parents[4]
        layout = workspace / 'layouts/wp03'
        spec = yaml.safe_load((layout / 'map.yaml').read_text(encoding='utf-8'))
        docks = yaml.safe_load((layout / 'docks.yaml').read_text(encoding='utf-8'))
        width, height, pixels = read_pgm(layout / spec['image'])
        resolution, (origin_x, origin_y) = spec['resolution'], spec['origin'][:2]
        checked = 0
        for identifier, bay in docks['stations'].items():
            if 'approach' not in bay:
                continue  # Home is not a physical production bay.
            goal = alignment_pose(bay)
            px, py = goal['x'], goal['y']
            cell_x = int((px - origin_x) / resolution)
            cell_y = int((py - origin_y) / resolution)
            radius_cells = math.ceil(0.27 / resolution)
            with self.subTest(bay=identifier):
                self.assertGreaterEqual(cell_x - radius_cells, 0)
                self.assertGreaterEqual(cell_y - radius_cells, 0)
                self.assertLess(cell_x + radius_cells, width)
                self.assertLess(cell_y + radius_cells, height)
                for y in range(cell_y - radius_cells, cell_y + radius_cells + 1):
                    for x in range(cell_x - radius_cells, cell_x + radius_cells + 1):
                        d = math.hypot(origin_x + (x + 0.5) * resolution - px,
                                       origin_y + (y + 0.5) * resolution - py)
                        if d <= 0.27:
                            self.assertEqual(pixels[(height - 1 - y) * width + x], 254)
            checked += 1
        self.assertEqual(checked, 42)

    def test_all_physical_approaches_have_static_rotation_clearance(self):
        # Conservative free-space check for in-place heading correction.
        # The live Nav2 Spin action still enforces its own collision checking.
        workspace = Path(__file__).resolve().parents[4]
        layout = workspace / 'layouts/wp03'
        spec = yaml.safe_load((layout / 'map.yaml').read_text(encoding='utf-8'))
        docks = yaml.safe_load((layout / 'docks.yaml').read_text(encoding='utf-8'))
        width, height, pixels = read_pgm(layout / spec['image'])
        resolution = spec['resolution']
        origin_x, origin_y = spec['origin'][:2]
        rotation_radius = math.hypot(STOP_FORWARD, STOP_HALF_WIDTH) + 0.05 + 0.02
        assert rotation_radius < 0.57
        tested = 0
        for identifier, bay in docks['stations'].items():
            if 'approach' not in bay:
                continue
            goal = bay['approach']
            px, py = goal['x'], goal['y']
            cell_x = int((px - origin_x) / resolution)
            cell_y = int((py - origin_y) / resolution)
            span = math.ceil(rotation_radius / resolution)
            with self.subTest(bay=identifier):
                for yy in range(cell_y - span, cell_y + span + 1):
                    for xx in range(cell_x - span, cell_x + span + 1):
                        distance = math.hypot(
                            origin_x + (xx + 0.5) * resolution - px,
                            origin_y + (yy + 0.5) * resolution - py,
                        )
                        if distance >= rotation_radius:
                            continue
                        self.assertTrue(0 <= xx < width and 0 <= yy < height)
                        self.assertEqual(pixels[(height - 1 - yy) * width + xx], 254)
            tested += 1
        self.assertEqual(tested, 42)

    def test_rejected_01_failed_heading_triggers_safe_realignment(self):
        # Physical run with 5 products, T013 Rejected_01 (2026-11-13).
        # The repeated attempts started from a laterally offset, misaligned
        # approach, making the *Collision Monitor* rectangle touch a divider.
        yaw = math.pi / 2
        bay = self.bay((-3.04, 7.0), yaw)
        failed_approach = (-2.9548857531, 5.46436428, 1.46551149)
        needed, available = entry_stop_clearance(failed_approach, bay)
        self.assertGreaterEqual(needed, available)
        corrected_approach = (-3.016, 5.44, 1.55)
        needed, available = entry_stop_clearance(corrected_approach, bay)
        self.assertLess(needed, available)
        align = alignment_pose(bay)
        self.assertAlmostEqual(align['x'], -3.04, places=5)
        self.assertAlmostEqual(align['y'], 5.04, places=5)
        # Rejected_01 completed successfully in WP05 from this actual pose.
        self.assertTrue(target_reached((-3.016342, 6.511129, 1.611123), bay, 'ENTER'))

    def test_actual_warehouse_alignment_failures_correctable_with_exterior_spin(self):
        # Actual measured lateral/yaw pairs from the failed 0.70 m/s run.
        # The waypoint is already near the APPROACH pose. A *new* Nav2
        # NavigateToPose goal is not a reliable yaw correction.
        bay = self.bay((3.5, -2.25), 0.0)
        poses = ((-0.007, -0.092), (0.013, 0.089),
                 (-0.073, -0.056), (-0.040, -0.080))
        for lateral, yaw in poses:
            with self.subTest(lateral=lateral, yaw=yaw):
                a = bay['approach']
                original = (a['x'], a['y'] + lateral, a['yaw'] + yaw)
                self.assertFalse(entry_preflight(original, bay))
                correction = heading_refinement_angle(original, bay)
                self.assertIsNotNone(correction)
                corrected = (original[0], original[1], original[2] + correction)
                self.assertTrue(entry_preflight(corrected, bay))

    def test_heading_refinement_requires_safe_exterior_space(self):
        bay = self.bay((3.5, -2.25), 0.0)
        a = bay['approach']
        m = bay['mouth']
        self.assertIsNone(heading_refinement_angle((m['x'] - 0.1, m['y'], 0.09), bay))
        self.assertIsNone(heading_refinement_angle((a['x'], a['y'] + 0.17, 0.09), bay))
        self.assertIsNone(heading_refinement_angle((a['x'], a['y'], 0.01), bay))

    def test_reject_unfinished_exit_and_rear_encroachment(self):
        bay = self.bay((3.5, -2.25), 0.0)
        self.assertFalse(target_reached((bay['x'], bay['y'], 0.0), bay, 'EXIT'))
        self.assertFalse(target_reached((3.10, -2.25, 0.0), bay, 'ENTER'))
        self.assertTrue(target_reached((bay['approach']['x'], bay['approach']['y'], 0.0),
                                       bay, 'EXIT'))


if __name__ == '__main__':
    unittest.main()
