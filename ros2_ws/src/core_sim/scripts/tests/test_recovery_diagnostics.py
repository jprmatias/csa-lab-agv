#!/usr/bin/env python3
"""ROS-free regression tests for best-effort recovery snapshots."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from recovery_diagnostics import collect_failure_snapshot


def coordinates(position, pose):
    x, y, yaw = position
    dx, dy = x - pose['x'], y - pose['y']
    c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
    return dx * c + dy * s, -dx * s + dy * c, math.remainder(yaw - pose['yaw'], math.tau)


def clearance(position, bay):
    _, lateral, yaw_error = coordinates(position, bay['approach'])
    projected = abs(lateral + 1.06 * math.sin(yaw_error))
    stop_width = 0.27 * abs(math.cos(yaw_error)) + 0.41 * abs(math.sin(yaw_error))
    return max(abs(lateral), projected) + stop_width + 0.05, bay['width'] / 2 - 0.02


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.bay = {
            'x': 2.79, 'y': -0.51, 'yaw': 0.0, 'width': 0.96,
            'approach': {'x': 1.73, 'y': -0.51, 'yaw': 0.0},
            'mouth': {'x': 2.39, 'y': -0.51, 'yaw': 0.0},
        }
        self.docks = SimpleNamespace(get=Mock(return_value=self.bay))
        self.physical = SimpleNamespace(
            position=Mock(return_value=(1.783, -0.498, -0.095)),
            last_stop={'agv_01': (9_100_000_000, 'SafetyStop')},
        )

    def capture(self, physical=None, now_ns=10_000_000_000):
        return collect_failure_snapshot(
            'agv_01', 'Assembly_03', self.physical if physical is None else physical,
            self.docks, now_ns, coordinates=coordinates, entry_stop_clearance=clearance,
        )

    def test_records_map_pose_bay_error_and_recent_stop(self):
        result = self.capture()
        self.assertEqual(result['estimated_pose'], [1.783, -0.498, -0.095])
        self.assertEqual(result['frame'], 'map')
        self.assertFalse(result['ground_truth'])
        self.assertIn('approach_error', result)
        self.assertIn('margin_m', result['entry_envelope'])
        self.assertEqual(result['last_safety_stop']['polygon'], 'SafetyStop')
        self.assertAlmostEqual(result['last_safety_stop']['age_s'], 0.9)

    def test_tf_failure_is_logged_without_crashing(self):
        physical = SimpleNamespace(
            position=Mock(side_effect=RuntimeError('TF stale')), last_stop={},
        )
        result = self.capture(physical)
        self.assertEqual(result['pose_error'], 'TF stale')
        self.assertNotIn('estimated_pose', result)

    def test_stale_stop_is_not_misrepresented_as_current(self):
        result = self.capture(now_ns=100_000_000_000)
        self.assertNotIn('last_safety_stop', result)

    def test_geometry_failure_preserves_pose(self):
        broken = SimpleNamespace(get=Mock(side_effect=KeyError('bay missing')))
        result = collect_failure_snapshot(
            'agv_01', 'Assembly_03', self.physical, broken, 10_000_000_000,
            coordinates=coordinates, entry_stop_clearance=clearance,
        )
        self.assertEqual(result['estimated_pose'], [1.783, -0.498, -0.095])
        self.assertIn('geometry_error', result)


if __name__ == '__main__':
    unittest.main()
