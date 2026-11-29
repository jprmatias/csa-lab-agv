#!/usr/bin/env python3
"""ROS-free regression checks for safe, finite retry classification."""
import unittest
from recovery_budget import is_geometry_correction

class TestRecoveryBudgets(unittest.TestCase):
    def test_initial_enter_envelope_is_separate_correction(self):
        self.assertTrue(is_geometry_correction('ENTER', 'alignment',
            'agv_02: ENTER collision monitor lateral envelope outside bay (required=0.507)'))

    def test_failed_heading_preflight_is_separate_correction(self):
        self.assertTrue(is_geometry_correction('HEADING', 'alignment',
            'heading correction still outside entry envelope: (-2.7, 1.2, 0.09)'))

    def test_enter_bad_pose_without_nav2_goal_is_separate_correction(self):
        self.assertTrue(is_geometry_correction('ENTER', 'alignment',
            'agv_01: ENTER alignment outside envelope (-0.02, -0.03, -0.1)'))

    def test_nav2_collision_is_never_classified_as_geometry(self):
        self.assertFalse(is_geometry_correction('ENTER', 'safety',
            'status=6 error=723 drive_on_heading failed:Collision Ahead'))

    def test_real_arrival_pose_failure_still_counts_as_action_failure(self):
        self.assertFalse(is_geometry_correction('ENTER', 'alignment',
            'pose outside target envelope: (-8.2, 6.5, 1.44)'))

    def test_failed_nav2_spin_still_counts_as_action_failure(self):
        self.assertFalse(is_geometry_correction('HEADING', 'alignment',
            'status=6 error=720 spin failed'))

    def test_retreat_envelope_problem_not_swallowed(self):
        self.assertFalse(is_geometry_correction('RETREAT', 'alignment',
            'RETREAT alignment outside envelope (0.00, -0.82, -0.12)'))

    def test_unrelated_errors_not_swallowed(self):
        for phase in ('APPROACH', 'ENTER', 'EXIT', 'HEADING'):
            self.assertFalse(is_geometry_correction(phase, 'localization', 'stale TF'))
            self.assertFalse(is_geometry_correction(phase, 'sensor', 'LiDAR unavailable'))
            self.assertFalse(is_geometry_correction(phase, 'invalid_goal', 'bad goal'))

if __name__ == '__main__':
    unittest.main()
