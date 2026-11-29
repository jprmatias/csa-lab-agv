"""Check recovery decisions, action ownership and task invariants."""

from concurrent.futures import Future
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from nav2_msgs.action import BackUp, ComputePathToPose, DriveOnHeading, FollowPath, Spin
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time

from generate_physical_docks import APPROACH_FROM_MOUTH, DEPTH, DOCK_FROM_REAR, WIDTH, pose
from navigation_recovery import bypass_waypoint, error_category
from physical_docking import PhysicalDocking, alignment_pose, entry_stop_clearance, outside_bay, overlaps_bay
from run_factory_v2 import FactoryFleetV2, Robot, Stage


class TestNavigationRecovery(unittest.TestCase):
    def setUp(self):
        rear = (3.5, -2.25)
        self.bay = pose(rear, 0, -DOCK_FROM_REAR)
        self.bay.update(rear=pose(rear, 0, 0), mouth=pose(rear, 0, -DEPTH),
                        approach=pose(rear, 0, -DEPTH - APPROACH_FROM_MOUTH), width=WIDTH)
        self.robot = Robot('agv_01', stage=Stage.RETRY, leg=Stage.PICKUP,
                           target='Assembly_01', maneuver='ENTER', task_id='T001')
        self.fleet = SimpleNamespace(physical=Mock(), simplified=False, docks=Mock(), send_phase=Mock(),
                                     finish_exit=Mock(), verify_arrival=Mock(), send_goal=Mock(),
                                     navigation_failed=Mock(), settle_before=Mock())
        self.fleet.docks.get.return_value = self.bay
        self.position = self.fleet.physical.position

    def test_error_codes_from_each_action(self):
        aborted = GoalStatus.STATUS_ABORTED
        self.assertEqual(error_category('ENTER', aborted, DriveOnHeading.Result.COLLISION_AHEAD), 'safety')
        self.assertEqual(error_category('RETREAT', aborted, BackUp.Result.TF_ERROR), 'localization')
        self.assertEqual(error_category('APPROACH', aborted, ComputePathToPose.Result.NO_VALID_PATH), 'planning')
        self.assertEqual(error_category('APPROACH', aborted, FollowPath.Result.FAILED_TO_MAKE_PROGRESS),
                         'controller')
        self.assertEqual(error_category('EXIT', GoalStatus.STATUS_CANCELED, 0), 'cancelled')

    def test_partial_entry_retreats_even_if_localized_at_target(self):
        for x in (self.bay['mouth']['x'] + 0.05, self.bay['x']):
            self.position.return_value = (x, self.bay['y'], 0.0)
            FactoryFleetV2.recover(self.fleet, self.robot)
            self.fleet.send_phase.assert_called_with(self.robot, 'RETREAT', retry=True)
        self.fleet.verify_arrival.assert_not_called()
        self.fleet.docks.confirm_exit.assert_not_called()

    def test_failed_entry_outside_uses_corrective_alignment_goal(self):
        self.robot.needs_alignment = True
        self.position.return_value = (self.bay['mouth']['x'] - 0.55,
                                      self.bay['y'], 0.0)
        self.assertTrue(outside_bay(self.position.return_value, self.bay))
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.send_phase.assert_called_once_with(self.robot, 'ALIGN', retry=True)
        self.fleet.docks.confirm_exit.assert_not_called()

    def test_retreat_after_failed_entry_realigns_before_new_approach(self):
        self.robot.maneuver = 'RETREAT'
        self.robot.needs_alignment = True
        self.robot.inside = ''
        FactoryFleetV2.finish_exit(self.fleet, self.robot, 'Assembly_01',
                                   (self.bay['approach']['x'], self.bay['y'], 0.0))
        self.fleet.settle_before.assert_called_once_with(self.robot, 'ALIGN')
        self.fleet.docks.confirm_exit.assert_not_called()

    def test_rejected_01_unsafe_approach_refuses_drive_on_heading(self):
        bay = dict(self.bay, x=-3.04, y=6.50, yaw=math.pi / 2,
                   approach={'x': -3.04, 'y': 5.44, 'yaw': math.pi / 2},
                   mouth={'x': -3.04, 'y': 6.10, 'yaw': math.pi / 2},
                   rear={'x': -3.04, 'y': 7.0, 'yaw': math.pi / 2},
                   width=0.96)
        docking = SimpleNamespace(require_scan=Mock(), position=self.position)
        self.position.return_value = (-2.9548857531, 5.46436428, 1.46551149)
        with self.assertRaisesRegex(RuntimeError, 'ENTER alignment outside envelope|collision monitor lateral envelope'):
            PhysicalDocking.goal(docking, 'agv_01', bay, 'ENTER')
        self.position.return_value = (-3.016, 5.44, 1.55)
        goal = PhysicalDocking.goal(docking, 'agv_01', bay, 'ENTER')
        self.assertGreater(goal.target.x, 0.0)
        self.assertFalse(goal.disable_collision_checks)

    def test_enter_collision_marks_alignment_required(self):
        self.fleet.args = SimpleNamespace(retries=2, retry_backoff=0.01)
        self.fleet.factory = SimpleNamespace(time=5.0)
        self.fleet.recovery_log = []
        self.fleet.stop_unresolved = Mock()
        self.robot.maneuver = 'ENTER'
        self.assertFalse(self.robot.needs_alignment)
        FactoryFleetV2.navigation_failed(self.fleet, self.robot,
                                          'Collision Monitor STOP SafetyStop', 'safety')
        self.assertTrue(self.robot.needs_alignment)
        self.assertEqual(self.robot.stage, Stage.RETRY)
        self.fleet.stop_unresolved.assert_not_called()

    def test_completed_corrective_alignment_reapproaches_existing_bay(self):
        self.robot.maneuver = 'ALIGN'
        self.robot.needs_alignment = True
        self.fleet.physical.require_scan = Mock()
        self.position.return_value = (self.bay['approach']['x'] - 0.40,
                                      self.bay['approach']['y'], 0.0)
        FactoryFleetV2.verify_arrival(self.fleet, self.robot)
        self.fleet.settle_before.assert_called_once_with(self.robot, 'APPROACH')
        self.fleet.verify_arrival.assert_not_called()

    def test_alignment_failure_recovery_selects_spin_from_verified_exterior(self):
        self.robot.needs_alignment = True
        self.robot.maneuver = 'ENTER'
        a = self.bay['approach']
        self.position.return_value = (a['x'], a['y'] + 0.011, 0.088)
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.send_phase.assert_called_once_with(self.robot, 'HEADING', retry=True)

    def test_heading_success_goes_directly_to_enter_when_pose_is_safe(self):
        self.robot.needs_alignment = True
        self.robot.maneuver = 'HEADING'
        a = self.bay['approach']
        self.position.return_value = (a['x'], a['y'] + 0.011, 0.015)
        self.fleet.physical.require_scan = Mock()
        FactoryFleetV2.verify_arrival(self.fleet, self.robot)
        self.fleet.settle_before.assert_called_once_with(self.robot, 'ENTER')
        self.fleet.navigation_failed.assert_not_called()

    def test_unsafe_heading_result_is_not_used_to_enter(self):
        self.robot.maneuver = 'HEADING'
        a = self.bay['approach']
        self.position.return_value = (a['x'], a['y'] + 0.18, 0.02)
        self.fleet.physical.require_scan = Mock()
        FactoryFleetV2.verify_arrival(self.fleet, self.robot)
        self.fleet.navigation_failed.assert_called_once()
        self.fleet.settle_before.assert_not_called()

    def test_heading_goal_uses_nav2_spin_with_collision_checks_enabled(self):
        self.position.return_value = (self.bay['approach']['x'],
                                      self.bay['approach']['y'] + 0.011, 0.088)
        docking = SimpleNamespace(require_scan=Mock(), position=self.position)
        goal = PhysicalDocking.heading_goal(docking, 'agv_01', self.bay)
        self.assertAlmostEqual(goal.target_yaw, -0.088)
        self.assertFalse(goal.disable_collision_checks)

    def test_nav2_spin_collision_is_a_safety_failure(self):
        self.assertEqual(error_category('HEADING', GoalStatus.STATUS_ABORTED,
                                        Spin.Result.COLLISION_AHEAD), 'safety')

    def test_partial_exit_keeps_original_bay_until_footprint_clears(self):
        self.robot.maneuver = 'EXIT'
        self.robot.inside = 'Warehouse_01'
        self.position.return_value = (self.bay['mouth']['x'] - 0.15, self.bay['y'], 0.0)
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.send_phase.assert_called_once_with(self.robot, 'RESUME_EXIT', retry=True)
        self.fleet.finish_exit.assert_not_called()
        self.position.return_value = (self.bay['mouth']['x'] - 0.50, self.bay['y'], 0.0)
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.finish_exit.assert_called_once_with(self.robot, 'Warehouse_01', self.position.return_value)

    def test_success_waiting_for_tf_checks_pose_before_any_new_action(self):
        self.robot.result_waiting_for_pose = True
        self.position.return_value = (self.bay['x'], self.bay['y'], 0.0)
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.verify_arrival.assert_called_once_with(self.robot)
        self.fleet.send_phase.assert_not_called()

    def test_failed_approach_beside_another_bay_replans(self):
        self.robot.maneuver = 'APPROACH'
        self.position.return_value = (self.bay['x'], self.bay['y'] + 1.02, 0.0)
        self.assertFalse(overlaps_bay(self.position.return_value, self.bay))
        FactoryFleetV2.recover(self.fleet, self.robot)
        self.fleet.send_phase.assert_called_once_with(self.robot, 'APPROACH', retry=True)

    def test_retreat_requires_swept_clearance(self):
        docking = SimpleNamespace(require_scan=Mock(), position=self.position)
        self.position.return_value = (self.bay['mouth']['x'] + 0.05, self.bay['y'], 0.0)
        self.assertFalse(outside_bay(self.position.return_value, self.bay))
        goal = PhysicalDocking.goal(docking, 'agv_01', self.bay, 'RETREAT')
        self.assertLess(goal.target.x, 0.0)
        self.assertFalse(goal.disable_collision_checks)
        self.position.return_value = (self.bay['mouth']['x'] + 0.05, self.bay['y'] + 0.3, 0.0)
        with self.assertRaisesRegex(RuntimeError, 'outside envelope'):
            PhysicalDocking.goal(docking, 'agv_01', self.bay, 'RETREAT')

    def test_retreat_from_measured_dispatch_pose_increases_platform_clearance(self):
        self.bay.update(x=-2.55, y=-7.50, yaw=-1.5707963267948966, width=0.96,
                        mouth={'x': -2.55, 'y': -7.10, 'yaw': -1.5707963267948966},
                        rear={'x': -2.55, 'y': -8.00, 'yaw': -1.5707963267948966},
                        approach={'x': -2.55, 'y': -6.44, 'yaw': -1.5707963267948966})
        docking = SimpleNamespace(require_scan=Mock(), position=self.position)
        self.position.return_value = (-2.4264899, -7.5895023, -1.4816029)
        goal = PhysicalDocking.goal(docking, 'agv_01', self.bay, 'RETREAT')
        self.assertLess(goal.target.x, 0.0)
        self.assertFalse(goal.disable_collision_checks)
        self.position.return_value = (-2.4264899, -7.77, -1.4816029)
        with self.assertRaisesRegex(RuntimeError, 'outside envelope'):
            PhysicalDocking.goal(docking, 'agv_01', self.bay, 'RETREAT')

    def test_retreat_from_assembly_uses_front_projection(self):
        bay = dict(self.bay, x=2.79, y=-2.55, width=0.96,
                   rear=pose((3.29, -2.55), 0, 0), mouth=pose((2.39, -2.55), 0, 0),
                   approach=pose((1.73, -2.55), 0, 0))
        docking = SimpleNamespace(require_scan=Mock(), position=self.position)
        self.position.return_value = (2.893, -2.407, 0.105)
        goal = PhysicalDocking.goal(docking, 'agv_02', bay, 'RETREAT')
        self.assertLess(goal.target.x, 0.0)
        self.assertFalse(goal.disable_collision_checks)

        self.position.return_value = (2.502, -2.394, 0.134)
        goal = PhysicalDocking.goal(docking, 'agv_02', bay, 'RETREAT')
        self.assertLess(goal.target.x, 0.0)
        self.position.return_value = (2.502, -2.394, -0.134)
        with self.assertRaisesRegex(RuntimeError, 'outside envelope'):
            PhysicalDocking.goal(docking, 'agv_02', bay, 'RETREAT')

    def test_success_racing_cancellation_does_not_confirm_arrival(self):
        self.robot.stage = Stage.CANCELLING
        self.robot.handle = Mock()
        self.robot.recovery_category = 'sensor'
        self.fleet.robots = {self.robot.name: self.robot}
        self.fleet.failed = False
        result = Future()
        result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,
                                          result=DriveOnHeading.Result()))
        FactoryFleetV2.on_result(self.fleet, self.robot.name, self.robot.epoch, result)
        self.assertIsNone(self.robot.handle)
        self.assertEqual(self.fleet.navigation_failed.call_args.args[-1], 'sensor')
        self.fleet.verify_arrival.assert_not_called()

    def test_exhaustion_preserves_claims_and_holds_robot_unavailable(self):
        self.fleet.abort = Mock()
        FactoryFleetV2.stop_unresolved(self.fleet, self.robot)
        self.assertEqual(self.robot.stage, Stage.UNRESOLVED)
        self.assertEqual(self.robot.task_id, 'T001')
        self.fleet.docks.release.assert_not_called()
        self.fleet.abort.assert_not_called()

    def test_tf_arriving_before_clock_is_interpolated_at_observed_time(self):
        current = Time(seconds=10)
        buffer = Mock()
        future = TransformStamped()
        future.header.stamp = Time(nanoseconds=current.nanoseconds + 1_000_000).to_msg()
        at_clock = TransformStamped()
        at_clock.header.stamp = current.to_msg()
        at_clock.transform.rotation.w = 1.0
        buffer.lookup_transform.side_effect = [future, at_clock]
        node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: current))
        docking = SimpleNamespace(node=node, buffers={self.robot.name: buffer})
        self.assertEqual(PhysicalDocking.position(docking, self.robot.name), (0.0, 0.0, 0.0))
        self.assertEqual(buffer.lookup_transform.call_args.args[-1].nanoseconds, current.nanoseconds)

    def test_scan_requires_observed_timestamp_and_expires(self):
        current = Time(seconds=10)
        node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: current))
        docking = SimpleNamespace(node=node, scans={self.robot.name: [9_800_000_000, 10_001_000_000]})
        PhysicalDocking.require_scan(docking, self.robot.name)
        current = Time(seconds=11)
        with self.assertRaisesRegex(RuntimeError, 'LiDAR observation unavailable or stale'):
            PhysicalDocking.require_scan(docking, self.robot.name)

    def test_multiple_clock_publishers_stop_execution(self):
        self.fleet.clock_check_wall = 0.0
        self.fleet.count_publishers = Mock(return_value=2)
        self.fleet.abort = Mock()
        self.assertFalse(FactoryFleetV2.check_clock_publishers(self.fleet, 1.0))
        self.fleet.abort.assert_called_once()

    def test_detour_around_serial_spawn_peer(self):
        approach = {'x': -1.73, 'y': -1.53}
        position = (1.68, -1.56, 0.0)
        waypoint = bypass_waypoint(position, approach, [(-0.9, -1.45, 0.0)])
        self.assertGreater(position[0], waypoint['x'])
        self.assertGreater(abs(waypoint['y'] + 1.45), 1.0)
        self.assertIsNone(bypass_waypoint(position, approach, [(-0.9, 0.5, 0.0)]))


if __name__ == '__main__':
    unittest.main()
