"""Regression checks for delayed acceptance and results during stage cancellation."""
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from test_fleet_navigation import FleetNavigation


class CallbackTests(unittest.TestCase):
    def setUp(self):
        self.fleet = object.__new__(FleetNavigation)
        self.fleet.epoch = 2
        self.fleet.cancelling = False
        self.fleet.pending = {'agv_01': 'pending-accept'}
        self.fleet.results = {}
        self.fleet.goal_handles = {}
        self.fleet.feedback = {}

    def test_old_acceptance_cancels_old_handle_without_changing_new_stage(self):
        handle = Mock(accepted=True)
        future = Future()
        future.set_result(handle)
        self.fleet.accept('agv_01', future, 1)
        handle.cancel_goal_async.assert_called_once()
        self.assertEqual(self.fleet.pending, {'agv_01': 'pending-accept'})
        self.assertFalse(self.fleet.goal_handles)

    def test_success_after_timeout_is_reported_as_failed(self):
        self.fleet.cancel_all()
        future = Future()
        future.set_result(SimpleNamespace(
            status=GoalStatus.STATUS_SUCCEEDED,
            result=SimpleNamespace(error_code=0, error_msg='')))
        self.fleet.finish('agv_01', future, 2)
        self.assertFalse(self.fleet.results['agv_01']['success'])

    def test_previous_stage_result_cannot_complete_current_stage(self):
        self.fleet.finish('agv_01', Mock(), 1)
        self.assertIn('agv_01', self.fleet.pending)
        self.assertFalse(self.fleet.results)


if __name__ == '__main__':
    unittest.main()
