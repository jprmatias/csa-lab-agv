"""Classify ROS action results using the installed Nav2 action interfaces."""

import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import BackUp, ComputePathToPose, DriveOnHeading, FollowPath, NavigateToPose, Spin


STRAIGHT = {'ENTER', 'EXIT', 'RETREAT', 'RESUME_EXIT'}
TERMINAL_STATUSES = {
    GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED,
}


def bypass_waypoint(position, destination, obstacles):
    """Propose a local Nav2 waypoint around a nearby stationary peer."""
    dx = destination['x'] - position[0]
    dy = destination['y'] - position[1]
    distance = math.hypot(dx, dy)
    if distance < 1.0:
        return None
    ux, uy = dx / distance, dy / distance
    for other in obstacles:
        ox, oy = other[0] - position[0], other[1] - position[1]
        forward, across = ox * ux + oy * uy, -ox * uy + oy * ux
        if 0.15 <= forward <= min(4.0, distance - 0.65) and abs(across) < 0.55:
            side = -1 if across >= 0 else 1
            ahead = min(forward, max(0.0, forward - 0.75))
            return {'x': position[0] + ahead * ux - side * 1.15 * uy,
                    'y': position[1] + ahead * uy + side * 1.15 * ux,
                    'yaw': math.atan2(uy, ux)}
    return None


def error_category(phase, status, code):
    if status == GoalStatus.STATUS_CANCELED:
        return 'cancelled'
    if code in (NavigateToPose.Result.GOAL_REJECTED, NavigateToPose.Result.SEND_GOAL_FAILURE):
        return 'action'
    if phase == 'HEADING':
        if code == Spin.Result.COLLISION_AHEAD:
            return 'safety'
        if code == Spin.Result.TF_ERROR:
            return 'localization'
        return 'alignment'
    if phase in STRAIGHT:
        result = DriveOnHeading.Result if phase == 'ENTER' else BackUp.Result
        if code == result.COLLISION_AHEAD:
            return 'safety'
        if code == result.TF_ERROR:
            return 'localization'
        if code == result.INVALID_INPUT:
            return 'invalid_goal'
        return 'docking'
    if code in (ComputePathToPose.Result.TF_ERROR, FollowPath.Result.TF_ERROR,
                NavigateToPose.Result.TF_ERROR):
        return 'localization'
    if code in (ComputePathToPose.Result.INVALID_PLANNER, ComputePathToPose.Result.GOAL_OUTSIDE_MAP,
                FollowPath.Result.INVALID_CONTROLLER, NavigateToPose.Result.FAILED_TO_LOAD_BEHAVIOR_TREE):
        return 'invalid_goal'
    if code in (ComputePathToPose.Result.START_OUTSIDE_MAP, ComputePathToPose.Result.START_OCCUPIED,
                ComputePathToPose.Result.GOAL_OCCUPIED, ComputePathToPose.Result.TIMEOUT,
                ComputePathToPose.Result.NO_VALID_PATH, ComputePathToPose.Result.UNKNOWN):
        return 'planning'
    if code in (FollowPath.Result.INVALID_PATH, FollowPath.Result.PATIENCE_EXCEEDED,
                FollowPath.Result.FAILED_TO_MAKE_PROGRESS, FollowPath.Result.NO_VALID_CONTROL,
                FollowPath.Result.CONTROLLER_TIMED_OUT, FollowPath.Result.TIMEOUT,
                FollowPath.Result.UNKNOWN):
        return 'controller'
    return 'action'
