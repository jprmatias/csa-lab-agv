"""Best-effort, read-only snapshots of physical docking navigation failures.

This module deliberately has no ROS dependency. A diagnostic failure must never
change robot state, bypass a safety check, or interrupt factory shutdown.
"""

import math


def _rounded_pose(pose):
    if pose is None or len(pose) != 3:
        return None
    result = [round(float(v), 5) for v in pose]
    return result if all(math.isfinite(v) for v in result) else None


def collect_failure_snapshot(name, target, physical, docks, now_ns, *,
                             coordinates, entry_stop_clearance):
    """Read observed map pose and contextualize it relative to the active bay.

    Do not assume the estimated map pose equals Gazebo ground truth. Pose/TF
    failures are recorded as errors instead of losing the recovery report.
    """
    snapshot = {'bay_id': target, 'frame': 'map', 'ground_truth': False}
    if physical is None:
        snapshot['pose_error'] = 'physical docking unavailable'
        return snapshot

    try:
        pose = _rounded_pose(physical.position(name))
        if pose is None:
            raise ValueError('invalid map-frame pose')
        snapshot['estimated_pose'] = pose
    except Exception as exc:
        snapshot['pose_error'] = str(exc)
        pose = None

    last_stops = getattr(physical, 'last_stop', None)
    if isinstance(last_stops, dict):
        last_stop = last_stops.get(name)
        if isinstance(last_stop, tuple) and len(last_stop) == 2:
            try:
                age_s = (int(now_ns) - int(last_stop[0])) / 1e9
                if math.isfinite(age_s) and 0 <= age_s <= 30.0:
                    snapshot['last_safety_stop'] = {
                        'polygon': str(last_stop[1]),
                        'age_s': round(age_s, 3),
                    }
            except (TypeError, ValueError, OverflowError):
                pass

    try:
        bay = docks.get(target)
        snapshot['target_pose'] = _rounded_pose((bay['x'], bay['y'], bay['yaw']))
        if pose is not None:
            along, lateral, yaw_error = coordinates(pose, bay['approach'])
            snapshot['approach_error'] = {
                'longitudinal_m': round(float(along), 4),
                'lateral_m': round(float(lateral), 4),
                'yaw_rad': round(float(yaw_error), 4),
            }
            stop_required, stop_available = entry_stop_clearance(pose, bay)
            snapshot['entry_envelope'] = {
                'required_half_width_m': round(float(stop_required), 4),
                'available_half_width_m': round(float(stop_available), 4),
                'margin_m': round(float(stop_available - stop_required), 4),
            }
            if 'mouth' in bay:
                depth, _, _ = coordinates(pose, bay['mouth'])
                snapshot['mouth_depth_m'] = round(float(depth), 4)
    except Exception as exc:
        snapshot['geometry_error'] = str(exc)
    return snapshot
