"""Simplified pickup/delivery at the exterior APPPROACH points of physical bays.

This is *logical* product transfer, not physical manipulation or an in-bay park.
No safety system is disabled. Nav2 NavigateToPose and live pose/LiDAR are mandatory.
"""
import math


def service_pose(bay):
    """Return the unchanged map-frame approach pose defined by WP03."""
    point = bay.get('approach')
    if point is None:
        raise ValueError('Simplified docking requires a physical approach pose')
    if not all(math.isfinite(float(point[k])) for k in ('x', 'y', 'yaw')):
        raise ValueError('Service pose must be finite')
    return point


def service_distance(position, bay):
    point = service_pose(bay)
    return math.hypot(position[0] - point['x'], position[1] - point['y'])


def service_reached(position, bay, radius=0.30):
    """Verify map-frame XY proximity; no arbitrary yaw requirement.

    The action must ALSO have succeeded. This function alone does not confirm
    a pickup/delivery and must not be used with stale TF or LiDAR.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Service radius must be positive and finite')
    return all(math.isfinite(v) for v in position[:2]) and service_distance(position, bay) <= radius


def clear_service_occupancy(manager, agv_id, position, *, release_distance=0.65):
    """Release old service occupancy only after a fresh observation shows departure.

    This is separate from physical docking: physical claims and confirm_exit()
    remain unchanged. Non-approach spawn claims (e.g. Home) are released using
    their existing center and exit-distance rule.
    """
    if not (isinstance(position, (tuple, list)) and len(position) >= 2
            and all(math.isfinite(float(x)) for x in position[:2])):
        return ()
    xy = (float(position[0]), float(position[1]))
    cleared = []
    for bay, owner in tuple(manager.occupied.items()):
        if owner != agv_id:
            continue
        pose = manager.get(bay)
        if 'approach' in pose:
            departed = service_distance(xy, pose) > release_distance
        else:
            departed = math.dist(xy, manager.centers[bay]) > manager.exit_distance
        if departed:
            del manager.occupied[bay]
            cleared.append(bay)
    # Protect the landing area while parked, release only once physically gone.
    manager.clear_approaches(agv_id, xy)
    return tuple(cleared)
