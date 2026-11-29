"""Position checks and Nav2 actions for the physical bay profile."""

import math

from nav2_msgs.action import BackUp, DriveOnHeading, NavigateToPose, Spin
from nav2_msgs.msg import CollisionMonitorState
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException

POSITION_AGE_NS = 750_000_000
TF_CLOCK_SKEW_NS = 50_000_000
SETTLE_NS = 1_000_000_000
DOCK_SPEED = 0.20
ROBOT_RADIUS = 0.22
WAFFLE_FRONT = 0.069 + 0.008 / 2
WAFFLE_HALF_WIDTH = 0.153
POSITION_MARGIN = 0.05
DOCK_SIDE_BUFFER = 0.02
SCAN_AGE_NS = 650_000_000
PACKAGE_DEPTH = 0.15
# Forward default-stop polygon currently configured in physical_dock_safety.yaml.
# Keep these values aligned with collision_monitor.SafetyStop.default_stop.
STOP_FORWARD = 0.41
STOP_HALF_WIDTH = 0.27
# A corrective Nav2 waypoint outside the existing approach. This is NOT a
# parking/staging resource; its safety is checked by Nav2 and Collision Monitor.
ALIGN_EXTRA_DISTANCE = 0.40

ACTIONS = {
    'APPROACH': (NavigateToPose, 'navigate_to_pose'),
    'ENTER': (DriveOnHeading, 'drive_on_heading'),
    'EXIT': (BackUp, 'backup'),
    'HEADING': (Spin, 'spin'),
}


def coordinates(position, pose):
    """Return longitudinal, lateral and yaw error relative to a map pose."""
    x, y, yaw = position
    dx, dy = x - pose['x'], y - pose['y']
    c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
    return dx * c + dy * s, -dx * s + dy * c, math.remainder(yaw - pose['yaw'], math.tau)


def straight_geometry(position, source, destination):
    """Return the signed straight distance and the full swept lateral envelope."""
    along, lateral, heading = coordinates(position, source)
    x, y, yaw = position
    distance = ((destination['x'] - x) * math.cos(yaw)
                + (destination['y'] - y) * math.sin(yaw))
    final_lateral = lateral + distance * math.sin(heading)
    swept = max(abs(lateral), abs(final_lateral)) + ROBOT_RADIUS + POSITION_MARGIN
    return along, lateral, heading, distance, swept


def entry_stop_clearance(position, bay):
    """Verify the swept *SafetyStop* polygon stays between the side dividers.

    The stop zone is wider than the robot footprint.  A straight DriveOnHeading
    with heading error may pass the footprint test but make this polygon touch a
    divider, causing a repeated COLLISION_AHEAD / SafetyStop failure.
    The test is conservative along the full projected straight entry; it does
    not disable or shrink any Nav2 / Collision Monitor safety mechanism.
    """
    source = bay['approach']
    _, lateral, heading, distance, _ = straight_geometry(position, source, bay)
    end_lateral = lateral + distance * math.sin(heading)
    # Rotation projects the front edge of the rectangular safety zone sideways.
    safety_projection = (STOP_HALF_WIDTH * abs(math.cos(heading))
                         + STOP_FORWARD * abs(math.sin(heading)))
    required_half_width = (max(abs(lateral), abs(end_lateral))
                           + safety_projection + POSITION_MARGIN)
    allowed_half_width = bay['width'] / 2 - DOCK_SIDE_BUFFER
    return required_half_width, allowed_half_width


def heading_refinement_angle(position, bay):
    """Return a small, collision-checked spin outside the mouth, or None.

    Nav2 NavigateToPose can finish with adequate XY accuracy but an AMCL yaw
    offset large enough to sweep the forward SafetyStop polygon into a divider.
    Only correct yaw in open space; never rotate inside a narrow docking bay.
    """
    along, lateral, yaw_error = coordinates(position, bay['approach'])
    mouth_depth, _, _ = coordinates(position, bay['mouth'])
    stop_radius = math.hypot(STOP_FORWARD, STOP_HALF_WIDTH)
    required_mouth_clearance = stop_radius + POSITION_MARGIN + DOCK_SIDE_BUFFER
    allowed_half_width = bay['width'] / 2 - DOCK_SIDE_BUFFER
    # If yaw alone cannot make the future entry safe, reposition using Nav2
    # instead of repeatedly spinning at a misplaced lateral coordinate.
    centered_after_spin = abs(lateral) + STOP_HALF_WIDTH + POSITION_MARGIN
    if (not outside_bay(position, bay)
            or abs(along) > 0.13
            or mouth_depth >= -required_mouth_clearance
            or centered_after_spin >= allowed_half_width - 0.01
            or not 0.025 <= abs(yaw_error) <= 0.50):
        return None
    return -yaw_error


def entry_preflight(position, bay):
    """Match the full geometry constraints used by a straight ENTER goal."""
    along, lateral, heading, longitudinal, swept = straight_geometry(
        position, bay['approach'], bay,
    )
    allowed_sweep = bay['width'] / 2 - DOCK_SIDE_BUFFER
    stop_required, stop_available = entry_stop_clearance(position, bay)
    return (abs(along) <= 0.13 and abs(heading) < 0.13
            and swept < allowed_sweep and longitudinal > 0
            and stop_required < stop_available)


def alignment_pose(bay):
    """Derive a corrective Nav2 target outside an existing physical bay.

    A robot that retreats with lateral/yaw error should move farther out and
    then approach the same predefined entrance, rather than repeating an
    identical unsafe straight insertion. Nav2 retains obstacle avoidance.
    """
    approach = bay['approach']
    yaw = bay['yaw']
    return {'x': approach['x'] - ALIGN_EXTRA_DISTANCE * math.cos(yaw),
            'y': approach['y'] - ALIGN_EXTRA_DISTANCE * math.sin(yaw),
            'yaw': yaw}


def target_reached(position, bay, phase):
    """Validate entry or exit with a fresh localized pose."""
    pose = bay if phase == 'ENTER' else bay['approach']
    along, across, yaw = coordinates(position, pose)
    if abs(along) > 0.13 or abs(yaw) > 0.13:
        return False
    depth, _, _ = coordinates(position, bay['mouth'])
    envelope = ROBOT_RADIUS + POSITION_MARGIN
    side_limit = bay['width'] / 2 - DOCK_SIDE_BUFFER
    if phase == 'ENTER':
        rear_clearance, _, _ = coordinates(position, bay['rear'])
        _, _, _, reverse, swept = straight_geometry(position, bay, bay['approach'])
        return (depth > envelope and reverse < 0 and swept < side_limit
                and -rear_clearance > envelope + PACKAGE_DEPTH)
    return depth < -envelope and abs(across) + envelope < side_limit


def outside_bay(position, bay):
    """Require the entire conservative footprint to clear the entry plane."""
    depth, _, _ = coordinates(position, bay['mouth'])
    return depth < -(ROBOT_RADIUS + POSITION_MARGIN)


def overlaps_bay(position, bay):
    """Test whether the conservative footprint could overlap the bay opening or interior."""
    depth, lateral, _ = coordinates(position, bay['mouth'])
    rear, _, _ = coordinates(position, bay['rear'])
    margin = ROBOT_RADIUS + POSITION_MARGIN
    return depth >= -margin and rear <= margin and abs(lateral) <= bay['width'] / 2 + margin


def navigation_goal(pose, stamp):
    """Build a map-frame NavigateToPose goal."""
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = 'map'
    goal.pose.header.stamp = stamp
    goal.pose.pose.position.x = pose['x']
    goal.pose.pose.position.y = pose['y']
    goal.pose.pose.orientation.z = math.sin(pose['yaw'] / 2)
    goal.pose.pose.orientation.w = math.cos(pose['yaw'] / 2)
    return goal


class PhysicalDocking:
    """Read each AGV's namespaced TF tree and build constrained action goals."""

    def __init__(self, node, names, observe_only=False):
        # observe_only=True (used by the Local Conflict Resolver): only the TF buffers and the LiDAR scans behind
        # position() / holding_scan_clear() / require_scan(). The four docking action clients per robot and the
        # docking Collision Monitor subscription are not created: an observer never sends docking goals, yet each
        # idle NavigateToPose client still receives and deserializes that robot's ~100 Hz action feedback.
        self.node = node
        self.buffers = {}
        self.clients = {}
        self.scans = {}
        self.latest_scan = {}
        self.last_stop = {}
        self.safety_observer = None
        self.subscriptions = []
        static_qos = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for name in names:
            buffer = Buffer()
            self.buffers[name] = buffer
            self.clients[name] = {} if observe_only else {
                phase: ActionClient(node, action, f'/{name}/{topic}')
                for phase, (action, topic) in ACTIONS.items()
            }
            for suffix, qos, add in (
                ('tf', qos_profile_sensor_data, buffer.set_transform),
                ('tf_static', static_qos, buffer.set_transform_static),
            ):
                self.subscriptions.append(node.create_subscription(
                    TFMessage, f'/{name}/{suffix}',
                    lambda message, add=add: self.insert_tf(message, add), qos,
                ))
            self.subscriptions.append(node.create_subscription(
                LaserScan, f'/{name}/scan',
                lambda message, name=name: self.record_scan(name, message),
                qos_profile_sensor_data,
            ))
            if observe_only:
                continue
            self.subscriptions.append(node.create_subscription(
                CollisionMonitorState, f'/{name}/collision_monitor_state',
                lambda message, name=name: self.record_safety(name, message), 10,
            ))

    def record_safety(self, name, message):
        if self.safety_observer:
            self.safety_observer(name, message)
        if message.action_type == CollisionMonitorState.STOP:
            self.last_stop[name] = self.node.get_clock().now().nanoseconds, message.polygon_name

    def record_scan(self, name, message):
        stamp = message.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        stamps = self.scans.setdefault(name, [])
        if message.ranges and stamp_ns > (stamps[-1] if stamps else 0):
            stamps.append(stamp_ns)
            del stamps[:-4]
            self.latest_scan[name] = message

    def holding_scan_clear(self, name, pose, point):
        """Require live LiDAR evidence across the forward/lateral swept corridor."""
        self.require_scan(name)
        scan = self.latest_scan[name]
        if scan.angle_increment <= 0:
            return False
        try:
            laser = self.buffers[name].lookup_transform('base_footprint', scan.header.frame_id, Time())
        except TransformException:
            return False
        p, q = laser.transform.translation, laser.transform.rotation
        yaw = pose[2]
        x = pose[0] + p.x * math.cos(yaw) - p.y * math.sin(yaw)
        y = pose[1] + p.x * math.sin(yaw) + p.y * math.cos(yaw)
        scan_yaw = yaw + math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        dx, dy = point[0] - x, point[1] - y
        distance = math.hypot(dx, dy)
        direction = math.atan2(dy, dx) - scan_yaw
        observed = 0
        for index, reading in enumerate(scan.ranges):
            angle = math.remainder(scan.angle_min + index * scan.angle_increment - direction, math.tau)
            if abs(angle) > math.pi / 2 or abs(math.tan(angle)) * distance > 0.34:
                continue
            observed += 1
            if math.isnan(reading) or reading < scan.range_min or reading < distance + 0.30:
                return False
        return observed >= 3 and scan.range_max >= distance + 0.30

    def require_scan(self, name):
        now = self.node.get_clock().now().nanoseconds
        if not any(0 <= now - stamp <= SCAN_AGE_NS for stamp in self.scans.get(name, ())):
            raise RuntimeError(f'{name}: LiDAR observation unavailable or stale')

    @staticmethod
    def insert_tf(message, add):
        """Keep the robot's TF frames in its own buffer."""
        for transform in message.transforms:
            add(transform, 'csa_physical_docking')

    def position(self, name):
        """Return a finite, recent map-to-base pose."""
        now_ns = self.node.get_clock().now().nanoseconds
        try:
            transform = self.buffers[name].lookup_transform('map', 'base_footprint', Time())
            stamp = transform.header.stamp
            age = now_ns - (stamp.sec * 10**9 + stamp.nanosec)
            if -TF_CLOCK_SKEW_NS <= age < 0 and now_ns > 0:
                # /clock and TF arrive on separate topics. Interpolate at the
                # observed clock instead of consuming a future transform.
                transform = self.buffers[name].lookup_transform(
                    'map', 'base_footprint', Time(nanoseconds=now_ns),
                )
        except TransformException as exc:
            raise RuntimeError(f'{name}: no map-to-base transform') from exc
        stamp = transform.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        age = now_ns - stamp_ns
        p, q = transform.transform.translation, transform.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        if not 0 <= age <= POSITION_AGE_NS or not all(map(math.isfinite, (p.x, p.y, yaw))):
            raise RuntimeError(f'{name}: stale or invalid localization ({age} ns)')
        return p.x, p.y, yaw

    def heading_goal(self, name, bay):
        """Correct measured heading without turning inside an occupied bay."""
        self.require_scan(name)
        position = self.position(name)
        angle = heading_refinement_angle(position, bay)
        if angle is None:
            raise RuntimeError(f'{name}: no safe exterior heading correction')
        goal = Spin.Goal()
        goal.target_yaw = angle
        goal.time_allowance.sec = 20
        goal.disable_collision_checks = False
        return goal

    def goal(self, name, bay, phase):
        """Request straight motion only when the swept envelope fits the bay."""
        self.require_scan(name)
        position = self.position(name)
        entering = phase == 'ENTER'
        source = bay['approach'] if entering else bay
        destination = bay if entering else bay['approach']
        along, lateral, heading, longitudinal, swept = straight_geometry(
            position, source, destination,
        )
        valid_start = abs(along) <= 0.13
        heading_limit = 0.13
        if phase in ('RETREAT', 'RESUME_EXIT'):
            rear, _, _ = coordinates(position, bay['rear'])
            endpoint = (position[0] + longitudinal * math.cos(position[2]),
                        position[1] + longitudinal * math.sin(position[2]), position[2])
            end_depth, _, _ = coordinates(endpoint, bay['mouth'])
            # The front faces the platform during a retreat. Project the actual
            # nose and wheel width onto the bay axis, including localization error.
            front = WAFFLE_FRONT * math.cos(heading) + WAFFLE_HALF_WIDTH * abs(math.sin(heading))
            valid_start = (not outside_bay(position, bay)
                           and -rear > front + POSITION_MARGIN + DOCK_SIDE_BUFFER + PACKAGE_DEPTH
                           and end_depth < -(ROBOT_RADIUS + POSITION_MARGIN))
            heading_limit = math.pi / 2
        # Preserve the WP04 validated reverse/recovery envelope.  A tighter
        # entry-specific check is needed because the physical side barriers
        # are also inside the larger forward Collision Monitor rectangle.
        allowed_sweep = bay['width'] / 2 - (DOCK_SIDE_BUFFER if entering else 0.0)
        if not valid_start or abs(heading) >= heading_limit or swept >= allowed_sweep:
            raise RuntimeError(f'{name}: {phase} alignment outside envelope '
                               f'({along:.3f}, {lateral:.3f}, {heading:.3f})')
        if entering:
            stop_width, available = entry_stop_clearance(position, bay)
            if stop_width >= available:
                raise RuntimeError(
                    f'{name}: ENTER collision monitor lateral envelope outside bay '
                    f'(required={stop_width:.3f}, available={available:.3f}, '
                    f'lateral={lateral:.3f}, heading={heading:.3f})'
                )
        if (entering and longitudinal <= 0) or (not entering and longitudinal >= 0):
            raise RuntimeError(f'{name}: invalid {phase} direction')
        goal = ACTIONS['ENTER' if entering else 'EXIT'][0].Goal()
        goal.target.x = longitudinal
        goal.speed = DOCK_SPEED
        goal.time_allowance.sec = 30
        goal.disable_collision_checks = False
        return goal
