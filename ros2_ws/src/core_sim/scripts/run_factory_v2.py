
#!/usr/bin/env python3
"""CSA Factory Core V2: 50 docking bays, FIFO, Nav2, metrics and bounded retries.

Products and payload transfers are LOGICAL. Only AGV motion is simulated physically.
No global inter-robot path reservations are implemented.
"""
import argparse
import csv
import json
import math
import hashlib
import signal
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from rcl_interfaces.srv import GetParameters
from action_msgs.msg import GoalStatus
from nav2_msgs.action import BackUp, NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions

from docking_manager import DockingManager
from experiment_metrics import ExperimentMetrics
from factory_core import FactoryCore, QUALITY_RESULTS
from navigation_recovery import STRAIGHT, TERMINAL_STATUSES, bypass_waypoint, error_category
from factory_deadlines import expired


def sim_seconds(node):
    """Node sim time in seconds, None if the node has no clock (test stubs)."""
    try:
        return node.get_clock().now().nanoseconds / 1e9
    except Exception:
        return None
from recovery_diagnostics import collect_failure_snapshot
from recovery_budget import is_geometry_correction
from production import Production, distribution
from physical_docking import (
    DOCK_SPEED, PhysicalDocking, SETTLE_NS, alignment_pose, coordinates, entry_preflight,
    entry_stop_clearance, heading_refinement_angle, navigation_goal, outside_bay, overlaps_bay,
    target_reached,
)
from task_manager import TaskManager
from service_docking import service_pose, service_reached, clear_service_occupancy
from traffic_coordination import CorridorAccess, FreeMap, TrafficCoordinator, TrafficSample

ROOT = Path(__file__).resolve().parents[1]

# Repeatable test scenario.
SCENARIO = [
    ('A', 'OK'),
    ('B', 'REWORK'),
    ('C', 'REJECTED'),
    ('D', 'OK'),
    ('A', 'OK')
]

TERMINAL = {'COMPLETED', 'REJECTED'}
MAX_POSITION_AGE_NS = 1_000_000_000
RESOURCE_STALL_S = 15.0


def parse_test_sequence(value):
    """Parse explicit variant and initial Quality outcome pairs."""
    pairs = [tuple(part.strip().upper() for part in item.split(':')) for item in value.split(',')]
    if any(len(pair) != 2 or not pair[0] or pair[1] not in QUALITY_RESULTS for pair in pairs):
        raise argparse.ArgumentTypeError('Expected TYPE:OK,TYPE:REWORK or TYPE:REJECTED')
    return pairs


class Stage(StrEnum):
    IDLE = 'IDLE'
    WAITING = 'WAITING'
    PICKUP = 'PICKUP'
    DELIVERY = 'DELIVERY'
    RETRY = 'RETRY'
    CANCELLING = 'CANCELLING'
    UNRESOLVED = 'UNRESOLVED'
    YIELD_WAIT = 'YIELD_WAIT'
    TRAFFIC_WAIT = 'TRAFFIC_WAIT'


AVAILABLE = {Stage.IDLE, Stage.WAITING}
NAVIGATING = {Stage.PICKUP, Stage.DELIVERY}
AWAITING_RESULT = NAVIGATING | {Stage.CANCELLING}


@dataclass
class Robot:
    name: str
    stage: Stage = Stage.IDLE
    leg: Stage | None = None
    target: str = ''
    task_id: str = ''
    docks: tuple = ()
    handle: object = None
    epoch: int = 0
    failures: int = 0
    alignment_corrections: int = 0
    started_wall: float = 0.0
    started_sim: float | None = None
    cancel_wall: float = 0.0
    retry_at: float = 0.0
    retry_delay: float = 0.0
    retry_sim: float | None = None
    retry_wall: float = 0.0
    xy: tuple = None
    goal_sent_ns: int = 0
    feedback_ns: int = 0
    feedback_xy: tuple = None
    distance_m: float = 0.0
    busy_s: float = 0.0
    nav_success: int = 0
    nav_failures: int = 0
    maneuver: str = 'TRANSIT'
    inside: str = ''
    dock_entries: int = 0
    service_arrivals: int = 0
    dock_exits: int = 0
    dock_failures: int = 0
    pending_phase: str = ''
    phase_after_ns: int = 0
    recovery_reason: str = ''
    recovery_category: str = ''
    recovery_started: float | None = None
    recovery_started_sim: float | None = None
    recovery_events: int = 0
    result_waiting_for_pose: bool = False
    feedback_wall: float = 0.0
    feedback_sim: float | None = None
    acceptance_expired: bool = False
    awaiting_acceptance: bool = False
    recovery_position: tuple | None = None
    observation_fault_wall: float | None = None
    bypass: dict | None = None
    needs_alignment: bool = False
    yield_event: dict | None = None
    yield_peer: str = ''
    yield_origin: tuple | None = None
    yield_deadline: float = 0
    yield_hold: bool = False
    yield_from_corridor_wait: bool = False
    corridor_retry: bool = False


class FactoryFleetV2(Node):

    def __init__(self, args):
        super().__init__('csa_factory_fleet_v2')

        self.set_parameters([
            Parameter('use_sim_time', Parameter.Type.BOOL, True)
        ])

        self.args = args
        self.simplified = getattr(args, 'docking_mode', 'physical') == 'simplified'
        self.startup_health = {}
        self.latest_odom = {}
        self.runtime_started_wall = None
        self.runtime_health = {}
        self.navigation_concurrency = {'peak_accepted_goals': 0, 'peak_observed_moving': 0,
                                       'sim_s_with_multiple_moving': 0.0}
        self.service_radius = 0.30  # Nav2 0.25m goal tolerance + 0.05m localization margin
        self.service_release_distance = 0.65  # leave previous service region before reuse

        self.factory = FactoryCore(
            ROOT / 'config/factory_core.yaml'
        )
        self.scenario = getattr(args, 'test_sequence', None) or SCENARIO
        self.production = Production(args, self.scenario, dict(SCENARIO))
        self.pending_limit = getattr(args, 'max_pending_tasks', 0)
        self.active_product_ids = {}
        self.interrupt = False

        self.manager = TaskManager(
            self.factory,
            num_agvs=args.agvs
        )

        safety = yaml.safe_load((ROOT / 'config/nav2_safety_params.yaml').read_text())
        goal_tolerance = safety['controller_server']['ros__parameters'][
            'general_goal_checker'
        ]['xy_goal_tolerance']
        costmaps = (
            safety[key][key]['ros__parameters']
            for key in ('local_costmap', 'global_costmap')
        )
        robot_radius = max(params['robot_radius'] for params in costmaps)
        layout = getattr(args, 'layout_dir', None)
        map_file = layout / 'map.yaml' if layout else ROOT / 'maps/factory_map.yaml'
        self.traffic = (TrafficCoordinator(FreeMap(map_file), args)
                        if getattr(args, 'traffic', False) else None)
        corridor_file = layout / 'traffic_corridors.yaml' if layout else None
        self.corridors = (CorridorAccess(corridor_file)
                          if getattr(args, 'corridors', False) and self.traffic
                          and corridor_file and corridor_file.is_file() else None)
        if self.traffic:
            # A holding move is one bounded transfer. Keep the planner and
            # normal controller collision checks, without internal recovery motion.
            self.holding_tree = str(Path(get_package_share_directory('nav2_bt_navigator'))
                                    / 'behavior_trees/navigate_w_replanning_only_if_goal_is_updated.xml')
        poses_file = layout / 'docks.yaml' if layout else ROOT / 'config/substation_nav_poses.yaml'
        spawn_file = layout / 'spawns.yaml' if layout else ROOT / 'config/agv_poses.yaml'
        map_spec = yaml.safe_load(map_file.read_text())
        self.docks = DockingManager(
            poses_file,
            robot_radius=robot_radius,
            goal_tolerance=goal_tolerance,
            localization_margin=float(map_spec['resolution']),
        )

        starts = yaml.safe_load(spawn_file.read_text())['robots']

        if len(starts) < args.agvs:
            raise ValueError(
                f'Need {args.agvs} entries in agv_poses.yaml'
            )

        self.robots = {}

        for i in range(1, args.agvs + 1):

            name = f'agv_{i:02d}'
            start = dict(starts[i - 1])

            xy = (float(start['x']), float(start['y']))
            self.robots[name] = Robot(name, xy=xy)
            self.docks.protect_spawn(name, xy)

        # Even in simplified mode retain fresh TF, LiDAR, and Nav2 Collision Monitor.
        # Do not spawn the robot through a fake teleport or drop these sensors.
        self.physical = PhysicalDocking(self, self.robots) if layout else None
        self.metrics = ExperimentMetrics(self.robots, args)
        self.contact_monitor = None
        self.contact_observation_error = None
        if self.physical:
            self.physical.safety_observer = self.observe_safety
            self.odom_subscriptions = [
                self.create_subscription(Odometry, f'/{name}/odom',
                                         lambda msg, name=name: self.observe_odom(name, msg),
                                         qos_profile_sensor_data)
                for name in self.robots
            ]
        if self.simplified:
            if not layout:
                raise ValueError('--docking-mode simplified requires --layout-dir layouts/wp03')
            for bay in self.docks.poses.values():
                if 'approach' in bay:
                    service_pose(bay)
        self.action_clients = {
            name: (self.physical.clients[name]['APPROACH'] if self.physical else
                   ActionClient(self, NavigateToPose, f'/{name}/navigate_to_pose'))
            for name in self.robots
        }

        self.sim_ns = None
        self.wall_start = time.monotonic()
        self.last_clock_wall = self.wall_start
        self.observed_clock = 0
        self.clock_check_wall = self.wall_start
        self.recovery_log = []

        self.created = 0
        self.next_product_time = 0.0
        self.created_at = {}
        self.completed_at = {}
        self.task_times = {}
        self.dock_waiting = set()
        self.resource_stall_since = None

        self.done = False
        self.failed = False
        self.fail_reason = ''
        self.starting = False

        self.timer = self.create_timer(
            0.25,
            self.tick
        )

    def observe_safety(self, name, message):
        if self.sim_ns is not None and not self.done and not self.failed:
            self.metrics.robots[name].safety(message.action_type)

    def observe_odom(self, name, message):
        position = message.pose.pose.position
        speed = message.twist.twist.linear
        stamp = message.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        if (message.header.frame_id == 'odom' and message.child_frame_id in ('base_footprint', 'base_link')
                and all(map(math.isfinite, (position.x, position.y, speed.x, speed.y)))):
            self.latest_odom[name] = stamp_ns
        if self.sim_ns is None or self.done or self.failed:
            return
        if stamp_ns < self.first_sim_ns:
            return
        self.metrics.robots[name].observe_odom(
            stamp_ns / 1e9, position.x, position.y, math.hypot(speed.x, speed.y),
        )

    def ready(self):

        for name, client in self.action_clients.items():

            print(f'[SETUP] Waiting for {name} Nav2')

            if not client.wait_for_server(timeout_sec=30.0):

                self.abort(
                    f'Nav2 unavailable: {name}'
                )

                return False
            if self.traffic and not self.physical.clients[name]['EXIT'].wait_for_server(timeout_sec=30.0):
                self.abort(f'Traffic BackUp action unavailable: {name}')
                return False

            if self.physical and not self.simplified:
                for phase in ('ENTER', 'EXIT', 'HEADING'):
                    if not self.physical.clients[name][phase].wait_for_server(timeout_sec=30.0):
                        self.abort(f'{phase} action unavailable: {name}')
                        return False

        if self.physical:
            self.starting = True
            pending = set(self.robots)
            services = {
                (name, component): self.create_client(GetState, f'/{name}/{component}/get_state')
                for name in pending for component in ('amcl', 'controller_server', 'bt_navigator', 'collision_monitor')
            }
            controller_checks = {
                name: self.create_client(GetParameters, f'/{name}/controller_server/get_parameters')
                for name in pending
            }
            controller_probes = {}
            probes = {}
            errors = {}
            deadline = time.monotonic() + getattr(self.args, 'startup_timeout', 45.0)
            while pending and rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
                for name in tuple(pending):
                    try:
                        self.physical.require_scan(name)
                        scan = self.physical.latest_scan[name]
                        if scan.header.frame_id != 'base_scan':
                            raise RuntimeError(f'unexpected LiDAR frame {scan.header.frame_id}')
                        pose = self.physical.position(name)
                        if math.dist(pose[:2], self.robots[name].xy) > 0.40:
                            raise RuntimeError(f'initial map pose {pose} outside spawn tolerance')
                        now = self.get_clock().now().nanoseconds
                        age = now - self.latest_odom.get(name, -10**10)
                        if not 0 <= age <= 10**9:
                            raise RuntimeError('missing fresh odometry with expected frames')
                        for key, client in services.items():
                            if key[0] == name and key not in probes and client.service_is_ready():
                                probes[key] = client.call_async(GetState.Request())
                        states = {key[1]: probes[key].result().current_state.id
                                  for key in services if key[0] == name
                                  and key in probes and probes[key].done() and probes[key].result()}
                        if len(states) != 4 or any(state != State.PRIMARY_STATE_ACTIVE for state in states.values()):
                            for key in services:
                                if key[0] == name and key[1] in states and states[key[1]] != State.PRIMARY_STATE_ACTIVE:
                                    probes.pop(key)
                            raise RuntimeError(f'waiting for lifecycle ACTIVE, observed {states}')
                        if name not in controller_probes and controller_checks[name].service_is_ready():
                            controller_probes[name] = controller_checks[name].call_async(
                                GetParameters.Request(names=['FollowPath.plugin']))
                        probe = controller_probes.get(name)
                        if probe is None or not probe.done() or not probe.result():
                            raise RuntimeError('waiting for FollowPath controller identification')
                        controller = probe.result().values[0].string_value
                        required = ('rpp' if getattr(self.args, 'require_rpp', False) else
                                    getattr(self.args, 'require_controller', None))
                        signatures = {
                            'rpp': '::RegulatedPurePursuitController',
                            'dwb': 'dwb_core::DWBLocalPlanner',
                            'mppi': '::MPPIController',
                        }
                        if required and not controller.endswith(signatures[required]):
                            raise RuntimeError(f'{required.upper()} required, observed {controller}')
                    except RuntimeError as exc:
                        errors[name] = str(exc)
                        continue
                    self.robots[name].xy = pose[:2]
                    self.startup_health[name] = {
                        'pose': pose, 'odom_age_s': age / 1e9, 'scan_age_s': (
                            now - self.physical.scans[name][-1]) / 1e9,
                        'lifecycle': states, 'navigate_to_pose_available': True,
                        'controller': controller,
                        'task_manager_slot': name in self.manager.agvs,
                    }
                    print(f'[HEALTH] {name} pose={pose} lifecycle=ACTIVE odom_age_s={age / 1e9:.3f}')
                    pending.remove(name)
            for client in services.values():
                self.destroy_client(client)
            for client in controller_checks.values():
                self.destroy_client(client)
            self.starting = False
            if pending:
                self.startup_health.update({name: {'error': errors.get(name, 'no samples')}
                                            for name in pending})
                self.abort(f'Fleet startup incomplete: {self.startup_health}')
                return False

        if getattr(self.args, 'observe_contacts', False):
            try:
                from gazebo_contacts import GazeboContacts
                self.contact_monitor = GazeboContacts(self.robots, self.args.layout_dir / 'world.sdf')
                print(f'[CONTACT] Observing {len(self.contact_monitor.topics)} Gazebo topics')
            except (ImportError, RuntimeError) as exc:
                self.contact_observation_error = str(exc)
                print(f'[WARN] Physical contacts unmeasured: {exc}')

        print(
            f'[SETUP] {len(self.robots)} Nav2 action servers ready; '
            f'docking_mode={"simplified" if self.simplified else "physical"}'
        )

        return True

    def abort(self, reason):

        if self.failed or self.done:
            return

        self.failed = True
        self.fail_reason = reason

        print(f'\n[FAIL] {reason}')

        for robot in self.robots.values():

            if robot.task_id:

                task = self.manager.tasks[robot.task_id]

                print(
                    f'[UNFINISHED] {robot.name}: '
                    f'{task.task_id}, '
                    f'leg={robot.leg}, '
                    f'state={task.state}'
                )

            if robot.handle is not None:

                try:
                    robot.handle.cancel_goal_async()
                except Exception:
                    pass

        print(
            '[SAFE] Unconfirmed pickups/deliveries '
            'remain unconfirmed in Core'
        )

    def send_goal(self, robot, leg, target, retry=False):

        robot.leg = leg
        robot.target = target
        robot.stage = leg
        if not retry:
            robot.failures = 0
            robot.alignment_corrections = 0
            robot.recovery_started = None
            robot.recovery_started_sim = None
            robot.result_waiting_for_pose = False
            robot.recovery_position = None
            robot.bypass = None
            robot.needs_alignment = False

        bay = self.docks.get(target)
        if self.simplified:
            # Reuse a service point only when a live observed pose confirms
            # that the same AGV still occupies it. Never infer pickup from
            # an old Nav2 goal or a stale feedback message.
            if self.docks.occupied.get(target) == robot.name:
                try:
                    self.physical.require_scan(robot.name)
                    position = self.physical.position(robot.name)
                except RuntimeError as exc:
                    self.navigation_failed(robot, str(exc), self.observation_category(exc))
                    return
                if service_reached(position, bay, self.service_radius):
                    robot.xy = position[:2]
                    print(f'[SERVICE-REUSE] {robot.name} {target}')
                    self.complete_leg(robot)
                    return
            self.send_phase(robot, 'SERVICE', retry=retry)
            return
        if robot.inside == target:
            try:
                self.physical.require_scan(robot.name)
                position = self.physical.position(robot.name)
                if not target_reached(position, bay, 'ENTER'):
                    raise RuntimeError('current pose no longer confirms the previous entry')
            except RuntimeError as exc:
                robot.maneuver = 'REUSE'
                self.navigation_failed(robot, str(exc), self.observation_category(exc))
                return
            robot.xy = position[:2]
            print(f'[DOCK-REUSE] {robot.name} {target}')
            self.complete_leg(robot)
            return

        phase = 'EXIT' if robot.inside else 'APPROACH' if 'approach' in bay else 'TRANSIT'
        if phase == 'EXIT':
            self.settle_before(robot, phase)
        else:
            self.send_phase(robot, phase, retry)

    def settle_before(self, robot, phase):
        """Allow odometry and several new scans to settle before straight motion."""
        robot.pending_phase = phase
        robot.handle = None
        robot.phase_after_ns = self.get_clock().now().nanoseconds + SETTLE_NS
        robot.started_wall = time.monotonic()
        robot.started_sim = sim_seconds(self)

    def send_phase(self, robot, phase, retry=False):
        if phase == 'SERVICE' and self.corridors:
            try:
                self.physical.require_scan(robot.name)
                start = self.physical.position(robot.name)[:2]
            except RuntimeError as exc:
                robot.maneuver = phase
                self.navigation_failed(robot, str(exc), self.observation_category(exc))
                return
            point = service_pose(self.docks.get(robot.target))
            if not self.corridors.request(robot.name, start, (point['x'], point['y']),
                                          robot.task_id, self.factory.time):
                if robot.stage != Stage.TRAFFIC_WAIT:
                    print(f'[CORRIDOR-WAIT] {robot.name} {robot.task_id} -> {robot.target}')
                robot.stage = Stage.TRAFFIC_WAIT
                robot.corridor_retry = retry
                return
            robot.stage = robot.leg
        robot.maneuver = phase
        robot.handle = None
        robot.started_wall = time.monotonic()
        robot.feedback_wall = robot.started_wall
        robot.started_sim = robot.feedback_sim = sim_seconds(self)
        robot.observation_fault_wall = None
        robot.acceptance_expired = False
        robot.awaiting_acceptance = False
        robot.epoch += 1
        epoch = robot.epoch
        now = self.get_clock().now()
        robot.goal_sent_ns = now.nanoseconds
        robot.feedback_ns = 0
        robot.feedback_xy = None

        target = robot.inside if phase in ('EXIT', 'RESUME_EXIT') else robot.target
        pose = self.docks.get(target) if phase != 'YIELD' else None
        client = self.action_clients[robot.name]
        try:
            if phase in ('SERVICE', 'YIELD'):
                if not self.simplified:
                    raise RuntimeError('SERVICE is only valid in simplified mode')
                self.physical.require_scan(robot.name)
                position = self.physical.position(robot.name)
                point = service_pose(pose) if phase == 'SERVICE' else dict(zip(
                    ('x', 'y', 'yaw'), self.traffic.claims[robot.name]))
                if phase == 'YIELD' and not self.physical.holding_scan_clear(
                        robot.name, position, (point['x'], point['y'])):
                    raise RuntimeError('holding corridor is no longer clear')
                if phase == 'YIELD' and self.corridors and not self.corridors.holding_allowed(
                        robot.name, position[:2], (point['x'], point['y'])):
                    raise RuntimeError('holding corridor now intersects another moving AGV permission')
                goal = navigation_goal(point, now.to_msg())
                if phase == 'YIELD':
                    goal.behavior_tree = self.holding_tree
                    angle = math.remainder(math.atan2(point['y'] - position[1], point['x'] - position[0])
                                           - position[2], math.tau)
                    if abs(angle) > math.pi / 2 + 0.10:
                        if abs(angle) < math.pi - 0.10:
                            raise RuntimeError('reverse holding corridor is no longer straight')
                        client = self.physical.clients[robot.name]['EXIT']
                        goal = BackUp.Goal()
                        goal.target.x = -math.dist(position[:2], (point['x'], point['y']))
                        goal.speed = 0.15
                        goal.time_allowance.sec = math.ceil(self.traffic.hold_timeout)
                        goal.disable_collision_checks = False
            elif phase in STRAIGHT:
                goal = self.physical.goal(robot.name, pose, phase)
                client = self.physical.clients[robot.name]['ENTER' if phase == 'ENTER' else 'EXIT']
            elif phase == 'HEADING':
                goal = self.physical.heading_goal(robot.name, pose)
                client = self.physical.clients[robot.name]['HEADING']
            else:
                if self.physical:
                    self.physical.require_scan(robot.name)
                    position = self.physical.position(robot.name)
                    if (phase == 'APPROACH' and robot.bypass is None
                            and (self.args.max_moving == 1 or retry)):
                        robot.bypass = self.stationary_bypass(robot, position, pose['approach'])
                        if robot.bypass:
                            phase = robot.maneuver = 'BYPASS'
                navigation_pose = (alignment_pose(pose) if phase == 'ALIGN' else
                                   robot.bypass if phase == 'BYPASS' else
                                   pose.get('approach', pose))
                goal = navigation_goal(navigation_pose, now.to_msg())
        except RuntimeError as exc:
            self.navigation_failed(robot, str(exc), self.observation_category(exc))
            return
        if hasattr(client, 'server_is_ready') and not client.server_is_ready():
            self.navigation_failed(robot, f'{phase} action server unavailable', 'action')
            return
        goal_pose = pose['approach'] if phase in ('SERVICE', 'APPROACH', 'EXIT', 'RESUME_EXIT', 'RETREAT') else pose
        if phase == 'BYPASS':
            goal_pose = robot.bypass
        elif phase == 'ALIGN':
            goal_pose = alignment_pose(pose)
        elif phase == 'HEADING':
            goal_pose = pose['approach']
        elif phase == 'YIELD':
            goal_pose = point
        print(
            f'[NAV] {robot.name} {robot.leg} -> {target} '
            f'({goal_pose["x"]:.2f}, {goal_pose["y"]:.2f})'
            + (f' [{phase}]' if phase != 'TRANSIT' else '')
            + (' [RETRY]' if retry else '')
        )

        robot.awaiting_acceptance = True
        if retry:
            self.metrics.robots[robot.name].retries += 1
        try:
            future = client.send_goal_async(
                goal, feedback_callback=lambda msg, n=robot.name, e=epoch:
                    self.on_feedback(n, e, msg),
            )
        except Exception as exc:
            self.abort(f'{robot.name}: action submission uncertain: {exc}')
            return

        future.add_done_callback(
            lambda f, n=robot.name, e=epoch:
                self.on_accepted(n, e, f)
        )

    def stationary_bypass(self, robot, position, approach):
        peers = []
        for other in self.robots.values():
            if other is robot or other.stage not in AVAILABLE or other.inside:
                continue
            try:
                peers.append(self.physical.position(other.name))
            except RuntimeError:
                continue
        return bypass_waypoint(position, approach, peers)

    def on_feedback(self, name, epoch, msg):

        robot = self.robots[name]

        if self.failed or robot.epoch != epoch or robot.stage not in NAVIGATING:
            return

        pose = getattr(msg.feedback, 'current_pose', None)
        if pose is None:
            if (robot.maneuver in STRAIGHT or robot.maneuver == 'YIELD') and math.isfinite(
                    getattr(msg.feedback, 'distance_traveled', math.nan)):
                robot.feedback_wall = time.monotonic()
                robot.feedback_sim = sim_seconds(self)
            return
        stamp = pose.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        age_ns = self.get_clock().now().nanoseconds - stamp_ns
        if (pose.header.frame_id != 'map' or stamp_ns < robot.goal_sent_ns
                or stamp_ns <= robot.feedback_ns or not 0 <= age_ns <= MAX_POSITION_AGE_NS):
            return

        pos = pose.pose.position
        xy = (float(pos.x), float(pos.y))
        if not all(math.isfinite(value) for value in xy):
            return
        robot.feedback_ns = stamp_ns
        robot.feedback_wall = time.monotonic()
        robot.feedback_sim = sim_seconds(self)
        robot.feedback_xy = xy

        if robot.xy is not None:

            travelled = math.dist(
                robot.xy,
                xy
            )

            if 0.005 < travelled < 0.8:
                robot.distance_m += travelled

        robot.xy = xy
        if self.corridors and robot.maneuver == 'SERVICE':
            target = service_pose(self.docks.get(robot.target))
            self.corridors.observe_departure(name, xy, (target['x'], target['y']), self.factory.time)
        if self.simplified:
            cleared = clear_service_occupancy(
                self.docks, name, xy, release_distance=self.service_release_distance,
            )
            if cleared:
                print(f'[SERVICE-RELEASE] {name}: {", ".join(cleared)}')

    def on_accepted(self, name, epoch, future):

        robot = self.robots[name]

        try:
            handle = future.result()
            if robot.epoch == epoch:
                robot.awaiting_acceptance = False

            if robot.epoch != epoch or self.failed or robot.stage not in NAVIGATING:
                if handle is not None and handle.accepted:
                    handle.cancel_goal_async()
                    if robot.epoch == epoch and self.failed:
                        robot.handle = handle
                        handle.get_result_async().add_done_callback(
                            lambda result, n=name, e=epoch: self.on_result(n, e, result)
                        )
                return

            if robot.handle is not None:
                return

            if handle is None or not handle.accepted:
                robot.epoch += 1
                self.navigation_failed(robot, 'Goal rejected', 'action')
                return

            robot.handle = handle

            result_future = (
                handle.get_result_async()
            )

            if robot.acceptance_expired:
                self.request_cancel(robot, 'delayed action acceptance')
            result_future.add_done_callback(
                lambda f, n=name, e=epoch:
                    self.on_result(n, e, f)
            )

        except Exception as exc:
            if not self.failed and robot.epoch == epoch:
                self.abort(f'Action response error {name}: {exc}')

    def on_result(self, name, epoch, future):

        robot = self.robots[name]

        if robot.epoch != epoch or robot.handle is None or robot.stage not in AWAITING_RESULT:
            return

        if self.failed:
            try:
                if future.result().status in TERMINAL_STATUSES:
                    robot.handle = None
            except Exception:
                pass
            return

        robot.epoch += 1
        try:
            reply = future.result()
            code = getattr(getattr(reply, 'result', None), 'error_code', None)
            status = getattr(reply, 'status', None)
            if status not in TERMINAL_STATUSES:
                self.abort(f'{name}: action termination unverified, status={status}')
                return
            robot.handle = None
            if robot.stage == Stage.CANCELLING and robot.yield_event and robot.maneuver != 'YIELD':
                # A racing success after cancellation must never grant service.
                if self.factory.time >= robot.yield_deadline:
                    self.finish_yield(robot, 'cancel_completed_after_traffic_deadline', resume=True)
                else:
                    robot.stage = robot.leg
                    self.send_phase(robot, 'YIELD')
                return
            if (robot.stage == Stage.CANCELLING or status != GoalStatus.STATUS_SUCCEEDED
                    or code != NavigateToPose.Result.NONE):
                category = (robot.recovery_category if robot.stage == Stage.CANCELLING
                            else error_category(robot.maneuver, status, code))
                detail = getattr(reply.result, 'error_msg', '') if reply.result else ''
                reason = f'status={status} error={code} {detail}'.strip()
                if self.physical and category in ('controller', 'docking', 'safety'):
                    stop = self.physical.last_stop.get(name)
                    if stop and stop[0] >= robot.goal_sent_ns:
                        category = 'safety'
                        reason = f'{reason}; Collision Monitor STOP {stop[1]}'
                if robot.stage == Stage.CANCELLING:
                    reason = f'{robot.recovery_reason}; {reason}'
                self.navigation_failed(robot, reason, category)
                return
            robot.nav_success += 1
            self.verify_arrival(robot)
        except Exception as exc:
            self.abort(f'Result handler error ({name}): {exc}')

    def verify_arrival(self, robot):
        phase = robot.maneuver
        name = robot.name
        if self.physical:
            try:
                self.physical.require_scan(name)
                position = self.physical.position(name)
            except RuntimeError as exc:
                robot.result_waiting_for_pose = True
                self.navigation_failed(robot, str(exc), self.observation_category(exc))
                return
            robot.xy = position[:2]
            if self.simplified:
                clear_service_occupancy(
                    self.docks, name, position,
                    release_distance=self.service_release_distance,
                )
            if phase in ('TRANSIT', 'APPROACH'):
                self.docks.clear_approaches(name, robot.xy)

        robot.result_waiting_for_pose = False
        if phase == 'YIELD':
            if math.dist(robot.xy, self.traffic.claims[name][:2]) > self.service_radius:
                self.navigation_failed(robot, 'holding pose not verified', 'traffic')
            else:
                robot.yield_hold = True
                robot.stage = Stage.YIELD_WAIT
                robot.yield_event.update(holding_verified_s=self.factory.time,
                                         verified_holding_pose=position)
            return
        if phase == 'SERVICE':
            bay = self.docks.get(robot.target)
            if not service_reached(position, bay, self.service_radius):
                self.navigation_failed(
                    robot,
                    f'service goal outside radius: {position}, '
                    f'distance={math.dist(position[:2], (bay["approach"]["x"], bay["approach"]["y"])):.3f}m',
                    'alignment',
                )
                return
            print(f'[SERVICE-ARRIVAL] {name} {robot.target} '
                  f'({position[0]:.3f}, {position[1]:.3f})')
            self.complete_leg(robot)
            return
        if phase in ('BYPASS', 'ALIGN'):
            self.settle_before(robot, 'APPROACH')
            return
        if phase == 'HEADING':
            # Do not run NavigateToPose again after correcting yaw: a new path
            # can reintroduce the same yaw error. Use the *measured* pose.
            bay = self.docks.get(robot.target)
            if entry_preflight(position, bay):
                self.settle_before(robot, 'ENTER')
            else:
                self.navigation_failed(
                    robot, f'heading correction still outside entry envelope: {position}',
                    'alignment',
                )
            return
        if phase == 'APPROACH':
            self.settle_before(robot, 'ENTER')
            return
        if phase in STRAIGHT:
            bay_id = robot.inside if phase in ('EXIT', 'RESUME_EXIT') else robot.target
            bay = self.docks.get(bay_id)
            expected = 'ENTER' if phase == 'ENTER' else 'EXIT'
            arrived = (outside_bay(position, bay) if phase in ('RETREAT', 'RESUME_EXIT')
                       else target_reached(position, bay, expected))
            if not arrived:
                self.navigation_failed(robot, f'pose outside target envelope: {position}', 'alignment')
                return
            if phase != 'ENTER':
                self.finish_exit(robot, bay_id, position)
                return
            robot.inside = bay_id
            robot.needs_alignment = False
            robot.dock_entries += 1
            print(f'[DOCK-ENTRY] {name} {bay_id} {position}')
        self.complete_leg(robot)

    def finish_exit(self, robot, bay_id, position):
        if robot.inside == bay_id:
            self.docks.confirm_exit(bay_id, robot.name)
            robot.inside = ''
        robot.dock_exits += 1
        print(f'[DOCK-EXIT] {robot.name} {bay_id} {position}')
        # A failed ENTER must be retried from a genuinely corrected approach,
        # not immediately from the same yaw/lateral offset after BackUp.
        phase = ('ALIGN' if robot.maneuver == 'RETREAT' and robot.needs_alignment
                 else 'APPROACH' if 'approach' in self.docks.get(robot.target)
                 else 'TRANSIT')
        self.settle_before(robot, phase)

    def complete_leg(self, robot):
        name = robot.name
        print(
            f'[NAV] {name} reached {robot.target}'
        )

        task = self.manager.tasks.get(robot.task_id)
        expected = {Stage.PICKUP: 'ASSIGNED', Stage.DELIVERY: 'IN_TRANSIT'}.get(robot.leg)
        if (task is None or expected is None or task.state != expected
                or self.manager.agvs[name] != robot.task_id or task.agv_id != name
                or not self.docks.occupy(robot.task_id, robot.target, name)):
            self.abort(f'Invalid arrival ownership: {name} {robot.task_id} {robot.target}')
            return

        print(f'[{"SERVICE" if self.simplified else "DOCK"}-OCCUPIED] {robot.target} by {name}')
        if getattr(self, 'corridors', None):
            self.corridors.release(name, self.factory.time)
        if robot.recovery_started is not None:
            self.metrics.robots[name].recoveries += 1
            robot.recovery_started = None
            robot.recovery_started_sim = None
        if self.simplified:
            robot.service_arrivals += 1
        age_ns = self.get_clock().now().nanoseconds - robot.feedback_ns
        observed = robot.xy if self.physical else (
            robot.feedback_xy if 0 <= age_ns <= MAX_POSITION_AGE_NS else None
        )
        if self.simplified:
            cleared = clear_service_occupancy(
                self.docks, name, observed,
                release_distance=self.service_release_distance,
            )
        else:
            cleared = self.docks.clear_departed(name, observed, robot.target)
        if cleared:
            x, y = observed
            print(f'[DOCK-CLEAR] {name} at ({x:.2f}, {y:.2f}): {", ".join(cleared)}')

        if robot.leg == Stage.PICKUP:

            self.manager.confirm_pickup(name)

            self.task_times[
                robot.task_id
            ]['pickup'] = self.factory.time

            self.send_goal(
                robot,
                Stage.DELIVERY,
                robot.docks[1]
            )

        elif robot.leg == Stage.DELIVERY:

            task = self.manager.confirm_delivery(name, robot.task_id)
            self.task_times[task.task_id]['delivery'] = self.factory.time

            product = self.factory.products[task.product_id]

            if product.state in TERMINAL:
                self.completed_at[
                    product.product_id
                ] = self.factory.time
                self.active_product_ids.pop(product.product_id, None)

            arrival = robot.target
            robot.task_id = ''
            robot.docks = ()
            robot.leg = None
            robot.target = ''
            robot.stage = Stage.WAITING
            self.dispatch(preferred=robot)
            if robot.stage == Stage.WAITING:
                print(f'[WAIT] {name} available at {arrival}')

        else:

            self.abort(
                f'Unexpected navigation leg: '
                f'{robot.leg}'
            )


    @staticmethod
    def observation_category(error):
        detail = str(error)
        if 'LiDAR' in detail:
            return 'sensor'
        if 'localization' in detail or 'transform' in detail or 'previous entry' in detail:
            return 'localization'
        return 'alignment'

    def navigation_failed(self, robot, reason, category='action'):
        if robot.yield_event and robot.maneuver == 'YIELD':
            queued = robot.yield_from_corridor_wait
            robot.yield_event['holding_failure_reason'] = reason
            self.finish_yield(robot, 'holding_failed', resume=False)
            if queued or not robot.task_id:
                return

        # A geometric ENTER preflight is a safety guard, not a failed Nav2
        # action. It needs a separate, finite correction budget. Otherwise an
        # initial yaw correction consumes the same retries as COLLISION_AHEAD.
        geometric = is_geometry_correction(robot.maneuver, category, reason)
        if geometric:
            robot.alignment_corrections += 1
        else:
            robot.nav_failures += 1
            robot.failures += 1
            if robot.maneuver in STRAIGHT:
                robot.dock_failures += 1
        robot.recovery_reason = reason
        robot.recovery_category = category
        if robot.maneuver == 'ENTER' and category in ('safety', 'alignment', 'docking'):
            robot.needs_alignment = True
        robot.recovery_events += 1
        now = time.monotonic()
        if robot.recovery_started is None:
            robot.recovery_started = now
            robot.recovery_started_sim = sim_seconds(self)
        # Capture diagnostics at the moment of failure, before the robot moves
        # or the simulation is restarted. Read-only and never safety-critical.
        try:
            snapshot = collect_failure_snapshot(
                robot.name, robot.target, self.physical, self.docks,
                self.get_clock().now().nanoseconds,
                coordinates=coordinates, entry_stop_clearance=entry_stop_clearance,
            )
        except Exception as exc:
            snapshot = {'capture_error': str(exc)}
        if snapshot.get('estimated_pose') is not None:
            print(f'[POSE-DIAG] {robot.name} {robot.target} '
                  f'map_pose={snapshot["estimated_pose"]} '
                  f'approach_error={snapshot.get("approach_error")} '
                  f'entry_envelope={snapshot.get("entry_envelope")} '
                  f'safety_stop={snapshot.get("last_safety_stop")}')
        self.recovery_log.append({
            'agv': robot.name, 'task': robot.task_id, 'leg': robot.leg, 'phase': robot.maneuver,
            'category': category, 'reason': reason,
            'attempt': robot.alignment_corrections if geometric else robot.failures,
            'budget': 'alignment' if geometric else 'action',
            'action_failures': robot.failures,
            'alignment_corrections': robot.alignment_corrections,
            'sim_time_s': round(self.factory.time, 2),
            'diagnostics': snapshot,
        })

        max_alignment = getattr(self.args, 'max_alignment_corrections', 4)
        count = robot.alignment_corrections if geometric else robot.failures
        limit = max_alignment if geometric else self.args.retries + 1
        budget = 'alignment corrections' if geometric else 'action attempts'
        print(
            f'[RECOVERY] {robot.name} {robot.leg} {robot.maneuver} [{category}]: '
            f'{reason} ({count}/{limit} {budget})'
        )

        if ((geometric and robot.alignment_corrections > max_alignment)
                or (not geometric and robot.failures > self.args.retries)
                or category == 'invalid_goal'):
            self.stop_unresolved(robot)
            return

        robot.stage = Stage.RETRY

        robot.retry_delay = getattr(self.args, 'retry_backoff', 4.0) * min(max(1, count), 3)
        robot.retry_at = now + robot.retry_delay
        robot.retry_wall, robot.retry_sim = now, sim_seconds(self)

        robot.handle = None

    def recover(self, robot):
        phase = robot.maneuver
        if not self.physical:
            self.send_goal(robot, robot.leg, robot.target, retry=True)
            return
        robot.stage = robot.leg
        if self.simplified:
            # A single bounded Nav2 retry to the exterior service point.
            # No ENTER, BackUp, Spin or unsafe reinterpretation of docking pose.
            self.send_phase(robot, 'SERVICE', retry=True)
            return
        try:
            self.physical.require_scan(robot.name)
            position = self.physical.position(robot.name)
        except RuntimeError as exc:
            self.navigation_failed(robot, str(exc), self.observation_category(exc))
            return
        robot.xy = position[:2]
        robot.recovery_position = position
        if robot.result_waiting_for_pose:
            self.verify_arrival(robot)
            return
        if phase == 'BYPASS':
            self.send_phase(robot, 'APPROACH', retry=True)
            return
        if phase == 'ALIGN':
            self.send_phase(robot, 'ALIGN', retry=True)
            return
        if phase == 'HEADING':
            bay = self.docks.get(robot.target)
            if heading_refinement_angle(position, bay) is not None:
                self.send_phase(robot, 'HEADING', retry=True)
            else:
                self.send_phase(robot, 'ALIGN', retry=True)
            return
        if phase == 'REUSE' and target_reached(position, self.docks.get(robot.target), 'ENTER'):
            self.send_goal(robot, robot.leg, robot.target, retry=True)
            return
        if phase in STRAIGHT or phase in ('APPROACH', 'REUSE'):
            exiting = phase in ('EXIT', 'RESUME_EXIT', 'REUSE')
            bay_id = robot.inside if exiting else robot.target
            bay = self.docks.get(bay_id)
            if phase == 'APPROACH' and not overlaps_bay(position, bay):
                self.send_phase(robot, 'APPROACH', retry=True)
            elif outside_bay(position, bay):
                if exiting:
                    self.finish_exit(robot, bay_id, position)
                elif robot.needs_alignment:
                    # Prefer an explicit Nav2 Spin for the measured yaw error.
                    # Sending ALIGN -> APPROACH alone may repeat the same
                    # unsafe approach indefinitely without correcting yaw.
                    refine = heading_refinement_angle(position, bay)
                    self.send_phase(robot, 'HEADING' if refine is not None else 'ALIGN', retry=True)
                else:
                    self.send_phase(robot, 'APPROACH', retry=True)
            else:
                self.send_phase(robot, 'RESUME_EXIT' if exiting else 'RETREAT', retry=True)
            return
        self.send_phase(robot, phase, retry=True)

    def stop_unresolved(self, robot):
        """Keep the task and dock claims after exhausting safe recovery."""
        reason = (f'Navigation recovery exhausted: {robot.name}, {robot.leg}, '
                  f'{robot.target}: {robot.recovery_reason}')
        if getattr(self, 'corridors', None) and robot.handle is None and not robot.awaiting_acceptance:
            self.corridors.release(robot.name, self.factory.time, 'navigation_unresolved')
        if not self.physical or robot.handle is not None or robot.awaiting_acceptance:
            self.abort(reason)
            return
        robot.pending_phase = ''
        robot.epoch += 1
        robot.stage = Stage.UNRESOLVED
        print(f'[UNRESOLVED] {reason}')

    def generation_finished(self):
        return self.production.boundary(self.factory.time, self.created)

    def admission_blocked(self):
        return (len(self.active_product_ids) >= self.args.max_in_system
                or bool(self.pending_limit and len(self.manager.pending) >= self.pending_limit))

    def production_finished(self):
        return (
            self.generation_finished()
            and not self.active_product_ids
            and all(p.state in TERMINAL for p in self.factory.products.values())
            and all(s.state == 'AVAILABLE' for s in self.factory.stations.values())
            and all(not p.station_id and not p.reserved_station_id for p in self.factory.products.values())
            and all(s.product_id is None and s.finish_at is None for s in self.factory.stations.values())
            and not self.manager.pending
            and not self.manager.active_products
            and all(t.state == 'COMPLETED' for t in self.manager.tasks.values())
            and all(task_id is None for task_id in self.manager.agvs.values())
            and all(r.stage in AVAILABLE and not r.task_id for r in self.robots.values())
            and not self.docks.held
            and not self.docks.by_task and not self.docks.owners
            and (not self.corridors or not (self.corridors.claims or self.corridors.waiting))
        )

    def spawn_products(self):

        if self.generation_finished():
            return

        if self.factory.time < self.next_product_time:
            return

        if self.admission_blocked():
            return

        variant, quality = self.production.product(self.created)

        product_id = self.factory.create_product(
            variant,
            quality
        )

        self.created_at[
            product_id
        ] = self.factory.time
        self.active_product_ids[product_id] = self.factory.products[product_id]

        self.created += 1

        self.next_product_time = (
            self.factory.time + self.args.interval
        )
        self.generation_finished()

    def dispatch(self, preferred=None):

        active = sum(
            r.stage not in AVAILABLE and r.stage != Stage.UNRESOLVED
            for r in self.robots.values()
        )

        robots = list(self.robots.values())
        if preferred is not None:
            robots.remove(preferred)
            robots.insert(0, preferred)

        blocked = set()
        for robot in robots:
            if active >= self.args.max_moving:
                break

            if robot.stage not in AVAILABLE or self.manager.agvs[robot.name] is not None:
                continue

            # FIFO among tasks with available docking bays.
            for task_id in list(self.manager.pending):

                task = self.manager.tasks[
                    task_id
                ]

                destinations = self.factory.destination_candidates(task.product_id)
                pair = self.docks.reserve(
                    task,
                    robot.xy,
                    robot.name,
                    destinations=destinations,
                )

                if pair is None:
                    blocked.add(task_id)
                    continue

                try:
                    destination = pair[1] if pair[1] in self.factory.stations else None
                    self.manager.assign_task(robot.name, task_id, destination=destination)
                except Exception:
                    self.docks.release(task_id)
                    raise

                robot.task_id = task_id
                robot.docks = pair

                self.task_times.setdefault(
                    task_id, {}
                ).update(assigned=self.factory.time, pickup_bay=pair[0], delivery_bay=pair[1])

                print(
                    f'[DOCK] {task_id}: {pair[0]} -> {pair[1]}'
                )

                self.send_goal(
                    robot,
                    Stage.PICKUP,
                    pair[0]
                )

                active += 1
                break

        self.dock_waiting.intersection_update(self.manager.pending)
        blocked.intersection_update(self.manager.pending)
        for task_id in self.manager.pending:
            if task_id in blocked - self.dock_waiting:
                task = self.manager.tasks[task_id]
                print(f'[DOCK-WAIT] {task_id}: {task.pickup} -> {task.destination}; '
                      f'occupied={self.docks.occupied}, reserved={self.docks.held}, '
                      f'approaches={self.docks.approaches}')
        self.dock_waiting.update(blocked)

    def check_resource_stall(self):
        """Report quiescent production that cannot progress with the current resources."""
        ready_products = [
            p for p in self.active_product_ids.values() if p.state == 'READY_FOR_PICKUP'
        ]
        # Legacy fixtures and callers can insert products directly into FactoryCore.
        if self.production.mode == 'finite':
            ready_products = [p for p in self.factory.products.values() if p.state == 'READY_FOR_PICKUP']
        unresolved = [r for r in self.robots.values() if r.stage == Stage.UNRESOLVED]
        if (unresolved and all(r.stage in AVAILABLE or r.stage == Stage.UNRESOLVED
                               for r in self.robots.values())
                and not any(s.state == 'PROCESSING' for s in self.factory.stations.values())
                and (self.generation_finished() or self.admission_blocked()
                     or len(unresolved) == len(self.robots))):
            detail = '; '.join(f'{r.name} {r.task_id}: {r.recovery_reason}' for r in unresolved)
            self.abort(f'Unresolved navigation prevents production completion: {detail}')
            return
        if (not ready_products
                or any(r.stage not in AVAILABLE for r in self.robots.values())
                or any(s.state == 'PROCESSING' for s in self.factory.stations.values())
                or (not self.generation_finished() and not self.admission_blocked())):
            self.resource_stall_since = None
            return

        if self.resource_stall_since is None:
            self.resource_stall_since = self.factory.time
        elif self.factory.time - self.resource_stall_since >= RESOURCE_STALL_S:
            requests = ', '.join(f'{p.product_id} {p.location} -> {p.next_area}'
                                 for p in ready_products)
            blocked_pickups = {
                task_id: {name: self.docks.blockers(task.pickup, name) for name in self.robots}
                for task_id in self.manager.pending
                if (task := self.manager.tasks[task_id]).pickup in self.docks.poses
            }
            self.abort(f'Resource stall: {requests}; pending={list(self.manager.pending)}, '
                       f'occupied={self.docks.occupied}, reserved={self.docks.held}, '
                       f'approaches={self.docks.approaches}, pickup_blockers={blocked_pickups}')

    def tick(self):

        if self.failed or self.done or self.starting:
            return

        if self.physical and not self.check_clock_publishers(time.monotonic()):
            return

        now_ns = self.get_clock().now().nanoseconds

        if self.sim_ns is None:
            if now_ns <= 0:
                return
            self.sim_ns = now_ns
            self.first_sim_ns = now_ns
            self.runtime_started_wall = time.monotonic()
            print('[CORE] Gazebo clock synchronized')
            return

        if now_ns < self.sim_ns:
            self.abort('Gazebo clock went backwards')
            return

        dt = (now_ns - self.sim_ns) / 1e9
        self.sim_ns = now_ns

        if dt <= 0:
            return
        self.observe_elapsed(dt, now_ns / 1e9)
        self.factory.advance_time(dt)

        was_running = self.production.stopped_at is None
        self.spawn_products()
        if (self.production.stopped_at is not None and self.production.drain_timeout
                and self.factory.time - self.production.stopped_at >= self.production.drain_timeout
                and not self.production_finished()):
            self.abort('Drain timeout: production did not finish within the simulated deadline')
            return

        candidates = (self.active_product_ids.values()
                      if self.production.mode == 'continuous' else None)
        task_ids = self.manager.discover_tasks(self.pending_limit, candidates)
        for task_id in task_ids:
            self.task_times[task_id] = {'created': self.factory.time}

        self.observe_queues()
        self.dispatch()
        self.observe_queues()
        if self.traffic:
            self.coordinate_traffic(now_ns / 1e9)
        if was_running and self.production.stopped_at is not None:
            print(f'[DRAINING] {self.production.stop_reason} at {self.production.stopped_at:.2f} s, '
                  f'created={self.created}, in_progress={len(self.active_product_ids)}')

        if self.production_finished():
            self.done = True
            print(
                f'\n[PASS] {self.created} products, '
                f'{len(self.manager.tasks)} tasks, '
                f'{self.factory.time:.1f}s simulated'
            )
        else:
            self.check_resource_stall()

    def observe_queues(self):
        self.metrics.observe_queues(
            pending_tasks=len(self.manager.pending),
            active_tasks=sum(task is not None for task in self.manager.agvs.values()),
            products_in_progress=len(self.active_product_ids),
            waiting_for_dock=len(self.dock_waiting),
        )

    def observe_elapsed(self, dt, stamp):
        start = self.factory.time
        if self.production.stopped_at is None and self.admission_blocked():
            horizon = self.production.duration or math.inf
            self.metrics.admission_wait_s += max(
                0, min(start + dt, horizon) - max(start, self.next_product_time),
            )
        available_areas = {s.area for s in self.factory.stations.values() if s.state == 'AVAILABLE'}
        for product in self.active_product_ids.values():
            if (product.state == 'READY_FOR_PICKUP' and not product.reserved_station_id
                    and product.next_area not in ('Dispatch', 'Rejected')
                    and product.next_area not in available_areas):
                self.metrics.workstation_wait_s[product.next_area] += dt
                self.metrics.product_workstation_wait_s[product.product_id] += dt
        for task_id in self.dock_waiting:
            target = self.manager.tasks[task_id].destination
            self.metrics.task_resource_wait_s[task_id] += dt
            self.metrics.resource_wait_s[target] += dt
            if '_' in target:
                self.metrics.resource_wait_s[target.rsplit('_', 1)[0]] += dt
        navigation = moving = 0
        for robot in self.robots.values():
            metric = self.metrics.robots[robot.name]
            if robot.stage == Stage.UNRESOLVED:
                state = 'unresolved'
            elif robot.stage == Stage.TRAFFIC_WAIT:
                state = 'resource_wait'
            elif robot.stage in (Stage.RETRY, Stage.CANCELLING, Stage.YIELD_WAIT):
                state = 'recovery' if robot.task_id else 'waiting'
            elif robot.handle is not None:
                state = 'navigation'
            elif robot.task_id:
                state = 'task_wait'
            elif self.dock_waiting:
                state = 'resource_wait'
            else:
                state = 'waiting' if robot.stage == Stage.WAITING else 'idle'
            if robot.recovery_started is not None and state not in ('recovery', 'unresolved'):
                metric.times['recovery_episode'] += dt
            if robot.stage not in AVAILABLE:
                robot.busy_s += dt
            odom = metric.odom
            speed = odom[3] if odom and abs(stamp - odom[0]) <= 1 else None
            if state == 'navigation':
                navigation += 1
                moving += speed is not None and speed > self.metrics.threshold
            peer = speed is not None and robot.xy is not None and any(
                other is not robot and other.xy and math.dist(robot.xy, other.xy) <= self.metrics.peer_radius
                for other in self.robots.values()
            )
            metric.observe_interval(start, start + dt, state, speed, peer,
                                    threshold=self.metrics.threshold, window=self.metrics.window)
        self.navigation_concurrency['peak_accepted_goals'] = max(
            self.navigation_concurrency['peak_accepted_goals'], navigation)
        self.navigation_concurrency['peak_observed_moving'] = max(
            self.navigation_concurrency['peak_observed_moving'], moving)
        if moving >= 2:
            self.navigation_concurrency['sim_s_with_multiple_moving'] += dt

    def check_clock_publishers(self, wall_now):
        if wall_now >= self.clock_check_wall:
            self.clock_check_wall = wall_now + 1.0
            if self.count_publishers('/clock') > 1:
                self.abort('Multiple publishers on /clock; use one ROS domain per simulation')
                return False
            if self.sim_ns is not None and self.physical:
                for name in self.robots:
                    stats = self.runtime_health.setdefault(name, {
                        'samples': 0, 'stale_odometry_samples': 0, 'stale_lidar_samples': 0,
                        'unavailable_action_samples': 0, 'max_odom_age_s': 0, 'max_scan_age_s': 0,
                    })
                    stats['samples'] += 1
                    for sensor, stamp, limit in (
                        ('odometry', self.latest_odom.get(name), 1.0),
                        ('lidar', self.physical.scans.get(name, [None])[-1], 0.65),
                    ):
                        age = (self.sim_ns - stamp) / 1e9 if stamp is not None else None
                        if age is None or age > limit:
                            stats[f'stale_{sensor}_samples'] += 1
                        if age is not None:
                            field = 'max_odom_age_s' if sensor == 'odometry' else 'max_scan_age_s'
                            stats[field] = max(stats[field], age)
                    stats['unavailable_action_samples'] += not self.action_clients[name].server_is_ready()
        return True

    def finish_yield(self, robot, outcome, *, resume):
        event = robot.yield_event
        event.update(resolution=outcome, resolution_s=self.factory.time)
        self.traffic.close(event, self.factory.time, outcome)
        self.traffic.claims.pop(robot.name, None)
        queued = robot.yield_from_corridor_wait
        robot.yield_event = None
        robot.yield_hold = False
        robot.yield_from_corridor_wait = False
        print(f'[TRAFFIC] {robot.name} {outcome} ({event["robots"]})')
        if queued:
            # Keep the pickup/delivery and its original queue timestamp.
            # The next allocation pass re-evaluates the route from the live pose.
            robot.stage = Stage.TRAFFIC_WAIT
        elif resume and robot.task_id:
            robot.stage = robot.leg
            self.send_phase(robot, 'SERVICE')
        elif not robot.task_id:
            robot.stage = Stage.WAITING

    def coordinate_traffic(self, stamp):
        traffic = self.traffic
        now = self.factory.time
        if now - traffic.last_sample < 0.5:
            return
        traffic.last_sample = now
        if self.corridors:
            for name in list(self.corridors.waiting):
                robot = self.robots[name]
                if robot.stage != Stage.TRAFFIC_WAIT:
                    continue
                waiting = self.corridors.waiting[name]
                if now - waiting['queued_s'] >= self.args.corridor_timeout:
                    self.abort(f'Corridor wait expired for {name} {robot.task_id}: {waiting}')
                    return
                self.send_phase(robot, 'SERVICE', retry=robot.corridor_retry)
                if self.failed:
                    return
        samples = {}
        for name, robot in self.robots.items():
            odom = self.metrics.robots[name].odom
            if odom is None or not 0 <= stamp - odom[0] <= 1:
                continue
            try:
                self.physical.require_scan(name)
                position = self.physical.position(name)
            except RuntimeError:
                continue
            goal = None
            if robot.stage in NAVIGATING and robot.handle is not None and robot.maneuver == 'SERVICE':
                p = service_pose(self.docks.get(robot.target))
                goal = (p['x'], p['y'])
            samples[name] = TrafficSample(
                position, odom[3], goal, robot.task_id,
                self.metrics.robots[name].safety_state, robot.stage in AVAILABLE, robot.epoch,
            )
        pending = traffic.observe(now, samples)
        for robot in self.robots.values():
            if not robot.yield_event or not robot.yield_hold:
                continue
            peer = samples.get(robot.yield_peer)
            event = robot.yield_event
            start = event['positions'][event['robots'].index(robot.name)]
            if (peer and math.dist(peer.xy, robot.yield_origin) >= 0.8
                    and math.dist(peer.xy, start) >= traffic.radius):
                event.update(peer_clearance_s=now, verified_peer_pose=peer.pose)
                self.finish_yield(robot, 'peer_progressed', resume=True)
            elif now >= robot.yield_deadline:
                self.finish_yield(robot, 'hold_timeout', resume=True)
        if len(samples) != len(self.robots):
            return

        def protected(point):
            return any(self.docks._distance_to_region(point, region) < 0.40
                       for region in self.docks.access_regions.values())

        for names, event in pending:
            if any(self.robots[name].yield_event for name in names):
                continue
            # A queued peer can physically block the owner of a strip. Prefer
            # clearing that peer with a verified local maneuver over cancelling
            # the owner, which may have no available route away from the peer.
            candidates = sorted(names, key=lambda name: (
                self.robots[name].stage != Stage.TRAFFIC_WAIT,
                not samples[name].available,
                -int(samples[name].task[1:] or 0),
            ))
            for name in candidates:
                robot = self.robots[name]
                sample = samples[name]
                queued = robot.stage == Stage.TRAFFIC_WAIT
                if not sample.goal and not sample.available and not queued:
                    continue
                if sample.available and sum(r.stage not in AVAILABLE and r.stage != Stage.UNRESOLVED
                                            for r in self.robots.values()) >= self.args.max_moving:
                    continue
                peer = next(other for other in names if other != name)
                key = (robot.task_id or name, robot.leg, samples[peer].task if not robot.task_id else '')
                if key in traffic.used_legs:
                    continue
                try:
                    point = traffic.point(
                        name, samples, protected,
                        lambda point: self.physical.holding_scan_clear(name, sample.pose, point),
                        lambda start, end: not self.corridors or self.corridors.holding_allowed(name, start, end),
                    )
                except RuntimeError:
                    point = None
                if point is None:
                    continue
                traffic.used_legs.add(key)
                traffic.claims[name] = point
                robot.yield_event = event
                robot.yield_peer = peer
                robot.yield_origin = samples[peer].xy
                robot.yield_deadline = now + traffic.hold_timeout
                robot.yield_from_corridor_wait = queued
                event.update(decision='yield', yielding_agv=name, holding_pose=point, decision_s=now,
                             yielding_from_corridor_wait=queued)
                print(f'[TRAFFIC] {name} yielding to {peer} towards {point}')
                if robot.handle is not None:
                    self.request_cancel(robot, f'confirmed local traffic conflict with {peer}', 'traffic')
                else:
                    robot.stage = robot.leg or Stage.PICKUP
                    self.send_phase(robot, 'YIELD')
                break
            else:
                event.update(decision='retain_nav2_recovery', decision_s=now)

    def check_navigation(self):
        if self.failed or self.done:
            return

        wall_now = time.monotonic()
        if self.physical:
            clock = self.get_clock().now().nanoseconds
            if not self.check_clock_publishers(wall_now):
                return
            if clock != self.observed_clock:
                self.last_clock_wall = wall_now
                self.observed_clock = clock
            elif wall_now - self.last_clock_wall > getattr(self.args, 'clock_timeout', 25.0):
                self.abort('Gazebo clock interrupted')
                return

        sim_now = sim_seconds(self)

        def late(timeout, start_sim, start_wall, robot, kind):
            fired = expired(timeout, start_sim, start_wall, sim_now, wall_now, self.deadline_clock(),
                            getattr(self.args, 'min_rtf', 0.05))
            if fired and kind:
                print(f'[DEADLINE] {robot.name} {kind}: clock={fired} timeout={timeout:g}s '
                      f'sim_elapsed={"n/a" if start_sim is None else f"{sim_now - start_sim:.1f}"}s '
                      f'wall_elapsed={wall_now - start_wall:.1f}s')
            return fired is not None

        for robot in self.robots.values():
            if (robot.recovery_started is not None and robot.stage not in AVAILABLE
                    and robot.stage != Stage.UNRESOLVED
                    and late(getattr(self.args, 'recovery_timeout', 240.0), robot.recovery_started_sim,
                             robot.recovery_started, robot, 'recovery')):
                robot.recovery_reason = f'recovery deadline expired after {robot.recovery_reason}'
                self.stop_unresolved(robot)
                if self.failed:
                    return
                continue
            if robot.pending_phase:
                if self.get_clock().now().nanoseconds >= robot.phase_after_ns:
                    phase, robot.pending_phase = robot.pending_phase, ''
                    self.send_phase(robot, phase)
                elif wall_now - robot.started_wall > self.args.goal_timeout:
                    self.abort(f'{robot.name} clock stalled before {robot.pending_phase}')
                    return
                continue
            if (
                robot.stage == Stage.RETRY
                and (wall_now >= robot.retry_at if self.deadline_clock() == 'wall'
                     else late(robot.retry_delay, robot.retry_sim, robot.retry_wall, robot, None))
            ):

                self.recover(robot)

            elif robot.stage in NAVIGATING:

                if robot.handle is None:
                    timeout = min(self.args.goal_timeout, getattr(self.args, 'ack_timeout', 15.0))
                    elapsed = wall_now - robot.started_wall
                    if elapsed > 2 * timeout:
                        self.abort(f'{robot.name}: goal acceptance unknown, motion may be active')
                        return
                    if elapsed > timeout and not robot.acceptance_expired:
                        robot.acceptance_expired = True
                        print(f'[WARN] {robot.name}: delayed goal acknowledgement')
                elif robot.maneuver == 'YIELD' and self.factory.time >= robot.yield_deadline:
                    self.request_cancel(robot, 'holding maneuver exceeded its simulated deadline', 'traffic')
                elif late(self.args.goal_timeout, robot.started_sim, robot.started_wall, robot, 'goal'):
                    self.request_cancel(robot, 'action result deadline')
                elif self.physical:
                    try:
                        self.physical.require_scan(robot.name)
                        if robot.maneuver in STRAIGHT:
                            self.physical.position(robot.name)
                    except RuntimeError as exc:
                        if robot.observation_fault_wall is None:
                            robot.observation_fault_wall = wall_now
                        elif wall_now - robot.observation_fault_wall >= 0.5:
                            self.request_cancel(robot, str(exc), self.observation_category(exc))
                    else:
                        robot.observation_fault_wall = None
                    if (robot.stage in NAVIGATING
                            and late(getattr(self.args, 'feedback_timeout', 30.0), robot.feedback_sim,
                                     robot.feedback_wall, robot, 'feedback')):
                        self.request_cancel(robot, 'action feedback deadline')

            elif (
                robot.stage == Stage.CANCELLING
                and wall_now - robot.cancel_wall > getattr(self.args, 'ack_timeout', 15.0)
            ):

                self.abort(
                    f'Cancel not acknowledged: '
                    f'{robot.name}'
                )

                return

    def deadline_clock(self):
        # The CLI default is 'sim'. An args object built without the option (programmatic callers, the existing
        # executor tests) keeps the previous wall-clock behaviour.
        return getattr(self.args, 'deadline_clock', 'wall')

    def request_cancel(self, robot, reason, category='action'):
        robot.stage = Stage.CANCELLING
        robot.cancel_wall = time.monotonic()
        robot.recovery_reason = reason
        robot.recovery_category = category
        print(f'[WARN] {robot.name}: requesting cancellation: {reason}')
        try:
            robot.handle.cancel_goal_async()
        except Exception as exc:
            self.abort(f'{robot.name}: cancellation submission uncertain: {exc}')

    def save_report(self):

        out = (
            ROOT.parents[1]
            / 'log'
            / 'csa_core_runs'
        )

        out.mkdir(
            parents=True,
            exist_ok=True
        )

        label = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:8]
        production, stations, areas, agvs, product_rows = self.metrics.report(self)
        self.observe_queues()
        layout = getattr(self.args, 'layout_dir', None)
        configs = [ROOT / 'config/nav2_safety_params.yaml', ROOT / 'config/factory_core.yaml']
        if layout:
            configs += [ROOT / 'config/physical_dock_safety.yaml',
                        *(layout / name for name in ('docks.yaml', 'map.yaml', 'map.pgm', 'spawns.yaml', 'world.sdf',
                                                    'traffic_corridors.yaml'))]
        settings = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in configs if path.is_file()}
        nav_profile = yaml.safe_load(configs[2].read_text()) if layout else {}

        elapsed = max(
            self.factory.time,
            0.001
        )

        finished = [
            p
            for p in self.factory.products.values()
            if p.state in TERMINAL
        ]

        completed_tasks = [
            t
            for t in self.manager.tasks.values()
            if t.state == 'COMPLETED'
        ]

        cycle_times = [
            self.completed_at[p.product_id]
            - self.created_at[p.product_id]
            for p in finished
            if p.product_id in self.completed_at
        ]

        summary = {
            'run_id': label,
            'scenario_id': getattr(self.args, 'scenario_id', None) or self.production.mode,
            'allocation_strategy': 'FIFO among eligible dock reservation pairs',
            'fleet_startup': self.startup_health,
            'runtime_health': self.runtime_health,
            'navigation_concurrency': self.navigation_concurrency,
            'experiment': {
                'production_mode': self.production.mode, 'interval_s': self.args.interval,
                'generation_duration_s': self.production.duration, 'max_products': self.production.limit,
                'seed': self.production.seed, 'test_sequence': self.production.sequence,
                'product_distribution': self.production.weights,
                'max_in_system': self.args.max_in_system, 'max_pending_tasks': self.pending_limit,
                'drain_timeout_s': self.production.drain_timeout, 'stopped_at_s': self.production.stopped_at,
                'stop_observed_at_s': self.production.observed_stop_at,
                'stop_reason': self.production.stop_reason,
                'state': 'DRAINING' if self.production.stopped_at is not None else 'RUNNING',
                'layout_dir': str(layout) if layout else None, 'configuration_sha256': settings,
                'navigation_limit_m_s': nav_profile.get('controller_server', {}).get('ros__parameters', {})
                .get('FollowPath', {}).get('max_linear_vel'),
                'dock_request_m_s': DOCK_SPEED if layout and not self.simplified else None,
                'deadline_clock': self.deadline_clock(),
                'deadline_min_rtf': getattr(self.args, 'min_rtf', 0.05),
                'timeout_wall_s': {key: getattr(self.args, key, None) for key in (
                    ('overall_timeout', 'ack_timeout', 'clock_timeout', 'startup_timeout')
                    + (('goal_timeout', 'feedback_timeout', 'recovery_timeout', 'retry_backoff')
                       if self.deadline_clock() == 'wall' else ()))},
                'timeout_sim_s': {key: getattr(self.args, key, None) for key in (
                    ('goal_timeout', 'feedback_timeout', 'recovery_timeout', 'retry_backoff')
                    if self.deadline_clock() == 'sim' else ())},
                'retries': self.args.retries,
                'max_alignment_corrections': getattr(self.args, 'max_alignment_corrections', 4),
            },
            'production_metrics': production,
            'agv_metrics': agvs,
            'workstation_metrics': stations,
            'station_category_metrics': areas,
            'queue_metrics': {
                'current': dict(self.metrics.queue), 'peak': dict(self.metrics.queue_peak),
                'admission_backpressure_s': self.metrics.admission_wait_s,
                'failed_tasks': sum(r.stage == Stage.UNRESOLVED and bool(r.task_id) for r in self.robots.values()),
            },
            'safety_metrics': {
                'collision_monitor_stop_events': sum(r['safety_stop_events'] for r in agvs.values()),
                'collision_monitor_slow_events': sum(r['safety_slow_events'] for r in agvs.values()),
                'collision_monitor_state_samples': sum(r['safety_samples'] for r in agvs.values()),
                'navigation_failures': sum(r['navigation_failures'] for r in agvs.values()),
                'navigation_retries': sum(r['retries'] for r in agvs.values()),
                'physical_contacts_requested': getattr(self.args, 'observe_contacts', False),
                'physical_contact_coverage_verified': False,
                'physical_contacts_measured': False, 'physical_contact_count': None,
                'physical_contact_observation_error': self.contact_observation_error,
                'congestion_speed_m_s': self.metrics.threshold, 'congestion_window_s': self.metrics.window,
                'congestion_peer_radius_m': self.metrics.peer_radius,
                'congestion_episodes': sum(r['congestion_episodes'] for r in agvs.values()),
                'congestion_agv_s': sum(r['congestion_s'] for r in agvs.values()),
            },
            'consistency': {
                'drained': self.production_finished(),
                'unique_active_task_ownership': len({t for t in self.manager.agvs.values() if t})
                == sum(bool(t) for t in self.manager.agvs.values()),
                'distinct_active_products': len({t.product_id for t in self.manager.tasks.values()
                                                 if t.state != 'COMPLETED'})
                == sum(t.state != 'COMPLETED' for t in self.manager.tasks.values()),
            },
            'success': self.done and not self.failed,
            'failure_reason': self.fail_reason,
            'agvs': self.args.agvs,
            'docking_mode': 'simplified' if self.simplified else 'physical',
            'service_radius_m': self.service_radius if self.simplified else None,
            'max_moving': self.args.max_moving,
            'products_created': self.created,
            'products_terminal': len(finished),
            'products_in_progress': len(self.factory.products) - len(finished),
            'products_dispatched': sum(p.state == 'COMPLETED' for p in finished),
            'products_rejected': sum(p.state == 'REJECTED' for p in finished),
            'generation_finished': self.generation_finished(),
            'tasks_created': len(self.manager.tasks),
            'tasks_completed': len(completed_tasks),
            'occupied_docks': self.docks.occupied,
            'reserved_docks': self.docks.held,
            'protected_approaches': self.docks.approaches,
            'pending_tasks': list(self.manager.pending),
            'assigned_tasks': [t.task_id for t in self.manager.tasks.values() if t.state == 'ASSIGNED'],
            'in_transit_tasks': [t.task_id for t in self.manager.tasks.values() if t.state == 'IN_TRANSIT'],
            'workstations_in_use': {
                s.station_id: {'state': s.state, 'product': s.product_id, 'finish_due_s': s.finish_at}
                for s in self.factory.stations.values() if s.state != 'AVAILABLE'
            },
            'recovery_events': self.recovery_log,
            'unresolved_tasks': {t.task_id: t.state for t in self.manager.tasks.values()
                                 if t.state != 'COMPLETED'},
            'sim_time_s': round(
                self.factory.time, 2
            ),
            'throughput_products_per_sim_hour': round(
                len(finished) * 3600 / elapsed, 2
            ),
            'mean_product_cycle_s': (
                round(
                    sum(cycle_times) / len(cycle_times),
                    2
                )
                if cycle_times else None
            ),
            'station_processing_utilization': round(
                sum(station['busy_s'] for station in stations.values())
                / (len(self.factory.stations) * elapsed),
                4
            ),
            'robots': {
                r.name: {
                    'distance_m_approx': round(
                        r.distance_m, 2
                    ),
                    'busy_fraction': round(
                        r.busy_s / elapsed, 4
                    ),
                    'successful_navigation_legs': r.nav_success,
                    'navigation_failures': r.nav_failures,
                    'dock_entries': r.dock_entries,
                    'service_arrivals': r.service_arrivals,
                    'dock_exits': r.dock_exits,
                    'dock_failures': r.dock_failures,
                    'recovery_events': r.recovery_events,
                    'task': r.task_id,
                    'phase': r.maneuver,
                    'last_recovery_pose': r.recovery_position,
                    'action_termination_unverified': bool(r.handle or r.awaiting_acceptance),
                    'state': r.stage
                }
                for r in self.robots.values()
            },
            'products': {
                p.product_id: {
                    'type': p.variant,
                    'state': p.state,
                    'location': p.location,
                    'history': p.history,
                }
                for p in self.factory.products.values()
            }
        }
        if self.corridors:
            summary['corridor_access'] = self.corridors.report()
            summary['corridor_access']['wait_timeout_s'] = self.args.corridor_timeout
        if self.runtime_started_wall is not None:
            wall_s = time.monotonic() - self.runtime_started_wall
            summary['experiment'].update(wall_runtime_s=wall_s,
                                         real_time_factor=self.factory.time / wall_s if wall_s else None)
        if self.traffic:
            for event in self.traffic.events:
                self.traffic.close(event, self.factory.time, 'unresolved_at_shutdown')
            summary['traffic_coordination'] = {
                'window_s': self.traffic.window, 'peer_radius_m': self.traffic.radius,
                'hold_timeout_s': self.traffic.hold_timeout, 'episodes': self.traffic.events,
                'outcomes': dict(Counter(e['outcome'] for e in self.traffic.events)),
                'active_holding_claims': self.traffic.claims,
            }
        if self.contact_monitor:
            summary['safety_metrics']['physical_contact_topics'] = len(self.contact_monitor.topics)
            self.contact_monitor.close()
            summary['safety_metrics'].update(self.contact_monitor.report())

        with (
            out / f'{label}_summary.json'
        ).open('w') as f:

            json.dump(
                summary,
                f,
                indent=2
            )

        with (
            out / f'{label}_tasks.csv'
        ).open('w', newline='') as f:

            fields = [
                'task_id',
                'product_id',
                'agv',
                'pickup',
                'delivery',
                'state',
                'created_s',
                'assigned_s',
                'picked_s',
                'delivered_s',
                'queue_wait_s',
                'transport_s',
                'pickup_bay',
                'delivery_bay',
                'loaded_travel_s',
                'recovery_events',
                'shared_dock_wait_s',
            ]

            writer = csv.DictWriter(
                f,
                fieldnames=fields
            )

            writer.writeheader()

            recoveries = Counter(event['task'] for event in self.recovery_log)

            for task_id, task in self.manager.tasks.items():

                tt = self.task_times.get(
                    task_id, {}
                )

                c = tt.get('created')
                a = tt.get('assigned')
                p = tt.get('pickup')
                d = tt.get('delivery')

                writer.writerow({
                    'task_id': task_id,
                    'product_id': task.product_id,
                    'agv': task.agv_id,
                    'pickup': task.pickup,
                    'delivery': task.destination,
                    'state': task.state,
                    'created_s': c,
                    'assigned_s': a,
                    'picked_s': p,
                    'delivered_s': d,
                    'queue_wait_s': (
                        round(a - c, 2)
                        if a is not None and c is not None
                        else ''
                    ),
                    'transport_s': (
                        round(d - a, 2)
                        if d is not None and a is not None
                        else ''
                    ),
                    'pickup_bay': tt.get('pickup_bay', ''),
                    'delivery_bay': tt.get('delivery_bay', ''),
                    'loaded_travel_s': round(d - p, 2) if d is not None and p is not None else '',
                    'recovery_events': recoveries[task_id],
                    'shared_dock_wait_s': self.metrics.task_resource_wait_s[task_id],
                })

        agv_rows = [{'agv': name, **metrics} for name, metrics in agvs.items()]
        for suffix, rows, empty_fields in (
            ('products', product_rows, ['product_id', 'type', 'state', 'location', 'created_s',
                                       'terminal_s', 'cycle_s', 'wait_for_transport_s',
                                       'wait_for_workstation_s', 'loaded_transport_s',
                                       'assembly_s', 'quality_s', 'rework_s', 'completed_rework_cycles']),
            ('agvs', agv_rows, []),
        ):
            with (out / f'{label}_{suffix}.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else empty_fields)
                writer.writeheader()
                writer.writerows(rows)

        print(
            f'[METRICS] {out}/{label}_summary.json'
        )

        print(
            f'[METRICS] {out}/{label}_tasks.csv'
        )

        print(
            '[RESULT]',
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        'success',
                        'products_terminal',
                        'tasks_completed',
                        'sim_time_s'
                    )
                },
                indent=2
            )
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--agvs',
        type=int,
        default=2,
        choices=[1, 2, 5, 10, 15, 20]
    )

    parser.add_argument(
        '--products',
        type=int,
        default=5
    )

    parser.add_argument(
        '--duration',
        type=float,
        default=0
    )

    parser.add_argument(
        '--interval',
        type=float,
        default=10.0
    )

    parser.add_argument(
        '--max-in-system',
        type=int,
        default=25
    )

    parser.add_argument(
        '--max-moving',
        type=int,
        default=2
    )

    parser.add_argument(
        '--retries',
        type=int,
        default=2
    )
    parser.add_argument(
        '--max-alignment-corrections', type=int, default=4,
        help='Bound for geometric alignment corrections per transport leg; '
             'independent of real Nav2 action failures',
    )

    parser.add_argument(
        '--goal-timeout',
        type=float,
        default=420.0,
        help='Action result deadline in seconds of --deadline-clock'
    )

    parser.add_argument(
        '--overall-timeout',
        type=float,
        default=3600.0
    )

    parser.add_argument('--layout-dir', type=Path, help='Physical docking assets directory')
    parser.add_argument(
        '--docking-mode', choices=('physical', 'simplified'),
        help='physical: original entry/exit; simplified: logical transfers at exterior APPROACH points',
    )
    parser.add_argument('--test-sequence', type=parse_test_sequence,
                        help='Repeat explicit TYPE:OUTCOME pairs (e.g. B:REWORK); default scenario otherwise')
    parser.add_argument('--retry-backoff', type=float, default=4.0,
                        help='Base recovery wait in seconds of --deadline-clock')
    parser.add_argument('--recovery-timeout', type=float, default=240.0,
                        help='Recovery deadline per leg in seconds of --deadline-clock')
    parser.add_argument('--ack-timeout', type=float, default=15.0, help='Action acknowledgement timeout in wall seconds')
    parser.add_argument('--feedback-timeout', type=float, default=30.0,
                        help='Physical action feedback timeout in seconds of --deadline-clock')
    parser.add_argument('--deadline-clock', choices=('sim', 'wall'), default='sim',
                        help='sim: goal/feedback/recovery/retry deadlines follow simulation time, each with a wall '
                             'backstop of timeout/--min-rtf; wall: previous behaviour (all in wall seconds)')
    parser.add_argument('--min-rtf', type=float, default=0.05,
                        help='Lowest real-time factor tolerated before a sim deadline is forced by its wall backstop')
    parser.add_argument('--clock-timeout', type=float, default=25.0, help='Gazebo clock watchdog in wall seconds')
    parser.add_argument('--production-mode', choices=('finite', 'continuous'), default='finite')
    parser.add_argument('--generation-duration', type=float, default=0, help='Continuous generation horizon in simulated seconds')
    parser.add_argument('--max-products', type=int, default=0, help='Continuous generation cap, 0 disables this limit')
    parser.add_argument('--max-pending-tasks', type=int, default=0, help='Pending task cap, 0 disables this limit')
    parser.add_argument('--product-distribution', type=distribution, help='Relative type weights, e.g. A:2,B:1,C:1,D:1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--drain-timeout', type=float, default=0, help='Simulated seconds after generation stops, 0 disables')
    parser.add_argument('--scenario-id')
    parser.add_argument('--startup-timeout', type=float, default=45, help='Fleet health deadline in wall seconds')
    parser.add_argument('--traffic', action=argparse.BooleanOptionalAction, default=None,
                        help='Opt-in local traffic yielding (default OFF for ACO-free baseline)')
    parser.add_argument('--traffic-window', type=float, default=5, help='Persistent conflict threshold in simulated seconds')
    parser.add_argument('--traffic-peer-radius', type=float, default=0.9)
    parser.add_argument('--traffic-hold-timeout', type=float, default=15)
    parser.add_argument('--corridors', action='store_true',
                        help='Legacy exclusive corridor reservations (OFF for baseline; requires --traffic)')
    parser.add_argument('--corridor-timeout', type=float, default=180,
                        help='Maximum wait for a shared corridor in simulated seconds')
    parser.add_argument('--require-rpp', action='store_true', help='Legacy alias for --require-controller rpp')
    parser.add_argument('--require-controller', choices=('rpp', 'dwb', 'mppi'),
                        help='Verify the actual Nav2 FollowPath plugin on every AGV')
    parser.add_argument('--observe-contacts', action='store_true',
                        help='Observe non-ground contacts on an isolated instrumented Gazebo instance')
    parser.add_argument('--congestion-speed', type=float, default=0.03, help='Linear odometry threshold in m/s')
    parser.add_argument('--congestion-window', type=float, default=4.0, help='Observation window in simulated seconds')
    parser.add_argument('--congestion-peer-radius', type=float, default=1.0, help='Peer proximity threshold in meters')
    args = parser.parse_args()

    if args.docking_mode is None:
        args.docking_mode = 'simplified' if args.production_mode == 'continuous' else 'physical'
    if args.traffic is None:
        args.traffic = False  # Baseline: local Nav2 avoidance without global traffic management
    if args.corridors and not args.traffic:
        parser.error('--corridors requires --traffic')
    if args.require_rpp and args.require_controller not in (None, 'rpp'):
        parser.error('--require-rpp conflicts with --require-controller')
    if args.traffic and args.docking_mode != 'simplified':
        parser.error('--traffic requires simplified docking')
    if args.docking_mode == 'simplified' and not args.layout_dir:
        parser.error('--docking-mode simplified requires --layout-dir layouts/wp03')
    if args.observe_contacts and not args.layout_dir:
        parser.error('--observe-contacts requires an instrumented layout directory')
    if args.require_rpp and not args.layout_dir:
        parser.error('--require-rpp requires --layout-dir')

    if args.production_mode == 'continuous':
        if args.generation_duration <= 0 and args.max_products <= 0:
            parser.error('continuous mode requires --generation-duration or --max-products')
        if args.duration or args.products != 5:
            parser.error('use --generation-duration and --max-products in continuous mode')
    elif args.generation_duration or args.max_products:
        parser.error('--generation-duration and --max-products require continuous mode')
    if args.product_distribution and (args.test_sequence or args.product_distribution.keys() - dict(SCENARIO).keys()):
        parser.error('--product-distribution accepts A/B/C/D and cannot be combined with --test-sequence')

    if args.test_sequence:
        catalogue = yaml.safe_load((ROOT / 'config/factory_core.yaml').read_text())['products']
        if any(variant not in catalogue for variant, _ in args.test_sequence):
            parser.error('--test-sequence includes an unknown product type')

    if (
        args.products < 0
        or not math.isfinite(args.duration) or args.duration < 0
        or not math.isfinite(args.interval) or args.interval <= 0
        or args.max_in_system < 1
        or args.max_moving < 1
        or args.max_moving > args.agvs
        or args.retries < 0
        or args.max_alignment_corrections < 0
        or args.max_pending_tasks < 0 or args.max_products < 0
        or not all(math.isfinite(value) and value >= 0 for value in (
            args.generation_duration, args.drain_timeout, args.congestion_speed))
        or not all(math.isfinite(value) and value > 0 for value in (
            args.goal_timeout, args.overall_timeout, args.retry_backoff, args.recovery_timeout,
            args.ack_timeout, args.feedback_timeout, args.clock_timeout,
            args.congestion_window, args.congestion_peer_radius,
            args.startup_timeout, args.traffic_window, args.traffic_peer_radius, args.traffic_hold_timeout,
            args.corridor_timeout,
        ))
        or not 0 < args.min_rtf <= 1
    ):
        parser.error('Invalid numeric settings')

    if args.products == 0 and args.duration <= 0:
        parser.error(
            '--products 0 requires --duration'
        )

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    node = FactoryFleetV2(args)
    def request_stop(_signum, _frame):
        if node.interrupt or node.production.mode != 'continuous' or node.sim_ns is None:
            raise KeyboardInterrupt
        node.interrupt = True

    old_handler = signal.signal(signal.SIGINT, request_stop)

    try:

        if node.ready():

            while (
                rclpy.ok()
                and not node.done
                and not node.failed
            ):

                rclpy.spin_once(
                    node,
                    timeout_sec=0.3
                )
                if node.interrupt and node.production.stopped_at is None:
                    node.production.stop(node.factory.time, 'operator_interrupt')
                    print(f'[DRAINING] operator_interrupt at {node.factory.time:.2f} s')
                node.check_navigation()

                if (
                    time.monotonic() - node.wall_start
                    > args.overall_timeout
                ):
                    node.abort(
                        'Overall test timeout'
                    )

    except KeyboardInterrupt:

        node.abort(
            'User interrupted'
        )

    except Exception as exc:

        node.abort(
            f'Unhandled runtime exception: {exc}'
        )

    finally:

        if node.failed and rclpy.ok():
            deadline = time.monotonic() + min(5.0, args.ack_timeout)
            while (time.monotonic() < deadline
                   and any(r.handle is not None or r.awaiting_acceptance for r in node.robots.values())):
                rclpy.spin_once(
                    node,
                    timeout_sec=0.1
                )

        node.save_report()
        signal.signal(signal.SIGINT, old_handler)

        success = (
            node.done and not node.failed
        )

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    if not success:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
