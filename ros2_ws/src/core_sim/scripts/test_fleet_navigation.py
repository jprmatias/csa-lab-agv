#!/usr/bin/env python3
"""20-AGV Navigation2 acceptance test, independent of FactoryCore production.

Runs the same goals concurrently for each stage. Uses real action results and
fresh /odom to report concurrency; never teleports a robot or disables safety.
"""
import argparse
import faulthandler
from datetime import datetime
import json
import hashlib
import math
import os
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from physical_docking import PhysicalDocking
from rcl_interfaces.srv import GetParameters
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
import yaml


HULL = [(-0.197, -0.153), (-0.197, 0.153), (0.073, 0.153), (0.073, -0.153)]  # TB3 Waffle hull about base_link


def hull_at(x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    return [(x + c*px - s_*py, y + s_*px + c*py) for px, py in HULL]


def _point_segment(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx-ax, by-ay
    t = max(0.0, min(1.0, ((px-ax)*dx + (py-ay)*dy) / (dx*dx + dy*dy)))
    return math.hypot(px-(ax+t*dx), py-(ay+t*dy))


def _inside(p, poly):
    sign = None
    for i in range(4):
        a, b = poly[i], poly[(i+1) % 4]
        cross = (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
        if abs(cross) < 1e-12:
            continue
        if sign is None:
            sign = cross > 0
        elif sign != (cross > 0):
            return False
    return True


def hull_gap(p, q):
    """Distance between two convex hull rectangles (0 when overlapping)."""
    if any(_inside(v, q) for v in p) or any(_inside(v, p) for v in q):
        return 0.0
    return min(min(_point_segment(v, q[i], q[(i+1) % 4]) for v in p for i in range(4)),
               min(_point_segment(v, p[i], p[(i+1) % 4]) for v in q for i in range(4)))


class GroundTruth:
    """Gazebo world poses of the agv models (gz-transport dynamic_pose/info). Falls back silently if unavailable."""

    def __init__(self, names):
        from threading import Lock
        from gz.msgs.pose_v_pb2 import Pose_V
        from gz.transport import Node as GzNode
        self.names, self.lock, self.poses, self.stamp = set(names), Lock(), {}, 0.0
        self.node = GzNode()
        try:
            if os.environ.get('CSA_TRUTH_THROTTLE', '0') == '1':
                from gz.transport import SubscribeOptions
                options = SubscribeOptions()
                options.msgs_per_sec = 20
                self.ok = self.node.subscribe(Pose_V, '/world/csa_factory/dynamic_pose/info', self.on_poses, options)
                return
        except Exception:
            pass
        self.ok = self.node.subscribe(Pose_V, '/world/csa_factory/dynamic_pose/info', self.on_poses)

    def on_poses(self, msg):
        now = time.monotonic()
        if now - self.stamp < 0.05:
            return
        found = {}
        for pose in msg.pose:
            if pose.name in self.names and pose.name not in found:
                q = pose.orientation
                found[pose.name] = (pose.position.x, pose.position.y,
                                    math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z)))
        with self.lock:
            self.poses.update(found); self.stamp = now

    def get(self):
        with self.lock:
            return dict(self.poses)

    def close(self):
        try:
            self.node.unsubscribe('/world/csa_factory/dynamic_pose/info')
        except Exception:
            pass


# LCR performance work: rclpy.spin_once() uses the global SingleThreadedExecutor, which adds the node, rebuilds a
# Python wait set of every entity and removes the node again on each call (the same hot path measured in the LCR).
# CSA_HARNESS_EXECUTOR=events spins this node on one persistent EventsExecutor instead: same callbacks, same thread,
# arrival order. Unset (or any other value) keeps the original rclpy.spin_once behavior.
_EXECUTOR = None


def use_events_executor(node):
    global _EXECUTOR
    from rclpy.experimental import EventsExecutor
    _EXECUTOR = EventsExecutor()
    _EXECUTOR.add_node(node)


def spin_once(node, timeout_sec):
    if _EXECUTOR is None:
        rclpy.spin_once(node, timeout_sec=timeout_sec)
    else:
        _EXECUTOR.spin_once(timeout_sec=timeout_sec)


def spin_until_future_complete(node, future, timeout_sec):
    if _EXECUTOR is None:
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_sec)
    else:
        _EXECUTOR.spin_until_future_complete(future, timeout_sec)


class FleetNavigation(Node):
    def __init__(self, count, spawns=None, truth=None):
        super().__init__('csa_nav20_acceptance')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.names=[f'agv_{i:02d}' for i in range(1,count+1)]
        self.nav_clients={n:ActionClient(self,NavigateToPose,f'/{n}/navigate_to_pose') for n in self.names}
        self.physical = PhysicalDocking(self, self.names)
        self.safety_states = {}
        self.physical.safety_observer = self.record_safety
        self.commands = {}
        self.targets = {}
        self.epoch = 0
        self.cancelling = False
        self.odom_velocity = {}
        self.diagnostics = []
        self.controller_parameters = {}
        self.odom={}
        self.evidence_dir='.'
        self.odom_updates={n:0 for n in self.names}
        self.peak_moving=0
        self.multiple_samples=0
        self.feedback={}
        self.goal_handles={}
        self.pending={}
        self.results={}
        # Ground-truth-like poses: Gazebo diff-drive odometry starts at the spawn pose (checked against AMCL in the report).
        self.spawns = spawns or {}
        self.truth = truth
        self.sep_source = 'gazebo_ground_truth' if truth else 'odometry_from_spawn'
        self.odom_pose = {}
        self.min_gap = {'gap_m': None, 'pair': None, 'sim_s': None}
        self.odom_amcl_offset_m = 0.0
        self.sep_timer = self.create_timer(0.25, self.track_separation)
        self.cm_stand = {n: {'since': None, 'max_s': 0.0, 'polygon': None} for n in self.names}
        self.sim_commands = {}
        self.stand_timer = self.create_timer(0.2, self.track_standstill)
        self.lcr_events = []
        self.subs_events = self.create_subscription(
            String, '/fleet/conflict_events', self.on_lcr_event,
            QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
        self.subs=[self.create_subscription(Odometry,f'/{n}/odom',
                    lambda msg,n=n:self.on_odom(n,msg),qos_profile_sensor_data)
                   for n in self.names]

        for name in self.names:
            for topic in ('cmd_vel_nav', 'cmd_vel_smoothed', 'cmd_vel_safe'):
                self.subs.append(self.create_subscription(
                    TwistStamped, f'/{name}/{topic}',
                    lambda msg, name=name, topic=topic: self.on_command(name, topic, msg),
                    qos_profile_sensor_data))

    def on_lcr_event(self, msg):
        try:
            self.lcr_events.append(json.loads(msg.data))
        except ValueError:
            pass

    def lcr_summary(self, t0, t1):
        """Local Conflict Resolver events in the sim window [t0, t1] (design section 6.4 report fields)."""
        ev = [e for e in self.lcr_events if t0 - 1e-6 <= e.get('t', 0) <= t1 + 1e-6]
        count = lambda name: sum(1 for e in ev if e['event'] == name)   # noqa: E731
        yields, open_pause, max_pause = {}, {}, {}
        for e in ev:
            if e['event'] == 'yield':
                yields[e['yielder']] = yields.get(e['yielder'], 0) + 1
            if e['event'] in ('no_safe_stop',):
                pass
            r = e.get('robot')
            if e['event'] == 'paused' and r:
                open_pause[r] = e['t']
            elif e['event'] in ('resumed', 'terminated', 'goal_ended', 'goal_changed') and r in open_pause:
                max_pause[r] = round(max(max_pause.get(r, 0.0), e['t'] - open_pause.pop(r)), 2)
        for r, t in open_pause.items():       # still paused at the end of the window
            max_pause[r] = round(max(max_pause.get(r, 0.0), t1 - t), 2)
        return {'episodes': count('yield') + count('no_safe_stop'), 'yields_per_robot': yields,
                'max_pause_s': max(max_pause.values(), default=0.0), 'max_pause_per_robot': max_pause,
                'retreats': count('retreat') + count('joint_retreat'), 'role_swaps': count('role_swap_stop_clearance'),
                'no_safe_stop': count('no_safe_stop'), 'cm_locks': count('cm_lock'),
                'terminated': count('terminated'), 'pause_ineffective': count('pause_ineffective'),
                'resume_ineffective': count('resume_ineffective'),
                'terminated_by_robot': {e['robot']: e.get('reason') for e in ev if e['event'] == 'terminated'},
                'events': ev}

    def on_command(self, name, topic, msg):
        self.commands[(name, topic)] = (time.monotonic(), msg.twist.linear.x, msg.twist.angular.z)
        self.sim_commands[(name, topic)] = (self.get_clock().now().nanoseconds / 1e9,
                                            msg.twist.linear.x, msg.twist.angular.z)

    def world_pose(self, name):
        odom = self.odom_pose.get(name)
        spawn = self.spawns.get(name)
        if odom is None or spawn is None:
            return None
        c, s_ = math.cos(spawn[2]), math.sin(spawn[2])
        return (spawn[0] + c*odom[0] - s_*odom[1], spawn[1] + s_*odom[0] + c*odom[1], spawn[2] + odom[2])

    def track_separation(self):
        poses = self.truth.get() if self.truth else {}
        if not poses:
            poses = {n: self.world_pose(n) for n in self.names}
        poses = {n: p for n, p in poses.items() if p}
        now = self.get_clock().now().nanoseconds / 1e9
        names = sorted(poses)
        for i, a in enumerate(names):
            for b in names[i+1:]:
                if math.dist(poses[a][:2], poses[b][:2]) > 1.2:
                    continue
                gap = hull_gap(hull_at(*poses[a]), hull_at(*poses[b]))
                if self.min_gap['gap_m'] is None or gap < self.min_gap['gap_m']:
                    self.min_gap = {'gap_m': round(gap, 3), 'pair': [a, b], 'sim_s': round(now, 1)}

    def track_standstill(self):
        """Sim-time length of continuous 'planner commands motion, Collision Monitor outputs zero'."""
        now = self.get_clock().now().nanoseconds / 1e9
        for name in self.names:
            nav = self.sim_commands.get((name, 'cmd_vel_nav'))
            safe = self.sim_commands.get((name, 'cmd_vel_safe'))
            entry = self.cm_stand[name]
            # F9 fix: the Collision Monitor stops publishing cmd_vel_safe ~2 s after entering STOP, which used to make a
            # multi-minute freeze look like 2.8 s. Blocked = the controller still commands motion AND either the CM
            # publishes fresh zero output, or its last reported state is STOP and the output went silent.
            cm = self.safety_states.get(name)
            cm_stop = cm is not None and cm['action_type'] == 1      # CollisionMonitorState.STOP
            safe_fresh = bool(safe) and now - safe[0] < 1.0
            safe_zero = safe_fresh and abs(safe[1]) < 0.005 and abs(safe[2]) < 0.01
            blocked = (name in self.pending and nav and now - nav[0] < 1.0
                       and (abs(nav[1]) > 0.02 or abs(nav[2]) > 0.05)
                       and (safe_zero or (cm_stop and not safe_fresh)))
            if blocked:
                if entry['since'] is None:
                    entry['since'] = now
                span = now - entry['since']
                if span > entry['max_s']:
                    entry['max_s'] = span
                    state = self.safety_states.get(name)
                    entry['polygon'] = state['polygon'] if state else None
            else:
                entry['since'] = None

    def record_safety(self, name, message):
        self.safety_states[name] = {
            'sim_s': self.get_clock().now().nanoseconds / 1e9,
            'action_type': message.action_type, 'polygon': message.polygon_name,
        }

    def stall_evidence(self, names, window=1.5, wait=4.0):
        """Evidence for a stage timeout (N=10 gate, agv_03: DWB commanded vx=0 forever, cause unknown): one local-costmap
        grid around each unfinished robot (ASCII, 0.1 m cells) plus the latest local plan, written next to the report."""
        from nav_msgs.msg import OccupancyGrid, Path as PathMsg
        got, subs = {}, []
        for n in names:
            subs.append(self.create_subscription(OccupancyGrid, f'/{n}/local_costmap/costmap',
                                                 lambda m, n=n: got.__setitem__((n, 'grid'), m), 1))
            subs.append(self.create_subscription(PathMsg, f'/{n}/local_plan',
                                                 lambda m, n=n: got.__setitem__((n, 'plan'), m), 1))
        end = time.monotonic() + wait
        while time.monotonic() < end and rclpy.ok() and not all((n, 'grid') in got for n in names):
            spin_once(self, timeout_sec=.1)
        out = []
        for n in names:
            g = got.get((n, 'grid'))
            try:
                pose = self.physical.position(n)
            except RuntimeError:
                pose = None
            out.append(f'== {n} pose={pose} target={self.targets.get(n)} grid={"yes" if g else "NO"}')
            if g and pose:
                # costmap frame is odom, pose is map: use odom-frame robot position from the grid's own origin via /odom
                od = self.odom.get(n) if hasattr(self, 'odom') else None
                info = g.info
                out.append(f'   frame={g.header.frame_id} res={info.resolution} size={info.width}x{info.height} '
                           f'origin=({info.origin.position.x:.2f},{info.origin.position.y:.2f}) odom={od}')
                if od:
                    cx = int((od[2] - info.origin.position.x) / info.resolution)
                    cy = int((od[3] - info.origin.position.y) / info.resolution)
                    r = int(window / info.resolution)
                    chars = ' .:-=+*#%@'
                    for y in range(cy + r, cy - r - 1, -1):
                        row = ''
                        for x in range(cx - r, cx + r + 1):
                            if 0 <= x < info.width and 0 <= y < info.height:
                                v = g.data[y * info.width + x]
                                row += 'R' if (x, y) == (cx, cy) else ('?' if v < 0 else chars[min(9, v * 10 // 100)])
                            else:
                                row += '~'
                        out.append('   ' + row)
            pl = got.get((n, 'plan'))
            out.append(f'   local_plan poses={len(pl.poses) if pl else None}')
        for sub in subs:
            self.destroy_subscription(sub)
        try:
            Path(self.evidence_dir).mkdir(parents=True, exist_ok=True)
            (Path(self.evidence_dir) / 'stall_evidence.txt').write_text('\n'.join(out) + '\n')
        except OSError as exc:
            print(f'[STALL] cannot write evidence: {exc}')
        print('[STALL] evidence saved for', names)

    def snapshot(self):
        samples = {}
        for name in self.names:
            sample = {'target': self.targets.get(name), 'distance_remaining': self.feedback.get(name)}
            try:
                pose = self.physical.position(name)
                sample['map_pose'] = pose
                target = self.targets.get(name)
                if target:
                    sample['euclidean_m'] = math.hypot(pose[0]-target['x'], pose[1]-target['y'])
                    sample['yaw_error_rad'] = math.remainder(pose[2]-target['yaw'], math.tau)
            except RuntimeError as exc:
                sample['pose_error'] = str(exc)
            sample['commands'] = {
                topic: {'age_wall_s': time.monotonic()-value[0], 'vx': value[1], 'wz': value[2]}
                for (robot, topic), value in self.commands.items() if robot == name
            }
            sample['collision_monitor'] = self.safety_states.get(name)
            sample['last_safety_stop'] = self.physical.last_stop.get(name)
            sample['odom'] = self.odom.get(name)
            sample['odom_velocity'] = self.odom_velocity.get(name)
            samples[name] = sample
        self.diagnostics.append({'sim_s': self.get_clock().now().nanoseconds / 1e9, 'robots': samples})
        return samples

    def on_odom(self,n,msg):
        sample_time=time.monotonic()
        v=msg.twist.twist
        self.odom_velocity[n] = {'vx': v.linear.x, 'vy': v.linear.y, 'wz': v.angular.z}
        q = msg.pose.pose.orientation
        self.odom_pose[n] = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                             math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z)))
        moving=math.hypot(v.linear.x,v.linear.y)>.045 or abs(v.angular.z)>.12
        self.odom[n]=(sample_time,moving,msg.pose.pose.position.x,msg.pose.pose.position.y)
        self.odom_updates[n]+=1
        count=sum(int(p[1]) for p in self.odom.values() if sample_time-p[0]<2.0)
        self.peak_moving=max(self.peak_moving,count)
        self.multiple_samples+=int(count>=2)

    def wait_ready(self, timeout):
        deadline=time.monotonic()+timeout
        for name,client in self.nav_clients.items():
            while time.monotonic()<deadline:
                if client.wait_for_server(timeout_sec=1.0):
                    break
                spin_once(self, timeout_sec=.03)
            else:
                raise RuntimeError(f'{name} navigate_to_pose action unavailable')
        while time.monotonic()<deadline and any(self.odom_updates[n]<2 for n in self.names):
            spin_once(self, timeout_sec=.1)
        missing=[n for n in self.names if self.odom_updates[n]<2]
        if missing:
            raise RuntimeError(f'Odometry unavailable: {missing}')
        for name in self.names:
            client = self.create_client(GetParameters, f'/{name}/controller_server/get_parameters')
            request = GetParameters.Request()
            request.names = ['FollowPath.plugin', 'FollowPath.xy_goal_tolerance',
                             'general_goal_checker.xy_goal_tolerance', 'general_goal_checker.yaw_goal_tolerance']
            if not client.wait_for_service(timeout_sec=5):
                raise RuntimeError(f'{name} controller parameters unavailable')
            future = client.call_async(request)
            spin_until_future_complete(self, future, timeout_sec=10)
            if not future.done() or future.result() is None:
                raise RuntimeError(f'{name} controller parameter query timed out')
            values = future.result().values
            self.controller_parameters[name] = dict(zip(request.names, [
                v.string_value if v.type == 4 else v.double_value for v in values]))
            if values[0].string_value != 'dwb_core::DWBLocalPlanner':
                raise RuntimeError(f'{name} expected active DWB')
            self.destroy_client(client)
            self.controller_parameters[name].update(self.query_geometry(name))
        for name in self.names:
            try:
                amcl = self.physical.position(name); world = self.world_pose(name)
                if world:
                    self.odom_amcl_offset_m = max(self.odom_amcl_offset_m, math.hypot(amcl[0]-world[0], amcl[1]-world[1]))
            except RuntimeError:
                pass
        print(f'[FLEET-READY] {len(self.names)} Nav2 action servers, live odometry (odom vs AMCL max offset {self.odom_amcl_offset_m:.2f} m)')

    def amcl_vs_truth(self):
        if not self.truth:
            return None
        truth, out = self.truth.get(), {}
        for n in self.names:
            try:
                p = self.physical.position(n)
            except RuntimeError:
                continue
            if n in truth:
                out[n] = round(math.hypot(p[0]-truth[n][0], p[1]-truth[n][1]), 3)
        return out

    def query_geometry(self, name):
        """Effective robot_radius / Collision Monitor polygons, for the report."""
        found = {}
        for key, node, param in (('local_robot_radius', 'local_costmap/local_costmap', 'robot_radius'),
                                 ('global_robot_radius', 'global_costmap/global_costmap', 'robot_radius'),
                                 ('collision_monitor_polygons', 'collision_monitor', 'polygons')):
            client = self.create_client(GetParameters, f'/{name}/{node}/get_parameters')
            request = GetParameters.Request()
            request.names = [param]
            if client.wait_for_service(timeout_sec=5):
                future = client.call_async(request)
                spin_until_future_complete(self, future, timeout_sec=10)
                if future.done() and future.result() and future.result().values:
                    v = future.result().values[0]
                    found[key] = list(v.string_array_value) if v.type == 9 else v.double_value
            self.destroy_client(client)
        return found

    def dispatch(self, stage, poses, timeout):
        self.epoch += 1
        epoch = self.epoch
        self.cancelling = False
        self.targets = {n: poses[n][stage] for n in self.names}
        self.pending={n:'pending-accept' for n in self.names}
        self.results={}
        self.goal_handles={}
        self.feedback={}
        sent=time.monotonic()
        self.peak_moving=0
        self.multiple_samples=0
        self.cm_stand = {n: {'since': None, 'max_s': 0.0, 'polygon': None} for n in self.names}
        self.min_gap = {'gap_m': None, 'pair': None, 'sim_s': None}
        for name in self.names:
            target=poses[name][stage]
            goal=NavigateToPose.Goal()
            goal.pose.header.frame_id='map'
            goal.pose.header.stamp=self.get_clock().now().to_msg()
            goal.pose.pose.position.x=float(target['x'])
            goal.pose.pose.position.y=float(target['y'])
            yaw=float(target['yaw'])
            goal.pose.pose.orientation.z=math.sin(yaw/2)
            goal.pose.pose.orientation.w=math.cos(yaw/2)
            future=self.nav_clients[name].send_goal_async(goal,
                feedback_callback=lambda msg,n=name,e=epoch:self.record_feedback(n,msg,e))
            future.add_done_callback(lambda f,n=name,e=epoch:self.accept(n,f,e))
        print(f'[STAGE {stage.upper()}] Sent {len(self.pending)} goals concurrently')
        sim_started = self.get_clock().now().nanoseconds / 1e9
        next_report=time.monotonic()+15
        while self.pending and rclpy.ok() and time.monotonic()-sent<timeout:
            spin_once(self, timeout_sec=.15)
            if time.monotonic()>=next_report:
                distances=', '.join(f'{n}:{self.feedback[n]:.1f}m' if n in self.feedback
                                    else f'{n}:pending' for n in sorted(self.pending))
                print(f'[PROGRESS] {len(self.results)}/{len(self.names)} results | '+distances)
                print('[DIAGNOSTIC] '+json.dumps(self.snapshot()))
                next_report=time.monotonic()+15
        if self.pending:
            print(f'[TIMEOUT] cancelling {sorted(self.pending)}')
            self.stall_evidence(sorted(self.pending))
            self.cancel_all()
            end=time.monotonic()+5
            while self.pending and rclpy.ok() and time.monotonic()<end:
                spin_once(self, timeout_sec=.1)
            for name in list(self.pending):
                self.results[name]={'success':False,'status':'timeout','error':'stage wall timeout'}
                self.pending.pop(name,None)
        completed=sum(bool(r['success']) for r in self.results.values())
        print(f'[STAGE {stage.upper()}] {completed}/{len(self.names)} succeeded; peak moving={self.peak_moving}')
        # An LCR terminal outcome cancels the goal FIRST and publishes 'terminated' only after V(X) has verified the stop
        # (>= 1 s sim later): give that event a short grace so the stage report cannot miss it.
        canceled = [n for n, r in self.results.items()
                    if r['status'] == GoalStatus.STATUS_CANCELED and not self.cancelling]
        if canceled and rclpy.ok():
            grace_wall = time.monotonic() + 60
            grace_sim = self.get_clock().now().nanoseconds / 1e9 + 4.0
            while (time.monotonic() < grace_wall and self.get_clock().now().nanoseconds / 1e9 < grace_sim
                   and any(not any(e['event'] == 'terminated' and e.get('robot') == n and e['t'] >= sim_started - 1e-6
                                   for e in self.lcr_events) for n in canceled)):
                spin_once(self, timeout_sec=.1)
        sim_end = self.get_clock().now().nanoseconds / 1e9
        sim_s = sim_end - sim_started
        wall_s = time.monotonic() - sent
        lcr = self.lcr_summary(sim_started, sim_end)
        for rn, reason in lcr['terminated_by_robot'].items():      # LCR terminal outcome: explicit, never a silent cancel
            if rn in self.results and not self.results[rn]['success']:
                self.results[rn]['error'] = f'LCR_UNRESOLVED:{reason}'
        lcr_clean = lcr['cm_locks'] == 0 and lcr['terminated'] == 0
        return {'stage':stage,'wall_s':round(wall_s,2),
                'sim_s': sim_s, 'min_robot_hull_gap': dict(self.min_gap, source=self.sep_source),
                'rtf': round(sim_s / wall_s, 4) if wall_s else None,
                'cm_standstill_max_s': {n: {'s': round(v['max_s'], 1), 'polygon': v['polygon']}
                                        for n, v in self.cm_stand.items()},
                'conflict_resolution': lcr, 'lcr_clean': lcr_clean,
                'final_pose_diagnostics': self.snapshot(),
                'amcl_vs_truth_m': self.amcl_vs_truth(),
                'completed':completed,'expected':len(self.names),
                'peak_observed_moving':self.peak_moving,
                'multiple_moving_samples':self.multiple_samples,
                'robots':dict(self.results)}

    def record_feedback(self,n,msg,epoch):
        if epoch != self.epoch:
            return
        self.feedback[n]=float(msg.feedback.distance_remaining)

    def accept(self,n,future,epoch):
        try:
            handle=future.result()
            if handle is None or not handle.accepted:
                self.complete(n,False,'rejected','Goal rejected')
                return
            if epoch != self.epoch or self.cancelling or n not in self.pending:
                handle.cancel_goal_async()
                return
            self.goal_handles[n]=handle
            self.pending[n]='active'
            handle.get_result_async().add_done_callback(lambda f,n=n,e=epoch:self.finish(n,f,e))
        except Exception as exc:
            self.complete(n,False,'exception',str(exc))

    def finish(self,n,future,epoch):
        if epoch != self.epoch:
            return
        try:
            outcome=future.result()
            success=outcome.status==GoalStatus.STATUS_SUCCEEDED and not self.cancelling
            detail=outcome.result
            message=f'{getattr(detail,"error_code",0)}: {getattr(detail,"error_msg","")}'
            self.complete(n,success,int(outcome.status),message)
        except Exception as exc:
            self.complete(n,False,'exception',str(exc))

    def complete(self,n,success,status,error):
        if n not in self.pending:
            return
        self.results[n]={'success':bool(success),'status':status,'error':error}
        self.pending.pop(n,None)
        self.goal_handles.pop(n,None)
        print(f'[{n}] {"SUCCESS" if success else "FAIL"} {error if not success else ""}')

    def cancel_all(self):
        self.cancelling = True
        for handle in list(self.goal_handles.values()):
            try:
                handle.cancel_goal_async()
            except Exception:
                pass


def main():
    faulthandler.enable()
    p=argparse.ArgumentParser()
    p.add_argument('--agvs',type=int,choices=range(1,21),metavar='1..20',default=5)
    p.add_argument('--layout-dir',type=Path,default=Path('layouts/wp03'))
    p.add_argument('--timeout',type=float,default=1500,help='Per-stage wall deadline, seconds')
    p.add_argument('--startup-timeout',type=float,default=300)
    p.add_argument('--stages',choices=('a','ab'),default='ab')
    p.add_argument('--observe-contacts',action='store_true')
    p.add_argument('--report-dir',type=Path,default=Path('log/csa_navigation'))
    a=p.parse_args()
    a.report_dir.mkdir(parents=True, exist_ok=True)
    file = a.report_dir / f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_nav{a.agvs}_summary.json'
    data=yaml.safe_load((a.layout_dir/'navigation_goals.yaml').read_text())
    names=[f'agv_{i:02d}' for i in range(1,a.agvs+1)]
    if any(n not in data['robots'] for n in names):
        p.error('navigation_goals.yaml missing robot entry')
    if a.timeout<30 or a.startup_timeout<10:
        p.error('Timeouts too short')
    rclpy.init()
    spawn_list = yaml.safe_load((a.layout_dir/'spawns.yaml').read_text())['robots']
    spawns = {n: (float(p['x']), float(p['y']), float(p.get('yaw', 0.0))) for n, p in zip(names, spawn_list)}
    truth=None
    try:
        truth=GroundTruth(names)
        if not truth.ok:
            truth=None
    except Exception as exc:
        print('[WARN] gazebo ground truth unavailable, separation from odometry:', exc)
    fleet=FleetNavigation(a.agvs, spawns, truth)
    if os.environ.get('CSA_HARNESS_EXECUTOR', '').lower() == 'events':
        use_events_executor(fleet)
    print(f'[HARNESS] executor: {"EventsExecutor" if _EXECUTOR is not None else "rclpy.spin_once (global)"}', flush=True)
    fleet.evidence_dir = a.report_dir
    monitor=None
    report={'started_at':datetime.now().isoformat(),'agvs':a.agvs,'stages':[],
            'controller':'dwb_core::DWBLocalPlanner',
            'global_corridor_reservations':False,'success':False}
    try:
        if a.observe_contacts:
            from gazebo_contacts import GazeboContacts, GazeboContactsProcess
            # P4: CSA_CONTACT_PROC=1 runs the identical monitor in its own process (off the harness GIL).
            contact_class = GazeboContactsProcess if os.environ.get('CSA_CONTACT_PROC', '0') == '1' else GazeboContacts
            print(f'[CSA] contact monitor: {contact_class.__name__}', flush=True)
            # gz-transport topic discovery lags with many robots under load: retry before declaring coverage incomplete.
            discovery_deadline=time.monotonic()+180
            while True:
                try:
                    monitor=contact_class(names,a.layout_dir/'world.sdf')
                    break
                except RuntimeError as exc:
                    if 'Incomplete Gazebo contact coverage' not in str(exc) or time.monotonic()>discovery_deadline:
                        raise
                    time.sleep(5)
        fleet.wait_ready(a.startup_timeout)
        for stage in a.stages:
            result=fleet.dispatch(stage,data['robots'],a.timeout)
            report['stages'].append(result)
            if monitor:
                report['physical_contacts'] = monitor.report()
            file.write_text(json.dumps(report, indent=2)+'\n')
            if result['completed']!=a.agvs or not result['lcr_clean']:
                break
        report['success']=len(report['stages'])==len(a.stages) and all(
             r['completed']==a.agvs and r['lcr_clean'] and r['peak_observed_moving'] >= min(2, a.agvs)
             for r in report['stages'])
        if monitor:
            report['physical_contacts']=monitor.report()
            report['success']=report['success'] and report['physical_contacts'].get('obstacle_contact_count',report['physical_contacts']['physical_contact_count'])==0
    except KeyboardInterrupt:
        report['success'] = False
        report['error']='User interruption';fleet.cancel_all()
    except Exception as exc:
        report['success'] = False
        fleet.cancel_all()
        report['error']=f'{type(exc).__name__}: {exc}'
        print('[ERROR]',report['error'])
    finally:
        if monitor:
            report['physical_contacts'] = monitor.report()
            report['contact_topics'] = len(monitor.topics)
            if getattr(monitor, 'perf', None):
                report['contact_monitor_perf'] = monitor.perf
        report['unfinished_stage_results'] = dict(fleet.results) if fleet.pending else {}
        report['pending_robots'] = dict(fleet.pending)
        report['controller_parameters'] = fleet.controller_parameters
        report['odom_vs_amcl_max_offset_m'] = round(fleet.odom_amcl_offset_m, 3)
        paths = [Path(__file__), a.layout_dir/'spawns.yaml', a.layout_dir/'navigation_goals.yaml',
                 a.layout_dir/'map.yaml', a.layout_dir/'map.pgm', a.layout_dir/'world.sdf',
                 Path(__file__).resolve().parents[1]/'config/nav2_dwb_baseline.yaml']
        report['configuration_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        report['collision_monitor_last_states'] = fleet.safety_states
        report['diagnostics'] = fleet.diagnostics
        report['final_odometry_received']=fleet.odom_updates
        a.report_dir.mkdir(parents=True,exist_ok=True)
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print(f'[REPORT] {file} | success={report["success"]}')
        if monitor:
            monitor.close()
        if truth:
            truth.close()
        fleet.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if report['success'] else 1

if __name__=='__main__':
    raise SystemExit(main())
