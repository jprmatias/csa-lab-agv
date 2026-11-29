#!/usr/bin/env python3
"""NAV20 Local Conflict Resolver (LCR): ROS 2 adapter around conflict_resolution.ConflictArbiter.

One centralized, event-driven node for the whole fleet (design section 3/4). It NEVER publishes velocities. Its only
actions are: <ns>/conflict_pause and <ns>/conflict_resume (Nav2 BT PauseResumeController services), a verified
Nav2 BackUp retreat, and cancelling a NavigateToPose goal (terminal outcome / crash watchdog).

Run:  python3 local_conflict_resolver.py --agvs 20 --layout-dir layouts/wp03 --state-file $logs/lcr_state.json
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import rclpy
import yaml
from action_msgs.msg import GoalInfo, GoalStatusArray
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import TwistStamped
from nav2_msgs.action import BackUp, ComputePathToPose
from nav2_msgs.msg import CollisionMonitorState
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from std_msgs.msg import String
from std_srvs.srv import Trigger
from unique_identifier_msgs.msg import UUID

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conflict_resolution import (CM_STOP, ConflictArbiter, Params, RobotState,  # noqa: E402
                                 STATUS_ACCEPTED, STATUS_EXECUTING, forward_path, goal_active)
from physical_docking import PhysicalDocking  # noqa: E402
from traffic_coordination import FreeMap  # noqa: E402

STATUS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)
EVENT_QOS = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
BEHAVIORS = ('spin', 'backup', 'drive_on_heading', 'wait')
ODOM_FRESH_S = 0.6
CALL_TIMEOUT_S = 1.0        # wall seconds for service/action calls, never blocking the tick


class Feed:
    """Latest observations of one robot (written by callbacks, read by the tick)."""

    def __init__(self):
        self.odom = None            # (v, w, sim_time_received)
        self.path = []
        self.path_t = None
        self.nav = {}               # goal uuid hex -> status
        self.fp = []
        self.beh = {b: [] for b in BEHAVIORS}
        self.cm = (0, None)         # (action_type, since)
        self.last_nonzero_cmd = None
        self.goal_id = None         # currently active NavigateToPose goal and the sim time it appeared
        self.goal_t = 0.0
        self.goal_pose = None       # last pose of the latest /plan = the NavigateToPose goal, for planner queries
        self.bypass = None          # (sim_time, ok, min_clearance_to_parked, parked_name)
        self.bypass_busy = False
        self.last_pose = None       # last good map pose (kept, flagged stale, when localization is missing)


class Resolver(Node):
    def __init__(self, args):
        super().__init__('csa_local_conflict_resolver')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.args = args
        self.names = [f'agv_{i:02d}' for i in range(1, args.agvs + 1)]
        layout = Path(args.layout_dir)
        # CSA_LCR_F1F2=0 disables the docking-manoeuvre awareness (F1), the controlled joint-hold release (F2) and the
        # repeated-retry guard, restoring the previous arbitration exactly.
        fixes = os.environ.get('CSA_LCR_F1F2', '1') != '0'
        self.params = Params(TERMINAL_ACTION=args.terminal_action, MANEUVER_AWARE=fixes, JOINT_RELEASE=fixes,
                             REPEAT_GUARD=fixes)
        self.freemap = FreeMap(layout / 'map.yaml')
        docks = yaml.safe_load((layout / 'docks.yaml').read_text()).get('stations', {})
        self.approaches = [(d['approach']['x'], d['approach']['y']) for d in docks.values() if 'approach' in d]
        self.bays = [d for d in docks.values() if 'approach' in d]
        # LCR performance: the resolver only reads poses and scans through PhysicalDocking; it never docks.
        # CSA_LCR_LEAN=0 restores the full docking client set (previous behavior).
        self.physical = PhysicalDocking(self, self.names, observe_only=os.environ.get('CSA_LCR_LEAN', '1') != '0')
        self.arb = ConflictArbiter(self.freemap.free, self.params, scan_clear_fn=self.scan_clear,
                                   protected_fn=self.protected, inject_unsafe=args.inject_unsafe or (), bays=self.bays)
        self.feed = {n: Feed() for n in self.names}
        self.pause_cli, self.resume_cli, self.cancel_cli, self.backup = {}, {}, {}, {}
        self.inflight = {}           # (kind, name) -> (future, wall_t0)
        self.retreat_handle = {}
        self.pausable = {n: False for n in self.names}
        self.planner = {}
        self.events = []
        self.event_pub = self.create_publisher(String, '/fleet/conflict_events', EVENT_QOS)
        self.event_file = open(args.events_file, 'a', buffering=1) if args.events_file else None
        self.shutting_down = False
        # 1 Hz replay trace (what the arbiter actually saw): poses, speeds, goal flags, modes and the first 3 m of every
        # plan, so an arbitration decision can be replayed offline (N=10 gate: premature resume, cause not provable).
        self.trace_file = open(args.trace_file, 'a', buffering=1) if getattr(args, 'trace_file', '') else None
        self.next_trace = 0.0
        for n in self.names:
            ns = f'/{n}'
            self.create_subscription(Odometry, f'{ns}/odom', lambda m, n=n: self.on_odom(n, m), qos_profile_sensor_data)
            self.create_subscription(PathMsg, f'{ns}/plan', lambda m, n=n: self.on_plan(n, m), 10)
            self.create_subscription(TwistStamped, f'{ns}/cmd_vel_nav', lambda m, n=n: self.on_cmd(n, m), 10)
            self.create_subscription(GoalStatusArray, f'{ns}/navigate_to_pose/_action/status',
                                     lambda m, n=n: self.on_nav_status(n, m), STATUS_QOS)
            self.create_subscription(GoalStatusArray, f'{ns}/follow_path/_action/status',
                                     lambda m, n=n: setattr(self.feed[n], 'fp', [s.status for s in m.status_list]),
                                     STATUS_QOS)
            for b in BEHAVIORS:
                self.create_subscription(GoalStatusArray, f'{ns}/{b}/_action/status',
                                         lambda m, n=n, b=b: self.feed[n].beh.__setitem__(
                                             b, [s.status for s in m.status_list]), STATUS_QOS)
            self.create_subscription(CollisionMonitorState, f'{ns}/collision_monitor_state',
                                     lambda m, n=n: self.on_cm(n, m), 10)
            self.pause_cli[n] = self.create_client(Trigger, f'{ns}/{args.pause_service}')
            self.resume_cli[n] = self.create_client(Trigger, f'{ns}/{args.resume_service}')
            self.cancel_cli[n] = self.create_client(CancelGoal, f'{ns}/navigate_to_pose/_action/cancel_goal')
            self.backup[n] = ActionClient(self, BackUp, f'{ns}/backup')
            self.planner[n] = ActionClient(self, ComputePathToPose, f'{ns}/compute_path_to_pose')
        self.last_state_write = 0.0
        self.tick_count = 0
        self.tick_dt_sim, self.tick_dt_wall, self.tick_cost, self._last_tick = [], [], [], None   # passive timing only
        self.timer = self.create_timer(0.2, self.tick)       # 5 Hz of SIM time

    # ------------------------------------------------------------------ callbacks
    def sim_now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, n, m):
        self.feed[n].odom = (m.twist.twist.linear.x, m.twist.twist.angular.z, self.sim_now())

    def on_plan(self, n, m):
        f = self.feed[n]
        f.path = [(p.pose.position.x, p.pose.position.y) for p in m.poses]
        f.path_t = self.sim_now()
        if m.poses:
            f.goal_pose = m.poses[-1]

    def on_cmd(self, n, m):
        v, w = m.twist.linear.x, m.twist.angular.z
        if abs(v) > 0.01 or abs(w) > 0.02:
            stamp = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
            self.feed[n].last_nonzero_cmd = stamp if stamp > 0 else self.sim_now()

    def on_nav_status(self, n, m):
        f = self.feed[n]
        f.nav = {bytes(s.goal_info.goal_id.uuid).hex(): s.status for s in m.status_list}
        active = [u for u, st in f.nav.items() if st in (STATUS_ACCEPTED, STATUS_EXECUTING)]
        gid = active[-1] if active else None
        if gid != f.goal_id:
            f.goal_id, f.goal_t = gid, self.sim_now()

    def on_cm(self, n, m):
        f = self.feed[n]
        if m.action_type != f.cm[0]:
            f.cm = (m.action_type, self.sim_now())
        elif m.action_type == CM_STOP and f.cm[1] is None:
            f.cm = (m.action_type, self.sim_now())

    # ------------------------------------------------------------------ helpers for the arbiter
    def scan_clear(self, name, pose, end):
        try:
            return bool(self.physical.holding_scan_clear(name, pose, end))
        except Exception:      # no/stale scan evidence -> not clear
            return False

    def protected(self, xy):
        return any(math.dist(xy, a) < self.params.RETREAT_DOCK_CLEAR for a in self.approaches)

    def build_states(self):
        now = self.sim_now()
        states = {}
        for n in self.names:
            f = self.feed[n]
            try:
                pose = self.physical.position(n)
            except Exception:
                pose = None
            pose_ok = pose is not None
            if pose_ok:
                f.last_pose = pose
            else:
                pose = f.last_pose          # localization lost: keep the robot visible but STALE, never invisible
            if pose is None:
                continue
            v, w, t_odom = f.odom if f.odom is not None else (0.0, 0.0, -1e9)
            fresh = pose_ok and f.odom is not None and now - t_odom <= ODOM_FRESH_S
            gid, active = None, False
            for uid, st in f.nav.items():
                if st in (STATUS_ACCEPTED, STATUS_EXECUTING):
                    gid, active = uid, True
            cm_action, cm_since = f.cm
            # /plan keeps the previous goal's plan until the planner publishes a new one: only trust plans received
            # after the current goal became active.
            plan_ok = f.path_t is not None and f.path_t >= f.goal_t
            states[n] = RobotState(
                name=n, pose=pose, v=v, w=w, goal_active=active, goal_id=gid, path=f.path if plan_ok else [],
                path_age=(now - f.path_t) if plan_ok else 1e9,
                cm_action=cm_action, cm_since=cm_since if cm_action == CM_STOP else None,
                follow_path_active=goal_active(f.fp), follow_path_executing=STATUS_EXECUTING in f.fp,
                behavior_active=any(goal_active(f.beh[b]) for b in BEHAVIORS),
                behavior=next((b for b in BEHAVIORS if goal_active(f.beh[b])), None),
                last_nonzero_cmd_stamp=f.last_nonzero_cmd, fresh=fresh, pausable=self.pausable[n],
                bypass=None if f.bypass is None else (now - f.bypass[0], f.bypass[1], f.bypass[2], f.bypass[3]))
        return states

    # ------------------------------------------------------------------ tick
    def tick(self):
        if self.shutting_down:
            return
        self.tick_count += 1
        now = self.sim_now()
        t_wall = time.monotonic()
        if self._last_tick is not None and now > 0.0:       # passive timing statistics (no influence on decisions)
            self.tick_dt_sim.append(now - self._last_tick[0])
            self.tick_dt_wall.append(t_wall - self._last_tick[1])
        self._last_tick = (now, t_wall)
        self.reap_inflight()
        if now <= 0.0:
            return
        states = self.build_states()
        if not self.args.disable:
            cmds = self.arb.step(now, states)
            for c in cmds:
                self.dispatch(c)
        if self.trace_file is not None and now >= self.next_trace:
            self.next_trace = now + 1.0
            rows = {}
            for n, st in states.items():
                head = [(round(x, 2), round(y, 2)) for (x, y, *_r) in forward_path(st, 3.0, self.arb.p, keep_plan=True)][::5]
                rows[n] = dict(p=[round(st.pose[0], 2), round(st.pose[1], 2), round(st.pose[2], 2)], v=round(st.v, 2),
                               g=int(st.goal_active), f=int(st.fresh), m=self.arb.mode(n), cm=st.cm_action, path=head,
                               b=st.behavior)
            self.trace_file.write(json.dumps({'t': round(now, 1), 'r': rows}, separators=(',', ':')) + '\n')
        self.write_state(now)
        self.tick_cost.append(time.monotonic() - t_wall)

    def timing_summary(self):
        def pct(values, q):
            if not values:
                return None
            ordered = sorted(values)
            return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 4)
        return {'ticks': self.tick_count,
                'interval_sim_s': {'p50': pct(self.tick_dt_sim, 0.5), 'p95': pct(self.tick_dt_sim, 0.95),
                                   'p99': pct(self.tick_dt_sim, 0.99), 'max': pct(self.tick_dt_sim, 1.0)},
                'interval_wall_s': {'p50': pct(self.tick_dt_wall, 0.5), 'p95': pct(self.tick_dt_wall, 0.95),
                                    'max': pct(self.tick_dt_wall, 1.0)},
                'tick_cost_wall_s': {'p50': pct(self.tick_cost, 0.5), 'p95': pct(self.tick_cost, 0.95),
                                     'max': pct(self.tick_cost, 1.0)}}

    def emit(self, event):
        line = json.dumps(event, sort_keys=True)
        self.events.append(event)
        self.event_pub.publish(String(data=line))
        if self.event_file:
            self.event_file.write(line + '\n')
        self.get_logger().info(f'[LCR] {line}')

    def dispatch(self, c):
        kind, n = c['cmd'], c.get('robot')
        if kind == 'event':
            self.emit(c['event'])
        elif kind == 'pause':
            self.call_trigger('pause', n, self.pause_cli[n], self.arb.on_pause_result)
        elif kind == 'resume':
            self.call_trigger('resume', n, self.resume_cli[n], self.arb.on_resume_result)
        elif kind == 'cancel_goal':
            self.call_cancel(n, c['goal_id'])
        elif kind == 'retreat':
            self.start_retreat(n, c['d'], c['speed'])
        elif kind == 'bypass_query':
            self.start_bypass_query(n, c['around'])
        elif kind == 'cancel_retreat':
            h = self.retreat_handle.pop(n, None)
            if h is not None:
                h.cancel_goal_async()

    def call_trigger(self, kind, n, client, callback):
        if (kind, n) in self.inflight:
            return
        if not client.service_is_ready():
            callback(n, False)
            return
        fut = client.call_async(Trigger.Request())
        self.inflight[(kind, n)] = (fut, time.monotonic(), callback)

    def call_cancel(self, n, goal_id):
        if ('cancel', n) in self.inflight:
            return
        client = self.cancel_cli[n]
        if not client.service_is_ready():
            return
        req = CancelGoal.Request()
        if goal_id:
            req.goal_info = GoalInfo(goal_id=UUID(uuid=list(bytes.fromhex(goal_id))))
        fut = client.call_async(req)
        self.inflight[('cancel', n)] = (fut, time.monotonic(), None)

    def reap_inflight(self):
        for key in list(self.inflight):
            fut, t0, cb = self.inflight[key]
            kind, n = key
            if fut.done():
                del self.inflight[key]
                try:
                    res = fut.result()
                except Exception:
                    res = None
                if kind == 'cancel':
                    # return_code 0 NONE, 2 UNKNOWN_GOAL_ID (already finished), 3 GOAL_TERMINATED: all mean "not running"
                    ok = res is not None and res.return_code in (0, 2, 3)
                    self.arb.on_cancel_result(n, ok)
                elif cb is not None:
                    cb(n, bool(res is not None and res.success))
            elif time.monotonic() - t0 > CALL_TIMEOUT_S:
                del self.inflight[key]
                (self.pause_cli if kind == 'pause' else self.resume_cli if kind == 'resume'
                 else self.cancel_cli)[n].remove_pending_request(fut)
                if cb is not None:
                    cb(n, False)

    def start_bypass_query(self, n, around):
        """Ask the robot's own Nav2 planner (global costmap incl. the parked robot) for a path to the goal."""
        f, client = self.feed[n], self.planner[n]
        parked = self.feed.get(around)
        if f.bypass_busy or f.goal_pose is None or parked is None or parked.last_pose is None \
                or not client.server_is_ready():
            return
        goal = ComputePathToPose.Goal()
        goal.goal = f.goal_pose
        goal.goal.header.frame_id = 'map'
        goal.use_start = False                   # start = the robot's current localized pose
        goal.planner_id = ''
        f.bypass_busy = True
        ppos = parked.last_pose[:2]
        fut = client.send_goal_async(goal)

        def done(rf, n=n, around=around, ppos=ppos):
            f = self.feed[n]
            ok, clear = False, 0.0
            try:
                res = rf.result().result
                pts = [(q.pose.position.x, q.pose.position.y) for q in res.path.poses]
                ok = len(pts) > 1 and res.error_code == 0
                if ok:
                    clear = min(math.dist(q, ppos) for q in pts)
            except Exception:
                ok = False
            f.bypass = (self.sim_now(), ok, clear, around)
            f.bypass_busy = False

        def accepted(gf, n=n):
            h = gf.result()
            if not h.accepted:
                self.feed[n].bypass_busy = False
                return
            h.get_result_async().add_done_callback(done)
        fut.add_done_callback(accepted)

    def start_retreat(self, n, d, speed):
        client = self.backup[n]
        if not client.server_is_ready():
            self.arb.on_retreat_result(n, False)
            return
        goal = BackUp.Goal()
        goal.target.x, goal.speed = float(d), float(speed)
        goal.time_allowance.sec = int(d / speed + 5)
        goal.disable_collision_checks = False
        fut = client.send_goal_async(goal)

        def accepted(f, n=n):
            h = f.result()
            if not h.accepted:
                self.arb.on_retreat_result(n, False)
                return
            self.retreat_handle[n] = h
            h.get_result_async().add_done_callback(lambda rf, n=n: self.retreat_done(n, rf))
        fut.add_done_callback(accepted)

    def retreat_done(self, n, rf):
        self.retreat_handle.pop(n, None)
        try:
            r = rf.result()
            ok = r.status == 4 and r.result.error_code == 0
        except Exception:
            ok = False
        self.arb.on_retreat_result(n, ok)

    def write_state(self, now):
        path = self.args.state_file
        if not path:
            return
        snap = self.arb.snapshot()
        tmp = f'{path}.tmp'
        with open(tmp, 'w') as fh:
            json.dump(snap, fh)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ startup / shutdown
    def wait_ready(self, wall_timeout=120.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < wall_timeout:
            for n in self.names:
                self.pausable[n] = (self.pause_cli[n].service_is_ready() and self.resume_cli[n].service_is_ready())
            if all(self.pausable.values()) and self.sim_now() > 1.0:
                break
            time.sleep(0.5)
        missing = [n for n in self.names if not self.pausable[n]]
        if missing:
            self.get_logger().warning(f'[LCR] robots without pause/resume services (UNPAUSABLE): {missing}')
        self.get_logger().info(f'[RESOLVER] ready ({len(self.names) - len(missing)}/{len(self.names)} pausable)')
        print('[RESOLVER] ready', flush=True)

    def graceful_shutdown(self):
        """SIGINT/SIGTERM/exception: resume a held robot ONLY if S holds on fresh data (2 ticks), else cancel its goal."""
        self.shutting_down = True
        try:
            states = self.build_states()
            self.arb.now, self.arb.states = self.sim_now(), states
            for n, info in list(self.arb.snapshot()['robots'].items()):
                rec = self.arb.rec[n]
                ok, why = (self.arb.safe_to_resume(n) if n in states else (False, 'no_state'))
                if ok and rec.s_ticks >= self.params.S_TICKS and info['mode'] in ('YIELDING', 'JOINT_HOLD'):
                    self.blocking_call(self.resume_cli[n], Trigger.Request(), 2.0)
                    self.emit(dict(event='shutdown_resume', robot=n, t=round(self.sim_now(), 2)))
                else:
                    req = CancelGoal.Request()
                    if info.get('goal_id'):
                        req.goal_info = GoalInfo(goal_id=UUID(uuid=list(bytes.fromhex(info['goal_id']))))
                    self.blocking_call(self.cancel_cli[n], req, 2.0)
                    self.emit(dict(event='shutdown_cancel', robot=n, why=why, t=round(self.sim_now(), 2)))
        except Exception as exc:       # never raise out of shutdown
            self.get_logger().error(f'[LCR] shutdown handling failed: {exc}')
        self.write_report()

    def blocking_call(self, client, req, timeout):
        if not client.service_is_ready():
            return None
        fut = client.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout:
            time.sleep(0.02)
        return fut.result() if fut.done() else None

    def write_report(self):
        if not self.args.report:
            return
        counts = dict(self.arb.counts)
        per_robot = {}
        open_pause = {}
        for e in self.events:
            n = e.get('robot')
            if e['event'] == 'paused' and n:
                open_pause[n] = e['t']
            elif e['event'] in ('resumed', 'terminated', 'goal_ended', 'goal_changed') and n in open_pause:
                d = per_robot.setdefault(n, dict(pauses=0, total_pause_s=0.0, max_pause_s=0.0))
                dur = e['t'] - open_pause.pop(n)
                d['pauses'] += 1
                d['total_pause_s'] = round(d['total_pause_s'] + dur, 2)
                d['max_pause_s'] = round(max(d['max_pause_s'], dur), 2)
        out = dict(counts=counts, per_robot=per_robot, still_held=self.arb.snapshot()['robots'],
                   events=self.events, ticks=self.tick_count, tick_timing=self.timing_summary())
        Path(self.args.report).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agvs', type=int, required=True)
    ap.add_argument('--layout-dir', required=True)
    ap.add_argument('--report', default='')
    ap.add_argument('--events-file', default='')
    ap.add_argument('--state-file', default='')
    ap.add_argument('--trace-file', default='')
    ap.add_argument('--disable', action='store_true', help='observe only; issue no commands')
    ap.add_argument('--terminal-action', choices=('cancel', 'hold'), default='cancel')
    ap.add_argument('--pause-service', default='conflict_pause')
    ap.add_argument('--resume-service', default='conflict_resume')
    ap.add_argument('--inject-unsafe', action='append', default=[], help='tests only: force not-safe for this robot')
    args = ap.parse_args()
    rclpy.init()
    node = Resolver(args)
    # P3: every callback is in the node's default mutually-exclusive callback group, so the 4 executor threads gave no
    # parallelism but cost ~3x the CPU on the 1 kHz sim clock. CSA_LCR_EXECUTOR=multi restores MultiThreadedExecutor(4).
    # LCR performance: SingleThreadedExecutor rebuilds its wait set in Python on every wake-up, which costs ~3 ms per
    # received message with the ~770 entities of a 15-robot fleet (92% of the spin thread, measured). EventsExecutor
    # dispatches the same callbacks, one at a time on one thread, in arrival order, without a wait set.
    # CSA_LCR_EXECUTOR=single|multi restore the previous executors.
    choice = os.environ.get('CSA_LCR_EXECUTOR', 'events').lower()
    if choice == 'multi':
        executor = MultiThreadedExecutor(num_threads=4)
    elif choice == 'single':
        executor = SingleThreadedExecutor()
    else:
        from rclpy.experimental import EventsExecutor
        executor = EventsExecutor()
    print(f'[LCR] executor: {type(executor).__name__} lean={os.environ.get("CSA_LCR_LEAN", "1") != "0"}', flush=True)
    executor.add_node(node)
    stop = {'now': False}

    def handler(signum, frame):
        stop['now'] = True
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    import threading
    th = threading.Thread(target=executor.spin, daemon=True)
    th.start()
    code = 0
    try:
        node.wait_ready()
        while not stop['now']:
            time.sleep(0.2)
    except Exception as exc:
        node.get_logger().error(f'[LCR] fatal: {exc}')
        code = 1
    finally:
        node.graceful_shutdown()
        executor.shutdown()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass
    return code


if __name__ == '__main__':
    sys.exit(main())
