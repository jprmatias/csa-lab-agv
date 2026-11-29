#!/usr/bin/env python3
"""NAV20 gate S1: does Nav2's BT PauseResumeController really stop and resume ONE robot's navigation?

Needs Gazebo + the Nav2 stack of agv_01 (run via run_nav20_baseline.bash 1 with CSA_ACCEPTANCE_CMD).
Per repetition (design section 6.2, S1; phases start/rotate/fast/near_goal/final_rotate/fast):
  1. send a NavigateToPose goal (~3.5 m);
  2. at a chosen phase (rotate-in-place / full speed / within ~0.6 m of the goal) call <ns>/conflict_pause;
  3. PASS iff V(X) (conflict_resolution.StopVerifier) holds within 3.0 s sim of the request: FollowPath has no active
     goal, no behaviour goal active, no cmd_vel_nav >0.01 stamped after +0.3 s, odom stopped. The service response
     is recorded but is NOT evidence;
  4. NavigateToPose must stay EXECUTING with the SAME goal id for HOLD_S sim seconds while the robot is stopped;
  5. call conflict_resume: R(X) = FollowPath EXECUTING again within 3 s, and the goal finishes SUCCEEDED (no 105).
Optional extra modes: --backup (S2) and --cancel (S3).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import rclpy
import yaml
from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import TwistStamped
from nav2_msgs.action import BackUp, NavigateToPose
from nav2_msgs.msg import CollisionMonitorState
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from std_srvs.srv import Trigger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conflict_resolution import (ACTIVE_STATUSES, STATUS_EXECUTING, StopVerifier,  # noqa: E402
                                 goal_active)

STATUS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)
BEHAVIORS = ('spin', 'backup', 'drive_on_heading', 'wait')
HOLD_S = 10.0
# Legs A<->B. Each goal's yaw points along the NEXT leg, so every leg starts facing its target (forward travel at the
# 0.46 m/s plant cap) and ends with a ~180 deg final heading alignment (rotate in place). The first leg starts from the
# spawn pose (initial turn in place while accelerating).
PHASES = ['start', 'fast', 'near_goal', 'final_rotate', 'fast', 'final_rotate']
REQUIRED_COVERAGE = {'start', 'fast', 'near_goal', 'final_rotate'}


def uuid_hex(goal_id):
    return bytes(goal_id.uuid).hex()


class S1(Node):
    def __init__(self, agv):
        super().__init__('csa_nav20_s1')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.agv = agv
        self.ns = f'/{agv}'
        self.v = self.w = None
        self.odom_stamp = None
        self.last_nonzero_cmd = None      # header stamp (s) of last cmd_vel_nav above the V(c) thresholds
        self.nav_cmd = (None, None)
        self.safe_cmd = (None, None)
        self.safe_max_hold = 0.0
        self.track_safe = False
        self.fp, self.nav, self.beh = [], {}, {b: [] for b in BEHAVIORS}
        self.nav_goals = {}                # uuid hex -> status
        self.plan_msgs = 0
        self.cm_action = None
        self.feedback_remaining = None
        self.series = []
        self._last_sample = -1.0
        self.create_subscription(Odometry, f'{self.ns}/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, f'{self.ns}/cmd_vel_nav', self.on_nav_cmd, 10)
        self.create_subscription(TwistStamped, f'{self.ns}/cmd_vel_safe', self.on_safe_cmd, 10)
        self.create_subscription(GoalStatusArray, f'{self.ns}/follow_path/_action/status',
                                 lambda m: setattr(self, 'fp', [s.status for s in m.status_list]), STATUS_QOS)
        self.create_subscription(GoalStatusArray, f'{self.ns}/navigate_to_pose/_action/status',
                                 self.on_nav_status, STATUS_QOS)
        for b in BEHAVIORS:
            self.create_subscription(GoalStatusArray, f'{self.ns}/{b}/_action/status',
                                     lambda m, b=b: self.beh.__setitem__(b, [s.status for s in m.status_list]),
                                     STATUS_QOS)
        self.create_subscription(PathMsg, f'{self.ns}/plan', lambda m: setattr(self, 'plan_msgs', self.plan_msgs + 1), 10)
        self.create_subscription(CollisionMonitorState, f'{self.ns}/collision_monitor_state',
                                 lambda m: setattr(self, 'cm_action', m.action_type), 10)
        self.nav_client = ActionClient(self, NavigateToPose, f'{self.ns}/navigate_to_pose')
        self.backup_client = ActionClient(self, BackUp, f'{self.ns}/backup')
        self.pause_cli = self.create_client(Trigger, f'{self.ns}/conflict_pause')
        self.resume_cli = self.create_client(Trigger, f'{self.ns}/conflict_resume')
        self.cancel_cli = self.create_client(CancelGoal, f'{self.ns}/navigate_to_pose/_action/cancel_goal')
        self.create_timer(0.05, self.sample)

    # ---- callbacks
    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_odom(self, m):
        self.v, self.w = m.twist.twist.linear.x, m.twist.twist.angular.z
        self.odom_stamp = self.now()
        self.odom_xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    def on_nav_cmd(self, m):
        v, w = m.twist.linear.x, m.twist.angular.z
        self.nav_cmd = (v, w)
        stamp = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
        if stamp == 0.0:
            stamp = self.now()
        if abs(v) > 0.01 or abs(w) > 0.02:
            self.last_nonzero_cmd = stamp

    def on_safe_cmd(self, m):
        v, w = m.twist.linear.x, m.twist.angular.z
        self.safe_cmd = (v, w)
        if self.track_safe:
            self.safe_max_hold = max(self.safe_max_hold, abs(v), abs(w))

    def on_nav_status(self, m):
        self.nav_goals = {uuid_hex(s.goal_info.goal_id): s.status for s in m.status_list}
        self.nav = self.nav_goals

    # ---- helpers
    def sample(self):
        t = self.now()
        if t - self._last_sample >= 0.2:
            self._last_sample = t
            self.series.append(dict(t=round(t, 2), v=self.v, w=self.w, nav=self.nav_cmd, safe=self.safe_cmd,
                                    fp=list(self.fp), cm=self.cm_action))

    def spin_until(self, pred, sim_timeout, desc=''):
        # The executor runs in a background thread (see main), so callbacks are never starved; poll here.
        t0, w0 = self.now(), time.monotonic()
        while True:
            if pred():
                return True
            if self.now() - t0 > sim_timeout or time.monotonic() - w0 > sim_timeout * 40 + 60:
                return False
            time.sleep(0.01)

    def behavior_active(self):
        return any(goal_active(self.beh[b]) for b in BEHAVIORS)

    def observation(self):
        return dict(follow_path_active=goal_active(self.fp), behavior_active=self.behavior_active(),
                    last_nonzero_cmd_stamp=self.last_nonzero_cmd, v_odom=self.v, w_odom=self.w)

    def call(self, client, request, wall_timeout=8.0):
        if not client.wait_for_service(timeout_sec=wall_timeout):
            return None
        fut = client.call_async(request)
        w0 = time.monotonic()
        while not fut.done() and time.monotonic() - w0 < wall_timeout:
            time.sleep(0.005)
        return fut.result() if fut.done() else None

    def discovery(self):
        topics = {}
        for name in ('plan', 'amcl_pose', 'cmd_vel_nav', 'cmd_vel_smoothed', 'cmd_vel_safe',
                     'follow_path/_action/status', 'navigate_to_pose/_action/status', 'backup/_action/status'):
            info = []
            for p in self.get_publishers_info_by_topic(f'{self.ns}/{name}'):
                info.append(dict(type=p.topic_type, rel=str(p.qos_profile.reliability.name),
                                 dur=str(p.qos_profile.durability.name), depth=p.qos_profile.depth))
            topics[name] = info
        services = [n for n, _ in self.get_service_names_and_types() if self.agv in n and
                    ('conflict' in n or 'cancel_goal' in n and ('navigate_to_pose' in n or 'follow_path' in n))]
        actions = sorted({n.split('/_action')[0] for n, _ in self.get_topic_names_and_types()
                          if self.agv in n and n.endswith('/_action/status')})
        return dict(topics=topics, services=sorted(services), actions=actions)


def send_goal(node, goal, timeout=20.0):
    if not node.nav_client.wait_for_server(timeout_sec=timeout):
        return None, 'no_server'
    msg = NavigateToPose.Goal()
    msg.pose.header.frame_id = 'map'
    msg.pose.pose.position.x, msg.pose.pose.position.y = float(goal['x']), float(goal['y'])
    msg.pose.pose.orientation.z = math.sin(float(goal['yaw']) / 2)
    msg.pose.pose.orientation.w = math.cos(float(goal['yaw']) / 2)

    def fb(m):
        node.feedback_remaining = m.feedback.distance_remaining
    node.feedback_remaining = None
    fut = node.nav_client.send_goal_async(msg, feedback_callback=fb)
    ok = node.spin_until(lambda: fut.done(), 30, 'goal accepted')
    if not ok or not fut.result().accepted:
        return None, 'rejected'
    return fut.result(), 'accepted'


def run_rep(node, idx, phase, goal, args):
    rep = dict(rep=idx, phase_wanted=phase, goal=goal)
    handle, why = send_goal(node, goal)
    if handle is None:
        rep.update(passed=False, error=f'goal {why}')
        return rep
    gid = uuid_hex(handle.goal_id)
    result_fut = handle.get_result_async()
    rep['goal_id'] = gid
    t_goal = node.now()
    # ---- wait for the requested phase
    dbg = rep.setdefault('phase_debug', [])

    def reached():
        v, w, rem = node.v or 0.0, node.w or 0.0, node.feedback_remaining
        if not dbg or node.now() - dbg[-1][0] >= 0.5:
            dbg.append((round(node.now(), 2), round(v, 3), round(w, 3), rem, result_fut.done()))
        if result_fut.done():
            return True
        if phase == 'start':
            return node.now() - t_goal >= 0.3
        if phase == 'rotate':        # initial turn-in-place towards the path
            return abs(w) > 0.3 and abs(v) < 0.08 and goal_active(node.fp) and node.now() - t_goal < 15
        if phase == 'final_rotate':   # final heading alignment at the goal
            return abs(w) > 0.3 and abs(v) < 0.08 and rem is not None and rem < 0.5
        if phase == 'fast':
            return v > 0.40
        if phase == 'near_goal':
            return rem is not None and rem < 0.65
        return True
    node.spin_until(reached, 60, 'phase')
    rep['phase_reached'] = not result_fut.done() and reached()
    if result_fut.done():
        rep.update(passed=False, error='goal finished before the pause (phase not reached)')
        return rep
    v0, w0, rem0 = node.v or 0.0, node.w or 0.0, node.feedback_remaining
    rep['phase_actual'] = ('final_rotate' if abs(w0) > 0.3 and abs(v0) < 0.08 and rem0 is not None and rem0 < 0.5 else
                           'rotate' if abs(w0) > 0.3 and abs(v0) < 0.08 else
                           'near_goal' if rem0 is not None and rem0 < 0.7 else
                           'fast' if v0 > 0.40 else 'reverse' if v0 < -0.05 else 'slow')
    rep['pre_pause'] = dict(v=node.v, w=node.w, nav_cmd=node.nav_cmd, fp=list(node.fp),
                            remaining=node.feedback_remaining, sim_since_goal=round(node.now() - t_goal, 2))
    # ---- pause
    odom0 = getattr(node, 'odom_xy', None)
    t_req = node.now()
    resp = node.call(node.pause_cli, Trigger.Request())
    rep['pause_response'] = None if resp is None else dict(success=resp.success, message=resp.message,
                                                          sim_latency=round(node.now() - t_req, 3))
    ver = StopVerifier(t_req)
    node.spin_until(lambda: ver.update(node.now(), **node.observation()) != 'pending',
                    args.t_verify_max + 5.0, 'V(X)')
    state = 'verified' if ver.verified_at is not None else 'failed'
    rep['V'] = dict(state=state, time_to_verified_s=None if ver.verified_at is None else round(ver.verified_at - t_req, 3),
                    reasons_if_not=ver.last_reasons)
    if odom0 and getattr(node, 'odom_xy', None):
        rep['stop_travel_m'] = round(math.dist(odom0, node.odom_xy), 3)
    if state != 'verified':
        rep.update(passed=False, error='V(X) not satisfied within the deadline',
                   at_failure=dict(fp=list(node.fp), beh={b: list(s) for b, s in node.beh.items()},
                                   nav_cmd=node.nav_cmd, v=node.v, w=node.w))
        return rep
    # ---- hold: goal preserved, robot stopped
    node.track_safe = True
    node.safe_max_hold = 0.0
    hold = dict(goal_executing=True, max_v=0.0, max_w=0.0, v_violations=[])
    t_hold = node.now()

    def holding():
        v, w = abs(node.v or 0.0), abs(node.w or 0.0)
        hold['max_v'], hold['max_w'] = max(hold['max_v'], v), max(hold['max_w'], w)
        if node.nav.get(gid) != STATUS_EXECUTING:
            hold['goal_executing'] = False
        bad = StopVerifier.conditions(t_request=t_req, **node.observation())
        if bad and node.now() - t_hold > 0.0:
            hold['v_violations'].append((round(node.now() - t_req, 2), bad))
        return result_fut.done() or node.now() - t_hold >= HOLD_S
    node.spin_until(holding, HOLD_S + 5, 'hold')
    node.track_safe = False
    hold['cmd_vel_safe_max_abs'] = node.safe_max_hold
    hold['goal_still_executing_same_id'] = node.nav.get(gid) == STATUS_EXECUTING and not result_fut.done()
    hold['fp_active_during_hold_end'] = goal_active(node.fp)
    rep['hold'] = hold
    if not hold['goal_still_executing_same_id'] or not hold['goal_executing'] or hold['v_violations']:
        rep.update(passed=False, error='goal not preserved or robot moved while paused')
        return rep
    if args.mode == 'backup':
        return backup_part(node, rep, gid, t_req, result_fut)
    if args.mode == 'cancel':
        return cancel_part(node, rep, gid, handle, result_fut, goal)
    # ---- resume
    t_res = node.now()
    resp = node.call(node.resume_cli, Trigger.Request())
    rep['resume_response'] = None if resp is None else dict(success=resp.success, message=resp.message)
    ok = node.spin_until(lambda: STATUS_EXECUTING in node.fp or result_fut.done(), 3.0, 'R(X)')
    rep['R'] = dict(follow_path_executing=ok, time_s=round(node.now() - t_res, 2))
    done = node.spin_until(lambda: result_fut.done(), args.goal_timeout, 'goal result')
    res = result_fut.result() if result_fut.done() else None
    rep['result'] = None if res is None else dict(status=res.status, error_code=res.result.error_code,
                                                  error_msg=res.result.error_msg)
    rep['passed'] = bool(ok and done and res.status == 4 and res.result.error_code == 0)
    if not rep['passed']:
        rep['error'] = 'resume did not lead to SUCCEEDED'
    return rep


def backup_part(node, rep, gid, t_req, result_fut):
    """S2: while paused, a 0.4 m BackUp at 0.08 m/s must succeed; V holds afterwards; resume -> SUCCEEDED."""
    if not node.backup_client.wait_for_server(timeout_sec=10):
        rep.update(passed=False, error='no backup server'); return rep
    goal = BackUp.Goal()
    goal.target.x, goal.speed, goal.time_allowance.sec = 0.4, 0.08, 15   # BackUp distance is positive
    fut = node.backup_client.send_goal_async(goal)
    node.spin_until(fut.done, 10, 'backup accepted')
    h = fut.result()
    res_fut = h.get_result_async()
    node.spin_until(res_fut.done, 60, 'backup done')
    res = res_fut.result()
    rep['backup'] = dict(status=res.status, error_code=res.result.error_code)
    t2 = node.now()
    ver = StopVerifier(t2 - 0.4)       # same V(X), re-evaluated after the retreat
    node.spin_until(lambda: ver.update(node.now(), **node.observation()) != 'pending', 8.0, 'V after backup')
    rep['V_after_backup'] = ver.verified_at is not None
    resp = node.call(node.resume_cli, Trigger.Request())
    ok = node.spin_until(lambda: STATUS_EXECUTING in node.fp or result_fut.done(), 3.0, 'R(X)')
    done = node.spin_until(result_fut.done, 90, 'goal result')
    r = result_fut.result() if done else None
    rep['result'] = None if r is None else dict(status=r.status, error_code=r.result.error_code)
    rep['passed'] = bool(res.status == 4 and rep['V_after_backup'] and ok and r and r.status == 4)
    return rep


def cancel_part(node, rep, gid, handle, result_fut, goal):
    """S3: while paused the client cancels -> CANCELED; a following goal must start, move and succeed (BT state reset)."""
    cf = handle.cancel_goal_async()
    node.spin_until(cf.done, 10, 'cancel accepted')
    done = node.spin_until(result_fut.done, 20, 'cancel result')
    r = result_fut.result() if done else None
    rep['cancel'] = None if r is None else dict(status=r.status)
    if not (r is not None and r.status == 5):
        rep['passed'] = False
        return rep
    # the next goal is the other leg: it must be accepted, FollowPath must become active, the robot must move, SUCCEEDED
    nxt = dict(x=goal['x'] + 0.0, y=goal['y'] + 0.0, yaw=goal['yaw'])
    nxt = node.next_goal
    h2, why = send_goal(node, nxt)
    if h2 is None:
        rep.update(passed=False, error=f'follow-up goal {why}')
        return rep
    rf = h2.get_result_async()
    moved = {'v': 0.0}

    def watch():
        moved['v'] = max(moved['v'], abs(node.v or 0.0))
        return rf.done()
    fp_ok = node.spin_until(lambda: STATUS_EXECUTING in node.fp or rf.done(), 15, 'follow_path after cancel')
    node.spin_until(watch, 120, 'follow-up result')
    res = rf.result() if rf.done() else None
    rep['followup'] = dict(follow_path_executing=fp_ok, max_speed=round(moved['v'], 3),
                           status=None if res is None else res.status,
                           error_code=None if res is None else res.result.error_code)
    rep['passed'] = bool(fp_ok and moved['v'] > 0.05 and res is not None and res.status == 4)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agv', default='agv_01')
    ap.add_argument('--layout-dir', default='layouts/wp03')
    ap.add_argument('--report-dir', default='.')
    ap.add_argument('--reps', type=int, default=6)
    ap.add_argument('--mode', choices=('s1', 'backup', 'cancel'), default='s1')
    ap.add_argument('--first-goal', choices=('a', 'b'), default='a')
    ap.add_argument('--t-verify-max', type=float, default=3.0)
    ap.add_argument('--goal-timeout', type=float, default=120.0)
    ap.add_argument('--startup-timeout', type=float, default=120.0)
    args = ap.parse_args()
    raw = yaml.safe_load((Path(args.layout_dir) / 'navigation_goals.yaml').read_text())['robots'][args.agv]
    pa, pb = raw['a'], raw['b']
    goals = {'a': dict(x=pa['x'], y=pa['y'], yaw=math.atan2(pb['y'] - pa['y'], pb['x'] - pa['x'])),
             'b': dict(x=pb['x'], y=pb['y'], yaw=math.atan2(pa['y'] - pb['y'], pa['x'] - pb['x']))}
    rclpy.init()
    node = S1(args.agv)
    from rclpy.executors import MultiThreadedExecutor
    import threading
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    report = dict(agv=args.agv, mode=args.mode, reps=[], started=time.strftime('%F %T'))
    node.next_goal = goals['b' if args.first_goal == 'a' else 'a']
    # wait until the sim clock runs and the robot's stack answers
    node.spin_until(lambda: node.now() > 1.0 and node.v is not None, args.startup_timeout, 'sim clock + odom')
    report['discovery'] = node.discovery()
    report['services_ready'] = (node.pause_cli.wait_for_service(timeout_sec=30)
                                and node.resume_cli.wait_for_service(timeout_sec=5))
    print('[S1] discovery:', json.dumps(report['discovery']))
    if not report['services_ready']:
        report['passed'] = False
        report['error'] = 'conflict_pause / conflict_resume services not available'
    else:
        order = ['a', 'b'] if args.first_goal == 'a' else ['b', 'a']
        phases = PHASES if args.mode == 's1' else ['fast']
        for i in range(args.reps if args.mode == 's1' else 1):
            rep = run_rep(node, i + 1, phases[i % len(phases)], goals[order[i % 2]], args)
            report['reps'].append(rep)
            print(f"[S1] rep {i + 1} phase={rep['phase_wanted']} passed={rep['passed']} "
                  f"V={rep.get('V')} err={rep.get('error')}", flush=True)
            if not rep['passed']:
                break
        report['coverage'] = sorted({r.get('phase_actual') for r in report['reps'] if r.get('passed')} |
                                    {r['phase_wanted'] for r in report['reps'] if r.get('passed') and r['phase_wanted'] == 'start'})
        report['passed'] = len(report['reps']) == (args.reps if args.mode == 's1' else 1) and \
            all(r['passed'] for r in report['reps']) and \
            (args.mode != 's1' or REQUIRED_COVERAGE <= set(report['coverage']))
    report['series_tail'] = node.series[-200:]
    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'conflict_pause_{args.mode}.json').write_text(json.dumps(report, indent=1, default=str))
    print(f"[S1] RESULT mode={args.mode} passed={report['passed']}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
