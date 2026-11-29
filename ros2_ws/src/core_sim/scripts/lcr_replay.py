"""Offline replay of recorded LCR deadlock windows (no ROS, no simulation).

The fixture test_data/lcr_deadlock_windows.json holds 1 Hz excerpts of the arbiter's input trace (lcr_trace.jsonl)
and its events. The trace does NOT contain every RobotState field, so a replay is a RECONSTRUCTION, not the exact
recorded input. Every reconstructed field is listed in RECONSTRUCTED and reported with the replay results:

  recorded      pose, v, goal_active (g), fresh (f), LCR mode (m), collision-monitor action (cm)
  approximated  path: the first 3 m of the arbiter's forward path, one point every 0.5 m (goal robots only; for
                goal-less robots the trace holds the arbiter's own heading-line fallback, which is not a plan)
  reconstructed behaviour name / behavior_active (from v sign inside a bay), follow_path flags, w, cm_since,
                last non-zero cmd stamp (zero once the recorded LCR held the robot), plan age, goal ids, the robot's
                own pose prepended to its plan, and every value between two 1 Hz samples (the arbiter ticks at 5 Hz)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'test_data' / 'lcr_deadlock_windows.json'
DOCKS = HERE.parents[2] / 'layouts' / 'wp03' / 'docks.yaml'
DT = 0.2
HELD = ('PAUSING', 'YIELDING', 'JOINT_HOLD', 'RETREATING', 'TERMINATING', 'TERMINATED')
RECONSTRUCTED = ('behavior', 'behavior_active', 'follow_path_active', 'follow_path_executing', 'w', 'cm_since',
                 'last_nonzero_cmd_stamp', 'path_age', 'goal_id', 'inter-sample poses (linear)', 'path (0.5 m subsampled)')


def anchor(path, xy):
    """[xy] + the part of `path` ahead of the robot's projection on it (1 Hz plan samples lag the robot)."""
    pts = [tuple(q) for q in path]
    if len(pts) < 2:
        return [tuple(xy)] + pts
    best, bd, bf = 0, 1e9, 0.0
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        ln2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
        f = 0.0 if ln2 < 1e-12 else max(0.0, min(1.0, ((xy[0] - a[0]) * (b[0] - a[0]) + (xy[1] - a[1]) * (b[1] - a[1])) / ln2))
        d = math.dist(xy, (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        if d < bd:
            best, bd, bf = i, d, f
    ahead = pts[best + 1:] if bf > 1e-6 else pts[best:]
    out = [(round(xy[0], 3), round(xy[1], 3))] + [q for q in ahead if math.dist(q, xy) > 0.02]
    return out if len(out) >= 2 else [tuple(xy), pts[-1]]


def load_window(key):
    return json.loads(FIXTURE.read_text())['windows'][key]


def load_bays():
    stations = yaml.safe_load(DOCKS.read_text()).get('stations', {})
    return [dict(d, name=n) for n, d in stations.items() if 'approach' in d]


def bay_coords(xy, bay):
    """(along, lateral, depth): along is measured from the approach pose towards the bay pose."""
    ax, ay = bay['approach']['x'], bay['approach']['y']
    bx, by = bay['x'], bay['y']
    depth = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / depth, (by - ay) / depth
    dx, dy = xy[0] - ax, xy[1] - ay
    return dx * ux + dy * uy, -dx * uy + dy * ux, depth


def in_bay(xy, bays):
    for b in bays:
        along, lat, depth = bay_coords(xy, b)
        if abs(lat) <= b.get('width', 0.96) / 2 + 0.25 and -0.40 <= along <= depth + 0.60:
            return b
    return None


def _goal_ids(window):
    """Synthetic goal ids: a new id whenever g goes 0 -> 1 or a recorded goal_changed event names the robot."""
    changed = {}
    for e in window['events']:
        if e['event'] == 'goal_changed':
            changed.setdefault(e['robot'], []).append(e['t'])
    ids, out = {}, {}
    for row in window['rows']:
        for n, r in row['r'].items():
            prev = ids.get(n)
            bump = any(prev is not None and prev[1] < tc <= row['t'] for tc in changed.get(n, []))
            if r['g'] and (prev is None or not prev[2] or bump):
                k = (prev[0] + 1) if prev else 1
            else:
                k = prev[0] if prev else 0
            ids[n] = (k, row['t'], r['g'])
            out[(n, row['t'])] = f'{n}_g{k}' if r['g'] else None
    return out


def reconstruct(window, t, RobotState, bays, last_cmd=None):
    """RobotStates at time t (linear pose interpolation between the two enclosing 1 Hz samples)."""
    rows = window['rows']
    i = max(k for k in range(len(rows)) if rows[k]['t'] <= t + 1e-9)
    r0 = rows[i]
    r1 = rows[i + 1] if i + 1 < len(rows) else r0
    f = 0.0 if r1['t'] == r0['t'] else min(1.0, (t - r0['t']) / (r1['t'] - r0['t']))
    gids = _goal_ids(window)
    last_cmd = {} if last_cmd is None else last_cmd
    out = {}
    for n, a in r0['r'].items():
        b = r1['r'].get(n, a)
        x = a['p'][0] + f * (b['p'][0] - a['p'][0])
        y = a['p'][1] + f * (b['p'][1] - a['p'][1])
        yaw = a['p'][2] + f * math.atan2(math.sin(b['p'][2] - a['p'][2]), math.cos(b['p'][2] - a['p'][2]))
        v, g = a['v'], bool(a['g'])
        behavior = None
        if not g and in_bay((x, y), bays) is not None:
            if v < -0.02:
                behavior = 'backup'            # the docking EXIT is a BackUp action
            elif v > 0.02:
                behavior = 'drive_on_heading'  # the docking ENTER is a DriveOnHeading action
        held = a['m'] in HELD and abs(v) < 0.02
        if abs(v) > 0.01 and a['m'] == 'FREE':     # cmd_vel_nav not recorded: assumed zero once the recorded LCR held it
            last_cmd[n] = t
        path = anchor(a['path'], (x, y)) if g and len(a['path']) >= 2 else []   # Nav2 replans from the robot pose
        out[n] = RobotState(
            name=n, pose=(x, y, yaw), v=v, w=0.0, goal_active=g, goal_id=gids[(n, r0['t'])],
            path=path, path_age=0.5,
            cm_action=a['cm'], cm_since=r0['t'] if a['cm'] == 1 else None,
            follow_path_active=g and not held, follow_path_executing=g and not held,
            behavior_active=behavior is not None, last_nonzero_cmd_stamp=last_cmd.get(n),
            fresh=bool(a['f']), pausable=True, **({'behavior': behavior} if 'behavior' in RobotState.__dataclass_fields__
                                                   else {}))
    return out


def open_loop(window, module, t0, t1, params=None, bays=None, until_first_cmd=False):
    """Feed the recorded (reconstructed) states to an arbiter from `module`; the plant is the recording itself.

    Valid as evidence only while the arbiter's commands match what the recorded arbiter did; with until_first_cmd the
    replay stops at the first pause/cancel/retreat/resume command (the point where a counterfactual starts).
    """
    bays = load_bays() if bays is None else bays
    kw = {'bays': bays} if 'bays' in module.ConflictArbiter.__init__.__code__.co_varnames else {}
    arb = module.ConflictArbiter(lambda xy, r: True, params or module.Params(), scan_clear_fn=lambda *a: False, **kw)
    events, cmds, last_cmd = [], [], {}
    t = t0
    while t <= t1 + 1e-9:
        states = reconstruct(window, t, module.RobotState, bays, last_cmd)
        for c in arb.step(t, states):
            if c['cmd'] == 'event':
                events.append(c['event'])
                continue
            cmds.append((round(t, 1), c))
            if c['cmd'] == 'pause':
                arb.on_pause_result(c['robot'], True)
            elif c['cmd'] == 'resume':
                arb.on_resume_result(c['robot'], True)
            elif c['cmd'] == 'cancel_goal':
                arb.on_cancel_result(c['robot'], True)
        if until_first_cmd and cmds:
            break
        t = round(t + DT, 3)
    return arb, events, cmds


def min_gap_to_future(window, mover, other, t_from, t_to):
    """Closest approach between `other`'s 3 m plan at t_from and every recorded position of `mover` in [t_from, t_to]."""
    rows = {r['t']: r['r'] for r in window['rows']}
    plan = rows[t_from][other]['path']
    pos = [rows[t][mover]['p'][:2] for t in sorted(rows) if t_from <= t <= t_to]
    return min(math.dist(p, q) for p in pos for q in plan)


# ---------------------------------------------------------------------------------------------------------------------
# Closed-loop reconstruction: the recorded configuration is the initial state, a kinematic plant reacts to commands
# ---------------------------------------------------------------------------------------------------------------------
def _along(route, s):
    """Point and tangent at arc length s of a polyline."""
    acc = 0.0
    for a, b in zip(route, route[1:]):
        ln = math.dist(a, b)
        if ln > 1e-9 and acc + ln >= s:
            f = (s - acc) / ln
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), ((b[0] - a[0]) / ln, (b[1] - a[1]) / ln)
        acc += ln
    a, b = route[-2], route[-1]
    ln = max(math.dist(a, b), 1e-9)
    return tuple(route[-1]), ((b[0] - a[0]) / ln, (b[1] - a[1]) / ln)


def _length(route):
    return sum(math.dist(a, b) for a, b in zip(route, route[1:]))


def _remaining(route, s):
    p, _ = _along(route, s)
    acc, out = 0.0, [p]
    for a, b in zip(route, route[1:]):
        acc += math.dist(a, b)
        if acc > s + 1e-6:
            out.append(tuple(b))
    return out if len(out) >= 2 else [p, p]


class Agent:
    """One robot of the kinematic plant.

    kind='goal': follows `route` at `speed` (reverse=True: drives backwards along it, as DWB did) while not paused.
    kind='script': goal-less robot replaying `script` = [(t, x, y, yaw, v, behaviour)] (the LCR never commands it);
    afterwards, if `then_route` is given, it receives a NavigateToPose goal at `then_t` and becomes kind='goal'.
    """

    def __init__(self, name, kind, pose, route=None, speed=0.3, reverse=False, script=None, then_route=None,
                 then_t=None, then_speed=0.3):
        self.name, self.kind, self.pose = name, kind, tuple(pose)
        self.route, self.speed, self.reverse = route, speed, reverse
        self.script, self.then_route, self.then_t, self.then_speed = script, then_route, then_t, then_speed
        self.initial_moving = False
        self.s, self.paused, self.goal_active, self.goal_n = 0.0, False, kind == 'goal', 1 if kind == 'goal' else 0
        self.v, self.behavior, self.cm, self.done = 0.0, None, 0, False
        self.retry_at, self.retreat = None, None
        self.travelled = 0.0
        self.cur, self.start_at = 0.0, 0.0


class ClosedLoop:
    """Minimal plant (pause reaches the robot 0.05 s after the command - the arbiter sends it one tick after deciding -,
    resume 0.4 s, Nav2 start 1.0 s then 0.5 m/s^2, instantaneous stop, cancel 0.3 s, Factory retry 1.0 s with
    the SAME route from the current pose). No DWB, no costmap, no Collision Monitor, no localisation error: the robots
    follow their polylines exactly. Evidence about arbitration logic only, never about physical safety."""

    PAUSE_LAT, RESUME_LAT, START_LAT, A_ACC = 0.05, 0.4, 1.0, 0.5

    def __init__(self, module, agents, t0, params=None, bays=None, retry_delay=1.0, max_retries=3, free_fn=None,
                 scan_clear_fn=None):
        self.m, self.t = module, t0
        self.agents = {a.name: a for a in agents}
        bays = load_bays() if bays is None else bays
        kw = {'bays': bays} if 'bays' in module.ConflictArbiter.__init__.__code__.co_varnames else {}
        self.arb = module.ConflictArbiter(free_fn or (lambda xy, r: True), params or module.Params(),
                                          scan_clear_fn=scan_clear_fn or (lambda *a: False), **kw)
        self.pending, self.events, self.cmds = [], [], []
        self.retry_delay, self.max_retries, self.retries = retry_delay, max_retries, {}
        self.min_gap = {}
        self.last_cmd = {}
        self.states = {}
        for a in agents:
            if a.kind == 'goal':
                a.cur = a.speed if a.initial_moving else 0.0
                a.start_at = t0 if a.initial_moving else t0 + self.START_LAT

    def _state(self, a):
        m = self.m
        has_beh = 'behavior' in m.RobotState.__dataclass_fields__
        moving = a.goal_active and not a.paused and not a.done and a.kind == 'goal'
        path = _remaining(a.route, a.s) if a.kind == 'goal' and a.goal_active else []
        st = m.RobotState(name=a.name, pose=a.pose, v=a.v, w=0.0, goal_active=a.goal_active,
                          goal_id=f'{a.name}_g{a.goal_n}' if a.goal_active else None, path=path, path_age=0.2,
                          cm_action=a.cm, cm_since=self.t if a.cm == 1 else None,
                          follow_path_active=moving, follow_path_executing=moving,
                          behavior_active=a.behavior is not None, last_nonzero_cmd_stamp=self.last_cmd.get(a.name),
                          fresh=True, pausable=True, **({'behavior': a.behavior} if has_beh else {}))
        return st

    def _move(self, a):
        if a.kind == 'script':
            rows = [r for r in a.script if r[0] <= self.t + 1e-9]
            if rows:
                t, x, y, yaw, v, beh = rows[-1]
                nxt = [r for r in a.script if r[0] > self.t + 1e-9]
                if nxt:
                    f = (self.t - t) / (nxt[0][0] - t)
                    x, y = x + f * (nxt[0][1] - x), y + f * (nxt[0][2] - y)
                a.pose, a.v, a.behavior = (x, y, yaw), v, beh
            if a.then_route and self.t >= a.then_t - 1e-9:
                a.kind, a.route, a.speed, a.s = 'goal', anchor(a.then_route, a.pose[:2]), a.then_speed, 0.0
                a.goal_active, a.goal_n, a.behavior, a.v = True, a.goal_n + 1, None, 0.0
                a.cur, a.start_at = 0.0, self.t + self.START_LAT
            return
        if a.retreat is not None:
            d, t_end = a.retreat
            if self.t >= t_end:
                x, y, yaw = a.pose
                a.pose = (x - d * math.cos(yaw), y - d * math.sin(yaw), yaw)
                a.retreat, a.behavior = None, None
                self.arb.on_retreat_result(a.name, True)
            return
        if not a.goal_active or a.paused or a.done or self.t < a.start_at - 1e-9:
            a.v, a.cur = 0.0, 0.0
            return
        a.cur = min(a.speed, a.cur + self.A_ACC * DT)
        a.s = min(_length(a.route), a.s + a.cur * DT)
        a.travelled += a.cur * DT
        p, (tx, ty) = _along(a.route, a.s)
        yaw = math.atan2(ty, tx) + (math.pi if a.reverse else 0.0)
        a.pose, a.v = (p[0], p[1], yaw), -a.cur if a.reverse else a.cur
        self.last_cmd[a.name] = self.t
        if a.s >= _length(a.route) - 1e-6:
            a.done, a.goal_active, a.v = True, False, 0.0

    def _apply(self, kind, name):
        a = self.agents[name]
        if kind == 'stop':
            a.paused, a.v = True, 0.0
        elif kind == 'go':
            a.paused, a.cur, a.start_at = False, 0.0, self.t
        elif kind == 'cancel':
            a.goal_active, a.paused, a.v = False, False, 0.0
            self.arb.on_cancel_result(name, True)
            n = self.retries.get(name, 0)
            if n < self.max_retries:                 # Factory runner: identical goal again from the same pose
                self.retries[name] = n + 1
                a.retry_at = self.t + self.retry_delay

    def step(self, n=1):
        for _ in range(n):
            self.t = round(self.t + DT, 3)
            for item in [i for i in self.pending if i[0] <= self.t + 1e-9]:
                self.pending.remove(item)
                self._apply(item[1], item[2])
            for a in self.agents.values():
                if a.retry_at is not None and self.t >= a.retry_at:
                    a.retry_at, a.goal_active, a.goal_n = None, True, a.goal_n + 1
                    a.route, a.s = [a.pose[:2]] + _remaining(a.route, a.s)[1:], 0.0
                    a.cur, a.start_at = 0.0, self.t + self.START_LAT
                self._move(a)
            self.states = {nm: self._state(a) for nm, a in self.agents.items()}
            names = sorted(self.agents)
            for i, x in enumerate(names):
                for y in names[i + 1:]:
                    d = math.dist(self.agents[x].pose[:2], self.agents[y].pose[:2])
                    k = (x, y)
                    self.min_gap[k] = min(self.min_gap.get(k, 1e9), d)
            for c in self.arb.step(self.t, self.states):
                if c['cmd'] == 'event':
                    self.events.append(c['event'])
                    continue
                self.cmds.append((self.t, c))
                r = c.get('robot')
                if c['cmd'] == 'pause':
                    self.arb.on_pause_result(r, True)
                    self.pending.append((self.t + self.PAUSE_LAT, 'stop', r))
                elif c['cmd'] == 'resume':
                    self.arb.on_resume_result(r, True)
                    self.pending.append((self.t + self.RESUME_LAT, 'go', r))
                elif c['cmd'] == 'cancel_goal':
                    if not any(p[1] == 'cancel' and p[2] == r for p in self.pending):
                        self.pending.append((self.t + 0.3, 'cancel', r))
                elif c['cmd'] == 'retreat':
                    self.agents[r].retreat = (c['d'], self.t + c['d'] / c['speed'])
                    self.agents[r].behavior = 'backup'

    def ev(self, name):
        return [e for e in self.events if e['event'] == name]

    def sent(self, kind, robot=None):
        return [c for _, c in self.cmds if c['cmd'] == kind and (robot is None or c.get('robot') == robot)]


def row(window, t):
    return next(r for r in window['rows'] if abs(r['t'] - t) < 0.05)['r']


def goal_agent(window, t, name, speed=None, reverse=None):
    """Goal robot at its recorded pose with its recorded (3 m, 0.5 m-subsampled) plan as the route."""
    r = row(window, t)[name]
    v = r['v']
    sp = abs(v) if speed is None and abs(v) > 0.05 else (speed or 0.3)
    a = Agent(name, 'goal', r['p'], route=anchor(r['path'], r['p'][:2]), speed=sp,
              reverse=(v < -0.05) if reverse is None else reverse)
    a.initial_moving = abs(v) > 0.05
    return a


def script_agent(window, name, t_from, t_to, bays, then_t=None, then_speed=0.3):
    """Goal-less robot replaying its recorded trajectory; the behaviour name is RECONSTRUCTED from v inside a bay."""
    script = []
    for r in window['rows']:
        if t_from - 1e-9 <= r['t'] <= t_to + 1e-9:
            q = r['r'][name]
            beh = None
            if in_bay(q['p'][:2], bays) is not None and abs(q['v']) > 0.02:
                beh = 'backup' if q['v'] < 0 else 'drive_on_heading'
            script.append((r['t'], q['p'][0], q['p'][1], q['p'][2], q['v'], beh))
    then_route = None
    if then_t is not None:
        q = row(window, then_t)[name]
        then_route = [tuple(q['p'][:2])] + [tuple(p) for p in q['path']]
    return Agent(name, 'script', script[0][1:4], script=script, then_route=then_route, then_t=then_t,
                 then_speed=then_speed)
