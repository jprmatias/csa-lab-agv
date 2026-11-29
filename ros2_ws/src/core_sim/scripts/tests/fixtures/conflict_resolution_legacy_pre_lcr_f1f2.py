"""NAV20 Local Conflict Resolver (LCR): pure logic, no rclpy imports.

Design: NAV20_DEADLOCK_SOLUTION.md (centralized LCR + Nav2 BT PauseResumeController).
Sections referenced below (4.x, 5, 6) are those of that document.

Safety stance implemented here:
  * a robot is only 'stopped' when V(X) holds (never because a service answered);
  * a held robot is only resumed when S(X) holds on 2 consecutive ticks with fresh data -
    NEVER because of a timeout, stale data, an exhausted retry budget or a cap;
  * every episode is bounded: it ends in a verified resume or in TERMINATED (goal cancelled, robot stopped,
    explicit event);
  * the acyclic wait-for property is a property of the arbitration only, not a proof of physical liveness.
"""
from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------------------------------
# Goal status helpers and verified stop V(X)
# ---------------------------------------------------------------------------------------------------
STATUS_ACCEPTED, STATUS_EXECUTING, STATUS_CANCELING = 1, 2, 3
ACTIVE_STATUSES = (STATUS_ACCEPTED, STATUS_EXECUTING, STATUS_CANCELING)

T_VERIFY = 1.0
T_VERIFY_MAX = 3.0
CMD_GRACE = 0.3
CMD_V_EPS, CMD_W_EPS = 0.01, 0.02
ODOM_V_EPS, ODOM_W_EPS = 0.02, 0.05

CM_DO_NOTHING, CM_STOP, CM_SLOWDOWN, CM_APPROACH, CM_LIMIT = 0, 1, 2, 3, 4


def goal_active(statuses) -> bool:
    return any(s in ACTIVE_STATUSES for s in statuses)


def executing(statuses) -> bool:
    return STATUS_EXECUTING in statuses


class StopVerifier:
    """V(X): ALL of the following hold continuously for T_VERIFY, deadline T_VERIFY_MAX after the request:

    (a) follow_path has no goal ACCEPTED/EXECUTING/CANCELING;
    (b) no spin/backup/drive_on_heading/wait goal is active (except an LCR-issued retreat);
    (c) no cmd_vel_nav with |v|>0.01 or |w|>0.02 stamped later than t_request + 0.3 s;
    (d) |v_odom| < 0.02 and |w_odom| < 0.05.
    The pause service response is deliberately NOT an input.
    """

    def __init__(self, t_request: float, allow_behavior: bool = False,
                 t_verify: float = T_VERIFY, t_verify_max: float = T_VERIFY_MAX):
        self.t_request = t_request
        self.allow_behavior = allow_behavior
        self.t_verify, self.t_verify_max = t_verify, t_verify_max
        self.since = None
        self.verified_at = None
        self.failed = False
        self.last_reasons: list[str] = []

    @staticmethod
    def conditions(*, follow_path_active, behavior_active, last_nonzero_cmd_stamp, v_odom, w_odom,
                   t_request, allow_behavior=False):
        bad = []
        if follow_path_active:
            bad.append('a')
        if behavior_active and not allow_behavior:
            bad.append('b')
        if last_nonzero_cmd_stamp is not None and last_nonzero_cmd_stamp > t_request + CMD_GRACE:
            bad.append('c')
        if v_odom is None or w_odom is None or abs(v_odom) >= ODOM_V_EPS or abs(w_odom) >= ODOM_W_EPS:
            bad.append('d')
        return bad

    def update(self, now: float, **obs) -> str:
        """Returns 'verified', 'pending' or 'failed' (deadline passed without verification)."""
        if self.verified_at is not None:
            return 'verified'
        bad = self.conditions(t_request=self.t_request, allow_behavior=self.allow_behavior, **obs)
        self.last_reasons = bad
        if bad:
            self.since = None
        elif self.since is None:
            self.since = now
        if self.since is not None and now - self.since >= self.t_verify:
            self.verified_at = now
            return 'verified'
        if now - self.t_request > self.t_verify_max:
            self.failed = True
            return 'failed'
        return 'pending'


# ---------------------------------------------------------------------------------------------------
# Parameters (all derived in section 4.3 / 4.5, none tuned)
# ---------------------------------------------------------------------------------------------------
@dataclass
class Params:
    W: float = 0.90            # conflict / clearance radius
    TAU: float = 1.0           # padding (s) added to the arrival windows before they are tested for overlap
    L: float = 3.0             # prediction path length (m)
    L_ADM: float = 6.0         # admissibility path length (m)
    T_H: float = 6.0           # prediction horizon (s)
    N_PERSIST: int = 2
    PREFILTER: float = 6.0
    # Arrival-time WINDOWS (N=5 gate evidence): a robot reaches a path point at s metres no earlier than s/V_HI (plant
    # cap, F2) and no later than s/V_LO. V_LO = DWB's reverse speed |min_vel_x| = 0.12 observed for 10-30 s stretches
    # (reversing towards a goal whose heading points away), rounded down. The old point estimate with a 0.30 m/s floor
    # released a yielder 2.5x too early behind a robot that was reversing at 0.12 m/s.
    V_HI: float = 0.46
    V_LO: float = 0.10
    COOLDOWN_IMMINENT: float = 4.0   # the post-resume cooldown never hides a conflict expected within this many seconds
    V_EXP_MIN: float = 0.30    # speed floor of the EXPECTED arrival (FCFS ordering, reports); the window uses V_LO
    T_LAT: float = 0.5
    A_DEC: float = 0.8
    STOP_MARGIN: float = 0.10
    DELTA: float = 0.75        # FCFS tie window (s)
    W_REL: float = 1.10        # release hysteresis
    PLAN_STALE: float = 3.0
    T_HOLD_MIN: float = 1.0
    T_STUCK: float = 6.0
    STUCK_MOVE: float = 0.30
    STUCK_DIST: float = 2.0
    T_ABS: float = 45.0
    T_JOINT: float = 10.0
    COOLDOWN: float = 5.0
    EPISODES_PER_PAIR: int = 3
    YIELDS_PER_GOAL: int = 6
    RETREATS_PER_GOAL: int = 2
    RETREAT_D: tuple = (0.60, 0.40, 0.25)
    RETREAT_SPEED: float = 0.08
    RETREAT_CLEAR_OTHER: float = 0.80
    RETREAT_DOCK_CLEAR: float = 0.95
    FREE_R_STOP: float = 0.30      # static-map clearance at a stop point / retreat end
    FREE_R_BYPASS: float = 0.35
    OTHER_CLEAR_STOP: float = 0.80
    BYPASS_OFFSETS: tuple = (0.0, 0.2, 0.4)
    RESUME_RETRIES: int = 5
    R_VERIFY: float = 3.0
    S_TICKS: int = 2
    CMLOCK_T: float = 2.0
    CMLOCK_DIST: float = 0.70
    S_NEIGHBOURS: float = 6.0
    # Parked robot (completed its goal, stationary) closer than W to a yielder: the yielder may be released only if
    # (1) both poses are fresh, (2) a geometric bypass exists (room_to_pass) and (3) a FRESH Nav2 ComputePathToPose
    # result for the yielder exists, succeeded and keeps >= PASS_CLEAR from the parked robot (it sees the costmap).
    V_PARKED: float = 0.03
    W_PARKED: float = 0.05
    PASS_CLEAR: float = 0.60
    BYPASS_FRESH: float = 3.0
    BYPASS_QUERY_PERIOD: float = 1.5
    ANGLE_MIN_DEG: float = 30.0
    TERMINAL_ACTION: str = 'cancel'   # 'cancel' (goal cancelled, explicit outcome) | 'hold' (goal stays EXECUTING, paused)


# modes
FREE, PAUSING, YIELDING, RESUMING = 'FREE', 'PAUSING', 'YIELDING', 'RESUMING'
RETREATING, JOINT_HOLD, TERMINATING, TERMINATED = 'RETREATING', 'JOINT_HOLD', 'TERMINATING', 'TERMINATED'
# Robots the LCR is responsible for keeping stopped (used by S rule 3 and the crash watchdog snapshot).
STOPPED_MODES = (PAUSING, YIELDING, RETREATING, JOINT_HOLD, TERMINATING, TERMINATED)
SNAPSHOT_MODES = (PAUSING, YIELDING, RESUMING, RETREATING, JOINT_HOLD, TERMINATING)


@dataclass
class RobotState:
    name: str
    pose: tuple                       # (x, y, yaw) map frame
    v: float = 0.0
    w: float = 0.0
    goal_active: bool = False         # NavigateToPose goal ACCEPTED/EXECUTING
    goal_id: str | None = None
    path: list = field(default_factory=list)   # latest /plan as [(x, y), ...]
    path_age: float = 0.0             # s of sim time since the plan was received
    cm_action: int = CM_DO_NOTHING
    cm_since: float | None = None
    follow_path_active: bool = False
    follow_path_executing: bool = False
    behavior_active: bool = False
    last_nonzero_cmd_stamp: float | None = None
    fresh: bool = True
    pausable: bool = True
    # newest Nav2 planner query for this robot: (age_s, ok, min_clearance_to_parked_m, parked_robot_name) or None
    bypass: tuple | None = None

    @property
    def rank(self) -> int:
        return int(self.name[-2:])

    @property
    def xy(self):
        return self.pose[0], self.pose[1]


# ---------------------------------------------------------------------------------------------------
# Geometry / prediction
# ---------------------------------------------------------------------------------------------------
def resample_path(points, step=0.10):
    """Polyline -> list of (x, y, s, tx, ty) every `step` metres of arc length."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    out = []
    if not pts:
        return out
    if len(pts) == 1:
        return [(pts[0][0], pts[0][1], 0.0, 1.0, 0.0)]
    seg_len = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total = sum(seg_len)
    if total < 1e-6:
        return [(pts[0][0], pts[0][1], 0.0, 1.0, 0.0)]
    s, i, acc = 0.0, 0, 0.0
    while s <= total + 1e-9:
        while i < len(seg_len) - 1 and acc + seg_len[i] < s - 1e-12:
            acc += seg_len[i]
            i += 1
        ln = seg_len[i]
        f = 0.0 if ln < 1e-9 else min(1.0, max(0.0, (s - acc) / ln))
        x = pts[i][0] + f * (pts[i + 1][0] - pts[i][0])
        y = pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
        tx, ty = ((pts[i + 1][0] - pts[i][0]) / ln, (pts[i + 1][1] - pts[i][1]) / ln) if ln > 1e-9 else (1.0, 0.0)
        out.append((x, y, s, tx, ty))
        s += step
    if total - (out[-1][2]) > 0.02:
        x, y = pts[-1]
        out.append((x, y, total, out[-1][3], out[-1][4]))
    return out


def forward_path(st: RobotState, length: float, p: Params, keep_plan: bool = False):
    """Resampled path from the robot's projection forward, truncated to `length` metres.

    Entries are (x, y, s, tx, ty) with s counted from the projection. Plan older than PLAN_STALE and robot
    moving (and not 'keep_plan'): straight line along the heading for min(length, |v|*T_H). No plan and not moving:
    a single point. A held robot keeps its last plan (keep_plan=True).
    """
    x, y, yaw = st.pose
    plan_ok = len(st.path) >= 2 and (keep_plan or st.path_age <= p.PLAN_STALE)
    if plan_ok:
        res = resample_path(st.path, 0.10)
        best, bd = 0, 1e9
        for i, e in enumerate(res):
            d = math.hypot(e[0] - x, e[1] - y)
            if d < bd:
                best, bd = i, d
        s0 = res[best][2]
        out = [(e[0], e[1], e[2] - s0, e[3], e[4]) for e in res[best:] if e[2] - s0 <= length + 1e-9]
        if out:
            return out
    moving = abs(st.v) > 0.05
    ln = min(length, max(abs(st.v) * p.T_H, 0.5)) if moving else 0.0
    tx, ty = math.cos(yaw), math.sin(yaw)
    if ln <= 0.0:
        return [(x, y, 0.0, tx, ty)]
    n = max(1, int(ln / 0.10))
    return [(x + tx * 0.1 * k, y + ty * 0.1 * k, 0.1 * k, tx, ty) for k in range(n + 1)]


def predict(st: RobotState, p: Params, keep_plan: bool = False):
    """[(x, y, t_exp, tx, ty, t_lo, t_hi)] for the first L metres.

    t_exp = s / clamp(|v|, V_EXP_MIN, V_HI) is the expected arrival (used for FCFS ordering and reporting);
    [t_lo, t_hi] = [s / V_HI, s / V_LO] is the window in which the robot may arrive. Points whose EARLIEST arrival
    t_lo is beyond the horizon T_H are dropped.
    """
    sp = min(p.V_HI, max(p.V_EXP_MIN, abs(st.v)))
    out = []
    for (x, y, s, tx, ty) in forward_path(st, p.L, p, keep_plan):
        t_lo = s / p.V_HI
        if t_lo > p.T_H:
            break
        out.append((x, y, s / sp, tx, ty, t_lo, s / p.V_LO if p.V_LO > 0 else math.inf))
    return out


@dataclass
class Conflict:
    a: str
    b: str
    point: tuple
    t_a: float
    t_b: float
    dist: float


def pair_key(a, b):
    return (a, b) if a < b else (b, a)


def detect_conflict(a: RobotState, b: RobotState, p: Params, w: float | None = None,
                    keep_a: bool = False, keep_b: bool = False):
    """Section 4.3 (arrival WINDOWS instead of point times). None if no conflict.

    Conflict iff some path points of a and b are closer than w, their tangents differ by >= 30 deg (same-direction
    following is left to DWB) and the arrival windows overlap within the TAU padding. Reported times are the expected
    arrivals t_exp.
    """
    w = p.W if w is None else w
    if math.dist(a.xy, b.xy) > p.PREFILTER:
        return None
    pa, pb = predict(a, p, keep_a), predict(b, p, keep_b)
    cos_min = math.cos(math.radians(p.ANGLE_MIN_DEG))
    best = None
    for (ax, ay, ta, atx, aty, a_lo, a_hi) in pa:
        for (bx, by, tb, btx, bty, b_lo, b_hi) in pb:
            d = math.hypot(ax - bx, ay - by)
            if d >= w:
                continue
            if atx * btx + aty * bty > cos_min:
                continue
            if max(a_lo, b_lo) > min(a_hi, b_hi) + p.TAU:      # windows do not overlap: no conflict
                continue
            key = (max(ta, tb), d)
            if best is None or key < best[0]:
                best = (key, Conflict(a.name, b.name, ((ax + bx) / 2, (ay + by) / 2), ta, tb, d))
    return None if best is None else best[1]


def stop_point(x: RobotState, p: Params, keep_plan: bool = False):
    """Predicted position where X is stopped if paused now: |v|*t_lat + v^2/(2 a_dec) + margin along its path."""
    v = abs(x.v)
    if v < 0.05:
        return x.xy
    d_stop = v * p.T_LAT + v * v / (2 * p.A_DEC) + p.STOP_MARGIN
    path = forward_path(x, max(p.L_ADM, d_stop + 0.5), p, keep_plan)
    pt = path[-1]
    for e in path:
        if e[2] >= d_stop:
            pt = e
            break
    return pt[0], pt[1]


def _poly_free(free_fn, pts, radius, spacing=0.12):
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        n = max(1, int(math.dist(a, b) / spacing))
        for k in range(n + 1):
            f = k / n
            if not free_fn((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), radius):
                return False
    return True


def room_to_pass(sigma, mover: RobotState, states: dict, free_fn, p: Params, keep_plan: bool = False,
                 exclude=()):
    """Can `mover` get past a stationary robot centred at `sigma`?  -> ('a'|'b'|None).

    (a) the mover's own path (first L_ADM m) stays >= W from sigma, or
    (b) a bypass exists: passing centre c = p* + (lambda +/- o) n is free (r=0.35), >= W from every other robot, and
        the polyline p*-1m -> c -> p*+1m is free (r=0.35).
    """
    path = forward_path(mover, p.L_ADM, p, keep_plan)
    d_min, idx = 1e9, 0
    for i, e in enumerate(path):
        d = math.hypot(e[0] - sigma[0], e[1] - sigma[1])
        if d < d_min:
            d_min, idx = d, i
    if d_min >= p.W:
        return 'a'
    pstar = path[idx]
    tx, ty = pstar[3], pstar[4]
    nx, ny = -ty, tx
    lam = (sigma[0] - pstar[0]) * nx + (sigma[1] - pstar[1]) * ny
    s_star = pstar[2]
    before = next((e for e in path if e[2] >= s_star - 1.0), path[0])
    after = next((e for e in path if e[2] >= s_star + 1.0), path[-1])
    others = [s for n_, s in states.items() if n_ != mover.name and n_ not in exclude]
    for side in (1, -1):
        for o in p.BYPASS_OFFSETS:
            off = lam + side * (p.W + o)
            c = (pstar[0] + off * nx, pstar[1] + off * ny)
            if not free_fn(c, p.FREE_R_BYPASS):
                continue
            if any(math.dist(c, s.xy) < p.W for s in others):
                continue
            if _poly_free(free_fn, [(before[0], before[1]), c, (after[0], after[1])], p.FREE_R_BYPASS):
                return 'b'
    return None


def admissible(x: RobotState, o: RobotState, states: dict, free_fn, p: Params):
    """Adm(X; O): X's predicted stop position sigma permits O to pass. Returns (ok, sigma, how)."""
    sigma = stop_point(x, p)
    if not free_fn(sigma, p.FREE_R_STOP):
        return False, sigma, 'sigma_not_free'
    if math.dist(sigma, o.xy) < p.W:
        return False, sigma, 'sigma_near_other'
    for r in states.values():
        if r.name not in (x.name, o.name) and math.dist(sigma, r.xy) < p.OTHER_CLEAR_STOP:
            return False, sigma, 'sigma_near_third'
    how = room_to_pass(sigma, o, states, free_fn, p, exclude=(x.name,))
    if how is None:
        return False, sigma, 'no_room_to_pass'
    return True, sigma, how


def select_retreat(r: RobotState, o: RobotState, states: dict, free_fn, scan_clear_fn, protected_fn, p: Params,
                   why: list | None = None):
    """Pick a BackUp distance for robot r (section 4.6). Returns the distance or None."""
    x, y, yaw = r.pose
    ux, uy = -math.cos(yaw), -math.sin(yaw)
    for d in p.RETREAT_D:
        end = (x + d * ux, y + d * uy)
        n = max(1, int(d / 0.12))
        seg = [(x + d * k / n * ux, y + d * k / n * uy) for k in range(n + 1)]
        def reject(reason, d=d):
            if why is not None:
                why.append((d, reason))
        if not all(free_fn(q, p.FREE_R_STOP) for q in seg[1:]):      # the robot's own pose is occupied by definition
            reject('map_not_free')
            continue
        others = [s for s in states.values() if s.name != r.name]
        if any(math.dist(end, s.xy) < p.RETREAT_CLEAR_OTHER for s in others):
            reject('end_near_other')
            continue
        if room_to_pass(end, o, states, free_fn, p, exclude=(r.name,)) is None:
            reject('no_room_to_pass')
            continue
        ok = True
        for s in others:
            dist = [math.dist(q, s.xy) for q in seg]
            if any(dist[i + 1] < dist[i] - 0.01 for i in range(len(dist) - 1)):
                ok = False
                break
        if not ok:
            reject('moves_toward_other')
            continue
        if scan_clear_fn is not None and not scan_clear_fn(r.name, r.pose, end):
            reject('scan_not_clear')
            continue
        if protected_fn is not None and protected_fn(end):
            reject('protected_dock')
            continue
        return d
    return None


# ---------------------------------------------------------------------------------------------------
# Arbiter + state machine
# ---------------------------------------------------------------------------------------------------
class Rec:
    """Per-robot LCR record."""

    def __init__(self):
        self.mode = FREE
        self.goal_id = None
        self.since = 0.0
        self.peer = None
        self.pref = None              # preferred yielder of the pair (JOINT_HOLD)
        self.after = YIELDING          # mode entered when V(X) holds
        self.t_request = None
        self.verifier = None
        self.reissue = True
        self.pause_attempts = 0
        self.hold_start = None         # episode clock (T_HOLD_MIN, T_STUCK, T_ABS count from here)
        self.joint_start = None
        self.retreat_used = False      # in the current episode
        self.last_bypass_query = -1e9
        self.diag_done = False
        self.retreats_goal = 0
        self.retreat_d = None
        self.resume_attempts = 0
        self.resume_ok_at = None
        self.resume_pending = False
        self.s_ticks = 0
        self.s_reason = None
        self.reason = None
        self.cancel_ok = False
        self.t_cancel = None
        self.unpausable = set()
        self.yields_goal = 0
        self.last_cancel_log = -1e9


class ConflictArbiter:
    def __init__(self, free_fn, p: Params | None = None, scan_clear_fn=None, protected_fn=None,
                 inject_unsafe=()):
        self.p = p or Params()
        self.free_fn, self.scan_clear_fn, self.protected_fn = free_fn, scan_clear_fn, protected_fn
        self.inject_unsafe = set(inject_unsafe)
        self.rec: dict[str, Rec] = {}
        self.persist: dict[tuple, tuple] = {}      # pair -> (count, Conflict)
        self.cooldown: dict[tuple, float] = {}
        self.episodes: dict[tuple, int] = {}
        self.edges: dict[str, str] = {}            # wait-for graph: yielder -> priority robot
        self.hist: dict[str, deque] = {}
        self.now = 0.0
        self.states: dict[str, RobotState] = {}
        self.counts = dict(episodes=0, role_swaps=0, no_safe_stop=0, cm_locks=0, terminated=0,
                           pause_ineffective=0, resume_ineffective=0, retreats=0)

    # ---------------------------------------------------------------- helpers
    def _rec(self, name):
        return self.rec.setdefault(name, Rec())

    def _ev(self, cmds, event, **kw):
        d = dict(event=event, t=round(self.now, 2), **kw)
        cmds.append(dict(cmd='event', event=d))

    def _set(self, rec, mode, **kw):
        rec.mode, rec.since = mode, self.now
        for k, v in kw.items():
            setattr(rec, k, v)

    def _obs(self, st: RobotState):
        return dict(follow_path_active=st.follow_path_active, behavior_active=st.behavior_active,
                    last_nonzero_cmd_stamp=st.last_nonzero_cmd_stamp,
                    v_odom=st.v if st.fresh else None, w_odom=st.w if st.fresh else None)

    def _pausable(self, st, rec):
        return st.pausable and st.goal_id not in rec.unpausable and st.fresh

    def held_names(self):
        return [n for n, r in self.rec.items() if r.mode in STOPPED_MODES]

    def _release_edges(self, name):
        self.edges.pop(name, None)

    def _moved(self, name, window):
        h = self.hist.get(name)
        if not h or h[-1][0] - h[0][0] < window * 0.8:
            return None
        t_end = h[-1][0]
        old = next((e for e in h if e[0] >= t_end - window), h[0])
        return math.dist((old[1], old[2]), (h[-1][1], h[-1][2]))

    # ---------------------------------------------------------------- callbacks
    def on_pause_result(self, name, ok):
        rec = self._rec(name)
        if rec.mode == PAUSING and not ok and rec.pause_attempts < 2:
            rec.pause_attempts += 1
            rec.reissue = True   # retried once; V(X) and its deadline are unaffected

    def on_resume_result(self, name, ok):
        rec = self._rec(name)
        if rec.mode != RESUMING:
            return
        rec.resume_pending = False
        if ok:
            rec.resume_ok_at = self.now
        else:
            rec.resume_ok_at = None

    def on_retreat_result(self, name, success):
        rec = self._rec(name)
        if rec.mode != RETREATING:
            return
        # always re-verify the stop (retreat ended, was cancelled, or failed): V(X) with no behaviour active
        nxt = rec.after if rec.peer is not None else YIELDING
        self._set(rec, PAUSING, reissue=False, t_request=self.now, verifier=StopVerifier(self.now),
                  after=nxt, reason='retreat_ok' if success else 'retreat_failed')

    def on_cancel_result(self, name, ok):
        rec = self._rec(name)
        if rec.mode == TERMINATING and ok and not rec.cancel_ok:
            rec.cancel_ok = True
            rec.t_cancel = self.now
            rec.verifier = StopVerifier(self.now)

    # ---------------------------------------------------------------- S(X)
    def is_parked(self, o):
        """Goal completed (no active NavigateToPose goal), no behavior running, stationary, fresh pose."""
        p = self.p
        return (o.fresh and not o.goal_active and not o.behavior_active and abs(o.v) < p.V_PARKED
                and abs(o.w) < p.W_PARKED)

    def safe_to_resume(self, name):
        """Section 4.5 S(X), single-tick evaluation. Returns (ok, reason)."""
        p, st = self.p, self.states[name]
        if name in self.inject_unsafe:
            return False, 'injected_unsafe'
        if not st.fresh:
            return False, 'stale_self'
        for o in self.states.values():
            if o.name != name and math.dist(o.xy, st.xy) <= p.S_NEIGHBOURS and not o.fresh:
                return False, 'stale_neighbour'
        for o in self.states.values():
            if o.name == name:
                continue
            ro = self._rec(o.name)
            if ro.mode == FREE and o.goal_active and o.fresh:
                # Release check: NO lower bound on the neighbour's speed (V_LO = 0). A robot that dithers, turns in place or
                # reverses very slowly (observed with DWB) can still be in the crossing when the yielder arrives; the
                # yielder therefore waits until the neighbour's predicted path no longer crosses its own.
                if detect_conflict(st, o, dataclasses.replace(p, V_LO=0.0), w=p.W_REL, keep_a=True) is not None:
                    return False, f'conflict_with_{o.name}'
        plan3 = forward_path(st, p.L, p, keep_plan=True)
        for h in self.held_names():
            if h == name or h not in self.states:
                continue
            hs = self.states[h]
            if any(math.hypot(e[0] - hs.pose[0], e[1] - hs.pose[1]) < p.W for e in plan3):
                if room_to_pass(hs.xy, st, self.states, self.free_fn, p, keep_plan=True, exclude=(h,)) is None:
                    return False, f'plan_through_held_{h}'
        if st.cm_action == CM_STOP:
            return False, 'cm_stop'
        for o in self.states.values():
            if o.name == name or math.dist(o.xy, st.xy) >= p.W:
                continue
            if not self.is_parked(o):
                return False, f'peer_within_W_{o.name}'
            # A parked robot is a physical obstacle, not an indefinitely active priority conflict.
            if not o.fresh:
                return False, f'stale_parked_{o.name}'
            if room_to_pass(o.xy, st, self.states, self.free_fn, p, keep_plan=True, exclude=(o.name,)) is None:
                return False, f'parked_no_bypass_{o.name}'
            bp = st.bypass
            if bp is None or bp[3] != o.name or bp[0] > p.BYPASS_FRESH:
                return False, f'bypass_pending_{o.name}'
            if not bp[1]:
                return False, f'parked_planner_no_path_{o.name}'
            if bp[2] < p.PASS_CLEAR:
                return False, f'parked_planner_path_too_close_{o.name}'
        if self._rec(name).mode == RETREATING:
            return False, 'retreat_running'
        return True, None

    # ---------------------------------------------------------------- step
    def step(self, now, states: dict):
        cmds = []
        self.now, self.states = now, states
        for n, st in states.items():
            self._rec(n)
            h = self.hist.setdefault(n, deque())
            h.append((now, st.pose[0], st.pose[1]))
            while h and now - h[0][0] > 8.0:
                h.popleft()
        for n in sorted(states):
            self._goal_check(n, cmds)
        for n in sorted(states):
            self._run_mode(n, cmds)
        self._joint_pairs(cmds)
        self._detect_and_arbitrate(cmds)
        self._cm_lock(cmds)
        return cmds

    # ---------------------------------------------------------------- goal changes
    def _goal_check(self, name, cmds):
        st, rec = self.states[name], self._rec(name)
        if st.goal_active and st.goal_id != rec.goal_id:
            if rec.mode != FREE:
                if rec.mode == RETREATING:
                    cmds.append(dict(cmd='cancel_retreat', robot=name))
                self._ev(cmds, 'goal_changed', robot=name, old=rec.mode)
                self._set(rec, FREE, peer=None)
                self._release_edges(name)
            rec.goal_id = st.goal_id
            rec.yields_goal = 0
            rec.retreats_goal = 0
            rec.retreat_used = False
            return
        if rec.mode in (PAUSING, YIELDING, JOINT_HOLD, RETREATING, RESUMING) and not st.goal_active:
            if rec.mode == RETREATING:
                cmds.append(dict(cmd='cancel_retreat', robot=name))
            self._ev(cmds, 'goal_ended', robot=name, was=rec.mode)
            self._set(rec, FREE, peer=None)
            self._release_edges(name)

    # ---------------------------------------------------------------- per-mode rules
    def _run_mode(self, name, cmds):
        rec, st, p = self._rec(name), self.states[name], self.p
        if rec.mode == PAUSING:
            if rec.reissue:
                rec.reissue = False
                cmds.append(dict(cmd='pause', robot=name))
            res = rec.verifier.update(self.now, **self._obs(st))
            if res == 'verified':
                if rec.hold_start is None:
                    rec.hold_start = self.now
                self._ev(cmds, 'paused', robot=name, peer=rec.peer, verify_s=round(self.now - rec.t_request, 2),
                         after=rec.after)
                self._set(rec, rec.after)
                rec.s_ticks = 0
            elif res == 'failed':
                self.counts['pause_ineffective'] += 1
                self._ev(cmds, 'pause_ineffective', robot=name, reasons=list(rec.verifier.last_reasons))
                rec.unpausable.add(st.goal_id)
                self._to_terminating(name, 'pause_ineffective', cmds)
        elif rec.mode == YIELDING:
            self._yielding(name, cmds)
        elif rec.mode == RESUMING:
            self._resuming(name, cmds)
        elif rec.mode == TERMINATING:
            self._terminating(name, cmds)

    def _to_terminating(self, name, reason, cmds):
        rec = self._rec(name)
        self._set(rec, TERMINATING, reason=reason, cancel_ok=False, verifier=None)
        self._release_edges(name)
        if self.p.TERMINAL_ACTION == 'hold':       # leave the goal EXECUTING and paused; the client decides
            rec.cancel_ok, rec.t_cancel, rec.verifier = True, self.now, StopVerifier(self.now)
            return
        cmds.append(dict(cmd='cancel_goal', robot=name, goal_id=rec.goal_id))

    def _yielding(self, name, cmds):
        rec, st, p = self._rec(name), self.states[name], self.p
        hold = self.now - rec.hold_start
        ok, why = self.safe_to_resume(name)
        rec.s_ticks = rec.s_ticks + 1 if ok else 0
        if why and why.startswith('bypass_pending_') and self.now - rec.last_bypass_query >= p.BYPASS_QUERY_PERIOD:
            rec.last_bypass_query = self.now
            cmds.append(dict(cmd='bypass_query', robot=name, around=why[len('bypass_pending_'):]))
        if why != rec.s_reason:            # evidence for long holds: log every change of the blocking S(X) reason
            self._ev(cmds, 'hold_reason', robot=name, why=why, hold_s=round(hold, 1))
        rec.s_reason = why
        if hold >= p.T_HOLD_MIN and rec.s_ticks >= p.S_TICKS:
            self._ev(cmds, 'resolved', robot=name, peer=rec.peer, hold_s=round(hold, 2))
            self._set(rec, RESUMING, resume_attempts=1, resume_ok_at=None, resume_pending=True)
            cmds.append(dict(cmd='resume', robot=name))
            return
        if hold >= p.T_ABS and not ok:
            reason = 'unresolved_stale' if why in ('stale_self', 'stale_neighbour') else 'unresolved_timeout'
            if rec.reason == 'cm_lock':
                reason = 'unresolved_cm_lock'
            self._ev(cmds, 'abs_timeout', robot=name, why=why, hold_s=round(hold, 1))
            self._to_terminating(name, reason, cmds)
            return
        peer = self.states.get(rec.peer)
        if (hold >= p.T_STUCK and not rec.retreat_used and rec.retreats_goal < p.RETREATS_PER_GOAL
                and peer is not None and self._rec(rec.peer).mode == FREE
                and math.dist(peer.xy, st.xy) < p.STUCK_DIST):
            moved = self._moved(rec.peer, p.T_STUCK)
            if moved is not None and moved < p.STUCK_MOVE:
                rec.retreat_used = True
                d = select_retreat(st, peer, self.states, self.free_fn, self.scan_clear_fn, self.protected_fn, p)
                if d is None:
                    self._ev(cmds, 'retreat_infeasible', robot=name, peer=rec.peer)
                else:
                    rec.retreats_goal += 1
                    self.counts['retreats'] += 1
                    self._set(rec, RETREATING, retreat_d=d, after=YIELDING)
                    self._ev(cmds, 'retreat', robot=name, peer=rec.peer, d=d)
                    cmds.append(dict(cmd='retreat', robot=name, d=d, speed=p.RETREAT_SPEED))

    def _resuming(self, name, cmds):
        rec, st, p = self._rec(name), self.states[name], self.p
        if st.follow_path_executing or not st.goal_active:
            self._ev(cmds, 'resumed', robot=name, attempts=rec.resume_attempts)
            for o in self.rec:
                if o != name:
                    self.cooldown[pair_key(name, o)] = max(self.cooldown.get(pair_key(name, o), 0), self.now + p.COOLDOWN)
            self._set(rec, FREE, peer=None)
            self._release_edges(name)
            return
        if rec.resume_ok_at is not None and self.now - rec.resume_ok_at > p.R_VERIFY:
            rec.resume_ok_at = None      # call accepted but no effect: count it as an attempt
            self._retry_resume(name, cmds)
        elif rec.resume_ok_at is None and not rec.resume_pending:
            self._retry_resume(name, cmds)

    def _retry_resume(self, name, cmds):
        rec = self._rec(name)
        if rec.resume_attempts >= self.p.RESUME_RETRIES:
            self.counts['resume_ineffective'] += 1
            self._ev(cmds, 'resume_ineffective', robot=name, attempts=rec.resume_attempts)
            self._to_terminating(name, 'resume_ineffective', cmds)
            return
        rec.resume_attempts += 1
        rec.resume_pending = True
        cmds.append(dict(cmd='resume', robot=name))

    def _terminating(self, name, cmds):
        rec, st = self._rec(name), self.states[name]
        if not rec.cancel_ok:
            if not st.goal_active:         # already ended (client cancel / finished)
                rec.cancel_ok, rec.t_cancel, rec.verifier = True, self.now, StopVerifier(self.now)
            else:
                cmds.append(dict(cmd='cancel_goal', robot=name, goal_id=rec.goal_id))
                if self.now - rec.last_cancel_log > 10.0:
                    rec.last_cancel_log = self.now
                    self._ev(cmds, 'terminate_cancel_pending', robot=name)
                return
        res = rec.verifier.update(self.now, **self._obs(st))
        if res == 'verified':
            self.counts['terminated'] += 1
            self._ev(cmds, 'terminated', robot=name, reason=rec.reason, peer=rec.peer, goal_id=rec.goal_id)
            self._set(rec, TERMINATED)

    # ---------------------------------------------------------------- JOINT_HOLD
    def _joint_pairs(self, cmds):
        p = self.p
        done = set()
        for name in sorted(self.rec):
            rec = self.rec[name]
            if rec.mode != JOINT_HOLD or name in done:
                continue
            peer = rec.peer
            pr = self.rec.get(peer)
            if pr is None or pr.mode not in (JOINT_HOLD, PAUSING, RETREATING) or pr.peer != name:
                # partner left the joint episode (terminated, goal ended...): normal YIELDING rules from now on
                self._set(rec, YIELDING)
                continue
            if pr.mode != JOINT_HOLD:
                continue
            done.update((name, peer))
            t0 = rec.joint_start if rec.joint_start is not None else rec.hold_start
            emit_diag = self.now - rec.hold_start >= 3.0
            if self.now - rec.hold_start >= p.T_ABS or self.now - t0 >= p.T_JOINT:
                for n in (name, peer):
                    self._ev(cmds, 'joint_unresolved', robot=n)
                    self._to_terminating(n, 'unresolved_no_safe_stop', cmds)
                continue
            order = [rec.pref, peer if rec.pref == name else name]
            for r_name in order:
                o_name = peer if r_name == name else name
                rr = self.rec[r_name]
                if rr.retreat_used or rr.retreats_goal >= p.RETREATS_PER_GOAL:
                    continue
                why = []
                d = select_retreat(self.states[r_name], self.states[o_name], self.states, self.free_fn,
                                   self.scan_clear_fn, self.protected_fn, p, why=why)
                if d is None:
                    if emit_diag and not rr.diag_done:
                        self._ev(cmds, 'joint_retreat_diag', robot=r_name, peer=o_name,
                                 reasons=[f'{dd}:{rw}' for dd, rw in why],
                                 retreat_used=rr.retreat_used, retreats_goal=rr.retreats_goal)
                        rr.diag_done = True            # one diagnostic event per robot per joint episode
                    continue
                rr.retreats_goal += 1
                self.counts['retreats'] += 1
                self._set(rr, RETREATING, retreat_d=d, after=YIELDING, peer=o_name)
                # the other robot is released from the joint hold into ordinary YIELDING (S(O) decides)
                oo = self.rec[o_name]
                self._set(oo, YIELDING, peer=r_name, s_ticks=0)
                self.edges[r_name] = o_name
                self._ev(cmds, 'joint_retreat', robot=r_name, peer=o_name, d=d)
                cmds.append(dict(cmd='retreat', robot=r_name, d=d, speed=p.RETREAT_SPEED))
                break

    # ---------------------------------------------------------------- detection and arbitration
    def _detect_and_arbitrate(self, cmds):
        p = self.p
        names = sorted(self.states)
        live = {}
        for i, a in enumerate(names):
            sa = self.states[a]
            ra = self._rec(a)
            if ra.mode != FREE or not sa.goal_active or not sa.fresh:
                continue
            for b in names[i + 1:]:
                sb = self.states[b]
                rb = self._rec(b)
                if rb.mode != FREE or not sb.goal_active or not sb.fresh:
                    continue
                c = detect_conflict(sa, sb, p)
                if c is not None:
                    live[(a, b)] = c
        newp = {}
        for k, c in live.items():
            n = self.persist.get(k, (0, None))[0] + 1
            newp[k] = (n, c)
        self.persist = newp
        cands = []
        for k, (n, c) in newp.items():
            if n < p.N_PERSIST:
                continue
            # The post-resume cooldown only suppresses chatter. It must not blind the resolver when the pair is
            # already inside the clearance radius (N=5 gate: the cooldown expired 5.2 s after a resume with the pair
            # 0.4 m apart, leaving no safe stop).
            if (self.cooldown.get(k, -1e9) > self.now and math.dist(self.states[k[0]].xy, self.states[k[1]].xy) >= p.W
                    and max(c.t_a, c.t_b) > p.COOLDOWN_IMMINENT):
                continue
            ek = k + (self._rec(k[0]).goal_id, self._rec(k[1]).goal_id)
            if self.episodes.get(ek, 0) >= p.EPISODES_PER_PAIR:
                continue
            cands.append((min(c.t_a, c.t_b), k, c))
        cands.sort(key=lambda e: (e[0], e[1]))
        for _, k, c in cands:
            a, b = k
            ra, rb = self._rec(a), self._rec(b)
            if ra.mode != FREE or rb.mode != FREE:
                continue
            self._decide(a, b, c, cmds)

    def _preferred_yielder(self, a, b, c):
        p = self.p
        d = c.t_b - c.t_a
        if abs(d) > p.DELTA:
            return b if d > 0 else a
        ya, yb = self._rec(a).yields_goal, self._rec(b).yields_goal
        if ya != yb:
            return b if ya > yb else a          # more yields so far -> priority (aging); the other yields
        return b if self.states[b].rank > self.states[a].rank else a   # lower ID has priority

    def _decide(self, a, b, c, cmds):
        p = self.p
        Y = self._preferred_yielder(a, b, c)
        P = b if Y == a else a
        sy, sp_ = self.states[Y], self.states[P]
        ry, rp = self._rec(Y), self._rec(P)
        ek = pair_key(a, b) + (self._rec(pair_key(a, b)[0]).goal_id, self._rec(pair_key(a, b)[1]).goal_id)
        self.episodes[ek] = self.episodes.get(ek, 0) + 1
        self.counts['episodes'] += 1
        ok_y, sig_y, how_y = admissible(sy, sp_, self.states, self.free_fn, p)
        base = dict(pair=[a, b], point=[round(c.point[0], 2), round(c.point[1], 2)],
                    t_a=round(c.t_a, 2), t_b=round(c.t_b, 2))
        if ok_y and self._pausable(sy, ry) and ry.yields_goal < p.YIELDS_PER_GOAL:
            self._start_yield(Y, P, sig_y, how_y, base, cmds, swapped=False)
            return
        ok_p, sig_p, how_p = admissible(sp_, sy, self.states, self.free_fn, p)
        if ok_p and self._pausable(sp_, rp) and rp.yields_goal < p.YIELDS_PER_GOAL:
            self.counts['role_swaps'] += 1
            self._ev(cmds, 'role_swap_stop_clearance', preferred=Y, yielder=P, why=how_y, **base)
            self._start_yield(P, Y, sig_p, how_p, base, cmds, swapped=True)
            return
        self.counts['no_safe_stop'] += 1
        self._ev(cmds, 'no_safe_stop', preferred=Y, why_pref=how_y, why_other=how_p, **base)
        for n, o in ((Y, P), (P, Y)):
            rr, st = self._rec(n), self.states[n]
            if not self._pausable(st, rr):
                continue
            rr.yields_goal += 1
            self._set(rr, PAUSING, peer=o, pref=Y, after=JOINT_HOLD, reissue=True, pause_attempts=0,
                      t_request=self.now, verifier=StopVerifier(self.now), hold_start=None,
                      joint_start=self.now, retreat_used=False, s_ticks=0)
        # whichever robot was paused starts its hold clock when verified; make the pair share one start
        for n in (Y, P):
            self._rec(n).joint_start = self.now

    def _start_yield(self, Y, P, sigma, how, base, cmds, swapped):
        ry = self._rec(Y)
        ry.yields_goal += 1
        self._set(ry, PAUSING, peer=P, after=YIELDING, reissue=True, pause_attempts=0, t_request=self.now,
                  verifier=StopVerifier(self.now), hold_start=None, retreat_used=False, s_ticks=0, reason=None)
        self.edges[Y] = P
        self._ev(cmds, 'yield', yielder=Y, priority=P, sigma=[round(sigma[0], 2), round(sigma[1], 2)],
                 room=how, swapped=swapped, **base)

    # ---------------------------------------------------------------- CM-lock watchdog (4.7)
    def _cm_lock(self, cmds):
        p = self.p
        names = sorted(self.states)
        for i, a in enumerate(names):
            sa, ra = self.states[a], self._rec(a)
            if ra.mode != FREE or not sa.goal_active or sa.cm_action != CM_STOP or sa.cm_since is None:
                continue
            if self.now - sa.cm_since < p.CMLOCK_T:
                continue
            for b in names[i + 1:]:
                sb, rb = self.states[b], self._rec(b)
                if rb.mode != FREE or not sb.goal_active or sb.cm_action != CM_STOP or sb.cm_since is None:
                    continue
                if self.now - sb.cm_since < p.CMLOCK_T or math.dist(sa.xy, sb.xy) >= p.CMLOCK_DIST:
                    continue
                self.counts['cm_locks'] += 1
                Y = sb.name if sb.rank > sa.rank else sa.name
                P = a if Y == b else b
                self._ev(cmds, 'cm_lock', pair=[a, b], dist=round(math.dist(sa.xy, sb.xy), 2), yielder=Y)
                ry, sy = self._rec(Y), self.states[Y]
                if self._pausable(sy, ry):
                    self._set(ry, PAUSING, peer=P, after=YIELDING, reissue=True, pause_attempts=0,
                              t_request=self.now, verifier=StopVerifier(self.now), hold_start=None,
                              retreat_used=True, s_ticks=0, reason='cm_lock')
                    self.edges[Y] = P
                break

    # ---------------------------------------------------------------- state export
    def snapshot(self):
        out = {}
        for n, r in self.rec.items():
            if r.mode in SNAPSHOT_MODES:
                out[n] = dict(mode=r.mode, goal_id=r.goal_id, since=round(r.since, 2), peer=r.peer, reason=r.reason)
        return dict(t=round(self.now, 2), robots=out, counts=dict(self.counts))

    def mode(self, name):
        return self._rec(name).mode
