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
from functools import lru_cache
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
    # ---- F1 (docking-manoeuvre awareness). A goal-less robot executing a docking behaviour (BackUp = EXIT,
    # DriveOnHeading = ENTER, Spin = heading refinement) or moving without a goal is an UNPAUSABLE mover: the LCR never
    # commands it, but goal robots predicted to meet its remaining swept centre-line yield to it.
    MANEUVER_AWARE: bool = True
    V_MNV: float = 0.20        # physical_docking.DOCK_SPEED: earliest arrival along the sweep; latest = never (CM stops)
    MNV_L: float = 1.20        # sweep length when no bay matches (approach -> bay depth is 1.06 m in WP03)
    MNV_EXTRA: float = 0.15    # overshoot beyond the manoeuvre end
    MNV_V_MOVE: float = 0.05   # a goal-less robot faster than this is a mover even without a behaviour flag
    MNV_GRACE: float = 3.0     # s after a BackUp (docking EXIT) ends without a new goal: still an unpausable obstacle
                               # (an EXIT is always followed by a departure goal; recorded gap ~1 s)
    # ---- physical clearance, deliberately distinct from the conservative conflict radius W. Bodies are circles of the
    # circumscribed hull radius (physical_docking.ROBOT_RADIUS = 0.22; rotation in place stays inside it).
    R_BODY: float = 0.22
    PHYS_MARGIN: float = 0.16  # 2 x 0.05 localisation + 0.06 tracking/stop; centre distance 0.60 (= PASS_CLEAR)
    # ---- F2 (controlled release from a close-range joint hold)
    JOINT_RELEASE: bool = True
    RELEASE_L: float = 6.0     # swept-path length checked (= L_ADM), from s = 0 (no skipped prefix)
    RELEASE_WATCH: float = 6.0  # s after a release during which the released robot's plan is re-checked
    # ---- repeated cancel/retry guard: a joint episode recreated by an identical retry (same pair, nobody moved more
    # than STUCK_MOVE since the last joint_unresolved, within REPEAT_WINDOW s) is not cancelled again at T_JOINT; it
    # keeps evaluating release/retreat every tick and ends at T_ABS with 'unresolved_repeat_no_progress'.
    REPEAT_GUARD: bool = True
    REPEAT_WINDOW: float = 120.0
    # ---- F3 (multi-robot wait-for cycles). OFF by default: the F1/F2 baseline is unchanged unless enabled.
    # Wait-for edges: a held robot -> the robot named by its blocking S(X) reason (or its joint partner); a FREE robot
    # with an active goal that has not moved STUCK_MOVE in CYCLE_STILL_T s -> every robot within W of the first
    # CYCLE_PATH_L m of its plan, or within CYCLE_CM_R of it while its Collision Monitor stops it. A cycle (strongly
    # connected set) that persists T_CYCLE s is resolved by releasing ONE held member, in deterministic priority
    # order (longest hold first, then name), and only through the full F2 physical check against every stationary
    # robot plus the ordinary S(X) for everyone else. With no safe release for T_CYCLE_ESCALATE s, the
    # lowest-priority held member is terminated early ('unresolved_cycle') so the client can replan / recover.
    CYCLE_RESOLVE: bool = False
    T_CYCLE: float = 5.0
    CYCLE_STILL_T: float = 3.0
    CYCLE_PATH_L: float = 1.5
    CYCLE_CM_R: float = 0.80
    T_CYCLE_ESCALATE: float = 15.0
    CYCLE_RELEASES_PER_GOAL: int = 2
    # Progress-aware T_ABS (F3): a yielder whose blocking robot (named by S(X)) is demonstrably progressing (moved
    # >= PROGRESS_MOVE m in the last PROGRESS_T s) is starved, not deadlocked: its T_ABS cancel is deferred, never
    # beyond the hard bound T_ABS_HARD.
    PROGRESS_MOVE: float = 0.50
    PROGRESS_T: float = 8.0
    T_ABS_HARD: float = 120.0
    # ---- H1 (held-obstacle awareness). OFF by default: the shared Params default (ROS 2 / Gazebo) and every historical
    # CSA 2D trace are unchanged unless enabled. Pair arbitration only sees FREE goal robots, so a FREE robot could drive
    # its plan into a robot the LCR itself keeps stopped (PAUSING / YIELDING / JOINT_HOLD / TERMINATING / TERMINATED)
    # until its Collision Monitor stopped it at close range - while S(X) already forbids RESUMING towards a held robot
    # ('plan_through_held'). With H1 the FREE robot is paused early ('held_obstacle' yield, wait-for edge -> that robot)
    # when its plan (first L m) comes within PHYS_CLEAR of a held robot while approaching it, and S(X) applies the same
    # physical rule. A Nav2 detour / replan that keeps PHYS_CLEAR lifts the hold; T_ABS bounds it.
    HELD_OBSTACLE: bool = False
    # S2 (reliability study, default off = historical behaviour): a FREE goal robot that the Collision Monitor has kept
    # stopped (CM_STOP, |v| < V_STALL) for >= T_STALL s is 'stalled'. Nobody is made to yield to it (it cannot pass
    # first), S(X) no longer waits for its predicted path, and it is treated as a static obstacle by the H1 rule (no
    # robot is let within PHYS_CLEAR of it). It is paired normally again as soon as the CM releases it.
    STALLED_PEER: bool = False
    # H1b (reliability study): centre distance the H1 / S2 obstacle rule keeps. None = PHYS_CLEAR (0.60 m, historical).
    # The emulated Collision Monitor stop polygon fires up to 0.63 m centre-to-centre (offset hull, any heading and
    # command; tests/test_lcr_reliability.py), so a plan admitted at 0.60-0.63 m ends in a CM stop that can lock the
    # pair. The study value is 0.68 m (CM reach + 0.05 m). Adjacent lanes (0.9-1.0 m) remain passable.
    HELD_CLEAR: float | None = None
    T_STALL: float = 20.0
    V_STALL: float = 0.02
    # P1 (recovery study; EVALUATED AND REJECTED - no measurable effect on 720 paired runs, kept off for reproducibility;
    # default off = historical behaviour): the aging counter (yields_goal: FCFS tie-break and
    # YIELDS_PER_GOAL budget) survives a goal change that only RETRIES the same navigation - the new plan ends within
    # AGE_DEST_TOL of the old destination and the robot is still within W of where it last yielded (same blocking
    # episode, no genuine progress). Any other goal change (new destination, or the robot got away) resets it as before.
    AGING_PERSIST: bool = False
    AGE_DEST_TOL: float = 0.30

    @property
    def PHYS_CLEAR(self) -> float:
        return 2 * self.R_BODY + self.PHYS_MARGIN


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
    behavior: str | None = None       # name of the active behaviour action ('backup', 'drive_on_heading', 'spin', ...)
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


@lru_cache(maxsize=512)
def _resampled_path(points):
    return tuple(resample_path(points, 0.10))


def forward_path(st: RobotState, length: float, p: Params, keep_plan: bool = False):
    """Resampled path from the robot's projection forward, truncated to `length` metres.

    Entries are (x, y, s, tx, ty) with s counted from the projection. Plan older than PLAN_STALE and robot
    moving (and not 'keep_plan'): straight line along the heading for min(length, |v|*T_H). No plan and not moving:
    a single point. A held robot keeps its last plan (keep_plan=True).
    """
    x, y, yaw = st.pose
    plan_ok = len(st.path) >= 2 and (keep_plan or st.path_age <= p.PLAN_STALE)
    if plan_ok:
        res = _resampled_path(tuple((p[0], p[1]) for p in st.path))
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
                    keep_a: bool = False, keep_b: bool = False, *, prediction=predict):
    """Section 4.3 (arrival WINDOWS instead of point times). None if no conflict.

    Conflict iff some path points of a and b are closer than w, their tangents differ by >= 30 deg (same-direction
    following is left to DWB) and the arrival windows overlap within the TAU padding. Reported times are the expected
    arrivals t_exp.
    """
    w = p.W if w is None else w
    if math.dist(a.xy, b.xy) > p.PREFILTER:
        return None
    pa, pb = prediction(a, p, keep_a), prediction(b, p, keep_b)
    cos_min = math.cos(math.radians(p.ANGLE_MIN_DEG))
    best = None
    for (ax, ay, ta, atx, aty, a_lo, a_hi) in pa:
        for (bx, by, tb, btx, bty, b_lo, b_hi) in pb:
            dx, dy = ax - bx, ay - by
            if abs(dx) >= w or abs(dy) >= w or atx * btx + aty * bty > cos_min:
                continue
            d = math.hypot(dx, dy)
            if d >= w:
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
# F1: goal-less manoeuvres (docking ENTER / EXIT / heading refinement)
# ---------------------------------------------------------------------------------------------------
def is_maneuvering(st: RobotState, p: Params) -> bool:
    """Goal-less robot that is executing a behaviour or moving: it cannot be paused by the LCR."""
    return not st.goal_active and (st.behavior_active or abs(st.v) > p.MNV_V_MOVE)


def _bay_axis(bay):
    ax, ay = bay['approach']['x'], bay['approach']['y']
    depth = math.hypot(bay['x'] - ax, bay['y'] - ay)
    return ax, ay, (bay['x'] - ax) / depth, (bay['y'] - ay) / depth, depth


def bay_of(xy, bays):
    """(bay, along, depth) of the bay corridor containing xy; along is measured from the approach pose inwards."""
    for b in bays or ():
        ax, ay, ux, uy, depth = _bay_axis(b)
        dx, dy = xy[0] - ax, xy[1] - ay
        along, lat = dx * ux + dy * uy, -dx * uy + dy * ux
        if abs(lat) <= b.get('width', 0.96) / 2 + 0.25 and -0.40 <= along <= depth + 0.60:
            return b, along, depth
    return None, 0.0, 0.0


def maneuver_path(st: RobotState, p: Params, bays=()):
    """Remaining swept centre-line [(x, y, s, tx, ty)] of a goal-less manoeuvre, s from the robot, tangent = motion.

    The direction comes from the behaviour that is running (BackUp drives backwards, DriveOnHeading forwards), NOT from
    the current velocity: a docking robot held by its Collision Monitor (v = 0) still intends to continue. Only when no
    behaviour name is known is the sign of v used; a behaviour of unknown kind with v = 0 sweeps both directions.
    The length runs to the bay end the motion points at (EXIT: the approach pose) + MNV_EXTRA, or MNV_L without a bay.
    Spin / wait: no translation (the robot's own position only).
    """
    x, y, yaw = st.pose
    hx, hy = math.cos(yaw), math.sin(yaw)
    kind = st.behavior
    if kind == 'backup':
        dirs = (-1,)
    elif kind == 'drive_on_heading':
        dirs = (1,)
    elif kind in ('spin', 'wait'):
        dirs = ()
    elif abs(st.v) > p.MNV_V_MOVE:
        dirs = (1 if st.v > 0 else -1,)
    elif st.behavior_active:
        dirs = (-1, 1)
    else:
        dirs = ()
    out = [(x, y, 0.0, hx, hy)]
    bay, along, depth = bay_of((x, y), bays)
    for d in dirs:
        tx, ty = d * hx, d * hy
        if bay is not None:
            _, _, ux, uy, _ = _bay_axis(bay)
            outward = tx * ux + ty * uy < 0
            ln = (max(0.0, along) if outward else max(0.0, depth - along)) + p.MNV_EXTRA
        else:
            ln = p.MNV_L
        n = max(1, int(round(ln / 0.10)))
        out += [(x + tx * ln * k / n, y + ty * ln * k / n, ln * k / n, tx, ty) for k in range(1, n + 1)]
    return out


def detect_maneuver_conflict(g: RobotState, d: RobotState, p: Params, bays=(), w: float | None = None,
                             keep_g: bool = False, *, prediction=predict):
    """Conflict between goal robot g and manoeuvring robot d (None if none).

    g's arrival windows are those of predict(); d may be anywhere on its remaining sweep from s/V_MNV on, for an
    unbounded time (its Collision Monitor can hold it). No heading filter: d cannot be paused, so following it closely
    is not left to DWB.
    """
    w = p.W if w is None else w
    if math.dist(g.xy, d.xy) > p.PREFILTER:
        return None
    pg = prediction(g, p, keep_g)
    sweep = maneuver_path(d, p, bays)
    best = None
    for (gx, gy, tg, _tx, _ty, g_lo, g_hi) in pg:
        for (dx, dy, s, _ux, _uy) in sweep:
            qx, qy = gx - dx, gy - dy
            if abs(qx) >= w or abs(qy) >= w:
                continue
            dd = math.hypot(qx, qy)
            if dd >= w:
                continue
            d_lo = s / p.V_MNV
            if d_lo > p.T_H or d_lo > g_hi + p.TAU:     # the manoeuvre cannot get there before g has passed
                continue
            key = (max(tg, d_lo), dd)
            if best is None or key < best[0]:
                best = (key, Conflict(g.name, d.name, ((gx + dx) / 2, (gy + dy) / 2), tg, d_lo, dd))
    return None if best is None else best[1]


def _seg_dist(q, a, b):
    ln2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
    if ln2 < 1e-12:
        return math.dist(q, a)
    f = max(0.0, min(1.0, ((q[0] - a[0]) * (b[0] - a[0]) + (q[1] - a[1]) * (b[1] - a[1])) / ln2))
    return math.dist(q, (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))


def polyline_clearance(pts, q):
    """Minimum distance from point q to the polyline pts (every segment, including the first)."""
    if len(pts) == 1:
        return math.dist(pts[0], q)
    return min(_seg_dist(q, a, b) for a, b in zip(pts, pts[1:]))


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
        self.age_xy = None             # P1: where the robot last yielded / joint-held, and that goal's destination
        self.age_dest = None
        self.last_cancel_log = -1e9
        self.release_used = False      # F2: at most one controlled release per robot per joint episode
        self.rel_ticks = 0
        self.rel_diag_done = False
        self.release_watch = None      # (partner, until): the released robot's plan is re-checked until `until`
        self.repeat = False            # joint episode recreated by an identical retry without progress
        self.cycle_releases = 0        # F3: cycle releases for the current goal
        self.abs_deferred = False      # F3: T_ABS deferred in this episode (blocker progressing)
        self.cyc_ticks = 0


class ConflictArbiter:
    def __init__(self, free_fn, p: Params | None = None, scan_clear_fn=None, protected_fn=None,
                 inject_unsafe=(), bays=None):
        self.p = p or Params()
        self.free_fn, self.scan_clear_fn, self.protected_fn = free_fn, scan_clear_fn, protected_fn
        self.bays = list(bays or ())   # docks.yaml stations (pose, approach, width): manoeuvre sweep lengths
        self.unresolved: dict[tuple, tuple] = {}   # pair -> (t, xy_a, xy_b) of the last joint_unresolved
        self.last_behavior: dict[str, tuple] = {}  # robot -> (sim time, behaviour name) last seen active
        self.inject_unsafe = set(inject_unsafe)
        self.rec: dict[str, Rec] = {}
        self.persist: dict[tuple, tuple] = {}      # pair -> (count, Conflict)
        self.cooldown: dict[tuple, float] = {}
        self.episodes: dict[tuple, int] = {}
        self.edges: dict[str, str] = {}            # wait-for graph: yielder -> priority robot
        self.hist: dict[str, deque] = {}
        self.now = 0.0
        self.states: dict[str, RobotState] = {}
        self._predictions = None
        self.counts = dict(episodes=0, role_swaps=0, no_safe_stop=0, cm_locks=0, terminated=0,
                           pause_ineffective=0, resume_ineffective=0, retreats=0)
        self.cycles: dict[frozenset, float] = {}   # F3: wait-for cycle -> first seen
        self.cycle_graph: dict[str, tuple] = {}    # F3: last wait-for graph (diagnostics / tests)
        self.held_persist: dict[str, tuple] = {}   # H1: robot -> (consecutive ticks, held obstacle)
        if self.p.HELD_OBSTACLE or self.p.STALLED_PEER:
            self.counts['held_obstacle_yields'] = 0
        self.stalled_now: set = set()              # S2: robots currently stalled (diagnostics: events on transitions)
        if self.p.STALLED_PEER:
            self.counts['stalled_peers'] = 0
        if self.p.AGING_PERSIST:
            self.counts['aging_kept'] = 0
        for k in ('maneuver_yields', 'maneuver_pass', 'joint_releases', 'release_aborts', 'joint_repeats',
                  'cycles_detected', 'cycle_releases', 'cycle_terminations'):
            if self._fix_enabled(k):
                self.counts[k] = 0

    def _fix_enabled(self, count_name):
        p = self.p
        return {'maneuver_yields': p.MANEUVER_AWARE, 'maneuver_pass': p.MANEUVER_AWARE,
                'joint_releases': p.JOINT_RELEASE, 'release_aborts': p.JOINT_RELEASE,
                'joint_repeats': p.REPEAT_GUARD, 'cycles_detected': p.CYCLE_RESOLVE,
                'cycle_releases': p.CYCLE_RESOLVE, 'cycle_terminations': p.CYCLE_RESOLVE}[count_name]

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

    def _maneuvering(self, st):
        """F1 mover: a running goal-less manoeuvre, or the MNV_GRACE window after a docking EXIT (BackUp) ended."""
        p = self.p
        if is_maneuvering(st, p):
            return True
        last = self.last_behavior.get(st.name)
        return (not st.goal_active and last is not None and last[1] == 'backup' and self.now - last[0] <= p.MNV_GRACE
                and abs(st.v) <= p.MNV_V_MOVE)

    def held_names(self):
        return [n for n, r in self.rec.items() if r.mode in STOPPED_MODES]

    # ---------------------------------------------------------------- H1: held robots are physical obstacles
    def _obstacle_names(self):
        """H1: robots the LCR keeps stopped (RETREATING excluded: it is moving), with a fresh pose; S2: plus stalled
        FREE robots."""
        held = [n for n in sorted(self.states) if self.states[n].fresh
                and self._rec(n).mode in STOPPED_MODES and self._rec(n).mode != RETREATING] if self.p.HELD_OBSTACLE else []
        return sorted(set(held) | self.stalled_now) if self.p.STALLED_PEER else held

    def _stalled(self, n):
        """S2: FREE goal robot held still by its Collision Monitor for >= T_STALL s."""
        p, st = self.p, self.states.get(n)
        if not p.STALLED_PEER or st is None or not st.fresh or not st.goal_active:
            return False
        return (self._rec(n).mode == FREE and st.cm_action == CM_STOP and st.cm_since is not None
                and self.now - st.cm_since >= p.T_STALL and abs(st.v) < p.V_STALL)

    def _update_stalled(self, cmds):
        now = {n for n in sorted(self.states) if self._stalled(n)}
        for n in sorted(now - self.stalled_now):
            self.counts['stalled_peers'] += 1
            st = self.states[n]
            self._ev(cmds, 'stalled_peer', robot=n, cm_s=round(self.now - st.cm_since, 1))
        for n in sorted(self.stalled_now - now):
            self._ev(cmds, 'stalled_peer_cleared', robot=n)
        self.stalled_now = now

    def _path_into(self, st, o, keep_plan):
        """Arc length at which st's plan (first L m, s >= 0.1) comes within PHYS_CLEAR of o while approaching it
        (closer than st is now); None if it never does. A robot moving away from o never triggers."""
        p = self.p
        d0 = math.dist(st.xy, o.xy)
        for (x, y, s, _tx, _ty) in forward_path(st, p.L, p, keep_plan=keep_plan):
            if s < 0.1:
                continue
            d = math.hypot(x - o.pose[0], y - o.pose[1])
            if d < (p.HELD_CLEAR or p.PHYS_CLEAR) and d < d0 - 0.02:
                return s
        return None

    def _held_obstacles(self, cmds):
        p = self.p
        obs = self._obstacle_names()
        for g in sorted(self.states):
            sg, rg = self.states[g], self._rec(g)
            if (rg.mode != FREE or not sg.goal_active or not sg.fresh or not self._pausable(sg, rg)
                    or self._maneuvering(sg)):
                self.held_persist.pop(g, None)
                continue
            hit = None
            for o in obs:
                so = self.states[o]
                if o == g or math.dist(sg.xy, so.xy) > p.L + 1.0:
                    continue
                s = self._path_into(sg, so, keep_plan=False)
                if s is not None and (hit is None or s < hit[0]):
                    hit = (s, o)
            if hit is None:
                self.held_persist.pop(g, None)
                continue
            n0, o0 = self.held_persist.get(g, (0, None))
            n = n0 + 1 if o0 == hit[1] else 1
            self.held_persist[g] = (n, hit[1])
            if n < p.N_PERSIST:
                continue
            o = hit[1]
            self.held_persist.pop(g, None)
            self.counts['held_obstacle_yields'] += 1
            self._ev(cmds, 'held_obstacle_yield', robot=g, obstacle=o, obstacle_mode=self._rec(o).mode,
                     s=round(hit[0], 2), d=round(math.dist(sg.xy, self.states[o].xy), 2))
            # not a priority conflict: the yield budget / aging counter (yields_goal) is not consumed
            self._set(rg, PAUSING, peer=o, after=YIELDING, reissue=True, pause_attempts=0, t_request=self.now,
                      verifier=StopVerifier(self.now), hold_start=None, abs_deferred=False, retreat_used=False,
                      s_ticks=0, reason='held_obstacle')
            self.edges[g] = o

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

    def safe_to_resume(self, name, release_peer=None, cycle_peers=frozenset()):
        """Section 4.5 S(X), single-tick evaluation. Returns (ok, reason).

        release_peer (F2 only): the verified-stopped joint-hold partner. Only the two partner-specific W rules
        (plan_through_held, peer_within_W) are skipped for it; the caller has already required a collision-free
        swept path at physical clearance from it. Every other rule is unchanged.
        """
        p, st = self.p, self.states[name]
        if name in self.inject_unsafe:
            return False, 'injected_unsafe'
        if not st.fresh:
            return False, 'stale_self'
        for o in self.states.values():
            if o.name != name and math.dist(o.xy, st.xy) <= p.S_NEIGHBOURS and not o.fresh:
                return False, 'stale_neighbour'
        dp = dataclasses.replace(p, V_LO=0.0)
        for o in self.states.values():
            if o.name == name:
                continue
            ro = self._rec(o.name)
            if (ro.mode == FREE and o.goal_active and o.fresh and o.name not in cycle_peers
                    and o.name not in self.stalled_now):
                # Release check: NO lower bound on the neighbour's speed (V_LO = 0). A robot that dithers, turns in place or
                # reverses very slowly (observed with DWB) can still be in the crossing when the yielder arrives; the
                # yielder therefore waits until the neighbour's predicted path no longer crosses its own.
                if detect_conflict(st, o, dp, w=p.W_REL, keep_a=True, prediction=self._predict) is not None:
                    return False, f'conflict_with_{o.name}'
            if p.JOINT_RELEASE and ro.mode == RESUMING and ro.release_watch and ro.release_watch[0] == name:
                return False, f'release_partner_resuming_{o.name}'    # F2: only one robot of the pair moves at a time
        plan3 = forward_path(st, p.L, p, keep_plan=True)
        for h in self.held_names():
            if h == name or h not in self.states or h == release_peer or h in cycle_peers:
                continue
            hs = self.states[h]
            if any(math.hypot(e[0] - hs.pose[0], e[1] - hs.pose[1]) < p.W for e in plan3):
                if room_to_pass(hs.xy, st, self.states, self.free_fn, p, keep_plan=True, exclude=(h,)) is None:
                    return False, f'plan_through_held_{h}'
        if p.HELD_OBSTACLE or p.STALLED_PEER:
            for h in self._obstacle_names():
                if h == name or h == release_peer or h in cycle_peers:
                    continue
                if self._path_into(st, self.states[h], keep_plan=True) is not None:
                    return False, f'held_obstacle_{h}'
        if st.cm_action == CM_STOP:
            return False, 'cm_stop'
        for o in self.states.values():
            if (o.name == name or math.dist(o.xy, st.xy) >= p.W or o.name == release_peer
                    or o.name in cycle_peers):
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
        if p.MANEUVER_AWARE:
            for o in self.states.values():
                # F1: never resume into the remaining sweep of a docking manoeuvre (it cannot be paused)
                if (o.name != name and o.fresh and self._maneuvering(o)
                        and detect_maneuver_conflict(st, o, dp, self.bays, w=p.W_REL, keep_g=True,
                                                     prediction=self._predict) is not None):
                    return False, f'maneuver_{o.name}'
        if self._rec(name).mode == RETREATING:
            return False, 'retreat_running'
        return True, None

    # ---------------------------------------------------------------- step
    def _predict(self, st, p, keep_plan):
        if self._predictions is None:
            return predict(st, p, keep_plan)
        # These are the only parameters used by predict() and forward_path() for a frozen tick state.
        key = (st.name, keep_plan, p.V_LO, p.V_HI, p.V_EXP_MIN, p.T_H, p.L, p.PLAN_STALE)
        if key not in self._predictions:
            self._predictions[key] = predict(st, p, keep_plan)
        return self._predictions[key]

    def step(self, now, states: dict):
        self._predictions = {}
        try:
            return self._step(now, states)
        finally:
            self._predictions = None

    def _step(self, now, states):
        cmds = []
        self.now, self.states = now, states
        for n, st in states.items():
            self._rec(n)
            h = self.hist.setdefault(n, deque())
            h.append((now, st.pose[0], st.pose[1]))
            while h and now - h[0][0] > 8.0:
                h.popleft()
            if st.behavior_active and not st.goal_active:
                self.last_behavior[n] = (now, st.behavior)
        for n in sorted(states):
            self._goal_check(n, cmds)
        for n in sorted(states):
            self._run_mode(n, cmds)
        self._joint_pairs(cmds)
        if self.p.JOINT_RELEASE:
            self._release_watch(cmds)
        if self.p.STALLED_PEER:
            self._update_stalled(cmds)
        self._detect_and_arbitrate(cmds)
        if self.p.HELD_OBSTACLE or self.p.STALLED_PEER:
            self._held_obstacles(cmds)
        self._cm_lock(cmds)
        if self.p.CYCLE_RESOLVE:
            self._cycles(cmds)
        return cmds

    # ---------------------------------------------------------------- F3: wait-for cycles
    def _blocker_of(self, name):
        """Robots `name` is currently waiting for (wait-for graph out-edges)."""
        p, st, rec = self.p, self.states[name], self._rec(name)
        if rec.mode in (YIELDING, JOINT_HOLD):
            out = []
            why = rec.s_reason or ''
            for o in self.states:                 # reasons end with the blocking robot's name
                if o != name and why.endswith(o):
                    out.append(o)
            if rec.mode == JOINT_HOLD and rec.peer in self.states and rec.peer not in out:
                out.append(rec.peer)
            if not out and rec.peer in self.states:
                out.append(rec.peer)
            return out
        if rec.mode != FREE or not st.goal_active or not st.fresh:
            return []
        moved = self._moved(name, p.CYCLE_STILL_T)
        if moved is None or moved >= p.STUCK_MOVE:
            return []
        pts = [(e[0], e[1]) for e in forward_path(st, p.CYCLE_PATH_L, p, keep_plan=True)]
        out = []
        for o, so in sorted(self.states.items()):
            if o == name:
                continue
            near_path = len(pts) >= 2 and polyline_clearance(pts, so.xy) < p.W
            cm = st.cm_action == CM_STOP and math.dist(st.xy, so.xy) < p.CYCLE_CM_R
            if near_path or cm:
                out.append(o)
        return out

    def _blocker_progressing(self, name, why):
        p = self.p
        for o in self.states:
            if o != name and (why or '').endswith(o):
                moved = self._moved(o, p.PROGRESS_T)
                return moved is not None and moved >= p.PROGRESS_MOVE
        return False

    def wait_for_cycles(self):
        """Strongly connected sets (size >= 2) of the current wait-for graph that contain a held robot."""
        g = {n: self._blocker_of(n) for n in sorted(self.states)}
        self.cycle_graph = {n: tuple(v) for n, v in g.items()}
        index, low, stack, on, out, k = {}, {}, [], set(), [], [0]

        def visit(v):                         # Tarjan (iterative depth is tiny: <= fleet size)
            index[v] = low[v] = k[0]
            k[0] += 1
            stack.append(v)
            on.add(v)
            for w in g.get(v, ()):
                if w not in g:
                    continue
                if w not in index:
                    visit(w)
                    low[v] = min(low[v], low[w])
                elif w in on:
                    low[v] = min(low[v], index[w])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) >= 2 and any(self._rec(c).mode in (YIELDING, JOINT_HOLD) for c in comp):
                    out.append(frozenset(comp))
        for v in sorted(g):
            if v not in index:
                visit(v)
        return out

    def _cycle_release_check(self, r, members):
        """F2's physical release criterion generalised to a cycle: r's swept path (RELEASE_L from s = 0) keeps
        PHYS_CLEAR from EVERY stationary robot (cycle members included), is map-free, leads out of the cycle
        (reaches W_REL from all members) and S(r) holds with only the cycle members' W / conflict rules skipped.
        Moving robots outside the cycle are checked by the ordinary S(r)."""
        p, sr = self.p, self.states[r]
        if not sr.fresh:
            return False, 'stale'
        if abs(sr.v) >= ODOM_V_EPS or abs(sr.w) >= ODOM_W_EPS or sr.follow_path_active or sr.behavior_active:
            return False, 'not_stopped'
        if sr.cm_action == CM_STOP:
            return False, 'cm_stop'
        path = forward_path(sr, p.RELEASE_L, p, keep_plan=True)
        if len(path) < 2:
            return False, 'no_plan'
        pts = [(e[0], e[1]) for e in path]
        if not all(self.free_fn(q, p.R_BODY) for q in pts):
            return False, 'map_not_free'
        others = [m for m in members if m != r]
        for t in self.states.values():
            if t.name == r:
                continue
            stationary = (t.name in members or self._rec(t.name).mode != FREE or not t.goal_active
                          or abs(t.v) < p.V_PARKED)
            if not stationary:
                continue
            if t.name in members and not t.fresh:
                return False, f'stale_{t.name}'
            if t.name in members and (abs(t.v) >= ODOM_V_EPS or abs(t.w) >= ODOM_W_EPS):
                return False, f'member_moving_{t.name}'
            if polyline_clearance(pts, t.xy) < p.PHYS_CLEAR:
                return False, f'swept_path_near_{t.name}'
        if others and max(min(math.dist(q, self.states[m].xy) for m in others) for q in pts) < p.W_REL:
            return False, 'no_escape'
        ok, why = self.safe_to_resume(r, cycle_peers=frozenset(others))
        return ok, why

    def _cycles(self, cmds):
        p = self.p
        found = self.wait_for_cycles()
        live = set(found)
        for key in list(self.cycles):
            if key not in live:
                del self.cycles[key]
        for key in found:
            if key not in self.cycles:
                self.cycles[key] = self.now
                self.counts['cycles_detected'] += 1
                self._ev(cmds, 'cycle_detected', members=sorted(key),
                         graph={n: list(self.cycle_graph.get(n, ())) for n in sorted(key)})
        for key in sorted(found, key=lambda k: sorted(k)):
            age = self.now - self.cycles[key]
            if age < p.T_CYCLE:
                continue
            held = [m for m in key if self._rec(m).mode in (YIELDING, JOINT_HOLD)]
            order = sorted(held, key=lambda m: (-(self.now - (self._rec(m).hold_start or self.now)), m))
            released = False
            diag = {}
            for r in order:
                rr = self._rec(r)
                if rr.cycle_releases >= p.CYCLE_RELEASES_PER_GOAL:
                    diag[r] = 'release_budget'
                    rr.cyc_ticks = 0
                    continue
                ok, why = self._cycle_release_check(r, key)
                rr.cyc_ticks = rr.cyc_ticks + 1 if ok else 0
                diag[r] = why
                if not ok or rr.cyc_ticks < p.S_TICKS:
                    continue
                rr.cycle_releases += 1
                rr.cyc_ticks = 0
                self.counts['cycle_releases'] += 1
                self._ev(cmds, 'cycle_release', robot=r, members=sorted(key), hold_s=round(self.now - rr.hold_start, 2)
                         if rr.hold_start is not None else None, cycle_s=round(age, 2))
                partner = rr.peer if rr.mode == JOINT_HOLD else None
                self._set(rr, RESUMING, resume_attempts=1, resume_ok_at=None, resume_pending=True)
                cmds.append(dict(cmd='resume', robot=r))
                self._release_edges(r)
                if partner is not None and self._rec(partner).mode == JOINT_HOLD:
                    self._set(self._rec(partner), YIELDING, peer=r, s_ticks=0)
                    self.edges[partner] = r
                released = True
                break
            if released:
                self.cycles[key] = self.now          # restart the clock for whatever remains of the cycle
                continue
            if age >= p.T_CYCLE + p.T_CYCLE_ESCALATE and order:
                victim = order[-1]                    # shortest hold: least sunk waiting, deterministic
                self.counts['cycle_terminations'] += 1
                self._ev(cmds, 'cycle_unresolved', robot=victim, members=sorted(key), why=diag,
                         cycle_s=round(age, 2))
                if self._rec(victim).mode == JOINT_HOLD:
                    pa = self._rec(victim).peer
                    if pa is not None and self._rec(pa).mode == JOINT_HOLD:
                        self._set(self._rec(pa), YIELDING, peer=victim, s_ticks=0)
                self._to_terminating(victim, 'unresolved_cycle', cmds)
                self.cycles[key] = self.now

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
            if self._aging_kept(st, rec):
                self.counts['aging_kept'] += 1
                self._ev(cmds, 'aging_kept', robot=name, yields=rec.yields_goal)
            else:
                rec.yields_goal = 0
            rec.retreats_goal = 0
            rec.retreat_used = False
            rec.cycle_releases = 0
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
        if hold >= p.T_ABS and not ok and p.CYCLE_RESOLVE and hold < p.T_ABS_HARD and self._blocker_progressing(name, why):
            if not rec.abs_deferred:
                rec.abs_deferred = True
                self._ev(cmds, 'abs_deferred', robot=name, why=why, hold_s=round(hold, 1))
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
            repeat = p.REPEAT_GUARD and (rec.repeat or pr.repeat)
            if self.now - rec.hold_start >= p.T_ABS or (self.now - t0 >= p.T_JOINT and not repeat):
                reason = 'unresolved_repeat_no_progress' if repeat else 'unresolved_no_safe_stop'
                if p.REPEAT_GUARD:
                    k = pair_key(name, peer)
                    self.unresolved[k] = (self.now, self.states[k[0]].xy, self.states[k[1]].xy)
                for n in (name, peer):
                    self._ev(cmds, 'joint_unresolved', robot=n, **({'reason': reason} if repeat else {}))
                    self._to_terminating(n, reason, cmds)
                continue
            order = [rec.pref, peer if rec.pref == name else name]
            started = False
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
                started = True
                break
            if not started and p.JOINT_RELEASE:
                # F2: the priority robot (not the preferred yielder) is tried first; at most one is released
                self._joint_release([order[1], order[0]], cmds, emit_diag)

    # ---------------------------------------------------------------- F2: controlled release
    def _release_check(self, r, o):
        """Can r (joint hold) start moving while its verified-stopped partner o stays paused?  -> (ok, why, info)

        Physical criterion, separate from the conflict radius W: r's whole swept path over RELEASE_L metres from its
        CURRENT pose (s = 0, nothing skipped) keeps centre distance >= PHYS_CLEAR = 2 R_BODY + PHYS_MARGIN from o and
        from every other stationary robot, is free on the static map at the body radius, and leads out of the conflict
        (reaches W_REL from o). Then the ordinary S(r) must hold with only the two partner-specific W rules skipped.
        """
        p, sr, so = self.p, self.states[r], self.states[o]
        if not (sr.fresh and so.fresh):
            return False, 'stale', {}
        for s in (sr, so):        # V(X) held when JOINT_HOLD was entered; it must still hold now
            if (abs(s.v) >= ODOM_V_EPS or abs(s.w) >= ODOM_W_EPS or s.follow_path_active or s.behavior_active):
                return False, f'not_stopped_{s.name}', {}
        if sr.cm_action == CM_STOP:
            return False, 'cm_stop', {}
        path = forward_path(sr, p.RELEASE_L, p, keep_plan=True)
        if len(path) < 2:
            return False, 'no_plan', {}
        pts = [(e[0], e[1]) for e in path]
        clear = polyline_clearance(pts, so.xy)
        info = dict(clear=round(clear, 2), start_gap=round(math.dist(sr.xy, so.xy), 2), phys=round(p.PHYS_CLEAR, 2))
        if clear < p.PHYS_CLEAR:
            return False, 'swept_path_too_close', info
        if max(math.dist(q, so.xy) for q in pts) < p.W_REL:
            return False, 'no_escape', info
        if not all(self.free_fn(q, p.R_BODY) for q in pts):
            return False, 'map_not_free', info
        for t in self.states.values():
            if t.name in (r, o):
                continue
            stationary = self._rec(t.name).mode != FREE or not t.goal_active or abs(t.v) < p.V_PARKED
            if stationary and polyline_clearance(pts, t.xy) < p.PHYS_CLEAR:
                return False, f'swept_path_near_{t.name}', info
        ok, why = self.safe_to_resume(r, release_peer=o)
        if not ok:
            return False, why, info
        return True, None, info

    def _joint_release(self, order, cmds, emit_diag):
        p = self.p
        for r in order:
            rr = self._rec(r)
            o = rr.peer
            if rr.release_used or self.now - (rr.hold_start or self.now) < p.T_HOLD_MIN:
                rr.rel_ticks = 0
                continue
            ok, why, info = self._release_check(r, o)
            rr.rel_ticks = rr.rel_ticks + 1 if ok else 0
            if not ok:
                if emit_diag and not rr.rel_diag_done:
                    rr.rel_diag_done = True
                    self._ev(cmds, 'joint_release_diag', robot=r, peer=o, why=why, **info)
                continue
            if rr.rel_ticks < p.S_TICKS:
                return                      # wait for the second consecutive tick before releasing anything
            rr.release_used = True
            self.counts['joint_releases'] += 1
            self._ev(cmds, 'joint_release', robot=r, peer=o, hold_s=round(self.now - rr.hold_start, 2), **info)
            self._set(rr, RESUMING, resume_attempts=1, resume_ok_at=None, resume_pending=True,
                      release_watch=(o, self.now + p.RELEASE_WATCH))
            cmds.append(dict(cmd='resume', robot=r))
            ro = self._rec(o)                # the partner stays paused; ordinary S(o) decides when it may go
            self._set(ro, YIELDING, peer=r, s_ticks=0)
            self.edges[o] = r
            self._release_edges(r)
            return

    def _release_watch(self, cmds):
        """After a release, re-check the released robot's CURRENT plan (Nav2 replans on resume) against its partner.

        If the new plan comes within PHYS_CLEAR of the still-stopped partner, the robot is paused again and the pair
        returns to JOINT_HOLD with its original clocks (T_JOINT / T_ABS keep running; no second release this episode).
        """
        p = self.p
        for n in sorted(self.rec):
            rec = self.rec[n]
            if rec.release_watch is None:
                continue
            o, until = rec.release_watch
            st, so = self.states.get(n), self.states.get(o)
            ro = self._rec(o)
            if (self.now > until or st is None or so is None or rec.mode not in (RESUMING, FREE)
                    or not st.goal_active or ro.mode not in (YIELDING, JOINT_HOLD) or ro.peer != n):
                rec.release_watch = None
                continue
            pts = [(e[0], e[1]) for e in forward_path(st, p.RELEASE_L, p, keep_plan=True)]
            clear = polyline_clearance(pts, so.xy)
            if clear >= p.PHYS_CLEAR:
                continue
            self.counts['release_aborts'] += 1
            self._ev(cmds, 'release_abort', robot=n, peer=o, clear=round(clear, 2))
            rec.release_watch = None
            self._set(rec, PAUSING, peer=o, after=JOINT_HOLD, reissue=True, pause_attempts=0, t_request=self.now,
                      verifier=StopVerifier(self.now), s_ticks=0)
            self._set(ro, JOINT_HOLD, peer=n)
            self._release_edges(n)
            self._release_edges(o)

    # ---------------------------------------------------------------- detection and arbitration
    def _detect_and_arbitrate(self, cmds):
        p = self.p
        names = sorted(self.states)
        live = {}
        for i, a in enumerate(names):
            sa = self.states[a]
            ra = self._rec(a)
            if ra.mode != FREE or not sa.goal_active or not sa.fresh or a in self.stalled_now:
                continue
            for b in names[i + 1:]:
                sb = self.states[b]
                rb = self._rec(b)
                if rb.mode != FREE or not sb.goal_active or not sb.fresh or b in self.stalled_now:
                    continue
                c = detect_conflict(sa, sb, p, prediction=self._predict)
                if c is not None:
                    live[(a, b)] = c
        if p.MANEUVER_AWARE:
            # F1: (goal robot, manoeuvring robot) pairs; key (g, d, 'mnv') keeps them apart from goal-goal pairs
            movers = [n for n in names if self.states[n].fresh and self._maneuvering(self.states[n])
                      and self._rec(n).mode in (FREE, TERMINATED)]
            for g in names:
                sg = self.states[g]
                if self._rec(g).mode != FREE or not sg.goal_active or not sg.fresh:
                    continue
                for d in movers:
                    if d != g:
                        c = detect_maneuver_conflict(sg, self.states[d], p, self.bays, prediction=self._predict)
                        if c is not None:
                            live[(g, d, 'mnv')] = c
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
            pk = pair_key(k[0], k[1])
            if (self.cooldown.get(pk, -1e9) > self.now and math.dist(self.states[k[0]].xy, self.states[k[1]].xy) >= p.W
                    and max(c.t_a, c.t_b) > p.COOLDOWN_IMMINENT):
                continue
            if len(k) == 3:
                ek = (k[0], k[1], self._rec(k[0]).goal_id, 'mnv')
            else:
                ek = k + (self._rec(k[0]).goal_id, self._rec(k[1]).goal_id)
            if self.episodes.get(ek, 0) >= p.EPISODES_PER_PAIR:
                continue
            cands.append((min(c.t_a, c.t_b), k, c))
        cands.sort(key=lambda e: (e[0], e[1]))
        for _, k, c in cands:
            if len(k) == 3:
                if self._rec(k[0]).mode == FREE:
                    self._decide_maneuver(k[0], k[1], c, cmds)
                continue
            a, b = k
            ra, rb = self._rec(a), self._rec(b)
            if ra.mode != FREE or rb.mode != FREE:
                continue
            self._decide(a, b, c, cmds)

    def _decide_maneuver(self, G, D, c, cmds):
        """F1: goal robot G is predicted to meet the remaining sweep of D's (unpausable) docking manoeuvre.

        G yields if its predicted stop point is free, clear of D's whole remaining sweep by the PHYSICAL clearance and
        clear of third robots; it then waits in YIELDING until S(G) no longer sees the sweep (or D's next goal) in its
        way. If G would stop INSIDE the sweep, pausing it would block the manoeuvre (the observed deadlock), so G is
        not paused: it keeps moving out of the bay mouth and D's Collision Monitor remains the physical backstop.
        The docking robot therefore does not always have priority.
        """
        p = self.p
        sg, sd = self.states[G], self.states[D]
        rg = self._rec(G)
        ek = (G, D, rg.goal_id, 'mnv')
        self.episodes[ek] = self.episodes.get(ek, 0) + 1
        self.counts['episodes'] += 1
        sweep = maneuver_path(sd, p, self.bays)
        sigma = stop_point(sg, p)
        clear = polyline_clearance([(e[0], e[1]) for e in sweep], sigma)
        base = dict(pair=[G, D], point=[round(c.point[0], 2), round(c.point[1], 2)], t_a=round(c.t_a, 2),
                    t_b=round(c.t_b, 2), maneuver=sd.behavior or ('moving' if abs(sd.v) > p.MNV_V_MOVE else 'unknown'),
                    sweep_clear=round(clear, 2))
        why = None
        if not self.free_fn(sigma, p.FREE_R_STOP):
            why = 'sigma_not_free'
        elif clear < p.PHYS_CLEAR:
            why = 'sigma_in_sweep'
        elif any(r.name not in (G, D) and math.dist(sigma, r.xy) < p.OTHER_CLEAR_STOP for r in self.states.values()):
            why = 'sigma_near_third'
        elif not self._pausable(sg, rg):
            why = 'not_pausable'
        elif rg.yields_goal >= p.YIELDS_PER_GOAL:
            why = 'yield_budget'
        if why is None:
            self.counts['maneuver_yields'] += 1
            self._start_yield(G, D, sigma, 'maneuver', base, cmds, swapped=False)
            return
        self.counts['maneuver_pass'] += 1
        self._ev(cmds, 'maneuver_pass', robot=G, peer=D, why=why, sigma=[round(sigma[0], 2), round(sigma[1], 2)],
                 **base)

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
        repeat = False
        if p.REPEAT_GUARD:
            last = self.unresolved.get(pair_key(a, b))
            if last is not None and self.now - last[0] <= p.REPEAT_WINDOW:
                xa, xb = self.states[pair_key(a, b)[0]].xy, self.states[pair_key(a, b)[1]].xy
                if math.dist(xa, last[1]) < p.STUCK_MOVE and math.dist(xb, last[2]) < p.STUCK_MOVE:
                    repeat = True
                    self.counts['joint_repeats'] += 1
                    self._ev(cmds, 'joint_repeat_no_progress', pair=list(pair_key(a, b)),
                             since_unresolved_s=round(self.now - last[0], 1))
        for n, o in ((Y, P), (P, Y)):
            rr, st = self._rec(n), self.states[n]
            if not self._pausable(st, rr):
                continue
            rr.yields_goal += 1
            self._age_mark(n)
            self._set(rr, PAUSING, peer=o, pref=Y, after=JOINT_HOLD, reissue=True, pause_attempts=0,
                      t_request=self.now, verifier=StopVerifier(self.now), hold_start=None, abs_deferred=False,
                      joint_start=self.now, retreat_used=False, s_ticks=0, release_used=False, rel_ticks=0,
                      rel_diag_done=False, release_watch=None, repeat=repeat)
        # whichever robot was paused starts its hold clock when verified; make the pair share one start
        for n in (Y, P):
            self._rec(n).joint_start = self.now

    def _aging_kept(self, st, rec):
        """P1: True when the new goal only retries the same navigation from the same blocking episode."""
        p = self.p
        if not p.AGING_PERSIST or rec.yields_goal <= 0 or rec.age_xy is None or rec.age_dest is None or not st.path:
            return False
        return (math.dist(st.xy, rec.age_xy) < p.W
                and math.dist((float(st.path[-1][0]), float(st.path[-1][1])), rec.age_dest) <= p.AGE_DEST_TOL)

    def _age_mark(self, name):
        """P1: remember where / for which destination the robot accumulated its aging."""
        if not self.p.AGING_PERSIST:
            return
        st, rec = self.states.get(name), self._rec(name)
        if st is not None and st.path:
            rec.age_xy = st.xy
            rec.age_dest = (float(st.path[-1][0]), float(st.path[-1][1]))

    def _start_yield(self, Y, P, sigma, how, base, cmds, swapped):
        ry = self._rec(Y)
        ry.yields_goal += 1
        self._age_mark(Y)
        self._set(ry, PAUSING, peer=P, after=YIELDING, reissue=True, pause_attempts=0, t_request=self.now,
                  verifier=StopVerifier(self.now), hold_start=None, abs_deferred=False, retreat_used=False, s_ticks=0, reason=None)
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
                              t_request=self.now, verifier=StopVerifier(self.now), hold_start=None, abs_deferred=False,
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
