"""Kinematic AGV plant: polyline following, rotate-in-place, straight docking moves, Nav2-like command chain.

Command chain per step (mirrors the real stack, without DWB / costmaps / LiDAR / AMCL):
  controller cmd (cmd_vel_nav)  ->  velocity smoother (open loop, Nav2 velocity_smoother limits)
  ->  Collision Monitor emulation (stop / slowdown / approach caps, peers only)  ->  robot motion.
The controller command is what the LCR StopVerifier sees as 'last_nonzero_cmd'; the robot velocity is 'odom'.
Position along a route is integrated on the polyline arc length (no lateral drift, no teleporting): x, y change
only by v*dt along the path, yaw only by w*dt.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field


def wrap(a):
    return math.remainder(a, math.tau)


class PathLine:
    """Polyline with arc-length parametrisation. `marks` = [(s, node_name)] for graph nodes on the path."""

    __slots__ = ('pts', 'cum', 'length', 'marks', 'headings', 'segments')

    def __init__(self, pts, marks=()):
        clean = [tuple(map(float, pts[0]))]
        for p in pts[1:]:
            if math.dist(p, clean[-1]) > 1e-6:
                clean.append((float(p[0]), float(p[1])))
        self.pts = clean
        self.cum = [0.0]
        for a, b in zip(clean, clean[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.length = self.cum[-1]
        self.headings = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(clean, clean[1:])]
        self.marks = list(marks)
        self.segments = []
        for a, b in zip(clean, clean[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            l2 = dx * dx + dy * dy
            self.segments.append((a[0], a[1], dx, dy, l2, math.sqrt(l2)))

    def seg(self, s):
        if len(self.pts) < 2:
            return 0
        i = bisect.bisect_right(self.cum, s) - 1
        return max(0, min(i, len(self.pts) - 2))

    def at(self, s):
        if len(self.pts) < 2:
            return self.pts[0]
        s = max(0.0, min(s, self.length))
        i = self.seg(s)
        ln = self.cum[i + 1] - self.cum[i]
        f = 0.0 if ln < 1e-12 else (s - self.cum[i]) / ln
        a, b = self.pts[i], self.pts[i + 1]
        return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])

    def heading(self, s):
        if not self.headings:
            return None
        return self.headings[self.seg(min(max(s, 0.0), self.length - 1e-9))]

    def next_turn(self, s):
        """(distance to the next vertex with a heading change, turn angle) after arc length s, or (inf, 0)."""
        i = self.seg(s)
        for k in range(i + 1, len(self.pts) - 1):
            turn = abs(wrap(self.headings[k] - self.headings[k - 1]))
            if turn > 0.05:
                return self.cum[k] - s, turn
        return math.inf, 0.0

    def remaining(self, s, pose_xy=None):
        i = self.seg(s)
        head = [pose_xy if pose_xy is not None else self.at(s)]
        return head + self.pts[i + 1:]

    def project(self, xy, s_lo=0.0, s_hi=None):
        """Arc length of the closest point to xy within [s_lo, s_hi]."""
        s_hi = self.length if s_hi is None else s_hi
        best, bd = s_lo, math.inf
        cum = self.cum
        i = max(0, bisect.bisect_left(cum, s_lo - 1e-9) - 1)
        for i in range(i, len(self.segments)):
            lo, hi = cum[i], cum[i + 1]
            if lo > s_hi + 1e-9:
                break
            ax, ay, dx, dy, l2, length = self.segments[i]
            f = max(0.0, min(1.0, ((xy[0] - ax) * dx + (xy[1] - ay) * dy) / l2))
            s = min(max(lo + f * length, s_lo), s_hi)
            if lo <= s < hi:
                u = (s - lo) / (hi - lo) if hi - lo >= 1e-12 else 0.0
                q = ax + u * dx, ay + u * dy
            elif s == hi and i + 1 < len(self.segments):
                q = self.pts[i + 1]
            else:
                q = self.at(s)
            d = math.dist(q, xy)
            if d < bd:
                best, bd = s, d
        return best, bd

    def min_distance(self, q, s_lo=0.0):
        return self.project(q, s_lo)[1]


@dataclass
class Limits:
    """Nav2 limits (velocity_smoother / DWB / docking), read from the merged config by the engine."""
    v_cruise: float = 0.5          # graph V_NOMINAL (DWB max_vel_x 0.6)
    v_max: float = 0.6
    a_acc: float = 0.6             # velocity_smoother max_accel
    a_dec: float = 0.8             # velocity_smoother max_decel
    w_max: float = 1.2
    alpha_acc: float = 1.8
    alpha_dec: float = 2.0
    v_reverse: float = 0.18        # smoother min_velocity
    dock_speed: float = 0.20       # physical_docking.DOCK_SPEED
    rotate_threshold: float = 0.35  # heading error above which the controller rotates in place
    yaw_tol: float = 0.05          # final heading tolerance (the 2D plant aligns exactly; Nav2 allows 0.25)
    k_heading: float = 2.5


@dataclass
class Body:
    x: float
    y: float
    yaw: float
    lim: Limits
    v: float = 0.0                 # robot (odom) velocities
    w: float = 0.0
    v_sm: float = 0.0              # smoother state (open loop)
    w_sm: float = 0.0
    v_cmd: float = 0.0             # controller output (cmd_vel_nav)
    w_cmd: float = 0.0
    last_nonzero_cmd: float | None = None
    odo: float = 0.0
    # motion primitives
    path: PathLine | None = None
    s: float = 0.0
    goal_yaw: float | None = None
    aligned: bool = False
    straight: tuple | None = None  # (x0, y0, yaw_axis, signed_distance, speed): straight move along yaw_axis
    straight_s: float = 0.0
    extras: dict = field(default_factory=dict)

    @property
    def xy(self):
        return self.x, self.y

    # -- controller -----------------------------------------------------------------------------------------
    def control_path(self, paused):
        """Controller command for path following (pure kinematic 'turn then go' tracker)."""
        L = self.lim
        p = self.path
        if paused or p is None:
            return 0.0, 0.0, False
        remaining = p.length - self.s
        if remaining > 1e-3:
            h = p.heading(self.s)
            err = wrap(h - self.yaw)
            w = max(-L.w_max, min(L.w_max, L.k_heading * err))
            if abs(err) > L.rotate_threshold:
                return 0.0, w, False
            d_turn, turn = p.next_turn(self.s)
            v_turn = 0.0 if turn > L.rotate_threshold else L.v_cruise * (1 - turn / L.rotate_threshold)
            v = min(L.v_cruise * math.cos(err),
                    math.sqrt(v_turn ** 2 + 2 * L.a_dec * max(d_turn, 0.0)),
                    math.sqrt(2 * L.a_dec * remaining) + 0.02)
            return max(v, 0.0), w, False
        if self.goal_yaw is None:
            return 0.0, 0.0, True
        err = wrap(self.goal_yaw - self.yaw)
        if abs(err) <= L.yaw_tol:
            return 0.0, 0.0, abs(self.w) < 0.02
        return 0.0, max(-L.w_max, min(L.w_max, L.k_heading * err)), False

    def control_straight(self, paused):
        if paused or self.straight is None:
            return 0.0, 0.0, False
        _, _, _, dist, speed = self.straight
        remaining = abs(dist) - self.straight_s
        if remaining <= 1e-3:
            return 0.0, 0.0, abs(self.v) < 0.01
        v = min(speed, math.sqrt(2 * self.lim.a_dec * remaining) + 0.02)
        return (v if dist > 0 else -v), 0.0, False

    # -- smoother + CM + integration ------------------------------------------------------------------------
    def apply(self, v_cmd, w_cmd, dt, t, cm=None):
        """cm: None or (scale, v_cap) from the emulated Collision Monitor (scale 0 = stop, v_cap = approach limit)."""
        L = self.lim
        self.v_cmd, self.w_cmd = v_cmd, w_cmd
        if abs(v_cmd) > 0.01 or abs(w_cmd) > 0.02:
            self.last_nonzero_cmd = t

        def ramp(cur, tgt, acc, dec):
            if abs(tgt) > abs(cur) and tgt * cur >= 0:
                return cur + max(-acc * dt, min(acc * dt, tgt - cur))
            return cur + max(-dec * dt, min(dec * dt, tgt - cur))

        self.v_sm = ramp(self.v_sm, v_cmd, L.a_acc, L.a_dec)
        self.w_sm = ramp(self.w_sm, w_cmd, L.alpha_acc, L.alpha_dec)
        v, w = self.v_sm, self.w_sm
        if cm is not None:
            scale, cap = cm
            v, w = v * scale, w * scale
            if cap is not None:
                v = max(-cap, min(cap, v))
        self.v, self.w = v, w
        return v, w

    def integrate_path(self, dt):
        p = self.path
        if abs(self.v) > 0:
            ds = self.v * dt
            if ds > 0:
                ds = min(ds, p.length - self.s)
            self.s = max(0.0, self.s + ds)
            nx, ny = p.at(self.s)
            self.odo += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
        self.yaw = wrap(self.yaw + self.w * dt)

    def integrate_straight(self, dt):
        x0, y0, axis, dist, _ = self.straight
        if abs(self.v) > 0:
            ds = abs(self.v) * dt
            ds = min(ds, abs(dist) - self.straight_s)
            self.straight_s += ds
            sign = 1.0 if dist > 0 else -1.0
            nx = x0 + sign * self.straight_s * math.cos(axis)
            ny = y0 + sign * self.straight_s * math.sin(axis)
            self.odo += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
        self.yaw = wrap(self.yaw + self.w * dt)

    def integrate_free(self, dt):
        """No primitive: only residual rotation / braking in place (never translates off a path)."""
        self.yaw = wrap(self.yaw + self.w * dt)
