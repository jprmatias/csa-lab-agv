"""Traffic layer of the 2D plant.

* CollisionMonitorEmulation  Nav2 Collision Monitor polygons (merged config: SafetyStop velocity polygons,
                             SafetySlow, HullApproach) applied to PEER AGV bodies only (no LiDAR, no static map).
* CollisionChecker           independent geometric check: body overlap between AGVs (2 x R_BODY), body vs map,
                             clearance violations (< PHYS_CLEAR). Never influences motion; it only reports.
* plan_detour                what the LCR design assumes Nav2 does for a STATIONARY obstacle: the global planner
                             routes around it when static space allows, keeping PASS_CLEAR. Also answers the
                             LCR 'bypass_query' (ComputePathToPose) with the same geometry.
* ArbiterAdapter             builds conflict_resolution.RobotState from the engine (same fields the ROS node
                             local_conflict_resolver.build_states fills), runs the UNCHANGED patched
                             ConflictArbiter.step(), and turns its commands into plant actions with latencies.
"""
from __future__ import annotations

import math
import os

import conflict_resolution as cr
from .plant import PathLine, wrap

R_BODY = cr.Params().R_BODY
PHYS_CLEAR = cr.Params().PHYS_CLEAR


def _poly_box(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), max(xs), min(ys), max(ys)


def _circle_box(px, py, r, box):   # kept for the collision checker / tests
    x0, x1, y0, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return dx * dx + dy * dy <= r * r


class CollisionMonitorEmulation:
    STOP, SLOW, APPROACH = cr.CM_STOP, cr.CM_SLOWDOWN, cr.CM_APPROACH

    # D1 (opt-in, CSA 2D only, NOT in the shared Nav2 YAML): 'straight_forward' stop polygon, the mirror image of the
    # configured straight_reverse one. For a near-straight FORWARD command (same |w| band as straight_reverse) the
    # trailing (rear) edge is trimmed by the same amount straight_reverse trims the trailing front edge (0.35 -> 0.24),
    # so peer points that only lie BEHIND the robot no longer stop a motion that moves away from them. Leading-side
    # protection (front edge, sides) is unchanged; any turning command still uses default_stop.
    FORWARD_BAND = (0.005, 1.0)

    def __init__(self, nav2_params, spacing=0.05, forward_polygon=False):
        cm = nav2_params['collision_monitor']['ros__parameters']
        import yaml
        stop = cm['SafetyStop']
        self.min_points = int(stop.get('min_points', 2))
        self.stop_polys = []
        for name in stop['velocity_polygons']:
            p = stop[name]
            self.stop_polys.append((float(p['linear_min']), float(p['linear_max']), float(p['theta_min']),
                                    float(p['theta_max']), _poly_box(yaml.safe_load(p['points']))))
        self.forward_polygon = bool(forward_polygon)
        if self.forward_polygon:
            rev = _poly_box(yaml.safe_load(stop['straight_reverse']['points']))
            dflt = _poly_box(yaml.safe_load(stop['default_stop']['points']))
            trim = dflt[1] - rev[1]                     # how much straight_reverse trims the trailing (front) edge
            r = stop['straight_reverse']
            box = (dflt[0] + trim, dflt[1], dflt[2], dflt[3])
            self.stop_polys.insert(0, (self.FORWARD_BAND[0], self.FORWARD_BAND[1], float(r['theta_min']),
                                       float(r['theta_max']), box))
        self.slow_box = _poly_box(yaml.safe_load(cm['SafetySlow']['points']))
        self.slow_min_points = int(cm['SafetySlow'].get('min_points', self.min_points))
        self.slow_ratio = float(cm['SafetySlow']['slowdown_ratio'])
        self.hull = _poly_box(yaml.safe_load(cm['HullApproach']['points']))
        self.ttc = float(cm['HullApproach']['time_before_collision'])
        # Peer body as the LiDAR sees it: points on the PHYSICAL hull (HullApproach is documented as hull + 0.02 m).
        x0, x1, y0, y1 = self.hull
        x0, x1, y0, y1 = x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02
        pts = []
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)),
                                   ((x0, y1), (x0, y0))):
            n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing)))
            pts += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
        self.peer_pts = pts

    def stop_box(self, v, w):
        for lo, hi, tlo, thi, box in self.stop_polys:
            if lo <= v <= hi and tlo <= w <= thi:
                return box
        return self.stop_polys[-1][4]

    def evaluate(self, pose, v, w, peers):
        """(action, scale, v_cap) for one robot; v, w = smoothed command; peers = [(x, y, yaw)].

        Points-based like nav2_collision_monitor: a polygon fires when >= min_points peer-hull points lie inside it.
        stop -> twist x 0; slowdown -> twist x slowdown_ratio; approach -> linear speed limited so the hull keeps
        >= time_before_collision to the first point on its straight-line sweep. v_cap None = no approach limit."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        local = []
        for qx, qy, qyaw in peers:
            dx, dy = qx - x, qy - y
            if dx * dx + dy * dy > 1.0:          # beyond every polygon + hull extent
                continue
            cq, sq = math.cos(qyaw), math.sin(qyaw)
            for ux, uy in self.peer_pts:
                wx, wy = dx + cq * ux - sq * uy, dy + sq * ux + cq * uy
                local.append((c * wx + s * wy, -s * wx + c * wy))
        if not local:
            return 0, 1.0, None

        def count(box):
            x0, x1, y0, y1 = box
            return sum(1 for px, py in local if x0 <= px <= x1 and y0 <= py <= y1)

        if count(self.stop_box(v, w)) >= self.min_points:
            return self.STOP, 0.0, None
        scale, cap, action = 1.0, None, 0
        if count(self.slow_box) >= self.slow_min_points:
            scale, action = self.slow_ratio, self.SLOW
        if abs(v) > 0.01:
            hx0, hx1, hy0, hy1 = self.hull
            d = [px - hx1 if v > 0 else hx0 - px for px, py in local if hy0 <= py <= hy1]
            d = sorted(x for x in d if x >= -1e-9)
            if len(d) >= self.min_points:
                cap = max(0.0, d[self.min_points - 1]) / self.ttc
                if action == 0:
                    action = self.APPROACH
        return action, scale, cap


def _hull_world(x, y, yaw, hull):
    x0, x1, y0, y1 = hull
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def _rects_overlap(A, B):
    """Separating-axis test for two convex quadrilaterals (touching counts as contact)."""
    for P in (A, B):
        for i in range(4):
            ax, ay = P[i]
            bx, by = P[(i + 1) % 4]
            nx, ny = ay - by, bx - ax
            pa = [nx * x + ny * y for x, y in A]
            pb = [nx * x + ny * y for x, y in B]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


class CollisionChecker:
    """Reports contacts; never moves robots.

    Robot-robot COLLISION = the oriented physical hulls intersect (HullApproach polygon minus its documented 0.02 m
    margin), i.e. what a Gazebo contact sensor reports. NEAR MISS = centre distance < 2 R_BODY (the LCR's
    circumscribed-circle body), reported separately. Static: body circle R_BODY vs blocked map cells."""

    def __init__(self, geo, r=R_BODY, phys_clear=PHYS_CLEAR, hull=None):
        self.geo, self.r, self.phys = geo, r, phys_clear
        self.hull = hull or (-0.197, 0.073, -0.153, 0.153)
        self.contacts = set()           # active hull contacts
        self.collisions = []            # (t, a, b, centre distance)
        self.near_active = set()
        self.near_misses = []           # (t, a, b, centre distance) circle overlaps without hull contact
        self.static_hits = []           # (t, agv, clearance)
        self.static_active = set()
        self.near_s = 0.0               # sim s summed over pairs closer than PHYS_CLEAR
        self.min_gap = math.inf

    def check(self, t, dt, agvs):
        names = sorted(agvs)
        reach = 2 * math.hypot(max(-self.hull[0], self.hull[1]), max(-self.hull[2], self.hull[3]))
        for i, a in enumerate(names):
            pa = agvs[a].body
            for b in names[i + 1:]:
                pb = agvs[b].body
                d = math.hypot(pa.x - pb.x, pa.y - pb.y)
                if d < self.min_gap:
                    self.min_gap = d
                key = (a, b)
                hit = d < reach and _rects_overlap(_hull_world(pa.x, pa.y, pa.yaw, self.hull),
                                                   _hull_world(pb.x, pb.y, pb.yaw, self.hull))
                if hit:
                    if key not in self.contacts:
                        self.contacts.add(key)
                        self.collisions.append((round(t, 2), a, b, round(d, 3)))
                else:
                    self.contacts.discard(key)
                if d < 2 * self.r - 1e-6 and not hit:
                    if key not in self.near_active:
                        self.near_active.add(key)
                        self.near_misses.append((round(t, 2), a, b, round(d, 3)))
                else:
                    self.near_active.discard(key)
                if d < self.phys:
                    self.near_s += dt
            # static: body vs blocked cells (cell-centre metric minus half a cell)
            clear = self.geo.clearance(pa.x, pa.y) - self.geo.resolution / 2
            if clear < self.r - 0.03:
                if a not in self.static_active:
                    self.static_active.add(a)
                    self.static_hits.append((round(t, 2), a, round(clear, 3)))
            else:
                self.static_active.discard(a)
        return self.collisions


def _segments_free(pts, geo, free_r, step=0.05):
    """True when every point of the polyline (sampled every <= step metres) keeps map clearance >= free_r."""
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = int(math.hypot(x1 - x0, y1 - y0) / step)
        for k in range(1, n + 1):          # endpoints are the already-checked samples
            f = k / (n + 1)
            if geo.clearance(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f) < free_r:
                return False
    return True


def plan_detour(path: PathLine, s0, robot_xy, q, geo, others, clearance=None, free_r=0.31, ramp=0.8,
                max_offset=1.2, *, projection=None, segment_check=False):
    """Detour of `path` (from arc s0, robot at robot_xy) around the stationary point q.

    segment_check=True also checks every detour segment continuously (WP03+ XL default; historical layouts keep the
    sample-only check so their deterministic traces are unchanged).
    Returns ('clear', None, d) when the path already keeps `clearance`, ('detour', PathLine, d) when a statically
    free detour exists, ('blocked', None, d) otherwise. The new PathLine starts at robot_xy.
    """
    c = (cr.Params().PASS_CLEAR + 0.05) if clearance is None else clearance
    if path is None or path.length - s0 < 0.2:
        return 'blocked', None, 0.0
    s_q, d_q = projection if projection is not None else path.project(q, s0)
    if d_q >= c - 1e-6:
        return 'clear', None, d_q
    step = 0.1
    # plateau [s_q - c, s_q + c] clipped to the path; ramps in from the robot at the earliest and back onto the
    # path by its end at the latest (the goal pose itself is never displaced). Every sample is re-checked below.
    p_lo, p_hi = max(s_q - c, s0 + 0.10), min(s_q + c, path.length)
    s_a = max(s0, p_lo - ramp)          # may start AT the robot: it rotates in place and leaves sideways
    s_b = min(path.length, p_hi + ramp)
    if math.dist(path.at(path.length), q) < c - 0.03:
        return 'blocked', None, d_q          # the goal itself is too close to the obstacle
    if p_hi >= s_b - 1e-6:
        p_hi = max(p_lo, s_b - 0.3)

    def tangent(s):
        hs = [path.heading(min(max(s + k, 0.0), path.length - 1e-6)) for k in (-0.3, 0.0, 0.3)]
        tx = sum(math.cos(h) for h in hs)
        ty = sum(math.sin(h) for h in hs)
        n = math.hypot(tx, ty) or 1.0
        return tx / n, ty / n

    # ONE displacement direction for the whole detour (the normal at the closest approach): around a corner the
    # detour is a translation of the path section, never a fold towards the obstacle.
    qx, qy = path.at(s_q)
    tx, ty = path.heading(min(s_q, path.length - 1e-6)), None
    tx, ty = math.cos(tx), math.sin(tx)
    lat = (q[0] - qx) * -ty + (q[1] - qy) * tx
    d_now = math.dist(robot_xy, q)
    sides = (-1, 1) if lat >= 0 else (1, -1)
    best = None
    for side in sides:
        o = lat + side * c
        if abs(o) > max_offset:
            continue
        nx, ny = -ty * o, tx * o
        pts, ok, dmin = [], True, math.inf
        n_steps = max(2, int((s_b - s_a) / step))
        for k in range(n_steps + 1):
            s = s_a + (s_b - s_a) * k / n_steps
            if s < p_lo:
                f = (s - s_a) / max(1e-6, p_lo - s_a)
            elif s > p_hi:
                f = (s_b - s) / max(1e-6, s_b - p_hi)
            else:
                f = 1.0
            px, py = path.at(s)
            x, y = px + nx * f, py + ny * f
            if geo.clearance(x, y) < free_r:
                ok = False
                break
            dq = math.hypot(x - q[0], y - q[1])
            dmin = min(dmin, dq)
            # never closer to the obstacle than the robot already is, and >= c once there is room for it
            if dq < min(c - 0.03, d_now - 0.01) or any(math.hypot(x - ox, y - oy) < PHYS_CLEAR for ox, oy in others):
                ok = False
                break
            pts.append((x, y))
        # Sample points are 0.1 m apart ALONG the path, but where the lateral ramp is short (robot already beside
        # the peer) consecutive displaced points can be up to max_offset apart: check every polyline segment
        # (robot -> first point included) continuously, as the robot will drive it.
        if ok and segment_check and not _segments_free([robot_xy] + pts, geo, free_r):
            ok = False
        if ok:
            best = (pts, dmin)
            break
    if best is None:
        return 'blocked', None, d_q
    pts, dmin = best
    i_a, i_b = path.seg(s_a), path.seg(s_b)
    i0 = path.seg(s0)
    new_pts = [robot_xy]
    for k in range(i0 + 1, i_a + 1):
        if path.cum[k] > s0 + 1e-6 and path.cum[k] < s_a - 1e-6:
            new_pts.append(path.pts[k])
    new_pts.extend(pts)
    for k in range(i_b + 1, len(path.pts)):
        if path.cum[k] > s_b + 1e-6:
            new_pts.append(path.pts[k])
    new = PathLine(new_pts)
    marks = []
    for s_m, name in path.marks:
        if s_m <= s0 + 1e-6:
            continue
        s_new = new.project(path.at(s_m), marks[-1][0] if marks else 0.0)[0]
        marks.append((s_new, name))
    new.marks = marks
    return 'detour', new, dmin


class ArbiterAdapter:
    """Runs the shared LCR (conflict_resolution.ConflictArbiter) on 2D states. F1/F2 on unless CSA_LCR_F1F2=0;
    F3 (wait-for cycle resolution) on unless CSA_LCR_F3=0 (the Params default, used by Gazebo, is off)."""

    def __init__(self, layout, *, terminal_action='cancel', fixes=None, f3=None, path_horizon=8.0, held_obstacle=False,
                 stalled_peer=False, held_clear=None, aging_persist=False):
        if fixes is None:
            fixes = os.environ.get('CSA_LCR_F1F2', '1') != '0'
        if f3 is None:
            f3 = os.environ.get('CSA_LCR_F3', '1') != '0'
        self.params = cr.Params(TERMINAL_ACTION=terminal_action, MANEUVER_AWARE=fixes, JOINT_RELEASE=fixes,
                                REPEAT_GUARD=fixes, CYCLE_RESOLVE=f3, HELD_OBSTACLE=bool(held_obstacle),
                                STALLED_PEER=bool(stalled_peer), HELD_CLEAR=held_clear,
                                AGING_PERSIST=bool(aging_persist))
        bays = list(layout.bays.values())
        self.approaches = [(d['approach']['x'], d['approach']['y']) for d in bays]
        self.free = layout.freemap.free
        self.arb = cr.ConflictArbiter(self.free, self.params, scan_clear_fn=self.scan_clear,
                                      protected_fn=self.protected, bays=bays)
        self.geo = layout.geo
        self.horizon = path_horizon
        self.agvs = {}
        self.ticks = 0
        self.compute_s = 0.0

    def protected(self, xy):
        return any(math.dist(xy, a) < self.params.RETREAT_DOCK_CLEAR for a in self.approaches)

    def scan_clear(self, name, pose, end):
        """LiDAR 'holding corridor clear' substitute: straight segment pose->end keeps R_BODY+margin from every
        other AGV body and the map (the ROS node uses the live scan; here the scan IS the other bodies)."""
        x0, y0 = pose[0], pose[1]
        n = max(2, int(math.dist((x0, y0), end) / 0.05))
        for k in range(n + 1):
            x = x0 + (end[0] - x0) * k / n
            y = y0 + (end[1] - y0) * k / n
            if self.geo.clearance(x, y) < R_BODY:
                return False
            for other, a in self.agvs.items():
                if other != name and math.hypot(a.body.x - x, a.body.y - y) < 2 * R_BODY + 0.08:
                    return False
        return True

    def state(self, a, now):
        b = a.body
        path = []
        if a.goal_active and b.path is not None:
            path = _truncate(b.path.remaining(b.s, (b.x, b.y)), self.horizon)
        moving = a.goal_active and not a.paused and now >= a.goal_start_at
        return cr.RobotState(
            name=a.name, pose=(b.x, b.y, b.yaw), v=b.v, w=b.w, goal_active=a.goal_active,
            goal_id=a.goal_id if a.goal_active else None, path=path,
            path_age=min(0.5, max(0.0, now - a.path_t)) if path else 1e9,
            cm_action=a.cm_action, cm_since=a.cm_since if a.cm_action == cr.CM_STOP else None,
            follow_path_active=moving, follow_path_executing=moving,
            behavior_active=a.behavior is not None, behavior=a.behavior,
            last_nonzero_cmd_stamp=b.last_nonzero_cmd, fresh=True, pausable=True,
            bypass=None if a.bypass is None else (now - a.bypass[0], a.bypass[1], a.bypass[2], a.bypass[3]))

    def remove_offline(self, names):
        # Physical clearance checks still use self.agvs. Remove cooperative history only.
        for name in names:
            self.arb.rec.pop(name, None)
            self.arb.hist.pop(name, None)
            self.arb.last_behavior.pop(name, None)
            self.arb.edges.pop(name, None)

    def step(self, now, agvs):
        import time as _t
        t0 = _t.perf_counter()
        self.agvs = agvs
        states = {n: self.state(a, now) for n, a in sorted(agvs.items()) if a.stage != 'OFFLINE'}
        cmds = self.arb.step(now, states)
        self.ticks += 1
        self.compute_s += _t.perf_counter() - t0
        return cmds, states

    def mode(self, name):
        rec = self.arb.rec.get(name)
        return rec.mode if rec else cr.FREE


def _truncate(pts, horizon):
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        d = math.dist(a, b)
        if acc + d >= horizon:
            f = (horizon - acc) / d if d > 0 else 0
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
            return out
        out.append(b)
        acc += d
    return out
