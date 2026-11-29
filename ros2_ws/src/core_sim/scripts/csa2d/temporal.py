"""Space-time traffic model shared by ACO Phase 2B and the congestion-aware Dijkstra baseline.

The model turns the engine's TrafficPrediction (timed routes of every active AGV) and the fleet snapshot (docking,
stationary, held robots) into a SOFT reservation table and prices a timed route against it.

Resources
  node zone   every graph node u has a zone Z(u) = nodes closer than `zone_radius_m` (default 1.0 m, the LCR conflict
              radius W = 0.9 m plus margin). Two robots near interfering nodes at overlapping times are a
              crossing / merging / docking conflict - the dominant LCR hold causes in the 15-AGV baseline.
  corridor    the undirected corridor of a directed edge. Opposite directions overlapping in time = head-on;
              the same direction closer than `headway_s` = following (Collision Monitor slow-downs).
  dwell       an AGV whose route ends at a bay access node stays there for settle + ENTER (+ settle + EXIT for a
              pickup); robots currently docking / settling occupy the nodes around their pose.
  stationary  robots that are stopped without a route (retry, unresolved, cancelled, idle off a Home) occupy the
              nodes around their pose for an unknown time; entering them is expensive (NavFn would route around).

Uncertainty
  predicted times are not guarantees (baseline mean |ETA error| 21.6 s). Each occupancy interval is padded by
  margin0 + margin_rate * lookahead on both sides, weighted by confidence 1 / (1 + lookahead / confidence_tau),
  ignored beyond `horizon_s`, and every nominal duration is stretched by an online ETA calibration factor rho
  estimated from completed legs (actual / nominal, EMA, bounded). Plans are re-evaluated periodically against
  fresh observations instead of being trusted.

LCR hold memory (option `hold_memory`, default OFF; on in `dijkstra_ca_hm` and `aco_2c`)
  HISTORICAL evidence, kept separate from the two other kinds of information above: CURRENT congestion (held /
  stationary / docking robots, inserted as presences) and PREDICTED congestion (the other robots' timed routes).
  The planner observes the fleet at every planning / coordination call (telemetry a fleet manager has: pose, LCR
  mode, route progress) and learns, per graph node u, the observed LCR hold per robot pass,
      E(u) = H(u) / (N(u) + prior)        H = held robot-seconds attributed to u, N = robot passes through u,
  both exponentially decayed with time constant `hm_tau_s` (recent evidence only; a node is never marked bad for
  ever). E(u) is an EXPECTED WAIT when a route departs from u: wait = max(predicted wait, hm_weight * E(u)), capped
  at max_wait_s. Taking the max (not the sum) keeps a hold the occupancy model already predicts from being counted
  twice; E(u) only adds the residual, systematic delay the model does not see (crossing / merging arbitration).

Cost of a conflict (seconds, comparable with travel time):
  zone      conf * (f_node + w_node * overlap)
  head-on   conf * (f_head + w_head * overlap)
  following conf * w_follow * (headway - |entry time difference|)
  stationary conf * stationary_cost
Expected waiting (wait_fraction * overlap, capped) shifts the planning clock, so later conflicts are evaluated
at the delayed times (genuine space-time propagation).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

INF = float('inf')
ROUTE_PHASES = ('ROUTE',)
DOCK_PHASES = ('ENTER', 'EXIT', 'SETTLE', 'RETREAT_BAY', 'ESCAPE')


@dataclass
class TemporalParams:
    horizon_s: float = 60.0
    margin0_s: float = 0.75
    margin_rate: float = 0.06
    confidence_tau_s: float = 40.0
    zone_radius_m: float = 1.0
    node_half_s: float = 1.0            # time a passing robot spends inside a node zone on each side of the node
    w_node: float = 1.0
    f_node: float = 2.0
    w_head: float = 1.5
    f_head: float = 6.0
    headway_s: float = 2.0
    w_follow: float = 0.3
    stationary_cost: float = 25.0
    stationary_s: float = 20.0
    hold_guess_s: float = 4.0
    # Model revision v2 (evaluated, OFF by default: not better on the tuning seeds, see the Phase 2B report)
    hold_growth: bool = False           # expected hold grows with the time already stopped; long stops = stationary
    dock_sweep: bool = False            # bay manoeuvres also occupy the access node / aisle in front of the bay
    edge_block: bool = False            # stationary robots block nearby edges (NavFn costmap rule)
    persistent_stop_s: float = 10.0     # stopped longer than this: treated as a stationary obstacle
    block_radius_m: float = 0.82        # edges passing this close to a stationary robot are blocked (PASS_CLEAR+R_BODY,
                                        # the engine's NavFn costmap rule in _stationary_obstacle_edges)
    wait_fraction: float = 0.5
    max_wait_s: float = 15.0
    calibrate: bool = True
    calib_gain: float = 0.5             # rho = 1 + gain * (observed ratio - 1)
    calib_min: float = 1.0
    calib_max: float = 1.5
    calib_ema: float = 0.2
    calib_min_legs: int = 3
    # LCR hold memory (historical conflict feedback; OFF by default, see the module docstring)
    hold_memory: bool = False
    hm_tau_s: float = 300.0             # decay time constant of the observed holds and passes
    hm_prior_passes: float = 3.0        # pseudo-passes with zero hold (shrinks estimates from few observations)
    hm_weight: float = 1.0
    hm_attach_m: float = 0.6            # a held robot within this distance of a node is attributed to it
    hm_max_gap_s: float = 2.0           # at most this much held time is credited between two observations


# ------------------------------------------------------------------------------------------------ static geometry
class StaticModel:
    """Per-graph precomputation: zones, corridors, directions, headings, reverse adjacency, goal lower bounds."""

    def __init__(self, graph, zone_radius_m=1.0):
        self.graph = g = graph
        n, m = len(g.nodes), len(g.edges)
        self.xy = [nd.xy for nd in g.nodes]
        self.service = [nd.service_point for nd in g.nodes]
        r2 = zone_radius_m * zone_radius_m
        self.zone = [[v for v in range(n) if (self.xy[u][0] - self.xy[v][0]) ** 2
                      + (self.xy[u][1] - self.xy[v][1]) ** 2 < r2] for u in range(n)]
        corridors = {}
        self.corr = [0] * m
        self.dir = [1] * m
        self.length = [0.0] * m
        self.heading = [0.0] * m
        self.start = [0] * m
        self.end = [0] * m
        for ei, e in enumerate(g.edges):
            c = e.meta.get('corridor') or f'e{e.id}'
            self.corr[ei] = corridors.setdefault(c, len(corridors))
            rev = e.meta.get('reverse_edge_id')
            self.dir[ei] = 1 if rev is None or e.id < int(rev) else -1
            u, v = g.node_index[e.start], g.node_index.get(e.end, -1)
            self.start[ei], self.end[ei] = u, v
            self.length[ei] = e.length
            a, b = self.xy[u], self.xy[v] if v >= 0 else self.xy[u]
            self.heading[ei] = math.atan2(b[1] - a[1], b[0] - a[0])
        self.n_corridors = len(corridors)
        self.corridor_name = {i: c for c, i in corridors.items()}
        self.radj = [[] for _ in range(n)]
        for ei in range(m):
            if self.end[ei] >= 0:
                self.radj[self.end[ei]].append(ei)
        self._lb = {}

    def edges_near(self, xy, radius):
        out = []
        for ei in range(len(self.start)):
            v = self.end[ei]
            if v < 0:
                continue
            (ax, ay), (bx, by) = self.xy[self.start[ei]], self.xy[v]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            f = 0.0 if l2 == 0 else max(0.0, min(1.0, ((xy[0] - ax) * dx + (xy[1] - ay) * dy) / l2))
            if math.hypot(ax + f * dx - xy[0], ay + f * dy - xy[1]) < radius:
                out.append(ei)
        return out

    def nodes_near(self, xy, radius):
        r2 = radius * radius
        return [i for i, p in enumerate(self.xy) if (p[0] - xy[0]) ** 2 + (p[1] - xy[1]) ** 2 < r2]

    def lower_bound(self, goal, speed):
        """Static travel-time lower bound to `goal` (node index) from every node: reverse Dijkstra on length/v."""
        key = (goal, speed)
        lb = self._lb.get(key)
        if lb is None:
            lb = [INF] * len(self.xy)
            lb[goal] = 0.0
            heap = [(0.0, goal)]
            while heap:
                d, v = heapq.heappop(heap)
                if d > lb[v]:
                    continue
                for ei in self.radj[v]:
                    u = self.start[ei]
                    nd = d + self.length[ei] / speed
                    if nd < lb[u]:
                        lb[u] = nd
                        heapq.heappush(heap, (nd, u))
            self._lb[key] = lb
        return lb


_STATIC = {}


def static_model(graph, zone_radius_m=1.0):
    key = (id(graph), zone_radius_m)
    sm = _STATIC.get(key)
    if sm is None or sm.graph is not graph:
        sm = _STATIC[key] = StaticModel(graph, zone_radius_m)
    return sm


# ------------------------------------------------------------------------------------------------ calibration
class EtaCalibrator:
    """Online ratio actual / nominal travel time of completed legs (EMA), turned into a bounded stretch factor."""

    def __init__(self, p: TemporalParams):
        self.p = p
        self.ratio = None
        self.seen = 0
        self.n = 0

    def update(self, legs):
        p = self.p
        new = legs[self.seen:]
        self.seen = len(legs)
        for leg in new:
            est, act = leg.get('est_s'), leg.get('actual_s')
            if est is None or act is None or est < 5.0:
                continue
            r = max(0.5, min(4.0, act / est))
            self.ratio = r if self.ratio is None else (1 - p.calib_ema) * self.ratio + p.calib_ema * r
            self.n += 1

    @property
    def rho(self):
        p = self.p
        if not p.calibrate or self.ratio is None or self.n < p.calib_min_legs:
            return 1.0
        return max(p.calib_min, min(p.calib_max, 1.0 + p.calib_gain * (self.ratio - 1.0)))


# ------------------------------------------------------------------------------------------------ timed routes
class TimedRoute:
    """A route with predicted node / corridor occupancy (already padded with this route's own uncertainty)."""
    __slots__ = ('agv', 'nodes', 'edges', 't_arr', 't_dep', 'dwell', 'travel', 'penalty', 'source', 'node_iv',
                 'corr_iv', '_zone', '_corr', 'meta')

    def __init__(self, agv, nodes, edges, t_arr, t_dep, dwell=0.0, source='current', meta=None):
        self.agv, self.nodes, self.edges = agv, list(nodes), list(edges)
        self.t_arr, self.t_dep, self.dwell = list(t_arr), list(t_dep), dwell
        self.travel = (self.t_arr[-1] - self.t_dep[0]) if self.t_arr else 0.0
        self.penalty = 0.0
        self.source = source
        self.node_iv = []
        self.corr_iv = []
        self._zone = None
        self._corr = None
        self.meta = meta or {}

    @property
    def signature(self):
        return tuple(self.nodes)

    def build(self, sm: StaticModel, p: TemporalParams, now, conf_weight=1.0):
        """Padded occupancy intervals: (node, a, b, conf) and (corridor, dir, t_in, t_out, pad, conf)."""
        half = p.node_half_s
        self.node_iv, self.corr_iv = [], []
        last = len(self.nodes) - 1
        for k, u in enumerate(self.nodes):
            a, b = self.t_arr[k], self.t_dep[k]
            if k == last:
                b = a + self.dwell
            look = a - now
            if look > p.horizon_s:
                break
            look = max(0.0, look)
            m = p.margin0_s + p.margin_rate * look
            conf = conf_weight / (1.0 + look / p.confidence_tau_s)
            self.node_iv.append((u, a - half - m, b + half + m, conf))
        for k, ei in enumerate(self.edges):
            t_in, t_out = self.t_dep[k], self.t_arr[k + 1]
            look = t_in - now
            if look > p.horizon_s:
                break
            look = max(0.0, look)
            m = p.margin0_s + p.margin_rate * look
            conf = conf_weight / (1.0 + look / p.confidence_tau_s)
            self.corr_iv.append((sm.corr[ei], sm.dir[ei], t_in, t_out, m, conf))
        self._zone = self._corr = None
        return self

    def zone_map(self, sm):
        if self._zone is None:
            z = {}
            for u, a, b, conf in self.node_iv:
                for v in sm.zone[u]:
                    z.setdefault(v, []).append((a, b, conf))
            self._zone = z
        return self._zone

    def corr_map(self):
        if self._corr is None:
            c = {}
            for corr, d, t_in, t_out, m, conf in self.corr_iv:
                c.setdefault(corr, []).append((d, t_in, t_out, m, conf))
            self._corr = c
        return self._corr


def pair_cost(A: TimedRoute, B: TimedRoute, sm, p: TemporalParams):
    """Symmetric expected-delay cost of two timed routes (zone, head-on and following conflicts)."""
    cost = 0.0
    zA = A.zone_map(sm)
    for v, a, b, cb in B.node_iv:
        lst = zA.get(v)
        if lst:
            for a0, b0, ca in lst:
                ov = (b if b < b0 else b0) - (a if a > a0 else a0)
                if ov > 0.0:
                    cost += min(ca, cb) * (p.f_node + p.w_node * ov)
    cA = A.corr_map()
    for corr, d, t_in, t_out, m, cb in B.corr_iv:
        lst = cA.get(corr)
        if not lst:
            continue
        for d0, i0, o0, m0, ca in lst:
            if d0 != d:
                ov = min(t_out + m, o0 + m0) - max(t_in - m, i0 - m0)
                if ov > 0.0:
                    cost += min(ca, cb) * (p.f_head + p.w_head * ov)
            else:
                gap = abs(t_in - i0)
                if gap < p.headway_s:
                    cost += min(ca, cb) * p.w_follow * (p.headway_s - gap)
    return cost


# ------------------------------------------------------------------------------------------------ reservation table
class ReservationTable:
    """Soft occupancy of node zones and corridors by OTHER robots, indexed for O(1) lookup per resource.

    node_tab[u] holds every interval of a robot near a node in Z(u) (zones are expanded at insertion), so the cost of
    occupying node u is a scan of one short list. Entries: (a, b, agv, conf, fixed, rate)."""

    def __init__(self, sm: StaticModel, p: TemporalParams, now, rho=1.0):
        self.sm, self.p, self.now, self.rho = sm, p, now, rho
        self.node_tab = {}
        self.corr_tab = {}
        self.edge_block = {}              # edge index -> [(t0, t1, agv, cost)] (stationary robots near the edge)
        self.routes = {}                  # agv -> TimedRoute (current, as predicted)
        self.static = {}                  # agv -> [(node, a, b)] position based occupancy
        self.held = set()
        self.hm = None                    # per-node expected LCR hold (HoldMemory.expected) or None

    # ---- insertion
    def add_route(self, tr: TimedRoute):
        self.routes[tr.agv] = tr
        p = self.p
        for u, a, b, conf in tr.node_iv:
            entry = (a, b, tr.agv, conf, p.f_node, p.w_node)
            for v in self.sm.zone[u]:
                self.node_tab.setdefault(v, []).append(entry)
        for corr, d, t_in, t_out, m, conf in tr.corr_iv:
            self.corr_tab.setdefault(corr, []).append((d, t_in, t_out, m, conf, tr.agv))

    def add_presence(self, agv, xy, t0, t1, stationary):
        """Robot near xy during [t0, t1]: every node within the zone radius is occupied."""
        p = self.p
        look = max(0.0, t0 - self.now)
        m = p.margin0_s + p.margin_rate * look
        conf = 1.0 / (1.0 + look / p.confidence_tau_s)
        fixed, rate = (p.stationary_cost, 0.0) if stationary else (p.f_node, p.w_node)
        near = self.sm.nodes_near(xy, p.zone_radius_m)
        self.static.setdefault(agv, []).extend((u, t0, t1) for u in near)
        entry = (t0 - m, t1 + m, agv, conf, fixed, rate)
        for u in near:
            self.node_tab.setdefault(u, []).append(entry)
        if stationary and p.edge_block:
            for ei in self.sm.edges_near(xy, p.block_radius_m):
                self.edge_block.setdefault(ei, []).append((t0 - m, t1 + m, agv, conf * p.stationary_cost))

    def remove(self, agv):
        for k, lst in self.node_tab.items():
            if any(e[2] == agv for e in lst):
                self.node_tab[k] = [e for e in lst if e[2] != agv]
        for k, lst in self.corr_tab.items():
            if any(e[5] == agv for e in lst):
                self.corr_tab[k] = [e for e in lst if e[5] != agv]
        self.routes.pop(agv, None)

    def replace_route(self, tr: TimedRoute):
        old = self.routes.get(tr.agv)
        if old is not None:
            # only the route entries are removed: position presences of the same robot stay
            p = self.p
            olds = {(a, b, tr.agv, conf, p.f_node, p.w_node) for _, a, b, conf in old.node_iv}
            for k, lst in self.node_tab.items():
                self.node_tab[k] = [e for e in lst if e not in olds]
            for k, lst in self.corr_tab.items():
                self.corr_tab[k] = [e for e in lst if e[5] != tr.agv]
        self.add_route(tr)

    # ---- queries
    def node_cost(self, u, a, b, exclude):
        """(cost, overlap) of occupying the zone of node u during [a, b] (already padded by the caller)."""
        lst = self.node_tab.get(u)
        if not lst:
            return 0.0, 0.0
        cost = ov_sum = 0.0
        for a0, b0, agv, conf, fixed, rate in lst:
            if agv in exclude:
                continue
            ov = (b if b < b0 else b0) - (a if a > a0 else a0)
            if ov > 0.0:
                cost += conf * (fixed + rate * ov)
                ov_sum += ov
        return cost, ov_sum

    def block_cost(self, ei, t_in, t_out, exclude):
        lst = self.edge_block.get(ei)
        if not lst:
            return 0.0
        return sum(c for a0, b0, agv, c in lst if agv not in exclude and a0 < t_out and b0 > t_in)

    def corr_cost(self, ei, t_in, t_out, m, exclude):
        sm, p = self.sm, self.p
        cost = self.block_cost(ei, t_in - m, t_out + m, exclude) if self.edge_block else 0.0
        lst = self.corr_tab.get(sm.corr[ei])
        if not lst:
            return cost, 0.0
        d = sm.dir[ei]
        wait = 0.0
        for d0, i0, o0, m0, conf, agv in lst:
            if agv in exclude:
                continue
            if d0 != d:
                ov = min(t_out + m, o0 + m0) - max(t_in - m, i0 - m0)
                if ov > 0.0:
                    cost += conf * (p.f_head + p.w_head * ov)
                    wait += ov
            else:
                gap = abs(t_in - i0)
                if gap < p.headway_s:
                    cost += conf * p.w_follow * (p.headway_s - gap)
                    wait += 0.5 * (p.headway_s - gap)
        return cost, wait

    def route_cost(self, tr: TimedRoute, exclude):
        """Penalty of a built TimedRoute against the table (excluding `exclude` robots)."""
        cost = 0.0
        for u, a, b, conf in tr.node_iv:
            c, _ = self.node_cost(u, a, b, exclude)
            cost += c
        if self.edge_block:
            for k, ei in enumerate(tr.edges[:len(tr.corr_iv)]):
                cost += self.block_cost(ei, tr.corr_iv[k][2] - tr.corr_iv[k][4], tr.corr_iv[k][3] + tr.corr_iv[k][4],
                                        exclude)
        for corr, d, t_in, t_out, m, conf in tr.corr_iv:
            lst = self.corr_tab.get(corr)
            if not lst:
                continue
            for d0, i0, o0, m0, c0, agv in lst:
                if agv in exclude:
                    continue
                if d0 != d:
                    ov = min(t_out + m, o0 + m0) - max(t_in - m, i0 - m0)
                    if ov > 0.0:
                        cost += c0 * (self.p.f_head + self.p.w_head * ov)
                else:
                    gap = abs(t_in - i0)
                    if gap < self.p.headway_s:
                        cost += c0 * self.p.w_follow * (self.p.headway_s - gap)
        return cost


# ------------------------------------------------------------------------------------------------ timing helpers
class RouteTimer:
    """Nominal kinematics of the engine EtaModel (cruise + rotate in place), stretched by the calibration rho."""

    def __init__(self, sm, eta, rho=1.0):
        self.sm, self.v, self.w, self.a, self.turn = sm, eta.v, eta.w, eta.a, eta.turn_rotate
        self.rho = rho

    def rot(self, h_in, ei):
        if h_in is None:
            return 0.0
        turn = abs(math.remainder(self.sm.heading[ei] - h_in, math.tau))
        return (turn / self.w + self.v / self.a) if turn > self.turn else 0.0

    def edge_time(self, h_in, ei):
        r = self.rot(h_in, ei)
        return self.rho * (self.sm.length[ei] / self.v + r), self.rho * r

    def time_route(self, agv, nodes, edges, t0, h0, dwell, source='candidate', table=None, exclude=(), p=None,
                   now=None):
        """Timed route; with a table, expected waiting (wait_fraction * overlap) is inserted at every node."""
        t_arr, t_dep = [t0], []
        t = t0
        h = h0
        waits = 0.0
        for k, ei in enumerate(edges):
            dt, r = self.edge_time(h, ei)
            if table is not None:
                wait = self._wait(table, nodes[k], ei, t, dt, exclude, p)
                waits += wait
                t += wait
            t_dep.append(t)
            t += dt
            t_arr.append(t)
            h = self.sm.heading[ei]
        t_dep.append(t)
        tr = TimedRoute(agv, nodes, edges, t_arr, t_dep, dwell, source)
        tr.meta['waits'] = waits
        return tr

    def _wait(self, table, u, ei, t, dt, exclude, p):
        half = p.node_half_s
        m = p.margin0_s + p.margin_rate * max(0.0, t - table.now)
        _, ov = table.node_cost(u, t - half - m, t + half + m, exclude)
        _, w2 = table.corr_cost(ei, t, t + dt, m, exclude)
        wait = p.wait_fraction * (ov + w2)
        if table.hm is not None and table.hm[u] > wait:
            wait = table.hm[u]
        return min(p.max_wait_s, wait)


def dock_dwell(graph, goal_name, purpose, timing):
    """Expected time at the goal access node: settle + ENTER (+ settle + EXIT for pickups)."""
    nd = graph.node(goal_name)
    meta = nd.meta
    if not meta.get('service_point'):
        return 0.0
    if 'bay_x' not in meta:                       # Home: the robot stops on the station pose
        return timing.get('park_dwell_s', 20.0)
    d = math.dist(nd.xy, (meta['bay_x'], meta['bay_y']))
    enter = timing['settle_s'] + d / timing['dock_speed']
    if purpose == 'pickup':
        return 2 * enter + timing['goal_start_latency']
    return enter


# ------------------------------------------------------------------------------------------------ building the table
def build_state(ctx, sm: StaticModel, p: TemporalParams, rho=1.0, purposes=None):
    """ReservationTable of the whole fleet from the planning context.

    Returns (table, timed) where timed[agv] is the TimedRoute of each AGV's current route (also inserted)."""
    now = ctx.t
    table = ReservationTable(sm, p, now, rho)
    pred = ctx.prediction()
    snaps = ctx.agvs
    timing = ctx.timing
    g = ctx.graph
    purposes = purposes or {}
    timed = {}
    for name in sorted(snaps):
        s = snaps[name]
        wins = pred.agv_windows.get(name)
        stopped = now - s.t_last_moved
        if s.phase == 'ROUTE' and wins and s.destination_node is not None:
            held = any(w.held for w in wins[:1]) or s.paused or s.cm == 1
            hold = p.hold_guess_s if held else 0.0
            long_stop = False
            if p.hold_growth:
                # expected remaining hold grows with the time already stopped (a long stop is likely to persist)
                held = held or stopped >= p.persistent_stop_s
                hold = min(p.stationary_s, max(p.hold_guess_s, stopped)) if held else 0.0
                long_stop = stopped >= p.persistent_stop_s
            shift = hold
            nodes, edges, t_arr, t_dep = [], [], [], []
            first = wins[0]
            ei0 = g.edge_index[first.edge_id]
            nodes.append(sm.start[ei0])
            t_arr.append(now)
            for w in wins:
                ei = g.edge_index[w.edge_id]
                if sm.start[ei] != nodes[-1]:
                    break                                     # non-contiguous prediction (detour): stop here
                t_in = now + rho * (w.t_in - now) + shift
                t_out = now + rho * (w.t_out - now) + shift
                t_dep.append(max(t_in, t_arr[-1]))
                edges.append(ei)
                nodes.append(sm.end[ei])
                t_arr.append(t_out)
            t_dep.append(t_arr[-1])
            goal = g.node(s.destination_node)
            dwell = 0.0
            if nodes[-1] == g.node_index[goal.id]:
                dwell = dock_dwell(g, s.destination_node, purposes.get(name) or s.stage.lower(), timing)
            tr = TimedRoute(name, nodes, edges, t_arr, t_dep, dwell, 'current').build(sm, p, now)
            tr.meta['held'] = held
            table.add_route(tr)
            timed[name] = tr
            if held:
                table.held.add(name)
                table.add_presence(name, (s.x, s.y), now, now + hold, long_stop)
            continue
        # not on a route: presence around the pose
        if s.phase in DOCK_PHASES:
            remaining = _dock_remaining(g, ctx, s, timing)
            stuck = p.hold_growth and stopped >= p.persistent_stop_s
            table.add_presence(name, (s.x, s.y), now, now + remaining, stuck)
            # the manoeuvre sweeps between the bay and its access node: the aisle in front of the bay is occupied
            bay = s.target if s.phase in ('ENTER', 'RETREAT_BAY') else (s.inside or s.target)
            node = ctx.station_node.get(bay) if bay else None
            if node is not None and p.dock_sweep:
                table.add_presence(name, g.node(node).xy, now, now + remaining, stuck)
        elif s.phase == 'ROUTE':                               # route installed but not timed (cancelled / braking)
            table.add_presence(name, (s.x, s.y), now, now + p.hold_guess_s, False)
        elif s.inside:
            continue                                           # inside a bay: off the aisle
        elif s.stage in ('IDLE', 'WAITING') and _at_home(g, s):
            continue                                           # parked on a Home service point (never transited)
        else:
            table.add_presence(name, (s.x, s.y), now, now + p.stationary_s, True)
    return table, timed


def _at_home(g, s):
    for nd in g.nodes:
        if nd.kind == 'home' and abs(nd.x - s.x) < 0.3 and abs(nd.y - s.y) < 0.3:
            return True
    return False


def _dock_remaining(g, ctx, s, timing):
    speed = timing['dock_speed']
    settle = timing['settle_s']
    bay = s.target if s.phase in ('ENTER', 'RETREAT_BAY') else (s.inside or s.target)
    node = ctx.station_node.get(bay) if bay else None
    d_full = 1.06
    if node is not None:
        meta = g.node(node).meta
        if 'bay_x' in meta:
            d_full = math.dist(g.node(node).xy, (meta['bay_x'], meta['bay_y']))
    if s.phase == 'ENTER':
        rem = settle + d_full / speed if s.stage == 'PICKUP' else 0.0
        return rem + d_full / speed
    if s.phase == 'EXIT':
        return d_full / speed + settle + timing['goal_start_latency']
    return settle + d_full / speed + timing['goal_start_latency']


# ------------------------------------------------------------------------------------------------ time-dependent Dijkstra
def td_dijkstra(sm, timer, table, p, start, goal, t0, h0, closed, exclude, dwell=0.0, label_limit=20000):
    """Time-dependent Dijkstra; (node, incoming edge) states for exact rotation costs. If that optimum revisits a node
    (time-dependent costs can make a loop look like useful waiting), re-solve over node states, which always yields a
    simple path."""
    res = _td_search(sm, timer, table, p, start, goal, t0, h0, closed, exclude, dwell, label_limit, True)
    if res is not None and len(set(res[1])) != len(res[1]):
        res = _td_search(sm, timer, table, p, start, goal, t0, h0, closed, exclude, dwell, label_limit, False)
    return res


def _td_search(sm: StaticModel, timer: RouteTimer, table: ReservationTable, p: TemporalParams, start, goal, t0,
               h0, closed, exclude, dwell, label_limit, edge_states):
    """Label-setting search over (node, incoming edge) states minimising travel + expected waiting + conflict cost.

    Edge weights depend on the entry time (the robot's clock includes expected waits). Station access / Home nodes are
    never intermediate (transit policy 'forbid'). Returns (cost, nodes, edges, clock_at_goal) or None."""
    if start == goal:
        return 0.0, [start], [], t0
    g = sm.graph
    off, adj_e, adj_t = g.offsets, g.adj_edge, g.adj_target
    half = p.node_half_s
    hm = table.hm
    best = {}
    heap = [(0.0, 0, start, -1, t0, None)]
    parent = {}
    counter = 1
    labels = 0
    while heap:
        J, _, u, ein, t, par = heapq.heappop(heap)
        key = (u, ein) if edge_states else (u, -1)
        if key in best:
            continue
        best[key] = J
        parent[key] = par
        labels += 1
        if labels > label_limit:
            break
        if u == goal:
            m = p.margin0_s + p.margin_rate * max(0.0, t - table.now)
            c, _ = table.node_cost(u, t - half - m, t + dwell + half + m, exclude)
            nodes, edges = [], []
            k = key
            while k is not None:
                nodes.append(k[0])
                k, e = parent[k] if parent[k] is not None else (None, -1)
                if e >= 0:
                    edges.append(e)
            nodes.reverse()
            edges.reverse()
            return J + c, nodes, edges, t
        if u != start and sm.service[u]:
            continue
        h_in = sm.heading[ein] if ein >= 0 else h0
        m = p.margin0_s + p.margin_rate * max(0.0, t - table.now)
        for k in range(off[u], off[u + 1]):
            ei, v = adj_e[k], adj_t[k]
            if v < 0 or closed[ei] or ((v, ei) if edge_states else (v, -1)) in best:
                continue
            dt, r = timer.edge_time(h_in, ei)
            if ein >= 0:
                c1, ov1 = table.node_cost(u, t - half - m, t + r + half + m, exclude)
            else:
                c1 = ov1 = 0.0
            c2, w2 = table.corr_cost(ei, t + r, t + dt, m, exclude)
            wait = p.wait_fraction * (ov1 + w2)
            if hm is not None and hm[u] > wait:
                wait = hm[u]
            wait = min(p.max_wait_s, wait)
            heapq.heappush(heap, (J + dt + wait + c1 + c2, counter, v, ei, t + wait + dt, (key, ei)))
            counter += 1
    return None


# ------------------------------------------------------------------------------------------------ LCR hold memory
STOPPED_MODES = ('PAUSING', 'YIELDING', 'RETREATING', 'JOINT_HOLD', 'TERMINATING', 'TERMINATED')   # = cr.STOPPED_MODES


class HoldMemory:
    """Observed LCR holds per graph node, from fleet telemetry (see the module docstring). Deterministic: robots are
    visited in name order, and only snapshot fields are read (pose, LCR mode, phase, goal id, route progress)."""

    def __init__(self, p: TemporalParams):
        self.p = p
        self.held = {}                    # node index -> decayed held robot-seconds
        self.passes = {}                  # node index -> decayed robot passes
        self.last_t = None
        self.progress = {}                # agv -> (goal_id, route_nodes, route_index) at the previous observation
        self.total_held_s = 0.0
        self.total_passes = 0
        self.observations = 0
        self._cache = None

    def observe(self, ctx, sm):
        now = ctx.t
        if self.last_t is not None and now <= self.last_t:
            return
        dt = 0.0 if self.last_t is None else now - self.last_t
        p = self.p
        if dt > 0.0:
            f = math.exp(-dt / p.hm_tau_s)
            for d in (self.held, self.passes):
                for k in d:
                    d[k] *= f
        g = ctx.graph
        credit = min(dt, p.hm_max_gap_s)
        for name in sorted(ctx.agvs):
            s = ctx.agvs[name]
            nodes = s.route_nodes
            prev = self.progress.get(name)
            if s.phase == 'ROUTE' and nodes and 0 < s.route_index <= len(nodes):
                lo = s.route_index - 1
                if prev is not None and prev[0] == s.goal_id and prev[1] == nodes:
                    lo = prev[2]                   # same route: every node reached since the last observation
                for k in range(lo, s.route_index):
                    u = g.node_index[g.node(nodes[k]).id]
                    self.passes[u] = self.passes.get(u, 0.0) + 1.0
                    self.total_passes += 1
            self.progress[name] = (s.goal_id, nodes, s.route_index)
            if credit > 0.0 and s.phase == 'ROUTE' and s.hold in STOPPED_MODES:
                u = self._attribute(s, sm, g)
                if u is not None:
                    self.held[u] = self.held.get(u, 0.0) + credit
                    self.total_held_s += credit
        self.last_t = now
        self.observations += 1
        self._cache = None

    def _attribute(self, s, sm, g):
        """Node the hold belongs to: the node the robot stands at (within hm_attach_m), else the next route node it is
        waiting to enter, else the nearest node."""
        best, bd = None, 1e18
        for i, (x, y) in enumerate(sm.xy):
            d = (x - s.x) ** 2 + (y - s.y) ** 2
            if d < bd:
                best, bd = i, d
        if bd <= self.p.hm_attach_m ** 2:
            return best
        if s.route_nodes and s.route_index < len(s.route_nodes):
            return g.node_index[g.node(s.route_nodes[s.route_index]).id]
        return best

    def expected(self, n):
        """Per-node expected hold (s) per pass, weighted and capped; a list of length n."""
        if self._cache is None or len(self._cache) != n:
            p = self.p
            out = [0.0] * n
            for u, h in self.held.items():
                out[u] = min(p.max_wait_s, p.hm_weight * h / (self.passes.get(u, 0.0) + p.hm_prior_passes))
            self._cache = out
        return self._cache

    def stats(self, sm, top=10):
        e = self.expected(len(sm.xy))
        ranked = sorted(((v, sm.graph.nodes[u].name) for u, v in enumerate(e) if v > 0.0), reverse=True)[:top]
        return {'observations': self.observations, 'observed_held_s': round(self.total_held_s, 1),
                'observed_passes': self.total_passes, 'nodes_with_hold': sum(v > 0.0 for v in e),
                'expected_hold_top_s': {name: round(v, 2) for v, name in ranked}}
