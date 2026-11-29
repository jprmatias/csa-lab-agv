"""Pluggable route planners behind one interface (contracts.Planner) and the traffic prediction they can consume.

DijkstraPlanner  exact reference (aco_routing.dijkstra_reference), same costs/transit policy as the ACO.
AcoPlanner       ACO Phase 2A (aco_routing.AcoRouter.plan_route), UNCHANGED, called only through this interface.
Both read dynamic blockages and per-edge penalties from the PlanningContext (aco_routing.AdjustedCost); a future
time-dependent / multi-AGV ACO (Phase 2B) receives the same context and can use ctx.prediction().
"""
from __future__ import annotations

import dataclasses
import math
import time
from bisect import bisect_right
from collections import defaultdict

import numpy as np

from aco_routing import AcoConfig, AcoRouter, AdjustedCost, DistanceCost, TransitPolicy, TravelTimeCost, \
    dijkstra_reference
from .contracts import EdgeWindow, RoutePlan, RouteRequest, TrafficPrediction

INF = float('inf')


@dataclasses.dataclass(frozen=True)
class EtaModel:
    """Nominal kinematic ETA: cruise speed + rotate-in-place time at turns (same model as the plant's controller)."""
    v: float = 0.5
    w: float = 1.2
    a: float = 0.6
    turn_rotate: float = 0.35        # turns above this heading change are taken in place

    def segment_times(self, coords, yaw0=None):
        out = []
        heading = yaw0
        for a, b in zip(coords, coords[1:]):
            d = math.dist(a, b)
            t = d / self.v if d > 0 else 0.0
            if d > 1e-6:
                h = math.atan2(b[1] - a[1], b[0] - a[0])
                if heading is not None:
                    turn = abs(math.remainder(h - heading, math.tau))
                    if turn > self.turn_rotate:
                        t += turn / self.w + self.v / self.a      # rotate + re-accelerate
                heading = h
            out.append(t)
        return out

    def etas(self, coords, t0, yaw0=None):
        etas = [t0]
        for dt in self.segment_times(coords, yaw0):
            etas.append(etas[-1] + dt)
        return etas


def _cost_provider(ctx, base, forbidden=()):
    """Static cost + dynamic penalty; globally blocked edges and the request's forbidden edges are closed."""
    b = DistanceCost() if base == 'distance' else TravelTimeCost()
    closed = np.zeros(len(ctx.graph.edges), dtype=bool)
    for eid in (*ctx.blocked_edges, *forbidden):
        closed[ctx.graph.edge_index[eid]] = True
    pen = ctx.edge_penalty_s if base == 'time' else None
    return AdjustedCost(b, penalty=pen, closed=closed, label=f'{base}+dynamic')


class _PlannerBase:
    name = 'base'

    def __init__(self, cost='distance', transit='forbid', eta: EtaModel | None = None):
        self.cost = cost
        self.policy = TransitPolicy(transit)
        self.eta = eta or EtaModel()
        self.calls = 0
        self.compute_s = 0.0

    def _result(self, req, ctx, status, node_ids, edge_ids, cost, units, compute_s, meta):
        g = ctx.graph
        names = [g.node(i).name for i in node_ids]
        coords = [g.node(i).xy for i in node_ids]
        etas = self.eta.etas(coords, req.t) if coords else []
        self.calls += 1
        self.compute_s += compute_s
        return RoutePlan(req.agv_id, self.name, status, list(node_ids), list(edge_ids), names, coords, cost, units,
                         etas, compute_s, req.t, req.purpose, meta)


class DijkstraPlanner(_PlannerBase):
    name = 'dijkstra'

    def plan(self, req: RouteRequest, ctx) -> RoutePlan:
        t0 = time.perf_counter()
        provider = (ctx.cost_provider(self.cost, req.forbidden_edges) if hasattr(ctx, 'cost_provider')
                    else _cost_provider(ctx, self.cost, req.forbidden_edges))
        g = ctx.graph
        cost, nodes, edges = dijkstra_reference(g, req.start_node, req.goal_node, provider, self.policy)
        status = 'ok' if nodes else 'unreachable'
        return self._result(req, ctx, status, nodes, edges, cost, provider.units, time.perf_counter() - t0,
                            {'algorithm': 'dijkstra', 'cost_label': provider.label})


class AcoPlanner(_PlannerBase):
    """ACO Phase 2A through the interface only. Deterministic: the ACS seed is derived from (seed, call number)."""
    name = 'aco'

    def __init__(self, cost='distance', transit='forbid', eta=None, config: AcoConfig | None = None, seed=0,
                 persistent_pheromone=False):
        super().__init__(cost, transit, eta)
        self.config = config or AcoConfig(keep_history=False)
        self.seed = seed
        self.persistent = persistent_pheromone
        self._router = None

    def plan(self, req: RouteRequest, ctx) -> RoutePlan:
        t0 = time.perf_counter()
        g = ctx.graph
        if self._router is None or self._router.graph is not g:
            self._router = AcoRouter(g, self.config, self.policy, persistent_pheromone=self.persistent)
        provider = (ctx.cost_provider(self.cost, req.forbidden_edges) if hasattr(ctx, 'cost_provider')
                    else _cost_provider(ctx, self.cost, req.forbidden_edges))
        cfg = dataclasses.replace(self.config, seed=(self.seed * 1_000_003 + self.calls) % (2 ** 31))
        res = self._router.plan_route(req.start_node, req.goal_node, provider, cfg)
        meta = {'algorithm': 'aco_phase2a', 'iterations': res.stats.get('iterations'),
                'aco_runtime_s': res.stats.get('runtime_s'), 'cost_label': provider.label, 'seed': cfg.seed}
        return self._result(req, ctx, res.status, res.node_ids, res.edge_ids, res.total_cost, res.cost_units,
                            time.perf_counter() - t0, meta)


def _traffic_planners():
    from .aco_phase2b import Aco2bPlanner, Aco2cPlanner
    from .coordination import CongestionDijkstraHoldMemoryPlanner, CongestionDijkstraPlanner
    return {'dijkstra_ca': CongestionDijkstraPlanner, 'aco_2b': Aco2bPlanner,
            'dijkstra_ca_hm': CongestionDijkstraHoldMemoryPlanner, 'aco_2c': Aco2cPlanner}


# 'aco' and 'aco_2a' are the same Phase 2A planner (the historical name 'aco' is kept for existing runs and tests).
PLANNERS = {'dijkstra': DijkstraPlanner, 'aco': AcoPlanner, 'aco_2a': AcoPlanner, 'dijkstra_ca': None, 'aco_2b': None,
            'dijkstra_ca_hm': None, 'aco_2c': None}      # *_hm / aco_2c: + LCR hold memory (experimental)


def make_planner(name, seed=0, cost='distance', params=None):
    if name in ('aco', 'aco_2a'):
        if params:
            raise ValueError(f'{name} takes no planner parameters')
        return AcoPlanner(cost=cost, seed=seed)
    if name == 'dijkstra':
        if params:
            raise ValueError('dijkstra takes no planner parameters')
        return DijkstraPlanner(cost=cost)
    traffic = _traffic_planners()
    if name in traffic:
        return traffic[name](seed=seed, params=params)
    raise ValueError(f'unknown planner {name}')


def route_timing(body, eta, now, start_at):
    """Nominal arrival estimates along the current executable polyline, including detours."""
    path = body.path
    i = path.seg(body.s)
    coords = path.remaining(body.s, body.xy)
    arcs = [body.s] + path.cum[i + 1:]
    accel_delay = max(0.0, eta.v - max(0.0, body.v)) ** 2 / (2 * eta.a * eta.v)
    times = eta.etas(coords, max(now, start_at) + accel_delay, body.yaw)
    return arcs, times


def time_at_arc(arc, arcs, times):
    i = bisect_right(arcs, arc) - 1
    if i < 0:
        return times[0]
    if i >= len(arcs) - 1:
        return times[-1]
    return times[i] + (times[i + 1] - times[i]) * (arc - arcs[i]) / (arcs[i + 1] - arcs[i])


def build_prediction(t, graph, routes, stationed, eta: EtaModel, radius):
    """Bucket timed route marks by graph resource. Idle nodes persist until an unknown departure."""
    edge_w, corr_w, node_w, agv_w = defaultdict(list), defaultdict(list), defaultdict(list), {}
    padding = radius / eta.v
    for agv, node in sorted(stationed.items()):
        node_w[node].append((agv, t, float('inf')))
    for agv, (marks, held, current_edge) in sorted(routes.items()):
        wins = []
        if current_edge is not None and marks:
            e = graph.edges[graph.edge_index[current_edge]]
            if e.end == marks[0][0]:
                wins.append(EdgeWindow(agv, e.id, e.meta.get('corridor', ''), t, marks[0][1], held))
        for (u, t0), (v, t1) in zip(marks, marks[1:]):
            for ei, vi in graph.out_edges(graph.node_index[u]):
                if vi >= 0 and graph.nodes[vi].id == v:
                    e = graph.edges[ei]
                    wins.append(EdgeWindow(agv, e.id, e.meta.get('corridor', ''), t0, t1, held))
                    break
        for node, arrive in marks:
            node_w[node].append((agv, max(t, arrive - padding), arrive + padding))
        for w in wins:
            edge_w[w.edge_id].append(w)
            corr_w[w.corridor].append(w)
        agv_w[agv] = wins
    reverse = {e.id: int(e.meta['reverse_edge_id']) for e in graph.edges if 'reverse_edge_id' in e.meta}
    return TrafficPrediction(t, dict(edge_w), dict(corr_w), dict(node_w), agv_w, reverse)
