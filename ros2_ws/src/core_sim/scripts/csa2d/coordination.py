"""Traffic-aware planners with periodic fleet coordination (shared by ACO Phase 2B and the congestion-aware Dijkstra
baseline). Both planners use the SAME space-time cost model (temporal.py), the SAME replanning triggers, hysteresis,
rate limits and protection rules; they differ only in how routes are searched and how the fleet is coordinated:

  dijkstra_ca   per request: time-dependent label-setting Dijkstra against the other robots' predicted occupancy.
                coordination: sequential (prioritised) best response - each conflicting robot is re-planned alone
                against everybody else's current routes, highest conflict first.
  aco_2b        per request: space-time ant colony (several candidates, persistent goal pheromone).
                coordination: joint ant colony over the interacting group (one candidate per robot, pairwise
                conflicts between candidates, persistent candidate pheromone) - see aco_phase2b.py.

Engine contract: plan(req, ctx) answers routing requests; coordination_due(t) / coordinate(view) are called by the
engine every step (cheap when not due) with a CoordinationView, whose apply_route() goes through the validated
Simulation.replace_route(). estimate() exposes traffic-aware travel times (for the future Rolling Horizon).
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields

from .contracts import RoutePlan
from .temporal import (INF, HoldMemory, RouteTimer, TemporalParams, EtaCalibrator, build_state, dock_dwell,
                       static_model, td_dijkstra)

NEW_GOAL_PURPOSES = ('pickup', 'delivery', 'retry', 'park', 'route')


@dataclass
class CoordinationParams:
    coordination: bool = True
    period_s: float = 2.0
    trigger_cost_s: float = 6.0          # predicted conflict cost of a robot's current route that triggers a round
    lcr_trigger: bool = True             # robots in an active LCR conflict are also re-examined
    min_gain_s: float = 4.0              # absolute improvement of the objective required to change routes
    min_gain_rel: float = 0.10           # ... and relative to the conflict cost of the affected robots
    switch_cost_s: float = 2.0           # objective cost per changed route (anti-oscillation)
    change_interval_s: float = 12.0      # minimum simulated time between coordination changes of one robot
    max_changes_per_round: int = 3
    max_group: int = 6
    protect_last_nodes: int = 2          # never re-route when <= this many route nodes remain (committed approach)


def _apply_params(obj, params, prefix=''):
    """Set dataclass fields from a flat {name: value} dict; returns the unknown keys."""
    unknown = []
    names = {f.name: f for f in fields(obj)}
    for k, v in params.items():
        if k in names:
            cur = getattr(obj, k)
            if isinstance(cur, bool):
                v = v if isinstance(v, bool) else str(v).lower() in ('1', 'true', 'yes', 'on')
            elif isinstance(cur, int):
                v = int(v)
            elif isinstance(cur, float):
                v = float(v)
            setattr(obj, k, v)
        else:
            unknown.append(k)
    return unknown


class CoordinatedPlanner:
    name = 'coordinated'
    algorithm = 'base'
    DEFAULTS = {}                        # parameter defaults of a named variant (explicit params still override)

    def __init__(self, seed=0, params=None):
        self.seed = seed
        self.tp = TemporalParams()
        self.cp = CoordinationParams()
        self._configure({**self.DEFAULTS, **(params or {})})
        self.calib = EtaCalibrator(self.tp)
        self.hmem = HoldMemory(self.tp) if self.tp.hold_memory else None
        self.sm = None
        self.calls = 0
        self.compute_s = 0.0
        self.next_round = 0.0
        self.dirty = False
        self.last_change = {}
        self.stats_c = Counter()
        self.sources = Counter()
        self.rounds = []
        self.round_compute = []
        self.fallbacks = []
        self.predicted_conflict = []

    # ---------------------------------------------------------------- configuration
    def _configure(self, params):
        unknown = _apply_params(self.tp, params)
        unknown = _apply_params(self.cp, {k: params[k] for k in unknown})
        unknown = self._configure_extra({k: params[k] for k in unknown})
        if unknown:
            raise ValueError(f'{self.name}: unknown planner parameter(s) {sorted(unknown)}')

    def _configure_extra(self, params):
        return list(params)

    def config(self):
        return {'temporal': asdict(self.tp), 'coordination': asdict(self.cp)}

    @property
    def coordination_period(self):
        return self.cp.period_s if self.cp.coordination else 0.0

    # ---------------------------------------------------------------- shared state
    def _sync(self, ctx):
        if self.sm is None or self.sm.graph is not ctx.graph:
            self.sm = static_model(ctx.graph, self.tp.zone_radius_m)
        self.calib.update(ctx.completed_legs())
        if self.hmem is not None:
            self.hmem.observe(ctx, self.sm)
        return RouteTimer(self.sm, ctx.eta_model, self.calib.rho)

    def _state(self, ctx):
        """Reservation table + timed current routes of the fleet; the hold memory (if on) is attached to the table."""
        table, timed = build_state(ctx, self.sm, self.tp, self.calib.rho)
        if self.hmem is not None:
            table.hm = self.hmem.expected(len(self.sm.xy))
        return table, timed

    def _closed(self, ctx, forbidden=()):
        g = ctx.graph
        closed = [False] * len(g.edges)
        for eid in (*ctx.blocked_edges, *forbidden):
            idx = g.edge_index.get(eid)
            if idx is not None:
                closed[idx] = True
        return closed

    def evaluate(self, timer, table, agv, nodes, edges, t0, h0, dwell, exclude, source='candidate'):
        """Single objective for every comparison: travel incl. expected waits + conflict cost vs the table."""
        tr = timer.time_route(agv, nodes, edges, t0, h0, dwell, source, table, exclude, self.tp, table.now)
        tr.build(self.sm, self.tp, table.now)
        tr.penalty = table.route_cost(tr, exclude)
        tr.meta['J'] = tr.travel + tr.penalty
        return tr

    # ---------------------------------------------------------------- routing requests
    def plan(self, req, ctx) -> RoutePlan:
        t_wall = time.perf_counter()
        timer = self._sync(ctx)
        sm, g = self.sm, ctx.graph
        table, _ = self._state(ctx)
        start = g.node_index[g.node(req.start_node).id]
        goal = g.node_index[g.node(req.goal_node).id]
        closed = self._closed(ctx, req.forbidden_edges)
        latency = ctx.timing['goal_start_latency'] if req.purpose in NEW_GOAL_PURPOSES else 0.0
        t0 = req.t + latency
        h0 = req.start_pose[2] if req.start_pose else None
        dwell = dock_dwell(g, req.goal_node, req.purpose, ctx.timing)
        exclude = {req.agv_id}
        best, meta = self._solve(req, ctx, timer, table, start, goal, t0, h0, closed, exclude, dwell)
        fallback = False
        if best is None:
            # Explicit, logged fallback: static shortest path (only when the traffic-aware search found nothing).
            cost, nodes, edges = g.shortest_path(g.nodes[start].id, g.nodes[goal].id,
                                                 weights=[INF if c else w for c, w in zip(closed, g.static_cost)])
            if nodes:
                fallback = True
                idx_nodes = [g.node_index[n] for n in nodes]
                idx_edges = [g.edge_index[e] for e in edges]
                best = self.evaluate(timer, table, req.agv_id, idx_nodes, idx_edges, t0, h0, dwell, exclude,
                                     'fallback_static')
                self.fallbacks.append({'t': round(req.t, 2), 'agv': req.agv_id, 'purpose': req.purpose,
                                       'reason': meta.get('failure', 'no traffic-aware route')})
        self.dirty = True
        compute = time.perf_counter() - t_wall
        self.calls += 1
        self.compute_s += compute
        if best is None:
            return RoutePlan(req.agv_id, self.name, 'unreachable', [], [], [], [], INF, 's', [], compute, req.t,
                             req.purpose, {'algorithm': self.algorithm, **meta})
        self.sources[best.source] += 1
        self.stats_c['requests'] += 1
        self.predicted_conflict.append(best.penalty)
        meta.update({'algorithm': self.algorithm, 'source': best.source, 'fallback': fallback,
                     'predicted_travel_s': round(best.travel, 3), 'predicted_conflict_s': round(best.penalty, 3),
                     'predicted_arrival_t': round(best.t_arr[-1], 3),
                     'rho': round(self.calib.rho, 3)})
        return self._route_plan(req.agv_id, ctx, best, req.t, req.purpose, compute, meta)

    def _route_plan(self, agv, ctx, tr, t, purpose, compute, meta):
        g = ctx.graph
        nodes = [g.nodes[i] for i in tr.nodes]
        return RoutePlan(agv, self.name, 'ok', [n.id for n in nodes], [g.edges[e].id for e in tr.edges],
                         [n.name for n in nodes], [n.xy for n in nodes], tr.meta['J'], 's',
                         [float(x) for x in tr.t_arr], compute, t, purpose, meta)

    def _solve(self, req, ctx, timer, table, start, goal, t0, h0, closed, exclude, dwell):
        raise NotImplementedError

    # ---------------------------------------------------------------- coordination
    def coordination_due(self, t):
        return self.cp.coordination and (t >= self.next_round - 1e-9 or self.dirty)

    def coordinate(self, view):
        t_wall = time.perf_counter()
        self.next_round = view.t + self.cp.period_s
        self.dirty = False
        timer = self._sync(view)
        sm, g, cp, now = self.sm, view.graph, self.cp, view.t
        table, timed = self._state(view)
        snaps = view.agvs
        movers = {}
        for name in sorted(timed):
            if not view.replannable(name, cp.protect_last_nodes):
                continue
            if now - self.last_change.get(name, -INF) < cp.change_interval_s:
                self.stats_c['rate_limited'] += 1
                continue
            cur = self._current_suffix(view, timer, table, snaps[name], timed[name])
            if cur is not None:
                movers[name] = cur
        self.stats_c['rounds'] += 1
        cost = {n: table.route_cost(timed[n], {n}) for n in movers}
        trigger = [n for n in movers if cost[n] >= cp.trigger_cost_s]
        if cp.lcr_trigger:
            for a, b in view.conflicts:
                for n in (a, b):
                    if n in movers and n not in trigger:
                        trigger.append(n)
        record = {'t': round(now, 2), 'movers': len(movers), 'triggered': len(trigger), 'changed': 0}
        if trigger:
            self.stats_c['triggered_rounds'] += 1
            trigger.sort(key=lambda n: (-cost[n], n))
            changed = self._resolve(view, timer, table, timed, movers, trigger, cost, record)
            record['changed'] = changed
        dt = time.perf_counter() - t_wall
        record['compute_s'] = round(dt, 6)
        self.round_compute.append(dt)
        if trigger:
            self.rounds.append(record)

    def _current_suffix(self, view, timer, table, snap, tr):
        """(start node, t0, heading, dwell, closed, suffix nodes, suffix edges) from the robot's next route node."""
        g = view.graph
        if snap.route_index >= len(snap.route_nodes):
            return None
        nxt = g.node_index[g.node(snap.route_nodes[snap.route_index]).id]
        try:
            k = tr.nodes.index(nxt)
        except ValueError:
            return None
        if k >= len(tr.nodes) - 1:
            return None
        h0 = self.sm.heading[tr.edges[k - 1]] if k > 0 else snap.yaw
        return {'start': nxt, 't0': tr.t_arr[k], 'h0': h0, 'dwell': tr.dwell, 'goal': tr.nodes[-1],
                'nodes': tr.nodes[k:], 'edges': tr.edges[k:]}

    def _apply(self, view, timer, name, tr, reason):
        plan = self._route_plan(name, view, tr, view.t, 'replan', 0.0,
                                {'algorithm': self.algorithm, 'source': tr.source, 'coordination': True,
                                 'predicted_arrival_t': round(tr.t_arr[-1], 3)})
        ok = view.apply_route(name, plan, reason)
        if ok:
            self.last_change[name] = view.t
            self.stats_c['route_changes'] += 1
            self.sources['coord:' + tr.source] += 1
        else:
            self.stats_c['apply_rejected'] += 1
        return ok

    def _resolve(self, view, timer, table, timed, movers, trigger, cost, record):
        raise NotImplementedError

    # ---------------------------------------------------------------- estimates for allocation
    def estimate(self, ctx, start_node, goal_node, *, t=None, agv=None, purpose='estimate'):
        """Traffic-aware travel time (s) from start_node to goal_node departing at t (default now), against the current
        fleet prediction. Returns {'travel_s', 'nominal_s', 'congestion_s', 'nodes'} or None if unreachable."""
        timer = self._sync(ctx)
        g = ctx.graph
        table, _ = self._state(ctx)
        s = g.node_index[g.node(start_node).id]
        e = g.node_index[g.node(goal_node).id]
        t0 = ctx.t if t is None else t
        res = td_dijkstra(self.sm, timer, table, self.tp, s, e, t0, None, self._closed(ctx), {agv} if agv else set())
        if res is None:
            return None
        J, nodes, edges, t_end = res
        nominal = sum(timer.edge_time(None, ei)[0] for ei in edges) / max(timer.rho, 1e-9)
        return {'travel_s': t_end - t0, 'objective_s': J, 'nominal_s': nominal, 'congestion_s': J - (t_end - t0),
                'rho': timer.rho, 'nodes': [g.nodes[i].name for i in nodes]}

    def estimate_many(self, ctx, queries):
        """Batch of estimate() queries [(start_node, goal_node, t | None, agv | None)] sharing ONE fleet-state build
        (allocation bids / petal costs). Same model and result format as estimate(); None = unreachable."""
        timer = self._sync(ctx)
        g = ctx.graph
        table, _ = self._state(ctx)
        closed = self._closed(ctx)
        out = []
        for start_node, goal_node, t, agv in queries:
            s = g.node_index[g.node(start_node).id]
            e = g.node_index[g.node(goal_node).id]
            t0 = ctx.t if t is None else t
            self.stats_c['estimates'] = self.stats_c.get('estimates', 0) + 1
            if s == e:
                out.append({'travel_s': 0.0, 'objective_s': 0.0, 'nominal_s': 0.0, 'congestion_s': 0.0,
                            'rho': timer.rho, 'nodes': [g.nodes[s].name]})
                continue
            res = self._estimate_route(timer, table, closed, s, e, t0, agv)
            if res is None:
                out.append(None)
                continue
            J, nodes, edges, t_end = res
            nominal = sum(timer.edge_time(None, ei)[0] for ei in edges) / max(timer.rho, 1e-9)
            out.append({'travel_s': t_end - t0, 'objective_s': J, 'nominal_s': nominal,
                        'congestion_s': J - (t_end - t0), 'rho': timer.rho, 'nodes': [g.nodes[i].name for i in nodes]})
        return out

    def _estimate_route(self, timer, table, closed, s, e, t0, agv):
        """(J, nodes, edges, t_end) of the planner's best route under the traffic model (TD-Dijkstra)."""
        return td_dijkstra(self.sm, timer, table, self.tp, s, e, t0, None, closed, {agv} if agv else set())

    # ---------------------------------------------------------------- reporting
    def stats(self):
        rc = self.round_compute
        return {
            'algorithm': self.algorithm, 'config': self.config(),
            'requests': self.calls, 'request_compute_s': round(self.compute_s, 4),
            'coordination_rounds': self.stats_c['rounds'], 'triggered_rounds': self.stats_c['triggered_rounds'],
            'coordination_compute_s': round(sum(rc), 4),
            'coordination_round_max_s': round(max(rc), 5) if rc else 0.0,
            'coordination_route_changes': self.stats_c['route_changes'],
            'apply_rejected': self.stats_c['apply_rejected'],
            'rejected_insufficient_gain': self.stats_c['no_gain'],
            'rate_limited_checks': self.stats_c['rate_limited'],
            'fallbacks': len(self.fallbacks), 'fallback_log': self.fallbacks[:50],
            'route_sources': dict(sorted(self.sources.items())),
            'eta_calibration_rho': round(self.calib.rho, 3), 'eta_ratio_observed': (
                round(self.calib.ratio, 3) if self.calib.ratio is not None else None),
            'predicted_conflict_mean_s': round(sum(self.predicted_conflict) / len(self.predicted_conflict), 3)
            if self.predicted_conflict else None,
            **({'hold_memory': self.hmem.stats(self.sm)} if self.hmem is not None and self.sm is not None else {}),
            **{k: v for k, v in self.stats_c.items() if k not in ('rounds', 'triggered_rounds', 'route_changes',
                                                                   'apply_rejected', 'no_gain', 'rate_limited')},
        }


class CongestionDijkstraPlanner(CoordinatedPlanner):
    """Baseline: same temporal cost model, solved per robot by time-dependent Dijkstra (no joint search)."""
    name = 'dijkstra_ca'
    algorithm = 'td_dijkstra_best_response'

    def _solve(self, req, ctx, timer, table, start, goal, t0, h0, closed, exclude, dwell):
        res = td_dijkstra(self.sm, timer, table, self.tp, start, goal, t0, h0, closed, exclude, dwell)
        if res is None:
            return None, {'failure': 'unreachable'}
        _, nodes, edges, _ = res
        if len(set(nodes)) != len(nodes):
            return None, {'failure': 'loop'}
        return self.evaluate(timer, table, req.agv_id, nodes, edges, t0, h0, dwell, exclude, 'td_dijkstra'), {}

    def _resolve(self, view, timer, table, timed, movers, trigger, cost, record):
        cp = self.cp
        changed = 0
        closed = self._closed(view)
        for name in trigger:
            if changed >= cp.max_changes_per_round:
                break
            cur = movers[name]
            ex = {name}
            cur_tr = self.evaluate(timer, table, name, cur['nodes'], cur['edges'], cur['t0'], cur['h0'],
                                   cur['dwell'], ex, 'current')
            res = td_dijkstra(self.sm, timer, table, self.tp, cur['start'], cur['goal'], cur['t0'], cur['h0'],
                              closed, ex, cur['dwell'])
            if res is None or res[1] == cur['nodes'] or len(set(res[1])) != len(res[1]):
                continue
            new = self.evaluate(timer, table, name, res[1], res[2], cur['t0'], cur['h0'], cur['dwell'], ex,
                                'td_dijkstra')
            gain = cur_tr.meta['J'] - new.meta['J'] - cp.switch_cost_s
            if gain < max(cp.min_gain_s, cp.min_gain_rel * cur_tr.penalty):
                self.stats_c['no_gain'] += 1
                continue
            if self._apply(view, timer, name, new, 'ca_coordination'):
                table.replace_route(new)
                changed += 1
        return changed


class CongestionDijkstraHoldMemoryPlanner(CongestionDijkstraPlanner):
    """dijkstra_ca + LCR hold memory: the SAME information as aco_2c, solved by time-dependent Dijkstra. Exists so that
    a gain of aco_2c over aco_2b can be split into 'better information' and 'better search'."""
    name = 'dijkstra_ca_hm'
    algorithm = 'td_dijkstra_best_response+hold_memory'
    DEFAULTS = {'hold_memory': True}
