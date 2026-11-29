"""Passive GUI instrumentation for the CSA 2D monitoring dashboard.

The Monitor only READS engine state after engine steps (positions, LCR modes, the event log, allocator / planner
records). It never writes engine state, never subscribes to the event bus (subscribers run inside the step) and never
consumes random numbers, so a run with the dashboard is bit-identical to the same run headless.

Spatial data (all in simulated time, so the result does not depend on the frame rate or the GUI speed):
  occupancy   AGV-seconds spent on each graph corridor edge (both directions merged), sampled every SAMPLE_S s
              from the AGV's current navigation edge while it drives a route (phase ROUTE with an active goal).
  lcr_wait    AGV-seconds spent in an LCR stopped mode (conflict_resolution.STOPPED_MODES) or paused by the LCR,
              accumulated in CELL x CELL m cells at the AGV position, sampled every SAMPLE_S s.
  conflicts   count of 'conflict_detected' events, placed at the midpoint of the involved AGVs' positions at the end of
              the step that emitted them, in the same cells.
Each is kept cumulatively and in BUCKET_S buckets for the recent window (RECENT_BUCKETS buckets).

ACO pheromones: see pheromone_view(). Only the ACO Phase 2B / 2C routing colony keeps a persistent pheromone memory.
"""
from __future__ import annotations

import math

import numpy as np
from collections import Counter, deque

from conflict_resolution import STOPPED_MODES

SAMPLE_S = 0.5
BUCKET_S = 30.0
RECENT_BUCKETS = 10                    # recent window = 5 min of simulated time
CELL = 0.5
SERIES_S = 10.0
EVENT_CAP = 4000

CATEGORIES = ('production', 'allocation', 'routing', 'navigation', 'lcr', 'cm', 'docking', 'parking', 'run')
CATEGORY_LABELS = {'production': 'Production', 'allocation': 'Allocation', 'routing': 'Routing',
                   'navigation': 'Navigation', 'lcr': 'LCR', 'cm': 'Collision', 'docking': 'Docking',
                   'parking': 'Parking', 'run': 'Run'}
KIND_CATEGORY = {
    'product_created': 'production', 'processing_finished': 'production', 'order_received': 'production',
    'priority_changed': 'production', 'station_outage_requested': 'production', 'station_unavailable': 'production',
    'station_restored': 'production', 'arrival_window_closed': 'production', 'drain_completed': 'production',
    'warehouse_unavailable': 'production', 'warehouse_restored': 'production', 'stock_retired': 'production',
    'demand_phase_changed': 'production', 'production_completed': 'production',
    'task_available': 'allocation', 'task_assigned': 'allocation', 'task_started': 'allocation',
    'task_completed': 'allocation', 'robot_available': 'allocation', 'plan_updated': 'allocation',
    'plan_invalidated': 'allocation',
    'route_changed': 'routing', 'routing_cost_changed': 'routing', 'blockage_changed': 'routing',
    'retry': 'navigation', 'unresolved': 'navigation',
    'conflict_detected': 'lcr', 'yield_started': 'lcr', 'resumed': 'lcr', 'lcr_event': 'lcr',
    'collision': 'cm', 'static_contact': 'cm',
    'docking_started': 'docking', 'docking_finished': 'docking', 'pickup_confirmed': 'docking',
    'delivery_confirmed': 'docking',
    'park_started': 'parking', 'park_finished': 'parking', 'final_parking_started': 'parking',
    'fleet_parked': 'parking', 'final_parking_attempt_failed': 'parking', 'final_parking_failed': 'parking',
    'run_finished': 'run', 'fleet_failure_started': 'run', 'fleet_failure_unavailable': 'run',
    'agv_offline': 'run', 'task_requeued': 'allocation', 'task_reassigned': 'allocation',
    'product_stranded': 'production', 'reservation_released': 'docking',
    'resource_inaccessible': 'docking', 'fleet_failure_route_inaccessible': 'routing',
}
SKIP_KINDS = ('waypoint_reached', 'planning_tick')          # high-volume, no information for the timeline
AGV_KEYS = ('agv', 'robot', 'yielder', 'priority', 'a', 'b', 'winner')


def event_agvs(data):
    out = []
    for k in AGV_KEYS:
        v = data.get(k)
        if isinstance(v, str) and v.startswith('agv_') and v not in out:
            out.append(v)
    for v in (*(data.get('pair') or ()), *(data.get('robots') or ())):
        if isinstance(v, str) and v.startswith('agv_') and v not in out:
            out.append(v)
    return tuple(out)


def event_text(kind, data):
    """One-line description built only from the recorded event fields."""
    d = data
    if kind == 'lcr_event':
        bits = [str(d.get('event', ''))]
        if d.get('yielder'):
            bits.append(f'{d["yielder"]} yields to {d.get("priority")}')
        for k in ('peer', 'why', 'reason', 'obstacle', 'hold_s'):
            if d.get(k) not in (None, ''):
                bits.append(f'{k} {d[k]}')
        return ' · '.join(bits)
    if kind == 'fleet_failure_started':
        return f'Seed {d["seed"]} · {", ".join(d["robots"])}'
    if kind == 'agv_offline':
        return f'{d["phase"]} · {d["task"] or "no task"} · {d["task_disposition"] or "stopped"}'
    if kind in ('task_requeued', 'task_reassigned', 'product_stranded', 'reservation_released'):
        return ' · '.join(str(d[k]) for k in ('task', 'product', 'station', 'bays') if d.get(k))
    if kind in ('resource_inaccessible', 'fleet_failure_route_inaccessible'):
        return f'{d.get("bay") or d.get("target") or "route"} blocked by an offline AGV'
    if kind == 'task_assigned':
        return f'{d.get("task")} {d.get("pickup", "")}→{d.get("delivery", "")} ({d.get("source", "")})'
    if kind == 'route_changed':
        return f'{d.get("reason", "")}' + (f' · {d.get("planner")}' if d.get('planner') else '')
    if kind in ('retry', 'unresolved'):
        return f'{d.get("task") or ""} {d.get("reason", "")}'.strip()
    if kind in ('docking_started', 'docking_finished'):
        return f'{d.get("maneuver", "")} {d.get("bay", "")}' + (f' failed {d["failed"]}' if d.get('failed') else '')
    if kind == 'conflict_detected':
        return f'{d.get("kind", "")}' + (f' {d.get("yielder")} yields to {d.get("priority")}' if d.get('yielder') else '')
    keep = [f'{k} {v}' for k, v in d.items() if k not in ('agv', 'robot') and not isinstance(v, (list, dict, tuple))]
    return ' · '.join(keep[:4])


class Heat:
    """Cumulative and recent (bucketed) accumulator keyed by edge index or cell."""

    def __init__(self):
        self.total = Counter()
        self.buckets = deque(maxlen=RECENT_BUCKETS)        # (bucket index, Counter)

    def add(self, key, value, t):
        self.total[key] += value
        b = int(t // BUCKET_S)
        if not self.buckets or self.buckets[-1][0] != b:
            self.buckets.append((b, Counter()))
        self.buckets[-1][1][key] += value

    def values(self, recent, t):
        if not recent:
            return self.total
        now = int(t // BUCKET_S)
        out = Counter()
        for b, c in self.buckets:
            if b > now - RECENT_BUCKETS:
                out.update(c)
        return out


class Monitor:
    def __init__(self, sim):
        self.sim = sim
        g = sim.graph
        self.edge_key = {}                               # edge id -> merged (undirected) edge index
        for i, e in enumerate(g.edges):
            rev = e.meta.get('reverse_edge_id')
            j = g.edge_index.get(int(rev)) if rev is not None and int(rev) in g.edge_index else i
            self.edge_key[e.id] = min(i, j)
        self.every = max(1, round(SAMPLE_S / sim.cfg.dt))
        self.series_every = max(1, round(SERIES_S / sim.cfg.dt))
        self.ev_i = 0
        self.seq = 0
        self.events = deque(maxlen=EVENT_CAP)            # (seq, t, kind, category, agvs, data)
        self.agv_events = {}
        self.task_hist = {}                              # agv -> deque of (t, task, what)
        self.assignments = deque(maxlen=300)             # (t, agv, task, pickup, delivery, source)
        self.occupancy, self.lcr_wait, self.conflicts = Heat(), Heat(), Heat()
        self.series = deque(maxlen=720)                  # one row per SERIES_S of simulated time (2 h)
        self.version = 0
        self.cat_counts = Counter()

    # ------------------------------------------------------------------ hook (called after every engine step)
    def after_step(self):
        sim = self.sim
        log = sim.bus.log
        if log is not None and len(log) > self.ev_i:
            self._ingest(log)
        if sim.k % self.every == 0:
            self._sample()
        if sim.k % self.series_every == 0:
            self._series()

    def catch_up(self):
        """Ingest events emitted while the GUI was not stepping (e.g. a run created and pre-stepped elsewhere)."""
        log = self.sim.bus.log
        if log is not None and len(log) > self.ev_i:
            self._ingest(log)

    def _ingest(self, log):
        sim = self.sim
        for ev in log[self.ev_i:]:
            kind = ev.kind
            if kind in SKIP_KINDS:
                continue
            cat = KIND_CATEGORY.get(kind, 'run')
            agvs = event_agvs(ev.data)
            self.seq += 1
            rec = (self.seq, ev.t, kind, cat, agvs, ev.data)
            self.events.append(rec)
            self.cat_counts[cat] += 1
            for n in agvs:
                q = self.agv_events.get(n)
                if q is None:
                    q = self.agv_events[n] = deque(maxlen=40)
                q.append(rec)
            if kind == 'task_assigned':
                d = ev.data
                self.assignments.append((ev.t, d.get('agv'), d.get('task'), d.get('pickup'), d.get('delivery'),
                                         d.get('source')))
                self._task(d.get('agv'), ev.t, d.get('task'), 'assigned')
            elif kind in ('task_completed', 'pickup_confirmed', 'delivery_confirmed'):
                self._task(ev.data.get('agv'), ev.t, ev.data.get('task'),
                           {'task_completed': 'completed', 'pickup_confirmed': 'picked up',
                            'delivery_confirmed': 'delivered'}[kind])
            elif kind == 'conflict_detected':
                pts = [sim.agvs[n].body.xy for n in agvs if n in sim.agvs]
                if pts:
                    x = sum(p[0] for p in pts) / len(pts)
                    y = sum(p[1] for p in pts) / len(pts)
                    self.conflicts.add(self.cell((x, y)), 1.0, ev.t)
                    self.version += 1
        self.ev_i = len(log)

    def _task(self, agv, t, task, what):
        if not agv or not task:
            return
        q = self.task_hist.get(agv)
        if q is None:
            q = self.task_hist[agv] = deque(maxlen=20)
        q.append((t, task, what))

    @staticmethod
    def cell(xy):
        return (math.floor(xy[0] / CELL), math.floor(xy[1] / CELL))

    def _sample(self):
        sim = self.sim
        t = sim.t
        dt = self.every * sim.cfg.dt
        lcr = sim.lcr
        for n, a in sim.agvs.items():
            if a.phase == 'ROUTE' and a.goal_active and a.edge_id is not None:
                k = self.edge_key.get(a.edge_id)
                if k is not None:
                    self.occupancy.add(k, dt, t)
            held = a.paused or (lcr is not None and lcr.mode(n) in STOPPED_MODES)
            if held:
                self.lcr_wait.add(self.cell(a.body.xy), dt, t)
        self.version += 1

    def _series(self):
        sim = self.sim
        m = sim.metrics
        lcr = sim.lcr
        self.series.append({
            't': sim.t, 'completed': len(sim.completed_at), 'generated': len(sim.factory.products),
            'conflicts': sim.bus.counts.get('conflict_detected', 0),
            'retries': sum(m.retries.values()),
            'cm_stops': sum(c['stop'] for c in m.cm_episodes.values()),
            'held': sum(1 for n, a in sim.agvs.items() if a.paused or (lcr is not None and lcr.mode(n) in STOPPED_MODES)),
            'active': sum(a.stage not in ('IDLE', 'WAITING', 'UNRESOLVED', 'OFFLINE') for a in sim.agvs.values()),
            'pending': len(sim.manager.pending),
        })

    # ------------------------------------------------------------------ queries (render side)
    def heat(self, kind, recent):
        src = {'occupancy': self.occupancy, 'lcr_wait': self.lcr_wait, 'conflicts': self.conflicts}[kind]
        return src.values(recent, self.sim.t)

    def recent_rate(self, key, window_s=300.0):
        """(delta of a cumulative series column over the last window, actual window length) from the series."""
        s = self.series
        if not s:
            return 0, 0.0
        last = s[-1]
        first = next((r for r in s if r['t'] >= last['t'] - window_s), s[0])
        return last[key] - first[key], last['t'] - first['t']


# ------------------------------------------------------------------------------------------------ ACO pheromones
def pheromone_support(planner):
    """(supported, explanation). Only a persistent per-destination pheromone memory is shown."""
    colony = getattr(planner, 'colony', None)
    if colony is not None and hasattr(colony, 'pher'):
        return True, ('ACO routing colony: one pheromone vector per destination node, kept between '
                      'planning calls and decaying back to τ0 (memory {:.0f} s).'.format(planner.ap.memory_s))
    name = getattr(planner, 'name', '?')
    if name in ('aco', 'aco_2a'):
        return False, ('ACO Phase 2A starts every planning call from τ0 and keeps no pheromone after the call '
                       '(no persistent store), so there is nothing to show between calls.')
    return False, f'The active planner ({name}) does not use pheromones.'


def pheromone_goals(planner):
    """Destination node indices with a pheromone vector, most recently updated first."""
    colony = getattr(planner, 'colony', None)
    if colony is None or not hasattr(colony, 'pher'):
        return []
    return [g for g, _ in sorted(colony.pher.items(), key=lambda kv: (-kv[1][2], kv[0]))]


def pheromone_view(planner, goal, now):
    """{edge index: tau/tau0} for one destination, decayed to `now` exactly as SpaceTimeColony._tau would decay it on
    its next use (read-only: the stored vector is not modified). None if the destination has no pheromone."""
    colony = getattr(planner, 'colony', None)
    entry = colony.pher.get(goal) if colony is not None and hasattr(colony, 'pher') else None
    if entry is None:
        return None
    tau, tau0, last = entry
    f = math.exp(-(now - last) / planner.ap.memory_s) if now > last else 1.0
    if tau0 <= 0:
        return None
    return {i: (tau0 + (v - tau0) * f) / tau0 for i, v in enumerate(tau)}, {'tau0': tau0, 'last': last}


def pheromone_global_view(planner, now):
    """Per-directed-edge maximum of the actual decayed τ/τ₀ values across destinations."""
    if not pheromone_support(planner)[0]:
        return None
    maximum = None
    count = 0
    for tau, tau0, last in planner.colony.pher.values():
        if tau0 <= 0:
            continue
        decay = math.exp(-(now - last) / planner.ap.memory_s) if now > last else 1.0
        normalized = (tau0 + (np.asarray(tau) - tau0) * decay) / tau0
        maximum = normalized if maximum is None else np.maximum(maximum, normalized, out=maximum)
        count += 1
    if maximum is None:
        return None
    return dict(enumerate(maximum.tolist())), {'destinations': count, 'sampled_at': now}
