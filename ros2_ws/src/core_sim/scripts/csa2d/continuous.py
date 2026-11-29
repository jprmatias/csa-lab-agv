"""Time-based continuous production for the CSA 2D engine.

Two parts, both independent of routing and allocation:

* ``ArrivalGenerator`` turns (mode, window, interval, arrival seed, product mix) into a deterministic order stream.
  It owns two private random streams, one for arrival *times* and one for the product *mix*, keyed only by the
  arrival seed. No routing, allocation, LCR or spawn randomness can shift them, so the same arrival configuration
  produces the same order schedule under every algorithm.  The k-th order always has the same variant, whatever
  the arrival intensity.

* ``ContinuousProduction`` is the engine-side controller.  It releases arrived orders into an explicit order
  backlog, admits them into the Factory Core strictly in FIFO order whenever admission is open, closes the arrival
  window, records the cutoff backlog and keeps the time series and per-order timestamps used by the metrics.

Saturated mode is a *stocked Warehouse*, not an arrival process: each Warehouse bay (8 on WP03 / WP03+) holds one
product from t = 0, and the instant an AGV confirms a pickup at a bay, that bay is restocked (same simulation step,
inside the pickup confirmation).  Stock does not depend on a queue target, the WIP limit or Assembly availability;
Assembly capacity and station reservations only decide when a stocked product gets a transport task (Factory Core
rule).  Bay exclusivity stays with the Docking Manager: at most one AGV reserves, occupies or picks at a bay.  The
Factory Core models the Warehouse as one location, so the product <-> bay binding is kept here as bookkeeping (a
pickup at bay B of a product listed under bay B' swaps the two listings) - the invariant is one unpicked product per
bay.  At the cutoff restocking stops; stocked products that never received a transport task are *retired* (they are
inventory, not admitted work) and every product already committed to transport finishes during the drain.

Dynamic Demand is an open-loop arrival process with a piecewise-constant rate (a ``DemandProfile`` of consecutive
phases: Normal / Overload / Recovery, each with a duration and an orders-per-hour rate).  Deterministic arrivals are
the inverse of the cumulative demand: with Lambda(t) = integral of the rate (orders), order k (k = 0, 1, ...) arrives
at the instant Lambda(t) = k, for every k < Lambda(D).  Inside a phase the spacing is exactly 3600 / rate, fractional
remainders carry across phase boundaries (no reset, no rounding of phases), a 0-rate phase generates nothing, and the
schedule is fixed before the run (identical across algorithms).  ``--demand-arrivals poisson`` instead maps a seeded
unit-rate Poisson process through the same Lambda (a non-homogeneous Poisson process with the profile as intensity).
The Warehouse is an unconstrained physical source (an 8-bay inventory ledger, replenished at every pickup during the
window) but *demand* releases work: only arrived orders become Factory Core products, so inventory can never create
products or tasks on its own.

Orders are never dropped: an order that arrives while admission is closed (WIP cap reached, pending-task cap reached
or Warehouse unavailable) waits in the backlog with its original arrival timestamp.

Admitted products are ordinary Factory Core products: processing times, Quality branching, station reservations,
Task Manager transport tasks and dock reservations are the unchanged project modules.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

ARRIVAL_MODES = ('periodic', 'stochastic', 'saturated', 'dynamic')
OPEN_LOOP = ('periodic', 'stochastic', 'dynamic')   # schedule fixed before the run (identical across algorithms)
DEMAND_KINDS = ('normal', 'overload', 'recovery')
DEMAND_ARRIVALS = ('deterministic', 'poisson')
# (name, kind, duration_s, rate_per_h): initial experimental parameters, not measured factory capacity
DEFAULT_DEMAND_PROFILE = (('Normal', 'normal', 300.0, 75.0), ('Overload peak 1', 'overload', 360.0, 180.0),
                          ('Recovery 1', 'recovery', 420.0, 60.0), ('Overload peak 2', 'overload', 360.0, 150.0),
                          ('Recovery 2', 'recovery', 360.0, 60.0))
PHASES = ('receiving_orders', 'draining_backlog', 'production_completed', 'returning_home', 'fleet_parked')
PHASE_LABELS = {'receiving_orders': 'Receiving Orders', 'draining_backlog': 'Draining Backlog',
                'production_completed': 'Production Completed', 'returning_home': 'Returning Home',
                'fleet_parked': 'Fleet Parked', 'window_closed': 'Arrival Window Closed (no drain)',
                'failed': 'Failed'}
TERMINAL_STATES = ('COMPLETED', 'REJECTED')


def _exact(x):
    return Fraction(repr(float(x)))


@dataclass(frozen=True)
class DemandPhase:
    name: str
    kind: str
    duration_s: float
    rate_per_h: float


class DemandProfile:
    """Consecutive demand phases; start times are derived from the durations (no gaps, no overlaps by construction).

    Lambda(t), the cumulative demand in orders, is evaluated exactly (rational arithmetic), so phase boundaries and
    arrival instants do not depend on floating-point accumulation."""

    def __init__(self, phases):
        rows = [p if isinstance(p, DemandPhase) else DemandPhase(*p) for p in phases]
        if not rows:
            raise ValueError('a demand profile needs at least one phase')
        out = []
        for i, p in enumerate(rows, 1):
            name = str(p.name).strip()
            if not name:
                raise ValueError(f'demand phase {i}: name must not be empty')
            if p.kind not in DEMAND_KINDS:
                raise ValueError(f'demand phase {i} ({name}): type must be one of {", ".join(DEMAND_KINDS)}')
            for label, v in (('duration', p.duration_s), ('arrival rate', p.rate_per_h)):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f'demand phase {i} ({name}): {label} must be a finite number')
            if p.duration_s <= 0:
                raise ValueError(f'demand phase {i} ({name}): duration must be positive')
            if p.rate_per_h < 0:
                raise ValueError(f'demand phase {i} ({name}): arrival rate must be nonnegative')
            out.append(DemandPhase(name, p.kind, float(p.duration_s), float(p.rate_per_h)))
        self.phases = tuple(out)
        self._d = [_exact(p.duration_s) for p in self.phases]
        self._r = [_exact(p.rate_per_h) / 3600 for p in self.phases]           # orders per second
        self._start = [Fraction(0)]
        self._lam = [Fraction(0)]                                               # Lambda at each phase start
        for d, r in zip(self._d, self._r):
            self._start.append(self._start[-1] + d)
            self._lam.append(self._lam[-1] + d * r)
        if not any(self._r):
            raise ValueError('a demand profile needs at least one phase with a positive arrival rate')

    # ---- construction / serialisation
    @classmethod
    def default(cls):
        return cls(DEFAULT_DEMAND_PROFILE)

    def as_tuple(self):
        return tuple((p.name, p.kind, p.duration_s, p.rate_per_h) for p in self.phases)

    def as_json(self):
        return [{'name': p.name, 'type': p.kind, 'start_s': float(self._start[i]), 'duration_s': p.duration_s,
                 'end_s': float(self._start[i + 1]), 'rate_per_h': p.rate_per_h,
                 'expected_orders': round(float(self._lam[i + 1] - self._lam[i]), 4)}
                for i, p in enumerate(self.phases)]

    @classmethod
    def parse(cls, text):
        """'default', a JSON file / JSON list, or 'NAME:TYPE:DURATION_S:RATE_PER_H,...' (ValueError when invalid)."""
        text = str(text).strip()
        if text in ('', 'default'):
            return cls.default()
        if text.startswith('['):
            return cls.from_json(json.loads(text))
        if text.endswith('.json'):
            from pathlib import Path
            return cls.from_json(json.loads(Path(text).read_text()))
        rows = []
        for i, item in enumerate(text.split(','), 1):
            parts = item.split(':')
            if len(parts) != 4:
                raise ValueError(f'demand phase {i}: expected NAME:TYPE:DURATION_S:RATE_PER_H, got {item!r}')
            name, kind, dur, rate = (x.strip() for x in parts)
            try:
                rows.append((name, kind.lower(), float(dur), float(rate)))
            except ValueError:
                raise ValueError(f'demand phase {i} ({name}): duration and rate must be numbers') from None
        return cls(rows)

    @classmethod
    def from_json(cls, rows):
        if isinstance(rows, dict):
            rows = rows.get('phases')
        if not isinstance(rows, list):
            raise ValueError('a JSON demand profile is a list of {name, type, duration_s, rate_per_h}')
        out = []
        for i, r in enumerate(rows, 1):
            try:
                out.append((r['name'], str(r.get('type', r.get('kind', ''))).lower(), r['duration_s'], r['rate_per_h']))
            except (KeyError, TypeError):
                raise ValueError(f'demand phase {i}: needs name, type, duration_s and rate_per_h') from None
        return cls(out)

    # ---- queries
    @property
    def total_s(self):
        return float(self._start[-1])

    @property
    def expected_orders(self):
        return float(self._lam[-1])

    def start_s(self, i):
        return float(self._start[i])

    def end_s(self, i):
        return float(self._start[i + 1])

    def index_at(self, t):
        """Phase index of simulated time t (half-open [start, end); t >= total -> last phase)."""
        t = _exact(t)
        for i in range(len(self.phases)):
            if t < self._start[i + 1]:
                return i
        return len(self.phases) - 1

    def rate_at(self, t):
        return self.phases[self.index_at(t)].rate_per_h

    def cumulative(self, t):
        """Lambda(t): expected orders in [0, t)."""
        t = min(max(_exact(t), Fraction(0)), self._start[-1])
        i = self.index_at(t) if t < self._start[-1] else len(self.phases) - 1
        return float(self._lam[i] + (t - self._start[i]) * self._r[i])

    def inverse(self, x):
        """Earliest t with Lambda(t) = x (x exact Fraction, 0 <= x < Lambda(D)); 0-rate phases are skipped."""
        for i in range(len(self.phases)):
            if self._r[i] and self._lam[i] <= x < self._lam[i + 1]:
                return self._start[i] + (x - self._lam[i]) / self._r[i]
        raise ValueError('x outside the profile')

    def arrival_times(self, arrivals='deterministic', rng=None):
        total = self._lam[-1]
        if arrivals == 'deterministic':
            out, k = [], 0
            while k < total:
                out.append(round(float(self.inverse(Fraction(k))), 3))
                k += 1
            return out
        out, x = [], 0.0
        while True:                       # unit-rate Poisson process mapped through Lambda^-1 (thinning-free NHPP)
            x += rng.expovariate(1.0)
            if x >= total:
                return out
            out.append(round(float(self.inverse(_exact(x))), 3))


@dataclass(frozen=True)
class Order:
    order_id: str
    index: int
    t_arrival: float
    variant: str
    quality: str
    priority: int = 0


class ArrivalGenerator:
    """Deterministic order stream for one arrival configuration.

    periodic    orders at 0, I, 2I, ... strictly inside [0, duration)
    stochastic  Poisson process with mean inter-arrival I (rate 3600 / I per hour), arrivals inside (0, duration)
    dynamic     piecewise-rate demand profile (DemandProfile): order k at Lambda(t) = k (deterministic) or a seeded
                non-homogeneous Poisson process; duration = sum of the phase durations
    saturated   stocked Warehouse: one product per Warehouse bay, restocked at every pickup (ContinuousProduction);
                only the product mix is drawn here
    """

    def __init__(self, mode, duration, interval, seed, sequence, outcomes, distribution=None, *, profile=None,
                 demand_arrivals='deterministic'):
        if mode not in ARRIVAL_MODES:
            raise ValueError(f'arrival mode must be one of {", ".join(ARRIVAL_MODES)}')
        if not (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0):
            raise ValueError('production duration must be positive and finite')
        self.profile = None
        if mode == 'dynamic':
            self.profile = profile if isinstance(profile, DemandProfile) else DemandProfile(profile or
                                                                                            DEFAULT_DEMAND_PROFILE)
            if abs(self.profile.total_s - duration) > 1e-6:
                raise ValueError(f'production duration {duration:g} s must equal the demand profile total '
                                 f'{self.profile.total_s:g} s (sum of the phase durations)')
            if demand_arrivals not in DEMAND_ARRIVALS:
                raise ValueError(f'demand arrivals must be one of {", ".join(DEMAND_ARRIVALS)}')
            interval = 0.0
        elif mode in OPEN_LOOP and not (isinstance(interval, (int, float)) and math.isfinite(interval)
                                        and interval > 0):
            raise ValueError('arrival interval must be positive and finite')
        self.demand_arrivals = demand_arrivals if mode == 'dynamic' else None
        self.mode, self.duration, self.interval, self.seed = mode, float(duration), float(interval or 0.0), seed
        self.sequence = list(sequence)
        self.outcomes = dict(outcomes)
        self.distribution = dict(distribution) if distribution else None
        self._mix = random.Random(f'csa2d-continuous-mix:{seed}')
        self._mix_cache = []

    @property
    def rate_per_h(self):
        """Constant arrival rate (periodic / stochastic); None for saturated and for the piecewise dynamic profile."""
        return 3600.0 / self.interval if self.mode in ('periodic', 'stochastic') else None

    def product(self, index):
        """(variant, quality) of the index-th order; independent of arrival times and of the arrival mode."""
        if self.distribution is None:
            return self.sequence[index % len(self.sequence)]
        while len(self._mix_cache) <= index:
            variant = self._mix.choices(tuple(self.distribution), weights=tuple(self.distribution.values()))[0]
            self._mix_cache.append((variant, self.outcomes[variant]))
        return self._mix_cache[index]

    def order(self, index, t_arrival):
        variant, quality = self.product(index)
        return Order(f'O{index + 1:04d}', index, round(float(t_arrival), 3), variant, quality)

    def arrival_times(self):
        """Open-loop arrival instants inside the window (empty for the closed-loop saturated mode)."""
        if self.mode == 'periodic':
            n = math.ceil(self.duration / self.interval - 1e-9)
            return [round(k * self.interval, 3) for k in range(n) if k * self.interval < self.duration - 1e-9]
        if self.mode == 'stochastic':
            rng = random.Random(f'csa2d-continuous-times:{self.seed}')
            out, t = [], 0.0
            while True:
                t += rng.expovariate(1.0 / self.interval)
                if t >= self.duration:
                    return out
                out.append(round(t, 3))
        if self.mode == 'dynamic':
            return self.profile.arrival_times(self.demand_arrivals,
                                              random.Random(f'csa2d-continuous-times:{self.seed}'))
        return []

    def schedule(self):
        return [self.order(i, t) for i, t in enumerate(self.arrival_times())]


def schedule_digest(orders):
    """SHA-256 of the order stream (id, arrival time, variant, quality): equal digests = equal schedules."""
    rows = [[o.order_id, o.t_arrival, o.variant, o.quality] for o in orders]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


class ContinuousProduction:
    """Arrival window, order backlog and FIFO admission for one Simulation (engine-owned, deterministic)."""

    def __init__(self, sim):
        cfg = sim.cfg
        self.sim = sim
        self.mode = cfg.arrival_mode
        self.duration = float(cfg.production_duration)
        self.drain = bool(cfg.drain_after_arrivals)
        self.max_drain = float(cfg.max_drain_time or 0.0)
        self.arrival_seed = cfg.seed if cfg.arrival_seed is None else cfg.arrival_seed
        from .engine import SCENARIO   # lazy: engine imports this module
        self.generator = ArrivalGenerator(self.mode, self.duration, cfg.arrival_interval, self.arrival_seed,
                                          cfg.test_sequence or SCENARIO, dict(SCENARIO), cfg.product_distribution,
                                          profile=cfg.demand_profile, demand_arrivals=cfg.demand_arrivals)
        self.profile = self.generator.profile                 # dynamic: DemandProfile, else None
        self.warehouse_bays = tuple(sim.layout_bays().get('Warehouse', ()))
        # dynamic: physical Warehouse inventory ledger (one unit per bay, replenished at each pickup in the window);
        # inventory never creates products or tasks - only arrived orders do
        self.inventory = {}
        self.inventory_pickups = 0
        self.pickups_after_cutoff = 0
        self.demand_index = -1                                 # dynamic: current demand phase (-1 before t = 0)
        self.demand_log = []                                   # dynamic: phase transitions with state snapshots
        self.demand_samples = []                               # dynamic: [t, phase, rate, order backlog, conflicts]
        self.bay_stock = {}                                    # saturated: Warehouse bay -> unpicked stocked product
        self.retired = set()                                   # saturated: stock without a task at the cutoff
        self.restocks = 0
        self.future = deque(self.generator.schedule())        # open-loop orders not yet arrived
        self.planned = len(self.future)
        self.backlog = deque()                                 # arrived, waiting for admission (FIFO)
        self.orders = {}                                       # order_id -> Order (every generated order)
        self.records = {}                                      # order_id -> timestamps / product id
        self.by_product = {}                                   # product_id -> order_id
        self.generated = 0
        self.closed_at = None                                  # first factory tick at or after the window end
        self.cutoff = None
        self.drain_completed_at = None
        self.samples = []
        self._next_sample = 0.0
        self._blocked_since = None
        self.admission_blocked_s = 0.0
        self.max_backlog = 0
        self.max_waiting_admission = 0
        if self.mode == 'saturated':
            if not self.warehouse_bays:
                raise ValueError('saturated mode needs Warehouse bays in the layout')
            sim.bus.subscribe('pickup_confirmed', self._on_pickup)
            for bay in self.warehouse_bays:
                self._stock(bay)
        elif self.mode == 'dynamic':
            if not self.warehouse_bays:
                raise ValueError('dynamic demand needs Warehouse bays in the layout')
            self.inventory = {bay: 1 for bay in self.warehouse_bays}
            sim.bus.subscribe('pickup_confirmed', self._on_inventory_pickup)

    # ------------------------------------------------------------------ state
    @property
    def window_open(self):
        return self.closed_at is None

    @property
    def arrivals_finished(self):
        return self.closed_at is not None

    def generation_finished(self):
        """All orders of the window have arrived and been admitted (the drain can complete)."""
        return self.closed_at is not None and not self.backlog

    def remaining_window_s(self):
        return max(0.0, self.duration - self.sim.t)

    def product_counts(self):
        """Admitted products by lifecycle state (Factory Core truth)."""
        c = {'at_warehouse': 0, 'in_transport': 0, 'processing': 0, 'waiting_at_station': 0,
             'completed': 0, 'rejected': 0}
        for p in self.sim.factory.products.values():
            if p.product_id in self.retired:
                continue
            if p.state == 'COMPLETED':
                c['completed'] += 1
            elif p.state == 'REJECTED':
                c['rejected'] += 1
            elif p.state == 'IN_TRANSPORT':
                c['in_transport'] += 1
            elif p.state == 'STRANDED':
                c['stranded'] = c.get('stranded', 0) + 1
            elif p.state == 'PROCESSING':
                c['processing'] += 1
            elif p.location == 'Warehouse':
                c['at_warehouse'] += 1
            else:
                c['waiting_at_station'] += 1
        return c

    def status(self):
        sim = self.sim
        c = self.product_counts()
        admitted = len(sim.factory.products) - len(self.retired)
        in_progress = c['at_warehouse'] + c['in_transport'] + c['processing'] + c['waiting_at_station']
        busy = sum(a.stage not in ('IDLE', 'WAITING', 'UNRESOLVED', 'OFFLINE') for a in sim.agvs.values())
        return {
            't': round(sim.t, 3), 'phase': self.phase,
            'orders_generated': self.generated, 'orders_waiting_admission': len(self.backlog),
            'products_admitted': admitted, 'products_in_progress': in_progress, **c,
            'products_terminal': c['completed'] + c['rejected'],
            'unfinished': len(self.backlog) + in_progress + c.get('stranded', 0),
            'pending_tasks': len(sim.manager.pending),
            'agvs_active': busy, 'agvs_idle': sum(a.stage in ('IDLE', 'WAITING') for a in sim.agvs.values()),
            'agvs_unresolved': sum(a.stage == 'UNRESOLVED' for a in sim.agvs.values()),
            'stock_retired': len(self.retired),
            'warehouse_stock': sum(self.inventory.values()) if self.mode == 'dynamic' else len(self.bay_stock),
        }

    @property
    def phase(self):
        sim = self.sim
        if sim.final_parking is not None:
            if sim.final_parking.finished_at is not None:
                return 'fleet_parked'
            return 'failed' if sim.finished else 'returning_home'
        if sim.finished:
            if sim.status == 'failed':
                return 'failed'
            return 'window_closed' if sim.outcome == 'window_closed' else 'production_completed'
        if sim.production_completed_at is not None:
            return 'production_completed'
        return 'receiving_orders' if self.closed_at is None else 'draining_backlog'

    def measured_rate_per_h(self, window_s=300.0):
        """Arrivals over the last window_s simulated seconds (or since start), per hour."""
        t = min(self.sim.t, self.duration)
        if t <= 0:
            return 0.0
        span = min(window_s, t)
        n = sum(1 for r in self.records.values() if t - span < r['arrival_s'] <= t)
        return n * 3600.0 / span

    # ------------------------------------------------------------------ factory tick
    def tick(self):
        """Called from Simulation.spawn_products at every factory tick in continuous mode."""
        sim = self.sim
        now = sim.factory.time
        if self.profile is not None and self.closed_at is None:
            self._demand_transitions(now)
        if self.closed_at is None:
            while self.future and self.future[0].t_arrival <= now + 1e-9:
                self._arrive(self.future.popleft())
            if now >= self.duration - 1e-9:
                self._close(now)
        blocked = False
        while self.backlog:
            if sim.admission_blocked():
                blocked = True
                break
            self._admit(self.backlog.popleft())
        if blocked:
            if self._blocked_since is None:
                self._blocked_since = now
        elif self._blocked_since is not None:
            self.admission_blocked_s += now - self._blocked_since
            self._blocked_since = None
        self.max_waiting_admission = max(self.max_waiting_admission, len(self.backlog))
        if now >= self._next_sample - 1e-9:
            self._sample()
            self._next_sample = now + sim.cfg.backlog_sample_s

    # ------------------------------------------------------------------ dynamic demand
    @property
    def demand_phase(self):
        return self.profile.phases[self.demand_index] if self.profile is not None and self.demand_index >= 0 else None

    def demand_rate_now(self):
        """Configured demand rate (orders/h) right now; 0 once the arrival window has closed."""
        if self.profile is None or self.closed_at is not None or self.demand_index < 0:
            return 0.0
        return self.profile.phases[self.demand_index].rate_per_h

    def phase_remaining_s(self):
        if self.profile is None or self.demand_index < 0 or self.closed_at is not None:
            return 0.0
        return max(0.0, self.profile.end_s(self.demand_index) - self.sim.t)

    def _demand_transitions(self, now):
        """Enter every demand phase whose start has been reached (factory-tick resolution; arrival times are exact).

        A transition only changes the arrival rate: backlog, products, tasks, reservations and processing states are
        untouched.  The snapshot is taken before the arrivals of this tick are released."""
        prof = self.profile
        while self.demand_index + 1 < len(prof.phases) and now >= prof.start_s(self.demand_index + 1) - 1e-9:
            self.demand_index += 1
            ph = prof.phases[self.demand_index]
            snap = self._demand_snapshot(now)
            self.demand_log.append({'index': self.demand_index, 'name': ph.name, 'type': ph.kind,
                                    'rate_per_h': ph.rate_per_h, 'start_s': prof.start_s(self.demand_index),
                                    'end_s': prof.end_s(self.demand_index), 'observed_s': round(now, 3), **snap})
            self.sim.emit('demand_phase_changed', index=self.demand_index, phase=ph.name, type=ph.kind,
                          rate_per_h=ph.rate_per_h, start_s=prof.start_s(self.demand_index),
                          end_s=prof.end_s(self.demand_index), order_backlog=snap['order_backlog'])

    def _demand_snapshot(self, now):
        s = self.status()
        alloc = self.sim.allocator
        return {'orders_generated': s['orders_generated'], 'orders_waiting_admission': s['orders_waiting_admission'],
                'at_warehouse': s['at_warehouse'], 'products_in_progress': s['products_in_progress'],
                'products_terminal': s['products_terminal'], 'order_backlog': s['unfinished'],
                'pending_tasks': s['pending_tasks'], 'agvs_active': s['agvs_active'],
                'rh_reassignments': getattr(alloc, 'reassignments', None)}

    def _on_inventory_pickup(self, ev):
        """Dynamic demand: a Warehouse pickup takes the unit of that bay; it is replaced at once during the window."""
        bay = ev.data.get('bay')
        if bay not in self.inventory:
            return
        self.inventory_pickups += 1
        rec = self.records.get(self.by_product.get(ev.data.get('product')))
        if rec is not None:
            rec['pickup_bay'] = bay
        if self.closed_at is None and self.sim.t < self.duration - 1e-9:
            self.restocks += 1                       # same step: the bay never shows empty during the window
        else:
            self.pickups_after_cutoff += 1
            self.inventory[bay] = 0                  # replenishment stopped at the cutoff

    def _arrive(self, order):
        sim = self.sim
        self.generated += 1
        self.orders[order.order_id] = order
        self.records[order.order_id] = {'arrival_s': order.t_arrival, 'released_s': sim.t, 'admitted_s': None,
                                        'product': None, 'variant': order.variant, 'quality': order.quality}
        self.backlog.append(order)
        sim.emit('order_received', order=order.order_id, variant=order.variant, quality=order.quality, count=1,
                 priority=order.priority, source=self.mode, arrival_s=order.t_arrival)

    def _stock(self, bay):
        """Saturated mode: place the next product of the mix in `bay` (bypasses the admission gate by design)."""
        sim = self.sim
        order = self.generator.order(self.generated, sim.t)
        self.generated += 1
        self.orders[order.order_id] = order
        self.records[order.order_id] = {'arrival_s': order.t_arrival, 'released_s': sim.t, 'admitted_s': sim.t,
                                        'product': None, 'variant': order.variant, 'quality': order.quality,
                                        'bay': bay}
        sim.emit('order_received', order=order.order_id, variant=order.variant, quality=order.quality, count=1,
                 priority=order.priority, source='saturated', arrival_s=order.t_arrival, bay=bay)
        self._admit(order)
        self.bay_stock[bay] = self.records[order.order_id]['product']

    def _on_pickup(self, ev):
        """A confirmed Warehouse pickup restocks that bay immediately (while the window is open)."""
        bay, pid = ev.data.get('bay'), ev.data.get('product')
        if bay not in self.warehouse_bays:
            return
        listed = next((b for b, q in self.bay_stock.items() if q == pid), None)
        if listed is None:                                # not stock (e.g. a scheduled scenario order)
            return
        if listed != bay and bay in self.bay_stock:       # fungible Warehouse: swap the two bay listings
            self.bay_stock[listed] = self.bay_stock.pop(bay)
        else:                                             # same bay, or bay already emptied after the cutoff
            del self.bay_stock[listed]
        rec = self.records.get(self.by_product.get(pid))
        if rec is not None:
            rec['pickup_bay'] = bay
        if self.closed_at is None and self.sim.t < self.duration - 1e-9:
            self.restocks += 1
            self._stock(bay)

    def _admit(self, order):
        sim = self.sim
        pid = sim._create_product(order.variant, order.quality, order.priority, order=order.order_id)
        sim.generated_base += 1
        rec = self.records[order.order_id]
        rec['admitted_s'], rec['product'] = sim.t, pid
        self.by_product[pid] = order.order_id

    def _close(self, now):
        sim = self.sim
        self.closed_at = now
        if self.profile is not None:
            self.demand_log.append({'index': None, 'name': 'window end', 'type': None, 'rate_per_h': 0.0,
                                    'start_s': self.duration, 'end_s': None, 'observed_s': round(now, 3),
                                    **self._demand_snapshot(now)})
        self.future.clear()
        if self.mode == 'saturated':        # stock never committed to transport is inventory, not admitted work
            for bay, pid in sorted(self.bay_stock.items()):
                if pid not in sim.manager.active_products:
                    self.retired.add(pid)
                    sim.active_product_ids.pop(pid, None)
                    sim.emit('stock_retired', bay=bay, product=pid, order=self.by_product[pid])
            self.bay_stock = {b: q for b, q in self.bay_stock.items() if q not in self.retired}
        self.cutoff = {**self.status(), 'window_end_s': self.duration, 'observed_at_s': round(now, 3),
                       'orders_planned': self.planned if self.mode in OPEN_LOOP else None}
        del self.cutoff['phase'], self.cutoff['t']
        sim.emit('arrival_window_closed', **self.cutoff)

    def _sample(self):
        s = self.status()
        lcr_held = 0
        if self.sim.lcr is not None:
            from conflict_resolution import STOPPED_MODES
            lcr_held = sum(self.sim.lcr.mode(n) in STOPPED_MODES for n in self.sim.agvs)
        occ = {(a, k): 0 for a in AREAS for k in STATION_STATES.values()}
        for st in self.sim.factory.stations.values():
            occ[(st.area, STATION_STATES.get(st.state, 'unavailable'))] += 1
        self.samples.append([s['t'], s['orders_generated'], s['orders_waiting_admission'], s['at_warehouse'],
                             s['products_in_progress'], s['products_terminal'], s['pending_tasks'],
                             s['agvs_active'], lcr_held, s['processing'],
                             *(occ[(a, k)] for a in AREAS for k in STATION_STATES.values())])
        self.max_backlog = max(self.max_backlog, s['orders_waiting_admission'] + s['at_warehouse'])
        if self.profile is not None:
            self.demand_samples.append([s['t'], self.demand_index, self.demand_rate_now(), s['unfinished'],
                                        len(self.sim.active_conflicts()), s['warehouse_stock']])

    def end_check(self):
        """After the arrival step: close without drain, or enforce the drain budget. True if the run ended."""
        sim = self.sim
        if self.closed_at is None or sim.finished:
            return sim.finished
        if not self.drain:
            self._sample()
            sim._finish_window()
            return True
        if self.max_drain and sim.factory.time - self.duration >= self.max_drain - 1e-9 and not sim.production_finished():
            s = self.status()
            self._sample()
            sim.abort(f'drain_timeout: {self.max_drain:g} s after the arrival window; {s["unfinished"]} orders '
                      f'unfinished ({s["orders_waiting_admission"]} waiting admission, {s["products_in_progress"]} '
                      f'in progress, {s["pending_tasks"]} pending tasks)', outcome='timeout')
            return True
        return False

    def on_production_finished(self):
        self.drain_completed_at = self.sim.t
        self._sample()
        self.sim.emit('drain_completed', arrivals_closed_s=round(self.closed_at, 3),
                      last_terminal_s=max(self.sim.completed_at.values(), default=None),
                      orders=self.generated, **({'stranded': len(self.sim.fleet_failure.stranded)}
                                               if self.sim.fleet_failure is not None else {}))

    # ------------------------------------------------------------------ reporting
    def blocked_resources(self):
        sim = self.sim
        f = sim.factory
        return {
            'warehouse_unavailable': bool(sim.warehouse_closed),
            'stations_unavailable': sorted(s for s, st in f.stations.items() if st.state == 'UNAVAILABLE'),
            'stations_occupied': {s: [st.state, st.product_id] for s, st in sorted(f.stations.items())
                                  if st.state not in ('AVAILABLE', 'UNAVAILABLE')},
            'unresolved_agvs': {n: [a.task_id, a.recovery_reason] for n, a in sorted(sim.agvs.items())
                                if a.stage == 'UNRESOLVED'},
            'agvs_in_retry': sorted(n for n, a in sim.agvs.items() if a.stage == 'RETRY'),
            'dock_reservations': {str(k): list(v) for k, v in sorted(sim.docks.by_task.items(), key=str)},
            'admission_blocked_now': bool(self.backlog) and sim.admission_blocked(),
        }

    def unfinished(self):
        sim = self.sim
        rows = []
        for pid, p in sim.factory.products.items():
            if p.state in TERMINAL_STATES or pid in self.retired:
                continue
            task = next((t for t in sim.manager.tasks.values()
                         if t.product_id == pid and t.state != 'COMPLETED'), None)
            rows.append({'order': self.by_product.get(pid), 'product': pid, 'variant': p.variant, 'state': p.state,
                         'location': p.location, 'next_area': p.next_area,
                         'task': task.task_id if task else None, 'task_state': task.state if task else None,
                         'agv': task.agv_id if task else None})
        rows += [{'order': o.order_id, 'product': None, 'variant': o.variant, 'state': 'WAITING_ADMISSION',
                  'location': None, 'next_area': 'Warehouse', 'task': None, 'task_state': None, 'agv': None}
                 for o in self.backlog]
        return rows


# ---------------------------------------------------------------------------------------------- metrics
AREAS = ('Assembly', 'Quality', 'Rework')
STATION_STATES = {'AVAILABLE': 'free', 'RESERVED': 'reserved', 'PROCESSING': 'processing',
                  'READY_FOR_PICKUP': 'awaiting_pickup', 'UNAVAILABLE': 'unavailable'}
SAMPLE_COLUMNS = ('t', 'orders_generated', 'orders_waiting_admission', 'at_warehouse', 'products_in_progress',
                  'products_terminal', 'pending_tasks', 'agvs_active', 'agvs_lcr_held', 'processing',
                  *(f'{a.lower()}_{k}' for a in AREAS for k in STATION_STATES.values()))


def _stats(xs):
    from experiment_metrics import stats
    return {k: (None if v is None else round(v, 2)) for k, v in stats(list(xs)).items()}


def _per_h(n, seconds):
    return round(n * 3600.0 / seconds, 2) if seconds and seconds > 0 else None


def summarise(cp):
    """The `continuous` section of metrics.json. Window metrics never include the drain period."""
    sim = cp.sim
    D = cp.duration
    prods = sim.factory.products
    done = sim.completed_at                                     # product -> terminal delivery time
    window_s = min(D, sim.t)
    in_window = [p for p, t in done.items() if t <= D + 1e-9]
    half = [p for p, t in done.items() if D / 2 - 1e-9 < t <= D + 1e-9]
    dispatched = lambda ids: sum(prods[p].state == 'COMPLETED' for p in ids)
    lead, admission_wait, flow, first_pickup, from_pickup = [], [], [], [], []
    by_variant = {}
    for oid, r in cp.records.items():
        pid = r['product']
        if r['admitted_s'] is not None:
            admission_wait.append(r['admitted_s'] - r['arrival_s'])
            picked = next((h['sim_time_s'] for h in prods[pid].history if h['event'] == 'picked_up'), None)
            if picked is not None:
                first_pickup.append(picked - r['admitted_s'])
                if pid in done:
                    from_pickup.append(done[pid] - picked)
        if pid in done:
            lead.append(done[pid] - r['arrival_s'])
            flow.append(done[pid] - r['admitted_s'])
            by_variant.setdefault(r['variant'], []).append(done[pid] - r['arrival_s'])
    task_wait = [d['assigned'] - d['created'] for d in sim.task_times.values() if 'assigned' in d and 'created' in d]
    unassigned = sum(t.state == 'PENDING' for t in sim.manager.tasks.values())
    window_samples = [row for row in cp.samples if row[0] <= D + 1e-9]
    n_agvs = len(sim.agvs)
    last_terminal = max(done.values(), default=None)
    if not cp.drain:
        drain_status = 'disabled'
    elif cp.drain_completed_at is not None:
        drain_status = 'degraded' if cp.status()['unfinished'] else 'completed'
    elif sim.finished:
        drain_status = 'timeout' if sim.outcome == 'timeout' else 'failed'
    elif cp.closed_at is not None:
        drain_status = 'running'
    else:
        drain_status = 'not_started'
    all_done = cp.drain_completed_at is not None and not cp.status()['unfinished']
    parking = sim.final_parking
    status = cp.status()
    gen = cp.generator
    return {
        'arrival': {
            'mode': cp.mode, 'production_duration_s': D,
            'interval_s': gen.interval if cp.mode in ('periodic', 'stochastic') else None,
            'rate_per_h': gen.rate_per_h,
            'arrival_seed': cp.arrival_seed, 'product_distribution': gen.distribution,
            'mix': 'weighted' if gen.distribution else 'scenario_cycle',
            'warehouse_bays': len(cp.warehouse_bays),
            'warehouse_stocked': cp.mode == 'saturated', 'restocks': cp.restocks,
            'stock_retired_at_cutoff': len(cp.retired),
            'max_in_system': sim.cfg.max_in_system, 'max_pending_tasks': sim.cfg.max_pending_tasks,
            'orders_planned': cp.planned if cp.mode in OPEN_LOOP else None,
            'schedule_sha256': schedule_digest(cp.orders.values()),
            'mix_sha256': hashlib.sha256(json.dumps([[o.variant, o.quality] for o in cp.orders.values()])
                                         .encode()).hexdigest(),
            'factory_tick_s': sim.cfg.factory_period,
        },
        'phase': cp.phase,
        'counts': {k: status[k] for k in (
            'orders_generated', 'orders_waiting_admission', 'stock_retired', 'products_admitted', 'products_in_progress',
            'at_warehouse', 'in_transport', 'processing', 'waiting_at_station', 'completed', 'rejected',
            'products_terminal', 'unfinished', 'pending_tasks', *(['stranded'] if 'stranded' in status else []))},
        'cutoff': cp.cutoff,
        'window': {
            'duration_s': D, 'observed_s': round(window_s, 3),
            'terminal_in_window': len(in_window), 'dispatched_in_window': dispatched(in_window),
            'throughput_per_h': _per_h(len(in_window), window_s),
            'dispatched_per_h': _per_h(dispatched(in_window), window_s),
            'second_half_throughput_per_h': _per_h(len(half), D / 2) if sim.t >= D else None,
            'orders_per_h': _per_h(sum(r['arrival_s'] < D for r in cp.records.values()), window_s),
            'agv_active_fraction': (round(sum(r[7] for r in window_samples) / (len(window_samples) * n_agvs), 4)
                                    if window_samples else None),
            'max_backlog': cp.max_backlog, 'max_orders_waiting_admission': cp.max_waiting_admission,
            'admission_blocked_s': round(cp.admission_blocked_s, 2),
        },
        'drain': {
            'enabled': cp.drain, 'max_drain_time_s': cp.max_drain or None, 'status': drain_status,
            'started_s': round(cp.closed_at, 3) if cp.closed_at is not None else None,
            'last_terminal_delivery_s': round(last_terminal, 2) if last_terminal is not None else None,
            'duration_s': (round(max(0.0, last_terminal - D), 2) if all_done and last_terminal is not None
                           else (round(0.0, 2) if all_done else None)),
            'verified_closed_s': round(cp.drain_completed_at, 3) if cp.drain_completed_at is not None else None,
            'terminal_after_window': len(done) - len(in_window),
        },
        'total_time_to_complete_s': (round(max(D, last_terminal or 0.0), 2) if all_done else None),
        'overall_throughput_incl_drain_per_h': (_per_h(len(done), max(D, last_terminal or 0.0)) if all_done
                                                else None),
        'final_return_home_s': (round(parking.finished_at - parking.started_at, 2)
                                if parking is not None and parking.finished_at is not None else None),
        'times_s': {
            'order_lead_time': _stats(lead), 'admission_wait': _stats(admission_wait),
            'flow_time': _stats(flow), 'first_pickup_wait': _stats(first_pickup),
            'first_pickup_to_terminal': _stats(from_pickup),
            'task_waiting': _stats(task_wait), 'tasks_unassigned_at_end': unassigned,
            'order_lead_time_by_variant': {v: _stats(xs) for v, xs in sorted(by_variant.items())},
        },
        'bottleneck': _bottleneck(cp, window_samples),
        'failure': None if sim.status != 'failed' else {
            'outcome': sim.outcome, 'reason': sim.reason, 'likely_cause': _cause(sim),
            'deadlock': sim.outcome == 'deadlock' or sim.reason.startswith('unresolved_navigation'),
            'unresolved_agvs': [n for n, a in sorted(sim.agvs.items()) if a.stage == 'UNRESOLVED'],
            'unfinished': cp.unfinished(), 'blocked_resources': cp.blocked_resources()},
        'unfinished': cp.unfinished() if status['unfinished'] else [],
        'blocked_resources': cp.blocked_resources(),
        'samples_columns': list(SAMPLE_COLUMNS), 'samples': cp.samples,
        **({'dynamic_demand': dynamic_summary(cp)} if cp.profile is not None else {}),
    }


RECOVERY_CRITERION = ('after an overload phase ends, recovery is complete at the first instant, before the next '
                      'overload phase starts (or the arrival window ends), at which the order backlog is at or below '
                      'its level when that overload phase started; otherwise recovery is recorded as incomplete')
BACKLOG_DEFINITION = ('order backlog B(t) = orders arrived by t (exact arrival timestamps) minus orders terminal '
                      '(dispatched or rejected) by t = orders waiting for admission + admitted products not yet terminal')
DEMAND_TIMELINE_COLUMNS = ('t', 'demand_phase', 'demand_rate_per_h', 'order_backlog', 'active_conflicts',
                           'warehouse_stock', 'orders_generated', 'orders_waiting_admission', 'at_warehouse',
                           'products_terminal', 'agvs_active', 'agvs_lcr_held', 'throughput_last_300s_per_h')


class _Backlog:
    """Exact order-backlog step function from arrival and terminal timestamps (no sampling)."""

    def __init__(self, arrivals, completions):
        ev = {}
        for t in arrivals:
            ev[t] = ev.get(t, 0) + 1
        for t in completions:
            ev[t] = ev.get(t, 0) - 1
        self.times = sorted(ev)
        self.after = []                                  # B right after all events at times[i]
        b = 0
        for t in self.times:
            b += ev[t]
            self.after.append(b)

    def before(self, t):
        """B(t-): events strictly before t."""
        import bisect
        i = bisect.bisect_left(self.times, t - 1e-9)
        return self.after[i - 1] if i else 0

    def at(self, t):
        """B(t): right-continuous value (events at t included)."""
        import bisect
        i = bisect.bisect_right(self.times, t + 1e-9)
        return self.after[i - 1] if i else 0

    def points(self, a, b):
        """(t, B(t)) at a and at every event instant in (a, b)."""
        out = [(a, self.at(a))]
        out += [(t, v) for t, v in zip(self.times, self.after) if a + 1e-9 < t < b - 1e-9]
        return out

    def maximum(self, a, b):
        return max(v for _, v in self.points(a, b))

    def mean(self, a, b):
        pts = self.points(a, b) + [(b, None)]
        area = sum(v * (pts[i + 1][0] - t) for i, (t, v) in enumerate(pts[:-1]))
        return round(area / (b - a), 3) if b > a else None


def dynamic_summary(cp):
    """Per-phase demand, throughput, backlog, utilisation, congestion, RH negotiation and recovery (measured)."""
    sim, prof = cp.sim, cp.profile
    D = cp.duration
    done = sim.completed_at
    prods = sim.factory.products
    arrivals = [r['arrival_s'] for r in cp.records.values()]
    B = _Backlog(arrivals, [done[r['product']] for r in cp.records.values() if r['product'] in done])
    n_agvs = len(sim.agvs)
    col = {c: i for i, c in enumerate(SAMPLE_COLUMNS)}
    rows = list(zip(cp.samples, cp.demand_samples))
    steps = getattr(sim.allocator, 'steps', None)
    marks = {e['index']: e for e in cp.demand_log if e['index'] is not None}
    window_end = next((e for e in cp.demand_log if e['index'] is None), None)
    overloads = [i for i, ph in enumerate(prof.phases) if ph.kind == 'overload']
    phases = []
    for i, ph in enumerate(prof.phases):
        a, b = prof.start_s(i), prof.end_s(i)
        within = lambda t: a - 1e-9 <= t < b - 1e-9
        arrived = [r for r in cp.records.values() if within(r['arrival_s'])]
        finished = [pid for pid, t in done.items() if within(t)]
        samp = [(s, d) for s, d in rows if within(s[0])]
        waits = [d['assigned'] - d['created'] for d in sim.task_times.values()
                 if 'assigned' in d and 'created' in d and within(d['created'])]
        leads = [done[r['product']] - r['arrival_s'] for r in arrived if r['product'] in done]
        nxt = marks.get(i + 1, window_end)
        rh = None
        if steps is not None:
            ps = [st for st in steps if within(st['t'])]
            r0 = marks.get(i, {}).get('rh_reassignments')
            r1 = nxt.get('rh_reassignments') if nxt else None
            rh = {'negotiation_steps': len(ps), 'negotiation_rounds': sum(st['rounds'] for st in ps),
                  'conflicts_negotiated': sum(st['conflicts'] for st in ps),
                  'messages': sum(st['messages'] for st in ps),
                  'compute_s': round(sum(st['compute_ms'] for st in ps) / 1000, 4),
                  'reassignments': (r1 - r0) if r0 is not None and r1 is not None else None}
        recovery = None
        if ph.kind == 'overload':
            later = [j for j in overloads if j > i]
            deadline = prof.start_s(later[0]) if later else D
            ref = B.before(a)
            t_rec = next((t for t, v in B.points(b, deadline) if v <= ref), None) if deadline > b else None
            recovery = {'reference_backlog': ref, 'deadline_s': deadline,
                        'status': 'complete' if t_rec is not None else 'incomplete',
                        'recovered_at_s': round(t_rec, 3) if t_rec is not None else None,
                        'recovery_time_s': round(t_rec - b, 3) if t_rec is not None else None,
                        'backlog_at_deadline': B.before(deadline),
                        'excess_at_deadline': B.before(deadline) - ref,
                        'peak_backlog': B.maximum(a, deadline)}
        mean_col = lambda c: (round(sum(s[col[c]] for s, _ in samp) / len(samp), 3) if samp else None)
        phases.append({
            'index': i, 'name': ph.name, 'type': ph.kind, 'start_s': a, 'end_s': b, 'duration_s': ph.duration_s,
            'rate_per_h': ph.rate_per_h,
            'expected_orders': round(prof.cumulative(b) - prof.cumulative(a), 4),
            'orders_arrived': len(arrived), 'arrival_rate_per_h': _per_h(len(arrived), b - a),
            'terminal_completed': len(finished),
            'dispatched': sum(prods[p].state == 'COMPLETED' for p in finished),
            'throughput_per_h': _per_h(len(finished), b - a) if sim.t >= b - 1e-9 else None,
            'order_backlog_start': B.before(a), 'order_backlog_end': B.before(b) if sim.t >= b - 1e-9 else None,
            'order_backlog_max': B.maximum(a, min(b, max(sim.t, a + 1e-6))),
            'order_backlog_mean': B.mean(a, min(b, sim.t)) if sim.t > a else None,
            'transition_observed_s': marks[i]['observed_s'] if i in marks else None,
            'agv_utilisation': (round(mean_col('agvs_active') / n_agvs, 4) if samp else None),
            'mean_agvs_lcr_held': mean_col('agvs_lcr_held'),
            'max_agvs_lcr_held': max((s[col['agvs_lcr_held']] for s, _ in samp), default=None),
            'mean_active_conflicts': (round(sum(d[4] for _, d in samp) / len(samp), 3) if samp else None),
            'task_waiting_s': _stats(waits), 'order_lead_time_s': _stats(leads),
            'orders_not_completed': sum(r['product'] not in done for r in arrived),
            'rolling_horizon': rh, 'recovery': recovery,
        })
    window_backlog = {'max': B.maximum(0.0, min(D, max(sim.t, 1e-6))), 'mean': B.mean(0.0, min(D, sim.t)) if sim.t > 0 else None,
                      'at_window_end': B.before(D) if sim.t >= D else None,
                      'max_including_drain': B.maximum(0.0, max(sim.t, 1e-6))}
    parking = sim.final_parking
    stock_in_window = [d[5] for s, d in rows if s[0] < D - 1e-9]
    return {
        'profile': prof.as_json(), 'arrivals': cp.generator.demand_arrivals,
        'expected_orders': round(prof.expected_orders, 4), 'orders_planned': cp.planned,
        'transitions': cp.demand_log,
        'backlog_definition': BACKLOG_DEFINITION, 'order_backlog': window_backlog,
        'recovery_criterion': RECOVERY_CRITERION, 'phases': phases,
        'inventory': {'bays': len(cp.warehouse_bays), 'restocks_in_window': cp.restocks,
                      'warehouse_pickups': cp.inventory_pickups, 'pickups_after_cutoff': cp.pickups_after_cutoff,
                      'min_stock_in_window': min(stock_in_window, default=None),
                      'stock_at_end': sum(cp.inventory.values())},
        'final_status': {
            'outcome': sim.outcome if sim.finished else 'running',
            'all_orders_completed': (cp.drain_completed_at is not None and cp.status()['unfinished'] == 0),
            'all_agvs_parked': (None if parking is None else parking.finished_at is not None
                                and len(parking.parked) == len(sim.agvs)),
        },
        'timeline_columns': list(DEMAND_TIMELINE_COLUMNS),
    }


def _demand_timeline(cp):
    done = sorted(cp.sim.completed_at.values())
    import bisect
    col = {c: i for i, c in enumerate(SAMPLE_COLUMNS)}
    out = []
    for s, d in zip(cp.samples, cp.demand_samples):
        t = s[0]
        n = bisect.bisect_right(done, t + 1e-9) - bisect.bisect_right(done, t - 300.0 + 1e-9)
        out.append([t, d[1], d[2], d[3], d[4], d[5], s[col['orders_generated']], s[col['orders_waiting_admission']],
                    s[col['at_warehouse']], s[col['products_terminal']], s[col['agvs_active']],
                    s[col['agvs_lcr_held']], round(n * 12.0, 2)])          # completions in (t - 300, t] per hour
    return out


def _bottleneck(cp, rows):
    """Window averages that locate the constraint: free stations per area, pending tasks, idle AGVs."""
    if not rows:
        return None
    col = {c: i for i, c in enumerate(SAMPLE_COLUMNS)}
    avg = lambda c: round(sum(r[col[c]] for r in rows) / len(rows), 3)
    n_agvs = len(cp.sim.agvs)
    counts = {}
    for st in cp.sim.factory.stations.values():
        counts[st.area] = counts.get(st.area, 0) + 1
    zero = lambda c: round(sum(r[col[c]] == 0 for r in rows) / len(rows), 3)
    return {'samples': len(rows), 'stations': counts,
            'mean_free_stations': {a: avg(f'{a.lower()}_free') for a in AREAS},
            'fraction_no_free_station': {a: zero(f'{a.lower()}_free') for a in AREAS},
            'mean_station_state': {a: {k: avg(f'{a.lower()}_{k}') for k in STATION_STATES.values()} for a in AREAS},
            'mean_pending_tasks': avg('pending_tasks'), 'mean_processing': avg('processing'),
            'mean_agvs_active': avg('agvs_active'), 'agv_idle_fraction': round(1 - avg('agvs_active') / n_agvs, 4),
            'mean_agvs_lcr_held': avg('agvs_lcr_held')}


def _cause(sim):
    unresolved = [n for n, a in sim.agvs.items() if a.stage == 'UNRESOLVED']
    if sim.outcome == 'collision':
        return 'collision'
    if unresolved:
        return f'navigation_unresolved ({len(unresolved)} AGVs left UNRESOLVED by LCR / recovery)'
    if sim.outcome == 'deadlock':
        return 'gridlock (no AGV motion with active tasks)'
    if sim.outcome == 'resource_stall':
        return 'resource_stall (ready products, no feasible destination or bay)'
    if sim.reason.startswith('drain_timeout'):
        return 'drain budget too short for the remaining work'
    return sim.outcome


def export_csv(cp, out_dir):
    import csv
    from pathlib import Path
    out_dir = Path(out_dir)
    sim = cp.sim
    with open(out_dir / 'orders.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['order', 'arrival_s', 'variant', 'quality', 'admitted_s', 'product', 'first_pickup_s',
                    'terminal_s', 'state', 'admission_wait_s', 'lead_time_s', 'warehouse_bay',
                    *(['demand_phase'] if cp.profile is not None else [])])
        for oid, r in cp.records.items():
            pid = r['product']
            p = sim.factory.products.get(pid) if pid else None
            picked = next((h['sim_time_s'] for h in p.history if h['event'] == 'picked_up'), None) if p else None
            done = sim.completed_at.get(pid) if pid else None
            state = 'STOCK_RETIRED' if pid in cp.retired else (p.state if p else 'WAITING_ADMISSION')
            w.writerow([oid, r['arrival_s'], r['variant'], r['quality'], r['admitted_s'], pid, picked, done, state,
                        round(r['admitted_s'] - r['arrival_s'], 3) if r['admitted_s'] is not None else None,
                        round(done - r['arrival_s'], 3) if done is not None else None,
                        r.get('pickup_bay') or r.get('bay'),
                        *([cp.profile.phases[cp.profile.index_at(r['arrival_s'])].name]
                          if cp.profile is not None else [])])
    with open(out_dir / 'backlog.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(SAMPLE_COLUMNS)
        w.writerows(cp.samples)
    if cp.profile is not None:
        dyn = dynamic_summary(cp)
        (out_dir / 'demand_profile.json').write_text(json.dumps({'arrivals': dyn['arrivals'],
                                                                 'phases': dyn['profile']}, indent=1) + '\n')
        with open(out_dir / 'demand_timeline.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(DEMAND_TIMELINE_COLUMNS)
            w.writerows(_demand_timeline(cp))
        keys = ('index', 'name', 'type', 'start_s', 'end_s', 'rate_per_h', 'expected_orders', 'orders_arrived',
                'arrival_rate_per_h', 'terminal_completed', 'dispatched', 'throughput_per_h', 'order_backlog_start',
                'order_backlog_end', 'order_backlog_max', 'order_backlog_mean', 'agv_utilisation',
                'mean_agvs_lcr_held', 'mean_active_conflicts', 'orders_not_completed')
        with open(out_dir / 'demand_phases.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow([*keys, 'task_wait_mean_s', 'lead_time_mean_s', 'rh_negotiation_steps', 'rh_reassignments',
                        'recovery_status', 'recovery_time_s', 'recovery_reference_backlog',
                        'backlog_at_recovery_deadline'])
            for ph in dyn['phases']:
                rh, rec = ph['rolling_horizon'] or {}, ph['recovery'] or {}
                w.writerow([*(ph[k] for k in keys), ph['task_waiting_s']['mean_s'], ph['order_lead_time_s']['mean_s'],
                            rh.get('negotiation_steps'), rh.get('reassignments'), rec.get('status'),
                            rec.get('recovery_time_s'), rec.get('reference_backlog'), rec.get('backlog_at_deadline')])
