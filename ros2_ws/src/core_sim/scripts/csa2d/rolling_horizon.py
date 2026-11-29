"""Decentralized Rolling Horizon task allocation: petals, bids, petal-cost negotiation and receding-horizon replanning.

Roles (see CSA_ROLLING_HORIZON_IMPLEMENTATION_REPORT.md for the full formulation)
  RhAgent        one per AGV. Owns its LOCAL planning state (negotiated plan, candidate petals, beliefs about its own
                 availability and cost calibration) and plans only from (a) its own snapshot and commitment and
                 (b) the shared Blackboard. It never reads another agent's internal state.
  Blackboard     the shared negotiation medium: published tasks (real and anticipated), bids, petal-cost messages and
                 awards (task ownership). Every message is counted.
  RollingHorizonAllocator
                 the contracts.Allocator host. It runs the agents' protocol at each planning step (synchronous rounds
                 in one process, deterministic order) and translates the outcome into engine Assignments. It does
                 NOT optimise: it only executes the protocol rules (publish -> bid -> detect conflict -> exchange
                 petal costs -> award) and enforces exclusive ownership.

Plan states (strictly separated)
  candidate petal   agent-local, never published as such (only bids on its tasks are);
  negotiated plan   the agent's petal restricted to the tasks it was AWARDED on the blackboard (real + anticipated);
  executable queue  the leading real tasks of the negotiated plan, sent to the engine queue (no dock reservations);
  committed         the next task only, started by the engine with an atomic dock reservation (Task Manager ASSIGNED);
  executing         picked up (IN_TRANSIT). Committed / executing tasks are never reassigned by this policy.

Petal cost (seconds, weighted completion time; components logged separately)
  For petal (k1..kn) of agent i available at location l0 and time t0:
      depart_k = t_{k-1}                  (real task)        | max(t_{k-1}, ready_k)  (anticipated: exists at ready)
      C_k      = depart_k + T(l_{k-1} -> pickup_k, depart_k) + T(pickup_k -> dest_k) + overhead
      J        = sum_k w_k (C_k - now) - V sum_k w_k,      w_k = 1 + w_priority * priority_k
  T: congestion-aware estimate of the routing planner (dijkstra_ca default; aco_2b alternative) for legs that depart
  within traffic_horizon_s, nominal shortest-path time x the step's observed traffic ratio otherwise. overhead is the
  calibrated per-task residual (docking manoeuvres + traffic waiting), learned online from completed tasks.
  V (service value) >> any completion time: every feasible task is worth serving; between agents only completion
  times matter (V cancels). Lookahead is bounded by horizon_s (no task departs later than now + horizon_s).

Bid   b_ik = J(petal_i) - J(petal_i \\ k): the removal marginal of k in i's petal (delay it causes, net of its value).
Negotiation (only for tasks with >= 2 bidders): each bidder sends its petal costs J_with (current petal) and
  J_without (re-planned best petal excluding k). The task goes to argmin_i (J_with_i - J_without_i + switch_i), i.e. the
  assignment minimising the SUM of the competing agents' petal costs (the losers' re-planned sequences are taken
  into account). switch_i = switch_penalty_s if i is not the incumbent owner from the previous step (hysteresis).
  Ties: lower J_with, then AGV id. Losers exclude k for the rest of the step and re-plan; at most
  negotiation_rounds rounds, then remaining conflicts are settled by the same rule without re-planning.
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field

from .contracts import Assignment

INF = float('inf')
PROCESS_NEXT = {'Assembly': 'Quality', 'Rework': 'Quality'}   # deterministic successor areas (Quality is uncertain)
DIRTY_EVENTS = ('task_available', 'task_completed', 'robot_available', 'priority_changed', 'station_unavailable',
                'station_restored', 'order_received', 'plan_invalidated', 'unresolved', 'retry',
                'processing_finished')


@dataclass
class RhParams:
    # receding horizon
    horizon_s: float = 300.0            # no petal task departs later than now + horizon_s
    max_petal_len: int = 3
    candidates: int = 6                 # tasks expanded per agent (pruned by single-task completion time)
    beam_width: int = 6                 # partial petals kept per depth
    replan_period_s: float = 5.0        # periodic re-evaluation
    min_interval_s: float = 0.5         # bound on event-triggered negotiation frequency
    planning_tick_s: float = 1.0        # engine planning_tick period requested by this policy
    availability_shift_s: float = 30.0  # replan when a planning agent's predicted availability drifts more than this
    # negotiation
    negotiation_rounds: int = 8
    switch_penalty_s: float = 8.0       # hysteresis against re-assigning negotiated (not committed) tasks
    bid_epsilon_s: float = 1.0          # a bid is re-published only if its value moved more than this
    blocked_retry_s: float = 3.0        # an agent whose commit failed (dock blocked) skips that task this long
    repair_attempts: int = 2            # local re-plans (unowned tasks only) after a failed commit
    # cost model
    w_priority: float = 1.0             # w_k = 1 + w_priority * priority
    service_value_s: float = 10000.0    # V: value of serving a task (>> completion times)
    anticipate: bool = True             # plan tasks of products still in processing (Assembly/Rework -> Quality)
    anticipate_s: float = 40.0          # ... finishing within this window
    max_wait_s: float = 25.0            # longest planned wait for an anticipated task
    successors: bool = True             # private chaining: deliver to a processing station, then carry it onwards
    traffic_aware: bool = True          # use the routing planner's congestion-aware estimates (estimate_many)
    traffic_horizon_s: float = 45.0     # ... for legs departing within this time; beyond: nominal x traffic ratio
    traffic_queries: int = 48           # per-step budget of traffic-aware estimates
    traffic_ttl_s: float = 4.0          # cache lifetime of a traffic-aware estimate
    overhead_prior_s: float = 80.0      # per-task residual prior (docking + waiting; measured on the 15-AGV baseline)
    calib_ema: float = 0.2
    calib_min_obs: int = 3
    overhead_max_s: float = 400.0
    # ablation
    single_task: bool = False           # sequential single-item auction among IDLE agents (no petals, no lookahead)


def _apply(obj, params):
    names = {f for f in obj.__dataclass_fields__}
    for k, v in (params or {}).items():
        if k not in names:
            raise ValueError(f'unknown rolling_horizon parameter {k!r}')
        cur = getattr(obj, k)
        if isinstance(cur, bool):
            v = v if isinstance(v, bool) else str(v).strip().lower() in ('1', 'true', 'yes', 'on')
        elif isinstance(cur, int):
            v = int(v)
        elif isinstance(cur, float):
            v = float(v)
        setattr(obj, k, v)
    return obj


# ------------------------------------------------------------------------------------------------ shared medium
@dataclass(frozen=True)
class BoardTask:
    id: str
    kind: str                   # real | anticipated
    product: str
    pickup_bays: tuple
    dest_bays: tuple
    dest_area: str
    ready_t: float
    priority: int
    created_t: float

    @property
    def weight_key(self):
        return (-self.priority, self.created_t, self.id)


@dataclass
class Bid:
    agv: str
    task: str
    value: float                # removal marginal of the task in the bidder's petal (s, lower = better)
    j_petal: float              # bidder's petal cost
    position: int
    t: float
    step: int


@dataclass
class Award:
    agv: str
    value: float
    t: float
    step: int


class Blackboard:
    """Shared negotiation state. Agents read tasks, bids and awards; they write only their own bids / petal costs."""

    def __init__(self):
        self.tasks: dict[str, BoardTask] = {}
        self.bids: dict[str, dict[str, Bid]] = {}
        self.awards: dict[str, Award] = {}
        self.msgs = Counter()
        self.step = 0
        self._published = {}        # task id -> published fields (re-announce only on change)

    def publish(self, tasks):
        """Replace the task set; announcements are counted only for new or changed tasks."""
        new = {}
        for bt in tasks:
            new[bt.id] = bt
            sig = (bt.kind, bt.pickup_bays, bt.dest_bays, round(bt.ready_t, 1), bt.priority)
            if self._published.get(bt.id) != sig:
                self.msgs['task_announce'] += 1
                self._published[bt.id] = sig
        for tid in [t for t in self._published if t not in new]:
            del self._published[tid]
            self.msgs['task_withdrawn'] += 1
        self.tasks = new
        for tid in [t for t in self.awards if t not in new]:
            del self.awards[tid]
        self.bids = {tid: b for tid, b in self.bids.items() if tid in new}

    def post_bid(self, bid: Bid):
        prev = self.bids.setdefault(bid.task, {}).get(bid.agv)
        self.bids[bid.task][bid.agv] = bid
        if prev is None or abs(prev.value - bid.value) > bid_eps(self):
            self.msgs['bid'] += 1

    def withdraw(self, agv, task):
        if self.bids.get(task, {}).pop(agv, None) is not None:
            self.msgs['bid_withdraw'] += 1

    def award(self, task, agv, value, t):
        prev = self.awards.get(task)
        self.awards[task] = Award(agv, value, t, self.step)
        if prev is None or prev.agv != agv:
            self.msgs['award'] += 1
        return prev

    def owner(self, task):
        a = self.awards.get(task)
        return a.agv if a else None


def bid_eps(board):
    return getattr(board, 'eps', 1.0)


# ------------------------------------------------------------------------------------------------ petals
@dataclass
class Petal:
    agv: str
    tasks: tuple                # task ids (board tasks and private successors '~P')
    J: float
    C: tuple                    # predicted completion time per task
    comps: dict                 # cost components (s): empty, loaded, wait, overhead, weighted, value
    first_travel: float = 0.0   # predicted travel (empty + loaded) of the first task (calibration)
    successors: dict = field(default_factory=dict)   # private successor pseudo-tasks used by this petal

    @property
    def length(self):
        return len(self.tasks)


@dataclass
class Availability:
    loc: str | None             # bay where the agent becomes free (None = its current pose)
    t: float
    state: str                  # idle | busy | parking | retry
    committed: str | None


class RhAgent:
    """Local planner of one AGV."""

    def __init__(self, name, host):
        self.name = name
        self.host = host                     # access to the cost oracle (travel estimates) and parameters only
        self.plan: tuple = ()                # negotiated plan (awarded tasks, petal order)
        self.petal: Petal | None = None
        self.avail: Availability | None = None
        self.excluded: set = set()           # tasks lost in this step's negotiation
        self.blocked: dict = {}              # task -> until t (commit failed: docks blocked)
        self.planned_avail_t = None
        self.private: dict = {}              # this agent's own successor pseudo-tasks ('~P' after delivering P)

    # ---------------------------------------------------------------- local petal search (beam search)
    def best_petal(self, board, now, allowed, exclude=()):
        p = self.host.p
        av = self.avail
        cands = [board.tasks[t] for t in sorted(allowed) if t not in exclude]
        max_len = 1 if p.single_task else p.max_petal_len
        # prune: single-task completion time from the availability state (incumbent tasks always kept)
        scored = []
        for bt in cands:
            st = self._append(_State((), av.loc, av.t, 0.0, (), _zero()), bt, now)
            if st is not None:
                scored.append((st.J, bt.id, bt))
        scored.sort(key=lambda x: (x[0], x[1]))
        keep = {bt.id for _, _, bt in scored[:p.candidates]} | {t for t in self.plan if t in allowed}
        pool = [bt for _, tid, bt in scored if tid in keep]
        best = _State((), av.loc, av.t, 0.0, (), _zero())
        beam = [best]
        for depth in range(max_len):
            nxt = []
            for st in beam:
                options = [bt for bt in pool if bt.id not in st.seq]
                if st.succ is not None and st.succ.id not in st.seq:
                    options.append(st.succ)
                for bt in options:
                    s2 = self._append(st, bt, now)
                    if s2 is not None:
                        nxt.append(s2)
            if not nxt:
                break
            nxt.sort(key=lambda s: (s.J, s.seq))
            beam = nxt[:p.beam_width]
            if beam[0].J < best.J - 1e-9:
                best = beam[0]
        return Petal(self.name, best.seq, best.J, best.C, dict(best.comps), best.first_travel)

    def timed(self, seq, board, now):
        """Petal of a FIXED sequence. A successor pseudo-task is kept only directly after its predecessor (removing
        the predecessor removes the chained successor too). Infeasible tasks are dropped."""
        st = _State((), self.avail.loc, self.avail.t, 0.0, (), _zero())
        succ = {}
        for tid in seq:
            if tid in board.tasks:
                bt = board.tasks[tid]
            elif st.succ is not None and st.succ.id == tid:
                bt = st.succ
            else:
                continue
            nxt = self._append(st, bt, now, horizon=False)
            if nxt is not None:
                if bt.id not in board.tasks:
                    succ[bt.id] = bt
                st = nxt
        petal = Petal(self.name, st.seq, st.J, st.C, dict(st.comps), st.first_travel)
        petal.successors = succ
        return petal

    def _append(self, st, bt, now, horizon=True):
        p, host = self.host.p, self.host
        if bt.kind == 'real':
            depart = st.t
        else:
            depart = max(st.t, bt.ready_t)
        wait = depart - st.t
        if bt.kind != 'real' and wait > p.max_wait_s:
            return None
        if horizon and depart > now + p.horizon_s:
            return None
        pick, t_empty = host.best_bay(self.name, st.loc, bt.pickup_bays, depart, now)
        if pick is None:
            return None
        start = depart + t_empty
        dest, t_load = host.best_bay(None, pick, bt.dest_bays, start, now)
        if dest is None:
            return None
        done = start + t_load + host.overhead
        w = 1.0 + p.w_priority * bt.priority
        comps = dict(st.comps)
        comps['empty'] += t_empty
        comps['loaded'] += t_load
        comps['wait'] += wait
        comps['overhead'] += host.overhead
        comps['weighted'] += w * (done - now)
        comps['value'] -= w * p.service_value_s
        J = st.J + w * (done - now) - w * p.service_value_s
        succ = None
        area = dest.split('_')[0]
        if (area in PROCESS_NEXT and bt.product and p.successors and p.anticipate and not p.single_task):
            succ = host.successor(bt.product, dest, area, done)
        ns = _State(st.seq + (bt.id,), dest, done, J, st.C + (done,), comps,
                    first_travel=(t_empty + t_load) if not st.seq else st.first_travel)
        ns.succ = succ
        return ns


def _zero():
    return {'empty': 0.0, 'loaded': 0.0, 'wait': 0.0, 'overhead': 0.0, 'weighted': 0.0, 'value': 0.0}


class _State:
    __slots__ = ('seq', 'loc', 't', 'J', 'C', 'comps', 'succ', 'first_travel')

    def __init__(self, seq, loc, t, J, C, comps, first_travel=0.0):
        self.seq, self.loc, self.t, self.J, self.C, self.comps = seq, loc, t, J, C, comps
        self.succ = None
        self.first_travel = first_travel


# ------------------------------------------------------------------------------------------------ host
class RollingHorizonAllocator:
    name = 'rolling_horizon'
    atomic_plans = True                  # engine exchanges negotiated queues atomically

    def __init__(self, seed=0, params=None):
        self.p = _apply(RhParams(), params)
        self.seed = seed
        self.planning_period_s = self.p.planning_tick_s
        self.board = Blackboard()
        self.board.eps = self.p.bid_epsilon_s
        self.agents: dict[str, RhAgent] = {}
        self.dirty = Counter()
        self.last_step_t = -INF
        self.overhead = self.p.overhead_prior_s
        self._overhead_obs = 0
        self._assigned = {}              # task -> (agv, t_assigned, predicted travel, predicted duration)
        self.pred_errors = []            # (task, predicted duration, actual duration)
        self._nominal = {}
        self._traffic = {}               # (agv|None, from, to) -> (t computed, seconds)
        self._traffic_budget = 0
        self._ratio = 1.0
        self._ctx = None
        self._private = {}
        self.steps = []                  # per negotiation step summary (negotiation.csv)
        self.decisions = deque(maxlen=400)   # recent awards / negotiations (GUI, debugging)
        self.st = Counter()
        self.compute_s = 0.0
        self.step_compute = []
        self.petal_lengths = Counter()
        self.reassignments = 0
        self.plan_revisions = 0
        self.trigger_counts = Counter()
        self._last_queue = {}

    # ---------------------------------------------------------------- engine hooks
    def attach(self, bus):
        for kind in DIRTY_EVENTS:
            bus.subscribe(kind, self._on_event)
        bus.subscribe('task_assigned', self._on_assigned)
        bus.subscribe('fleet_failure_started', self._on_fleet_failure)

    def _on_fleet_failure(self, event):
        offline = set(event.data['robots'])
        for name in sorted(offline):
            self.agents.pop(name, None)
            self._last_queue.pop(name, None)
            for task in self.board.bids:
                self.board.withdraw(name, task)
        self.board.awards = {t: a for t, a in self.board.awards.items() if a.agv not in offline}
        self._assigned = {t: record for t, record in self._assigned.items() if record[0] not in offline}
        self._traffic.clear()
        self._nominal.clear()
        self.dirty['fleet_failure'] += 1

    def _on_event(self, ev):
        self.dirty[ev.kind] += 1
        if ev.kind == 'task_completed':
            rec = self._assigned.pop(ev.data.get('task'), None)
            if rec is not None:
                agv, t0, travel, pred = rec
                actual = ev.t - t0
                self.pred_errors.append((ev.data.get('task'), round(pred, 2), round(actual, 2)))
                obs = min(self.p.overhead_max_s, max(0.0, actual - travel))
                self._overhead_obs += 1
                if self._overhead_obs >= self.p.calib_min_obs:
                    self.overhead += self.p.calib_ema * (obs - self.overhead)
        elif ev.kind in ('unresolved', 'retry'):
            pass

    def _on_assigned(self, ev):
        agv, task = ev.data.get('agv'), ev.data.get('task')
        ag = self.agents.get(agv)
        travel, pred = None, None
        if ag is not None and ag.petal is not None and ag.petal.tasks and ag.petal.tasks[0] == task:
            travel = ag.petal.first_travel
            pred = ag.petal.C[0] - ag.avail.t if ag.avail else None
        if travel is None:
            travel = 0.0
        self._assigned[task] = (agv, ev.t, travel, pred if pred is not None else travel + self.overhead)

    # ---------------------------------------------------------------- cost oracle (shared, read-only for agents)
    def nominal(self, agv, frm, to):
        if frm is None:                 # from the current pose
            start = self._start.get(agv)
            if start is not None:       # inside a bay / next route node: cached graph distance (no pose attach)
                return self.nominal(agv, start, to) if start != to else 0.0
            key = (agv, to)
            v = self._pose.get(key)
            if v is None:
                v = self._pose[key] = self._ctx.travel_estimate(agv, to)
            return v
        key = (frm, to)
        v = self._nominal.get(key)
        if v is None:
            v = self._nominal[key] = self._ctx.travel_estimate(agv or self._any, to, from_station=frm)
        return v

    def travel(self, agv, frm, to, depart, now):
        if frm == to:
            return 0.0
        key = (agv if frm is None else None, frm, to)
        if self.p.traffic_aware and depart - now <= self.p.traffic_horizon_s:
            hit = self._traffic.get(key)
            if hit is not None and now - hit[0] <= self.p.traffic_ttl_s:
                return hit[1]
        return self.nominal(agv, frm, to) * self._ratio

    def best_bay(self, agv, frm, bays, depart, now):
        best, bt = None, INF
        for b in bays:
            x = self.travel(agv, frm, b, depart, now)
            if x is not None and x < bt - 1e-9:
                best, bt = b, x
        return best, bt

    def successor(self, product, station, area, ready):
        nxt = PROCESS_NEXT[area]
        proc = self._proc.get(product, {}).get(area.lower(), 0.0)
        dests = self._free_stations.get(nxt, ())
        if not dests:
            return None
        return BoardTask('~' + product, 'anticipated', product, (station,), dests, nxt, ready + proc + 0.25,
                         self._prio.get(product, 0), ready)

    # ---------------------------------------------------------------- observation -> board
    def _board_tasks(self, ctx, parts):
        bays = ctx.bays
        products = ctx.products
        self._proc = {pid: v[4] for pid, v in products.items()}
        stations = ctx.stations
        outages = ctx.outages
        inaccessible = getattr(ctx, 'inaccessible_bays', ())
        held, occupied = ctx.reservations, ctx.occupied
        self._free_stations = {}
        for sid, (state, _, _) in sorted(stations.items()):
            if state == 'AVAILABLE' and sid not in outages and sid not in inaccessible:
                self._free_stations.setdefault(sid.split('_')[0], []).append(sid)
        self._free_stations = {k: tuple(v) for k, v in self._free_stations.items()}
        self._prio = {}
        out = []
        for tv in ctx.pending:
            self._prio[tv.product_id] = tv.priority
        for tv in ctx.pending:
            if tv.queued_by is not None and tv.queued_by not in parts:
                continue            # still queued by an agent outside the negotiation (engine owns that queue)
            if tv.pickup in bays:   # an area (Warehouse): any free bay of it
                area_bays = bays[tv.pickup]
                pick = tuple(b for b in area_bays if b not in held) or area_bays
            else:
                pick = (tv.pickup,)
            if tv.destination in stations:
                dest = (tv.destination,)
            else:
                area_bays = bays.get(tv.destination, ())
                dest = tuple(b for b in area_bays if b not in held and b not in occupied) or area_bays
            if inaccessible:
                pick = tuple(b for b in pick if b not in inaccessible)
                if tv.destination in stations:
                    dest = tv.candidates
                dest = tuple(b for b in dest if b not in inaccessible)
                if not pick or not dest:
                    continue
            out.append(BoardTask(tv.task_id, 'real', tv.product_id, tuple(pick), tuple(dest),
                                 tv.destination.split('_')[0], ctx.t, tv.priority, tv.created_t))
        if self.p.anticipate and not self.p.single_task:
            pending_products = {tv.product_id for tv in ctx.pending}
            for sid, (state, pid, finish) in sorted(stations.items()):
                if state != 'PROCESSING' or pid is None or finish is None or pid in pending_products or sid in inaccessible:
                    continue
                area = sid.split('_')[0]
                nxt = PROCESS_NEXT.get(area)
                if nxt is None or finish > ctx.t + self.p.anticipate_s:
                    continue
                dests = self._free_stations.get(nxt, ())
                if not dests:
                    continue
                out.append(BoardTask('~' + pid, 'anticipated', pid, (sid,), dests, nxt, finish + 0.25,
                                     self._prio.get(pid, 0), finish))
        return out

    def _availability(self, ctx, name, snap, commitments):
        now = ctx.t
        c = commitments.get(name)
        if snap.stage in ('IDLE', 'WAITING') and c is None:
            return Availability(None, now, 'idle', None)
        if snap.stage == 'PARKING':
            tgt = snap.target
            t = now + (self.nominal(name, None, tgt) if tgt else 0.0) + 7.0
            return Availability(tgt, t, 'parking', None)
        if c is None:
            return Availability(None, now + self.overhead / 2, 'busy', None)
        if c.state == 'ASSIGNED':
            rem = self.nominal(name, None, c.pickup) + self.nominal(name, c.pickup, c.destination) + self.overhead
        else:
            rem = self.nominal(name, None, c.destination) + self.overhead / 2
        if snap.stage == 'RETRY':
            rem += 20.0
        return Availability(c.destination, now + rem, 'busy' if snap.stage != 'RETRY' else 'retry', c.task_id)

    # ---------------------------------------------------------------- the protocol
    def allocate(self, ctx):
        w0 = time.perf_counter()
        try:
            out = self._allocate(ctx)
        finally:
            dt = time.perf_counter() - w0
            self.compute_s += dt
            self._ctx = None
        return out

    def _participants(self, ctx, snaps, commitments):
        out = []
        for name in sorted(snaps):
            s = snaps[name]
            if s.stage == 'UNRESOLVED':
                continue
            if self.p.single_task and not (s.stage in ('IDLE', 'WAITING') and commitments.get(name) is None):
                continue
            out.append(name)
        return out

    def bind(self, ctx, snaps=None):
        """Attach the cost oracle to an allocation context (done by allocate(); public for tests / tools)."""
        snaps = ctx.agvs if snaps is None else snaps
        self._ctx = ctx
        self._pose = {}
        for name in snaps:
            if name not in self.agents:
                self.agents[name] = RhAgent(name, self)
        self._any = min(snaps)
        self._start = {}
        for name, sn in snaps.items():
            if sn.inside:
                self._start[name] = sn.inside
            elif sn.route_nodes and 0 <= sn.route_index < len(sn.route_nodes):
                self._start[name] = sn.route_nodes[sn.route_index]
        return snaps

    def observe(self, ctx):
        """Bind and refresh every agent's availability and the board's free-station view (no negotiation)."""
        snaps = self.bind(ctx)
        commitments = ctx.commitments
        for name, ag in self.agents.items():
            ag.avail = self._availability(ctx, name, snaps[name], commitments)
        return snaps, commitments

    def _allocate(self, ctx):
        p = self.p
        now = ctx.t
        snaps = self.bind(ctx)
        commitments = ctx.commitments
        trigger = ctx.trigger
        if trigger == 'planning_tick':      # availability drift check at the planning-tick rate only
            for name, ag in self.agents.items():
                if not ag.plan or ag.planned_avail_t is None:
                    continue
                av = self._availability(ctx, name, snaps[name], commitments)
                if av.state != 'idle' and abs(av.t - ag.planned_avail_t) > p.availability_shift_s:
                    self.dirty['availability_shift'] += 1
                    break
        due = now - self.last_step_t >= p.replan_period_s
        dirty = bool(self.dirty) and now - self.last_step_t >= p.min_interval_s
        if not (due or dirty or trigger == 'fleet_failure'):
            return self._commit_pass(ctx, snaps, commitments, negotiated=False)
        reasons = dict(self.dirty) if self.dirty else {'periodic': 1}
        for k in reasons:
            self.trigger_counts[k] += 1
        self.dirty.clear()
        return self._step(ctx, snaps, commitments, trigger, reasons)

    def _step(self, ctx, snaps, commitments, trigger, reasons):
        p, board = self.p, self.board
        now = ctx.t
        w0 = time.perf_counter()
        board.step += 1
        self.last_step_t = now
        for name, ag in self.agents.items():
            ag.avail = self._availability(ctx, name, snaps[name], commitments)
        parts = self._participants(ctx, snaps, commitments)
        part_set = set(parts)
        tasks = self._board_tasks(ctx, part_set)
        # an award on an anticipated task carries over to the real task of the same product when it appears
        real_of = {bt.product: bt.id for bt in tasks if bt.kind == 'real'}
        for tid in [t for t in board.awards if t.startswith('~')]:
            real = real_of.get(tid[1:])
            if real is not None and real not in board.awards:
                board.awards[real] = board.awards[tid]
                self.st['anticipation_realised'] += 1
        incumbent = {tid: a.agv for tid, a in board.awards.items()}
        board.publish(tasks)
        for tid in [t for t, a in board.awards.items() if a.agv not in part_set]:
            del board.awards[tid]
        self._prefetch_traffic(ctx, parts)
        for name in parts:
            ag = self.agents[name]
            ag.blocked = {t: u for t, u in ag.blocked.items() if u > now}
            ag.excluded = set(ag.blocked)
            ag.private = {}
        msgs0 = sum(board.msgs.values())
        rounds = conflicts = 0
        active = list(parts)
        board.bids = {tid: {} for tid in board.tasks}       # bids are step-scoped: older bids are stale
        for _ in range(max(1, p.negotiation_rounds)):
            rounds += 1
            for name in active:
                ag = self.agents[name]
                ag.petal = ag.best_petal(board, now, self._allowed(ag, board))
                self._publish_bids(ag, ag.petal, board, now)
            losers = set()
            for tid in sorted((t for t, b in board.bids.items() if len(b) > 1), key=lambda t: board.tasks[t].weight_key):
                bids = board.bids[tid]
                if len(bids) < 2:
                    continue
                conflicts += 1
                winner, value, detail = self._negotiate(tid, bids, board, incumbent, now)
                board.award(tid, winner, value, now)
                self.decisions.append({'t': round(now, 2), 'step': board.step, 'task': tid, 'winner': winner,
                                       'incumbent': incumbent.get(tid), **detail})
                for agv in sorted(bids):
                    if agv != winner:
                        board.withdraw(agv, tid)
                        self.agents[agv].excluded.add(tid)
                        losers.add(agv)
            for tid, bids in board.bids.items():
                if len(bids) == 1:
                    (agv, b), = bids.items()
                    board.award(tid, agv, b.value, now)
                elif not bids:
                    board.awards.pop(tid, None)
            active = sorted(losers)
            if not active:
                break
        if active:
            self.st['budget_exhausted'] += 1
        # negotiated plan = own petal restricted to awarded tasks (+ chained private successors), re-timed
        for name in parts:
            ag = self.agents[name]
            keep = tuple(t for t in ag.petal.tasks if (t in board.tasks and board.owner(t) == name)
                         or (t not in board.tasks and t.startswith('~')))
            ag.petal = ag.timed(keep, board, now)       # re-timed; chained successors re-derived consistently
            ag.private = dict(ag.petal.successors)
            if ag.plan and ag.petal.tasks != ag.plan:
                self.plan_revisions += 1
            ag.plan = ag.petal.tasks
            ag.planned_avail_t = ag.avail.t
            self.petal_lengths[len(ag.plan)] += 1
        for tid in [t for t, a in board.awards.items() if t in board.tasks and t not in self.agents[a.agv].plan]:
            del board.awards[tid]
        for tid, owner in incumbent.items():
            now_owner = board.owner(tid)
            if now_owner is not None and now_owner != owner:
                self.reassignments += 1
        for name in self.agents:
            if name not in part_set:
                self.agents[name].plan = ()
                self.agents[name].petal = None
        dt = time.perf_counter() - w0
        self.step_compute.append(dt)
        out = self._commit_pass(ctx, snaps, commitments, negotiated=True)
        self.steps.append({'t': round(now, 2), 'step': board.step, 'trigger': trigger,
                           'reasons': ';'.join(sorted(reasons)), 'participants': len(parts),
                           'tasks': len(board.tasks),
                           'anticipated': sum(bt.kind != 'real' for bt in board.tasks.values()),
                           'rounds': rounds, 'conflicts': conflicts, 'messages': sum(board.msgs.values()) - msgs0,
                           'awards': len(board.awards), 'compute_ms': round(1000 * dt, 3),
                           'traffic_queries': self._traffic_budget,
                           'plans': ' '.join(f"{n}:{'>'.join(self.agents[n].plan)}" for n in parts
                                             if self.agents[n].plan)})
        self.st['steps'] += 1
        return out

    def _allowed(self, ag, board):
        """Tasks this agent may bid on: published, not lost to a competitor in this step."""
        return {tid for tid in board.tasks if tid not in ag.excluded}

    def _publish_bids(self, ag, petal, board, now):
        for tid in [t for t, bids in board.bids.items() if ag.name in bids and t not in petal.tasks]:
            board.withdraw(ag.name, tid)
        J = petal.J
        for pos, tid in enumerate(petal.tasks):
            if tid not in board.tasks:
                continue            # private successor: not yet a published task
            rest = petal.tasks[:pos] + petal.tasks[pos + 1:]
            value = J - ag.timed(rest, board, now).J
            board.post_bid(Bid(ag.name, tid, value, J, pos, now, board.step))

    def _negotiate(self, tid, bids, board, incumbent, now):
        """Petal-cost exchange among the competing bidders of one task.

        Score_i = J_with_i - J_without_i + switch_i, J_without_i = the bidder's re-planned best petal without the task
        (never worse than its current petal minus the task). Hence score_i >= bid_i + switch_i: bidders are asked for
        their petal costs in increasing order of bid and the exchange stops as soon as the next bid cannot beat the
        best score (exact pruning: same winner as asking everyone, far fewer messages)."""
        p = self.p
        inc = incumbent.get(tid)
        order = sorted(bids.values(), key=lambda b: (b.value + (p.switch_penalty_s if inc is not None and b.agv != inc
                                                               else 0.0), b.agv))
        best = None
        detail = {'bidders': {}, 'pruned': 0}
        for b in order:
            switch = p.switch_penalty_s if (inc is not None and b.agv != inc) else 0.0
            if best is not None and b.value + switch >= best[0][0]:
                detail['pruned'] = len(order) - len(detail['bidders'])
                break
            ag = self.agents[b.agv]
            board.msgs['petal_cost_request'] += 1
            J_with = ag.petal.J
            rest = tuple(t for t in ag.petal.tasks if t != tid)
            J_rest = ag.timed(rest, board, now).J
            alt = ag.best_petal(board, now, self._allowed(ag, board) - {tid}, exclude=(tid,))
            J_without = min(alt.J, J_rest)
            board.msgs['petal_cost_reply'] += 1
            score = J_with - J_without + switch
            detail['bidders'][b.agv] = {'bid': round(b.value, 1), 'J_with': round(J_with, 1),
                                        'J_without': round(J_without, 1), 'switch': switch, 'score': round(score, 1)}
            key = (score, J_with, b.agv)
            if best is None or key < best[0]:
                best = (key, b.agv, J_with - J_without)
        return best[1], best[2], detail

    # ---------------------------------------------------------------- engine translation
    def _commit_pass(self, ctx, snaps, commitments, negotiated):
        """Translate negotiated plans into engine Assignments. Executable queue = the leading REAL tasks of the
        negotiated plan (an anticipated / private next task ends it: the AGV waits for it). An idle agent commits
        the first one now through an atomic tentative dock reservation (ctx.reserve); if the docks are blocked the
        task is skipped by that agent for blocked_retry_s and the agent re-plans at the next step."""
        out = []
        now = ctx.t
        pending = {tv.task_id for tv in ctx.pending}
        available = set(ctx.available)
        budget = ctx.max_new
        for name in sorted(self.agents):
            ag = self.agents[name]
            snap = snaps.get(name)
            if snap is None or snap.stage == 'UNRESOLVED':
                continue
            seq = []
            for tid in ag.plan:
                if tid in pending and self.board.owner(tid) == name:
                    seq.append(tid)
                else:
                    break
            idle = name in available and commitments.get(name) is None
            if idle and seq and budget > 0:
                pair = ctx.reserve(seq[0], name)
                attempts = 0
                while pair is None:
                    # docks blocked (reserved / occupied / neighbour rule): local repair over UNOWNED tasks only, no
                    # negotiation needed because nobody else claims them
                    self.st['commit_blocked'] += 1
                    self.decisions.append({'t': round(now, 2), 'step': self.board.step, 'commit_blocked': seq[0],
                                           'agv': name})
                    ag.blocked[seq[0]] = now + self.p.blocked_retry_s
                    self.board.awards.pop(seq[0], None)
                    seq = []
                    attempts += 1
                    if attempts > self.p.repair_attempts or not negotiated:
                        break
                    ag.avail = self._availability(ctx, name, snap, commitments)
                    free = {t for t in self.board.tasks if t not in ag.blocked
                            and self.board.owner(t) in (None, name) and t in pending}
                    petal = ag.best_petal(self.board, now, free)
                    self.st['local_repairs'] += 1
                    if not petal.tasks or petal.tasks[0] not in pending:
                        break
                    ag.petal = petal
                    ag.plan = petal.tasks
                    for t in petal.tasks:
                        if t in self.board.tasks:
                            self.board.award(t, name, 0.0, now)
                    seq = [t for t in petal.tasks if t in pending][:1]
                    pair = ctx.reserve(seq[0], name)
                if pair is None:
                    if tuple(snap.queue):
                        out.append(Assignment(name, [], meta={'policy': self.name, 'plan': list(ag.plan)}))
                    continue
                else:
                    budget -= 1
                    self.st['commits'] += 1
                    out.append(Assignment(name, list(seq), meta={'policy': self.name, 'plan': list(ag.plan)}))
                    continue
            if tuple(seq) != tuple(snap.queue):
                out.append(Assignment(name, list(seq), meta={'policy': self.name, 'plan': list(ag.plan)}))
        return out

    def _prefetch_traffic(self, ctx, parts):
        """One batched, traffic-aware estimate call per step (budgeted) for the legs that depart soon: idle agents
        to candidate pickups, and every published task's loaded leg."""
        p = self.p
        self._traffic_budget = 0
        if not p.traffic_aware:
            return
        now = ctx.t
        queries, keys = [], []
        seen = set()

        def want(agv, frm, to, t):
            key = (agv if frm is None else None, frm, to)
            hit = self._traffic.get(key)
            if key in seen or frm == to or (hit is not None and now - hit[0] <= p.traffic_ttl_s):
                return
            seen.add(key)
            queries.append((agv or self._any, frm if frm is not None else self._start.get(agv), to, t))
            keys.append(key)

        tasks = sorted(self.board.tasks.values(), key=lambda b: b.weight_key)
        for bt in tasks:
            if bt.kind != 'real':
                continue
            frm = bt.pickup_bays[0] if len(bt.pickup_bays) == 1 else None
            if frm is None:
                continue
            for d in bt.dest_bays[:2]:
                want(None, frm, d, None)
        for name in parts:
            ag = self.agents[name]
            if ag.avail.t - now > p.traffic_horizon_s:
                continue
            near = sorted(tasks, key=lambda b: min(self.nominal(name, ag.avail.loc, x) for x in b.pickup_bays))
            for bt in near[:3]:
                bay = min(bt.pickup_bays, key=lambda x: (self.nominal(name, ag.avail.loc, x), x))
                want(name, ag.avail.loc, bay, None if ag.avail.t <= now else ag.avail.t)
        queries, keys = queries[:p.traffic_queries], keys[:p.traffic_queries]
        if not queries:
            return
        res, provider = ctx.travel_estimates(queries)
        self.st['traffic_queries'] += len(queries)
        self._traffic_budget = len(queries)
        if provider == 'nominal':
            self.st['traffic_unavailable'] += 1
            return
        ratios = []
        for key, q, r in zip(keys, queries, res):
            if r is None:
                continue
            self._traffic[key] = (now, r)
            nom = self.nominal(q[0], key[1], key[2])
            if nom and nom > 1.0:
                ratios.append(r / nom)
        if ratios:
            self._ratio = min(3.0, max(1.0, sum(ratios) / len(ratios)))

    # ---------------------------------------------------------------- reporting / GUI
    def plans(self):
        out = {}
        for name, ag in sorted(self.agents.items()):
            out[name] = {
                'plan': list(ag.plan),
                'kinds': ['anticipated' if t.startswith('~') else 'real' for t in ag.plan],
                'J': round(ag.petal.J, 1) if ag.petal else None,
                'C': [round(c, 1) for c in (ag.petal.C if ag.petal else ())],
                'available_t': round(ag.avail.t, 1) if ag.avail else None,
                'state': ag.avail.state if ag.avail else None,
            }
        return out

    def config(self):
        return asdict(self.p)

    def stats(self):
        sc = self.step_compute
        errs = [a - pr for _, pr, a in self.pred_errors if pr is not None]
        return {
            'algorithm': 'single_task_auction' if self.p.single_task else 'decentralized_rolling_horizon',
            'config': self.config(),
            'negotiation_steps': len(self.steps), 'trigger_counts': dict(sorted(self.trigger_counts.items())),
            'negotiation_rounds': sum(s['rounds'] for s in self.steps),
            'conflicts_negotiated': sum(s['conflicts'] for s in self.steps),
            'messages': dict(sorted(self.board.msgs.items())), 'messages_total': sum(self.board.msgs.values()),
            'commits': self.st['commits'], 'commit_blocked': self.st['commit_blocked'],
            'local_repairs': self.st['local_repairs'], 'anticipation_realised': self.st['anticipation_realised'],
            'reassignments_negotiated': self.reassignments, 'plan_revisions': self.plan_revisions,
            'petal_length_hist': {str(k): v for k, v in sorted(self.petal_lengths.items())},
            'multi_task_plans': sum(v for k, v in self.petal_lengths.items() if k >= 2),
            'anticipated_in_plans': sum('~' in s['plans'] for s in self.steps),
            'budget_exhausted': self.st['budget_exhausted'],
            'traffic_queries': self.st['traffic_queries'], 'traffic_unavailable_steps': self.st['traffic_unavailable'],
            'traffic_ratio': round(self._ratio, 3), 'overhead_s': round(self.overhead, 2),
            'overhead_observations': self._overhead_obs,
            'prediction': {'tasks': len(errs),
                           'mean_abs_error_s': round(sum(abs(e) for e in errs) / len(errs), 2) if errs else None,
                           'bias_s': round(sum(errs) / len(errs), 2) if errs else None},
            'compute_s': round(self.compute_s, 4),
            'step_compute_mean_ms': round(1000 * sum(sc) / len(sc), 3) if sc else None,
            'step_compute_max_ms': round(1000 * max(sc), 3) if sc else None,
        }
