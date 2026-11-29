"""Optional single-owner simulation process for the monitoring dashboard.

The parent sends desired control state. Only the child constructs and steps the authoritative engine.
Each channel has one slot. The fast channel carries poses and map geometry references and the slower
channel carries an isolated view of sidebar data. No engine object or full run log crosses IPC.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import pickle
import time
from threading import Event, Lock, Thread
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full
from statistics import fmean, median
from types import SimpleNamespace

from .gui_monitor import CATEGORIES, Monitor
from .routing import route_timing

POSE_PERIOD = 1 / 30
DETAIL_PERIOD = .35
POSE_HISTORY = 40


def fields(obj, names):
    return SimpleNamespace(**{name: getattr(obj, name) for name in names.split()})


class Tail(list):
    """Bounded recent records with the actual total available for readouts."""

    def __init__(self, records, keep):
        super().__init__(list(records)[-keep:] if isinstance(records, deque) else records[-keep:])
        self.total = len(records)


@dataclass(frozen=True)
class ProductionReadout:
    generated: int
    factory_total: int
    dispatched: int
    rejected: int
    terminal: int
    last_completed: float
    recent: int
    span: float
    window_done: int
    window_s: float
    histogram: tuple
    lead_times: tuple


def production_readout(sim):
    t, cp = sim.t, sim.continuous
    base_t = min(t, cp.duration) if cp is not None else (sim.production_completed_at or t)
    span = min(300.0, t)
    done = sim.completed_at
    lead = sorted(c - sim.created_at[p] for p, c in done.items() if p in sim.created_at)
    last = [done[p] - sim.created_at[p] for p in sorted(done, key=done.get)[-20:] if p in sim.created_at]
    hist = [0] * 30
    for c in done.values():
        i = int((c - (t - 1800)) // 60)
        if c > t - 1800 and 0 <= i < 30:
            hist[i] += 1
    counts = [p.state for p in sim.factory.products.values()]
    return ProductionReadout(
        cp.generated if cp else len(counts), len(counts), counts.count('COMPLETED'), counts.count('REJECTED'),
        len(done), max(done.values(), default=0),
        sum(t - span < c <= t + 1e-9 for c in done.values()) if span else 0, span,
        sum(c <= base_t + 1e-9 for c in done.values()), base_t, tuple(hist),
        (fmean(lead), median(lead), lead[round(.95 * (len(lead) - 1))],
         fmean(last)) if lead else ())


class ContinuousView(SimpleNamespace):
    """Computed readouts for one observation of continuous production."""

    def status(self):
        return self.summary

    def phase_remaining_s(self):
        return self.phase_remaining

    def remaining_window_s(self):
        return self.window_remaining

    def measured_rate_per_h(self):
        return self.measured_rate


class AllocatorView(SimpleNamespace):
    def plans(self):
        return self.current_plans


class ResolverView(SimpleNamespace):
    def mode(self, name):
        record = self.arb.rec.get(name)
        return record.mode if record else 'FREE'


class DetailView(SimpleNamespace):
    def active_conflicts(self):
        return self.conflicts


def monitor_view(monitor, controls):
    data = fields(monitor, 'edge_key occupancy lcr_wait conflicts series version cat_counts agv_events task_hist assignments')
    # The timeline draws a bounded number of rows per filter. Preserve the latest rows of each category,
    # the unfiltered timeline and every AGV's own retained events.
    tail = list(monitor.events)
    retained = {event[0]: event for event in tail[-80:]}
    for cat in CATEGORIES:
        retained.update((e[0], e) for e in [row for row in tail if row[3] == cat][-80:])
    for history in monitor.agv_events.values():
        retained.update((e[0], e) for e in history)
    if controls.events_for_agv and controls.selected:
        matching = [e for e in tail if controls.selected in e[4]
                    and (controls.event_category is None or controls.event_category == e[3])]
        retained.update((e[0], e) for e in matching[-80:])
    lcr = [e for e in tail if e[2] == 'lcr_event' and e[5].get('event') != 'hold_reason']
    retained.update((e[0], e) for e in lcr[-30:])
    data.events = [retained[i] for i in sorted(retained)]
    return data


def detail_view(sim, monitor, controls):
    view = DetailView(**vars(fields(sim, 't k finished status outcome reason parking_status production_completed_at pol')))
    view.conflicts = sim.active_conflicts()
    view.failure = sim.stress_test_readout()
    view.production_readout = production_readout(sim)
    cp = sim.continuous
    view.continuous = None if cp is None else ContinuousView(
        **vars(fields(cp, 'phase profile duration demand_phase closed_at demand_index generated warehouse_bays '
                          'restocks bay_stock drain drain_completed_at max_drain')),
        generator=fields(cp.generator, 'mode rate_per_h'), summary=cp.status(),
        phase_remaining=cp.phase_remaining_s(), window_remaining=cp.remaining_window_s(),
        measured_rate=cp.measured_rate_per_h())
    park = sim.final_parking
    view.final_parking = fields(park, 'parked started_at finished_at') if park else None
    view.lcr = (ResolverView(arb=SimpleNamespace(rec={
        name: fields(record, 'mode hold_start peer reason s_reason pause_attempts yields_goal retreat_used')
        for name, record in sim.lcr.arb.rec.items()})) if sim.lcr else None)
    view.agvs = {}
    view.routes = {}
    for name, robot in sim.agvs.items():
        row = fields(robot, 'stage phase paused cm_action task_id target dest_node route_nodes node_idx goal_active '
                            'queue inside tasks_done exit_wait_since')
        body = robot.body
        row.body = fields(body, 'x y yaw v odo')
        view.agvs[name] = row
        if name == controls.selected and robot.phase == 'ROUTE' and body.path is not None and robot.goal_active:
            eta = route_timing(body, sim.eta, sim.t, robot.goal_start_at)[1][-1]
            view.routes[name] = body.path.length - body.s, max(0.0, eta - sim.t)
    tasks = sim.manager.tasks
    task_counts = {
        'active': sum(t.state in ('ASSIGNED', 'IN_TRANSIT') for t in tasks.values()),
        'completed': sum(t.state == 'COMPLETED' for t in tasks.values()),
    }
    ids = {a.task_id for a in sim.agvs.values()} | {controls.task}
    ids.update(tid for _, _, tid, *_ in list(monitor.assignments)[-20:])
    ids.update(tid for history in monitor.task_hist.values() for _, tid, _ in list(history)[-10:])
    alloc = sim.allocator
    if callable(getattr(alloc, 'plans', None)):
        decisions = list(alloc.decisions)[-100:]
        ids.update(d.get('task') or d.get('commit_blocked') for d in decisions)
        view.allocator = AllocatorView(name=alloc.name, decisions=decisions, current_plans=alloc.plans(),
                                       steps=Tail(alloc.steps, 1), reassignments=alloc.reassignments,
                                       board=fields(alloc.board, 'awards msgs'))
    else:
        view.allocator = fields(alloc, 'name')
    pending = list(sim.manager.pending)[:30]
    ids.update(pending)
    view.manager = SimpleNamespace(tasks={tid: tasks[tid] for tid in ids if tid in tasks},
                                   pending=pending, pending_count=len(sim.manager.pending), **task_counts)
    view.bus = fields(sim.bus, 'counts')
    view.metrics = fields(sim.metrics, 'robot_time cm_episodes cm_time retries recoveries escapes requeued '
                                      'exit_gate_waits exit_gate_s reentries loaded_m route_changes detours '
                                      'costmap_replans max_standstill')
    view.metrics.planner_calls = Tail(sim.metrics.planner_calls, 400)
    planner = sim.planner
    view.planner = fields(planner, 'name')
    if hasattr(planner, 'stats_c'):
        view.planner.stats_c = planner.stats_c
        view.planner.fallback_count = len(planner.fallbacks)
    if getattr(planner, 'hmem', None) is not None and getattr(planner, 'sm', None) is not None:
        view.planner.hmem = fields(planner.hmem, 'total_held_s total_passes observations')
        view.planner.sm = True
    colony = getattr(planner, 'colony', None)
    if colony is not None and hasattr(colony, 'pher'):
        view.planner.colony = fields(colony, 'pher')
        view.planner.ap = fields(planner.ap, 'memory_s')
    view.prediction = sim.prediction() if controls.predict else None
    return view, monitor_view(monitor, controls)


def pose_row(sim, stamp):
    return stamp, sim.k, tuple((a.body.x, a.body.y, a.body.yaw) for a in sim.agvs.values())


def live_view(sim, history, controls):
    names = tuple(sim.agvs)
    routes = {}
    for name, a in sim.agvs.items():
        b = a.body
        if ((controls.all_routes or name == controls.selected or name in controls.highlight) and
                a.phase == 'ROUTE' and a.goal_active and b.path is not None):
            routes[name] = b.path.remaining(b.s, (b.x, b.y))
    return SimpleNamespace(t=sim.t, k=sim.k, finished=sim.finished, history=tuple(history), names=names,
                           routes=routes, blocked=tuple(sim.blocked), conflicts=sim.active_conflicts(),
                           stress_unavailable=sim.stress_test_unavailable,
                           failure_time=sim.fleet_failure.t if sim.fleet_failure is not None else None,
                           styles={n: (a.stage, a.paused or a.cm_action == 1 or
                                       (sim.lcr is not None and sim.lcr.mode(n) in controls.stopped_modes))
                                   for n, a in sim.agvs.items()})


@dataclass(frozen=True)
class Controls:
    run: int
    cfg: object
    playing: bool
    speed: float
    selected: str | None = None
    task: str | None = None
    highlight: tuple = ()
    all_routes: bool = False
    predict: bool = False
    events_for_agv: bool = False
    event_category: str | None = None
    stopped_modes: tuple = ()
    stress: bool = False


def packet(channel, payload):
    if channel.full():
        return False
    # Serialize here, at the step boundary, rather than letting a feeder read mutable engine records.
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        channel.put_nowait(data)
    except Full:
        return False
    return True


def receive(channel):
    try:
        data = channel.get_nowait()
    except Empty:
        return None
    return pickle.loads(data), len(data)


def _run(commands, frames, details, stop, out_dir, initial, starting_sim):
    from .cli import finish
    from .engine import Simulation

    # Exports belong to the engine owner. During GUI closure the feeder must not wait for a reader.
    frames.cancel_join_thread()
    details.cancel_join_thread()
    sim = None
    applied = None
    history = deque(maxlen=POSE_HISTORY)
    budget = 0.0
    last = time.perf_counter()
    frame_at = detail_at = -math.inf
    emitted_k = detail_k = -1
    frame_controls = None
    exported = False
    controls = initial
    step_ms = deque(maxlen=512)
    perf_counts = [0, 0, 0.0, 0.0]
    try:
        while not stop.is_set():
            try:
                controls = commands.get_nowait()
            except Empty:
                pass
            now = time.perf_counter()
            if applied is None or controls.run != applied.run:
                sim = starting_sim if applied is None and starting_sim is not None else Simulation(controls.cfg)
                starting_sim = None
                monitor = Monitor(sim)
                monitor.catch_up()
                budget = 0.0
                last = now = time.perf_counter()
                history.clear()
                history.append(pose_row(sim, now))
                frame_at = detail_at = -math.inf
                emitted_k = detail_k = -1
                exported = False
                step_ms.clear()
                perf_counts = [0, 0, 0.0, 0.0]
            elif controls != applied:
                detail_at = -math.inf
                if controls.playing != applied.playing or controls.speed != applied.speed:
                    budget = 0.0
                    last = now
            if controls.stress and (applied is None or applied.run != controls.run or not applied.stress):
                sim.request_fleet_failure()
            applied = controls
            dt = sim.cfg.dt
            if controls.playing and not sim.finished:
                budget = min(controls.speed / 4 + dt, budget + (now - last) * controls.speed)
            last = now

            if sim.finished and not exported:
                finish(sim, out_dir)
                exported = True

            if (controls != frame_controls or sim.k != emitted_k or now - frame_at >= .2) \
                    and now - frame_at >= POSE_PERIOD:
                if not frames.full():
                    ts = time.perf_counter()
                    live = live_view(sim, history, controls)
                    sent = packet(frames, (controls.run, now, controls, live))
                    perf_counts[0] += sent
                    perf_counts[2] += time.perf_counter() - ts
                    if sent:
                        emitted_k, frame_at, frame_controls = sim.k, now, controls
            if (sim.k != detail_k or detail_at == -math.inf) and now - detail_at >= DETAIL_PERIOD \
                    and not details.full():
                ts = time.perf_counter()
                view, telemetry = detail_view(sim, monitor, controls)
                view.worker_stats = SimpleNamespace(steps=tuple(step_ms), publishing=tuple(perf_counts),
                                                    cpu_s=time.process_time(), engine_perf=dict(sim.metrics.perf),
                                                    wall_elapsed=sim.wall_elapsed)
                sent = packet(details, (controls.run, now, controls, (view, telemetry)))
                perf_counts[1] += sent
                perf_counts[3] += time.perf_counter() - ts
                if sent:
                    detail_at, detail_k = now, sim.k

            if controls.playing and not sim.finished and budget + 1e-9 >= dt:
                started = time.perf_counter()
                try:
                    sim.step()
                except Exception as exc:
                    sim.abort(f'{type(exc).__name__}: {exc}')
                ended = time.perf_counter()
                step_ms.append((sim.k, (ended - started) * 1000))
                monitor.after_step()
                history.append(pose_row(sim, ended))
                budget -= dt
            else:
                stop.wait(.004)
    finally:
        if sim is not None and not sim.finished and out_dir is not None and stop.is_set():
            sim.abort('window closed', outcome='interrupted')
            finish(sim, out_dir)


class SimulationWorker:
    def __init__(self, initial, out_dir=None, *, starting_sim=None):
        context = mp.get_context('spawn')
        self.commands, self.frames, self.details = (context.Queue(maxsize=1) for _ in range(3))
        self.stop = context.Event()
        self.sent = initial
        self.process = context.Process(target=_run, args=(self.commands, self.frames, self.details, self.stop, out_dir,
                                                          initial, starting_sim), name='CSA 2D simulation')
        self.process.start()
        self._receive_stop = Event()
        self._lock = Lock()
        self._latest = [None, None]
        self._receiver = Thread(target=self._receive, name='CSA 2D snapshot receiver', daemon=True)
        self._receiver.start()

    def _receive(self):
        # Queue headers may become readable before the pipe contains a complete message.
        # Keep both the pipe read and decoding out of the Pygame thread.
        while not self._receive_stop.wait(.002):
            for i, channel in enumerate((self.frames, self.details)):
                try:
                    message = receive(channel)
                except (OSError, ValueError, EOFError):
                    return
                if message is not None:
                    with self._lock:
                        self._latest[i] = message

    def send(self, desired):
        if desired != self.sent:
            try:
                self.commands.put_nowait(desired)
            except Full:
                return
            self.sent = desired

    def poll(self):
        with self._lock:
            frames, details = self._latest
            self._latest = [None, None]
        return frames, details

    def close(self):
        self.stop.set()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self._receive_stop.set()
        self._receiver.join(timeout=.25)
        for channel in (self.commands, self.frames, self.details):
            channel.cancel_join_thread()
            channel.close()
