"""CSA 2D engine: deterministic fixed-step simulation of the CSA factory on the 2D plant.

Production rules are shared: FactoryCore, TaskManager, Production and DockingManager are the project modules
driven at the same points as run_factory_v2.FactoryFleetV2 (spawn_products, discover_tasks,
dispatch, complete_leg, finish_exit, verify_arrival, navigation_failed, production_finished, check_resource_stall).
The runner's ROS actions are replaced by the 2D plant (plant.py) and its Nav2 goals by graph routes from a planner.

Single source of truth: Simulation (this object). snapshot() is the read-only view used by the GUI and algorithms.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import math
import random
import time
from argparse import Namespace
from collections import Counter, deque
from weakref import WeakKeyDictionary

import numpy as np

import conflict_resolution as cr
from aco_graph import effective_nav2_params
from docking_manager import DockingManager
from factory_core import FactoryCore
from production import Production
from service_docking import clear_service_occupancy
from task_manager import TaskManager

from . import CORE_DIR, SCRIPTS
from .allocation import make_allocator
from .contracts import AgvSnapshot, Commitment, EventBus, RouteRequest, TaskView
from .continuous import ARRIVAL_MODES, ContinuousProduction
from .final_parking import FinalParking
from .fleet_failure import FAILED_FLEET, INITIAL_FLEET, OFFLINE, STRANDED, activate, segment_distance
from .layout import Layout, area_of, load_layout
from .metrics import Metrics
from .plant import Body, Limits, PathLine, wrap
from .routing import EtaModel, _cost_provider, build_prediction, make_planner, route_timing, time_at_arc
from .scenario import schedule
from .traffic import ArbiterAdapter, CollisionChecker, CollisionMonitorEmulation, _truncate, plan_detour


def _runner_constants():
    """SCENARIO / TERMINAL / RESOURCE_STALL_S read from run_factory_v2.py (not copied: no divergence possible)."""
    tree = ast.parse((SCRIPTS / 'run_factory_v2.py').read_text())
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ('SCENARIO', 'TERMINAL', 'RESOURCE_STALL_S')):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


RUNNER = _runner_constants()
SCENARIO, TERMINAL, RESOURCE_STALL_S = RUNNER['SCENARIO'], RUNNER['TERMINAL'], RUNNER['RESOURCE_STALL_S']
AVAILABLE = ('IDLE', 'WAITING')
PARK_PREFIX = 'park:'


@dataclasses.dataclass
class SimConfig:
    layout: str = 'wp03'
    agvs: int = 5
    products: int = 5
    duration: float = 0.0               # finite mode: generation duration limit (0 = none)
    arrival_jitter: float = 0.0
    shuffle_spawns: bool = False
    spawn_pool: str = 'all'             # shuffle pool: 'all' spawns (historical) | 'fleet' = permute Home_01..Home_N only
    park_arrival_check: str = 'auto'    # final-parking arrival: 'at_rest' (historical) | 'pose' | 'auto' = layout manifest
    detour_check: str = 'auto'          # local detours: 'samples' (historical) | 'segments' | 'auto' = layout manifest
    scenario_events: list = dataclasses.field(default_factory=list)
    interval: float = 10.0
    max_in_system: int = 25
    max_moving: int = 0                 # 0 = number of AGVs (runner default 2 is a Gazebo throughput limit)
    max_pending_tasks: int = 0
    production_mode: str = 'finite'
    generation_duration: float = 0.0
    max_products: int = 0
    drain_timeout: float = 0.0
    # time-based continuous production (csa2d/continuous.py); '' keeps the fixed-product workload unchanged
    arrival_mode: str = ''              # '' (fixed products) | periodic | stochastic | saturated | dynamic
    production_duration: float = 0.0    # arrival window in simulated seconds
    arrival_interval: float = 30.0      # periodic spacing / stochastic mean inter-arrival (s)
    arrival_seed: int | None = None     # None: --seed; dedicated arrival streams, independent of algorithms
    drain_after_arrivals: bool = True
    max_drain_time: float = 0.0         # simulated s after the window end (0 = bounded by max_time only)
    backlog_sample_s: float = 10.0
    demand_profile: tuple | None = None   # dynamic: ((name, normal|overload|recovery, duration_s, rate_per_h), ...)
    demand_arrivals: str = 'deterministic'  # dynamic: deterministic (Lambda(t) = k) | poisson (seeded NHPP)
    test_sequence: list | None = None
    product_distribution: dict | None = None
    planner: str = 'dijkstra'
    planner_params: dict = dataclasses.field(default_factory=dict)   # traffic planners (dijkstra_ca, aco_2b)
    route_cost: str = 'distance'
    allocator: str = 'core_fifo'
    allocator_params: dict = dataclasses.field(default_factory=dict)  # allocation policies with parameters (rolling_horizon)
    seed: int = 42
    stress_test_at: float | None = None
    stress_test_seed: int | None = None
    dt: float = 0.05
    lcr: bool = True
    lcr_period: float = 0.2             # LCR tick (local_conflict_resolver 5 Hz)
    factory_period: float = 0.25        # runner tick
    planning_period: float = 0.0        # periodic planning_tick event (0 = off)
    docking_mode: str = 'physical'      # physical (ENTER/EXIT) | simplified (service at the approach)
    retries: int = 2
    retry_backoff: float = 4.0
    goal_timeout: float = 420.0
    max_time: float = 7200.0            # sim s hard stop (explicit failure)
    gridlock_s: float = 240.0
    settle_s: float = 1.0               # physical_docking.SETTLE_NS
    goal_start_latency: float = 1.0     # NavigateToPose accept + plan + controller start
    pause_latency: float = 0.05
    resume_latency: float = 0.4
    cancel_latency: float = 0.3
    bypass_latency: float = 0.3
    cm_emulation: bool = True
    detours: bool = True
    detour_paused: bool = True
    detour_lookahead: float = 5.0
    park_policy: str = 'terminal'       # none (runner: robot stays in its last bay) | terminal | all
    final_return_home: bool = False     # WP03+ only
    final_parking_timeout: float = 900.0 # simulated seconds after production closes
    park_delay: float = 5.0             # idle time in a bay before parking
    costmap_replan: bool = True         # NavFn-like global replan when a stationary / held peer blocks the corridor
    costmap_replan_period: float = 3.0
    costmap_replan_still_s: float = 2.0          # held robots keep a plan around stationary peers (last NavFn plan)
    replan_on_blockage: bool = True
    stop_on_collision: bool = False
    terminal_action: str = 'cancel'
    lcr_fixes: bool = True
    lcr_f3: bool | None = None          # None: env CSA_LCR_F3 (default on in CSA 2D)
    recovery: bool = True               # F3 runner side: bounded recovery rounds before UNRESOLVED
    recovery_rounds: int = 2
    recovery_backoff: float = 20.0
    retry_costmap: bool = True
    maneuver_time_allowance: float = 30.0
    lock_escape: bool = True            # F3 runner side: short straight escape out of a Collision-Monitor lock
    lock_escape_t: float = 3.0
    lock_escape_max: int = 3            # per robot per lock_escape_window
    lock_escape_window: float = 120.0   # physical_docking DriveOnHeading / BackUp goal time_allowance          # retries replan around stationary robots (NavFn global costmap)
    keep_events: bool = True
    # ---- LCR reliability policy (docs/csa2d/CSA_LCR_RELIABILITY_OPTIMIZATION_REPORT.md). 'original' reproduces every
    # historical trace; individual features can be overridden (None = take the policy's value) for A/B tests.
    lcr_policy: str = 'original'
    lcr_held_obstacle: bool | None = None   # H1 (shared LCR): FREE robots stop before a held robot they cannot pass
    lcr_stalled_peer: bool | None = None    # S2 (shared LCR): nobody yields to a robot the CM keeps stopped >= 20 s
    lcr_cm_clearance: bool | None = None    # H1b (LCR + escape): keep the CM stop reach (0.68 m), not 0.60 m
    escape_path_check: bool | None = None   # E1 (runner): a lock escape never moves into a goal robot's next path
    skip_stuck_assign: bool | None = None   # T1 (runner): no new task for a robot whose last leg failed in place
    # D1 (CSA 2D CM emulation only, explicit opt-in, never part of an LCR policy): straight_forward stop polygon
    # mirroring straight_reverse. Changes the emulated safety model; requires a matching Nav2 change + Gazebo validation.
    cm_forward_polygon: bool = False
    exit_reenter: bool | None = None        # K3 (runner): a robot stuck part-way out of its bay with a CM-locked robot at
                                            # its mouth drives back into its (empty) bay first, then exits through K2
    lcr_aging_persist: bool | None = None   # P1 (shared LCR): aging survives a retry of the same navigation
    exit_gate: bool | None = None           # K2 (runner): a bay EXIT (BackUp) does not start while the emulated CM would
                                            # stop it on its sweep (robot standing in / unable to stop before the band)
    queue_timeout: float = 60.0

    def public(self):
        d = dataclasses.asdict(self)
        for key in ('stress_test_at', 'stress_test_seed'):
            if d[key] is None:
                del d[key]
        return {k: v for k, v in d.items()}


LCR_POLICIES = {
    'original': {},
    'v2': {'lcr_held_obstacle': True, 'escape_path_check': True, 'skip_stuck_assign': True},
    'v3': {'lcr_held_obstacle': True, 'escape_path_check': True, 'skip_stuck_assign': True, 'lcr_stalled_peer': True},
    'v4': {'lcr_held_obstacle': True, 'escape_path_check': True, 'skip_stuck_assign': True, 'lcr_stalled_peer': True,
           'lcr_cm_clearance': True},
    # v5 (docs/csa2d/CSA_LCR_RECOVERY_AND_SCALING_FINAL_REPORT.md): v3 + K2 bay-exit gate. The recommended configuration
    # adds the separate, explicit CSA 2D Collision Monitor option --cm-forward-polygon (D1), which is a safety-model
    # change and therefore never part of a policy. P1 (aging persistence) was evaluated and rejected (no evidence).
    'v5': {'lcr_held_obstacle': True, 'escape_path_check': True, 'skip_stuck_assign': True, 'lcr_stalled_peer': True,
           'exit_gate': True},
    # v6: v5 + K3 bay re-entry (breaks the circular wait 'half-out robot gated by a robot it CM-locks'). Recommended
    # together with --cm-forward-polygon (D1); without D1 K3 rarely finds a forward motion the CM allows.
    'v6': {'lcr_held_obstacle': True, 'escape_path_check': True, 'skip_stuck_assign': True, 'lcr_stalled_peer': True,
           'exit_gate': True, 'exit_reenter': True},
}
POLICY_FEATURES = ('lcr_held_obstacle', 'escape_path_check', 'skip_stuck_assign', 'lcr_stalled_peer',
                   'lcr_cm_clearance', 'exit_gate', 'lcr_aging_persist', 'exit_reenter')
CM_CLEAR = 0.68        # H1b: emulated CM stop reach 0.63 m (centre-to-centre) + 0.05 m


def resolve_policy(cfg):
    if cfg.lcr_policy not in LCR_POLICIES:
        raise ValueError(f'unknown lcr_policy {cfg.lcr_policy!r} (choose from {sorted(LCR_POLICIES)})')
    base = LCR_POLICIES[cfg.lcr_policy]
    return {f: bool(base.get(f, False)) if getattr(cfg, f) is None else bool(getattr(cfg, f)) for f in POLICY_FEATURES}


class Agv:
    def __init__(self, name, body):
        self.name, self.body = name, body
        self.stage, self.phase, self.next_phase, self.phase_until = 'IDLE', 'NONE', None, 0.0
        self.task_id = None
        self.leg = None
        self.target = None
        self.docks = ()
        self.inside = ''
        self.queue, self.queue_since = [], None
        self.route = None
        self.route_nodes, self.node_idx, self.edge_id, self.edge_t = [], 0, None, 0.0
        self.dest_node = None
        self.closure_exit_edge = None
        self.goal_seq, self.goal_id, self.goal_active, self.goal_t0, self.goal_start_at = 0, None, False, 0.0, 0.0
        self.paused, self.path_t, self.braking = False, 0.0, False
        self.behavior = None
        self.retreat = None               # (t_start, allowance)
        self.cm_action, self.cm_since, self.cm_cap = 0, None, None
        self.exit_wait_since = None       # K2: EXIT gated since (sim s)
        self.reenter = False              # K3: current ENTER is a re-entry into the bay it is leaving
        self.reentries = 0                # K3: re-entries for the current bay stay (bounded)
        self.bypass = None
        self.costmap_replan_t = -1e9
        self.park_id, self.available_since = None, 0.0
        self.detour_around = {}
        self.recovery_rounds = 0
        self.maneuver_t, self.failed_maneuver = 0.0, None
        self.home = None
        self.escapes = []
        self.nav_stuck_xy = None          # T1: pose where the last leg failed for good (requeue / failed relocation)
        self.failures, self.retry_at, self.recovery_reason = 0, None, ''
        self.t_task_assigned = self.t_leg_started = None
        self.t_last_moved = 0.0
        self.leg_rec = None
        self.tasks_done = self.dock_entries = self.dock_exits = 0


class _Sink:
    def __init__(self, lines):
        self.lines = lines

    def write(self, s):
        if s and s != '\n':
            self.lines.append(s.rstrip('\n'))

    def flush(self):
        pass


class PlanningView:
    """contracts.PlanningContext implementation (read-only view for planners)."""

    def __init__(self, sim):
        self.sim = sim
        self.t = sim.t
        self.graph = sim.graph
        self.blocked_edges = frozenset(sim.blocked)
        self.edge_penalty_s = sim.edge_penalty.copy()
        self.edge_penalty_s.flags.writeable = False
        self._pred = None

    @property
    def agvs(self):
        return self.sim.snapshot_agvs()

    @property
    def active_routes(self):
        return {n: copy.deepcopy(a.route) for n, a in self.sim.agvs.items() if a.goal_active and a.route is not None}

    @property
    def congestion(self):
        return dict(Counter(a.edge_id for a in self.sim.agvs.values() if a.edge_id is not None and a.phase == 'ROUTE'))

    @property
    def conflicts(self):
        return self.sim.active_conflicts()

    def prediction(self):
        if self._pred is None:
            self._pred = self.sim.prediction()
        return self._pred

    def cost_provider(self, base='distance', forbidden=()):
        return _cost_provider(self, base, forbidden)

    # read-only additions for the traffic-aware planners (ACO Phase 2B, congestion-aware Dijkstra)
    @property
    def eta_model(self):
        return self.sim.eta

    @property
    def station_node(self):
        return self.sim.layout.station_node

    @property
    def timing(self):
        cfg = self.sim.cfg
        return {'settle_s': cfg.settle_s, 'goal_start_latency': cfg.goal_start_latency,
                'dock_speed': self.sim.limits.dock_speed, 'dt': cfg.dt, 'park_dwell_s': cfg.park_delay * 4}

    def completed_legs(self):
        return tuple(self.sim.metrics.legs)


class CoordinationView(PlanningView):
    """PlanningView plus the explicit, validated execution interface used by periodic fleet coordination.
    Route changes always go through Simulation.replace_route (geometry, blocked edges, goal and connector checks)."""

    PROTECTED_LCR = ('RETREATING', 'JOINT_HOLD', 'TERMINATING', 'TERMINATED')

    def replannable(self, name, protect_last_nodes=2):
        sim = self.sim
        a = sim.agvs[name]
        if a.phase != 'ROUTE' or not a.goal_active or a.dest_node is None or a.route is None:
            return False
        if a.retreat is not None or a.stage in ('RETRY', 'UNRESOLVED') or sim.final_parking is not None:
            return False
        if sim.lcr is not None and sim.lcr.mode(name) in self.PROTECTED_LCR:
            return False
        if any(d[3] == name and d[2] == 'cancel' for d in sim.delayed):
            return False
        if len(a.route_nodes) - a.node_idx <= protect_last_nodes:
            return False
        if a.leg_rec is not None and a.path_t > a.leg_rec['t_start'] + 1e-6:
            return False                    # path modified by a local detour / re-anchor: leave it to Nav2 / LCR
        return True

    def apply_route(self, name, plan, reason):
        try:
            self.sim.replace_route(name, plan, reason)
        except (ValueError, RuntimeError) as exc:
            self.sim.emit('plan_invalidated', agv=name, reason=f'{reason}: {exc}')
            return False
        return True


class AllocationView:
    """contracts.AllocationContext implementation; reserve() makes TENTATIVE dock reservations."""

    def __init__(self, sim, trigger, available, *, reserve_enabled=False):
        self.sim, self.t, self.trigger = sim, sim.t, trigger
        self.available = available
        self.tentative = {}
        self._reserve_enabled = reserve_enabled
        self.max_new = sim.move_budget()
        queued = {t: n for n, a in sim.agvs.items() for t in a.queue}
        self.pending = []
        for tid in sorted(sim.manager.pending, key=lambda tid: -sim.task_priority(sim.manager.tasks[tid])):
            t = sim.manager.tasks[tid]
            p = sim.factory.products[t.product_id]
            self.pending.append(TaskView(tid, t.product_id, p.variant, t.pickup, t.destination, p.next_area,
                                         tuple(sim.factory.destination_candidates(t.product_id)),
                                         sim.task_times.get(tid, {}).get('created', sim.t), queued.get(tid),
                                         sim.task_priority(t), p.processing_times.get(p.next_area.lower(), 0),
                                         sim.last_product_task.get(t.product_id)))

    @property
    def agvs(self):
        return {n: a for n, a in self.sim.snapshot_agvs().items() if a.stage != OFFLINE}

    @property
    def commitments(self):
        out = {}
        for agv, tid in self.sim.manager.agvs.items():
            if tid is not None:
                task = self.sim.manager.tasks[tid]
                pickup, destination = self.sim.agvs[agv].docks
                out[agv] = Commitment(agv, tid, task.state, pickup, destination)
        return out

    @property
    def stations(self):
        return {sid: (s.state, s.product_id, s.finish_at) for sid, s in self.sim.factory.stations.items()}

    @property
    def inaccessible_bays(self):
        return frozenset(self.sim.docks.inaccessible)

    @property
    def reservations(self):
        return dict(self.sim.docks.held)

    @property
    def occupied(self):
        return dict(self.sim.docks.occupied)

    @property
    def completed(self):
        return frozenset(t.task_id for t in self.sim.manager.tasks.values() if t.state == 'COMPLETED')

    def reserve(self, task_id, agv_id):
        if not self._reserve_enabled:
            raise RuntimeError('tentative reservations are available inside allocate()')
        if task_id in self.tentative:
            return self.tentative[task_id][1] if self.tentative[task_id][0] == agv_id else None
        if agv_id not in self.available:
            return None
        pair = self.sim._reserve(task_id, agv_id)
        if pair is not None:
            self.tentative[task_id] = (agv_id, pair)
        return pair

    def release(self, task_id):
        if task_id in self.tentative:
            self.sim.docks.release(task_id)
            del self.tentative[task_id]

    def travel_estimate(self, agv_id, station_id, *, from_station=None, traffic_aware=False, t=None):
        return self.sim.travel_estimate(agv_id, station_id, from_station=from_station, traffic_aware=traffic_aware,
                                        t=t)

    def travel_estimates(self, queries):
        return self.sim.travel_estimates(queries)

    @property
    def bays(self):
        """Static layout: area -> bay ids (processing stations are their own bay)."""
        return self.sim.layout_bays()

    @property
    def products(self):
        """Public product state for planning: id -> (state, location/station, next_area, variant, processing times,
        reworked). The hidden quality outcome is NOT exposed."""
        return {pid: (p.state, p.station_id or p.location, p.next_area, p.variant, dict(p.processing_times),
                      p.reworked) for pid, p in self.sim.factory.products.items()}

    @property
    def outages(self):
        return frozenset(self.sim.station_outages)

    @property
    def task_records(self):
        """Task id -> (state, agv, product) for every task the Task Manager knows."""
        return {tid: (t.state, t.agv_id, t.product_id) for tid, t in self.sim.manager.tasks.items()}


class Simulation:
    def __init__(self, cfg: SimConfig | None = None, layout: Layout | None = None, planner=None, allocator=None):
        self.cfg = cfg = cfg or SimConfig()
        self.layout = lay = layout or load_layout(cfg.layout)
        if cfg.agvs < 1 or cfg.agvs > len(lay.spawns):
            raise ValueError(f'{lay.name} supports 1..{len(lay.spawns)} AGVs')
        if cfg.final_return_home and not lay.manifest.get('home_access'):
            raise ValueError('Final return to Home requires WP03+ or WP03+ XL (a layout with validated Home access)')
        if cfg.spawn_pool not in ('all', 'fleet'):
            raise ValueError("spawn_pool must be 'all' or 'fleet'")
        if cfg.park_arrival_check not in ('auto', 'at_rest', 'pose'):
            raise ValueError("park_arrival_check must be 'auto', 'at_rest' or 'pose'")
        check = (lay.manifest.get('final_parking_arrival_check', 'at_rest') if cfg.park_arrival_check == 'auto'
                 else cfg.park_arrival_check)
        self.park_arrival_at_rest = check == 'at_rest'
        if cfg.detour_check not in ('auto', 'samples', 'segments'):
            raise ValueError("detour_check must be 'auto', 'samples' or 'segments'")
        self.detour_segments = (lay.manifest.get('detour_check', 'samples') if cfg.detour_check == 'auto'
                                else cfg.detour_check) == 'segments'
        if not math.isfinite(cfg.final_parking_timeout) or cfg.final_parking_timeout <= 0:
            raise ValueError('Final parking timeout must be positive and finite')
        if cfg.arrival_mode:
            if cfg.arrival_mode not in ARRIVAL_MODES:
                raise ValueError(f'arrival_mode must be one of {", ".join(ARRIVAL_MODES)}')
            if cfg.production_mode != 'finite':
                raise ValueError('arrival_mode replaces the legacy production_mode="continuous"; do not combine them')
            if not (math.isfinite(cfg.production_duration) and cfg.production_duration > 0):
                raise ValueError('Continuous production requires a positive, finite production_duration')
            if cfg.max_time <= cfg.production_duration:
                raise ValueError('max_time must exceed the production (arrival window) duration')
            if not (math.isfinite(cfg.max_drain_time) and cfg.max_drain_time >= 0):
                raise ValueError('max_drain_time must be finite and nonnegative')
            if not cfg.drain_after_arrivals and (cfg.final_return_home or cfg.max_drain_time):
                raise ValueError('Without the drain, final return to Home and a drain timeout do not apply')
            if not (math.isfinite(cfg.backlog_sample_s) and cfg.backlog_sample_s > 0):
                raise ValueError('backlog_sample_s must be positive')
        if cfg.demand_profile is not None and cfg.arrival_mode != 'dynamic':
            raise ValueError('demand_profile applies to arrival_mode="dynamic" only')
        self.graph = lay.graph
        self.core_log = []
        self.bus = EventBus(keep=cfg.keep_events)
        self.t, self.k = 0.0, 0
        self.fleet_failure = None
        self._failure_requested = False
        self._scheduled_failure = cfg.stress_test_at
        self._failure_distances = {}
        if cfg.stress_test_at is not None:
            if cfg.agvs != INITIAL_FLEET:
                raise ValueError('Fleet failure stress testing requires exactly 15 AGVs')
            if not math.isfinite(cfg.stress_test_at) or not 0 <= cfg.stress_test_at < cfg.max_time:
                raise ValueError('Stress test time must be finite, nonnegative and before max_time')
        nav2 = effective_nav2_params(CORE_DIR)
        sm = nav2['velocity_smoother']['ros__parameters']
        fp = nav2['controller_server']['ros__parameters']['FollowPath']
        self.limits = Limits(v_cruise=float(lay.graph.header.get('design', {}).get('v_nominal_mps', 0.5)),
                             v_max=float(fp['max_vel_x']), a_acc=float(sm['max_accel'][0]),
                             a_dec=-float(sm['max_decel'][0]), w_max=float(fp['max_vel_theta']),
                             alpha_acc=float(sm['max_accel'][2]), alpha_dec=-float(sm['max_decel'][2]),
                             v_reverse=-float(sm['min_velocity'][0]), yaw_tol=0.01)
        self.eta = EtaModel(v=self.limits.v_cruise, w=self.limits.w_max, a=self.limits.a_acc,
                            turn_rotate=self.limits.rotate_threshold)
        with self._quiet():
            self.factory = FactoryCore(CORE_DIR / 'config/factory_core.yaml')
            sequence = cfg.test_sequence or SCENARIO
            args = Namespace(production_mode=cfg.production_mode, duration=cfg.duration, products=cfg.products,
                             generation_duration=cfg.generation_duration, max_products=cfg.max_products,
                             product_distribution=cfg.product_distribution, seed=cfg.seed,
                             drain_timeout=cfg.drain_timeout)
            self.production = Production(args, sequence, dict(SCENARIO))
            self.manager = TaskManager(self.factory, num_agvs=cfg.agvs)
            self.docks = DockingManager(lay.path / 'docks.yaml', robot_radius=lay.nav2['costmap_robot_radius'],
                                        goal_tolerance=lay.nav2['xy_goal_tolerance'],
                                        localization_margin=lay.nav2['map_resolution'], expected=lay.counts)
        self.max_moving = cfg.max_moving or cfg.agvs
        self.events_due = schedule(cfg.scenario_events, self.factory)
        self.orders = deque()
        self.warehouse_closed = False       # scenario warehouse_unavailable: no admission, no new Warehouse pickups
        self.station_outages = set()
        self.task_priorities, self.product_priorities = {}, {}
        self.arrivals = random.Random(f'csa2d-arrivals:{cfg.seed}')
        pool = lay.spawns[:cfg.agvs] if cfg.spawn_pool == 'fleet' else lay.spawns
        spawns = (random.Random(f'csa2d-spawns:{cfg.seed}').sample(pool, cfg.agvs)
                  if cfg.shuffle_spawns else lay.spawns)
        self.agvs = {}
        for i in range(1, cfg.agvs + 1):
            name = f'agv_{i:02d}'
            sp = spawns[i - 1]
            body = Body(float(sp['x']), float(sp['y']), float(sp.get('yaw', 0.0)), self.limits)
            self.agvs[name] = Agv(name, body)
            self.agvs[name].home = next((h for h in lay.homes
                                         if math.dist((body.x, body.y), (lay.stations[h]['x'], lay.stations[h]['y']))
                                         < 0.05), None)
            self.docks.protect_spawn(name, (body.x, body.y))
        self.planner = planner or make_planner(cfg.planner, seed=cfg.seed, cost=cfg.route_cost,
                                               params=dict(cfg.planner_params or {}))
        self._coordinates = callable(getattr(self.planner, 'coordinate', None))
        self.allocator = allocator or make_allocator(cfg.allocator, seed=cfg.seed,
                                                     params=dict(cfg.allocator_params or {}))
        self.pol = resolve_policy(cfg)
        self._esc_log = {}
        self.lcr = ArbiterAdapter(lay, terminal_action=cfg.terminal_action, fixes=cfg.lcr_fixes,
                                  f3=cfg.lcr_f3, held_obstacle=self.pol['lcr_held_obstacle'],
                                  stalled_peer=self.pol['lcr_stalled_peer'],
                                  held_clear=CM_CLEAR if self.pol['lcr_cm_clearance'] else None,
                                  aging_persist=self.pol['lcr_aging_persist']) if cfg.lcr else None
        self.cm = CollisionMonitorEmulation(nav2, forward_polygon=cfg.cm_forward_polygon) if cfg.cm_emulation else None
        hull = None
        if self.cm is not None:
            h = self.cm.hull                       # HullApproach = physical hull + 0.02 m (documented in config)
            hull = (h[0] + 0.02, h[1] - 0.02, h[2] + 0.02, h[3] - 0.02)
        self.collisions = CollisionChecker(lay.geo, hull=hull)
        self.metrics = Metrics(self.agvs)
        self.blocked = set()
        self.edge_penalty = np.zeros(len(self.graph.edges))
        self.delayed = []
        self._seq = 0
        self.created = 0
        self.generated_base = 0
        self.next_product_time = 0.0
        self.created_at, self.completed_at, self.task_times = {}, {}, {}
        self.active_product_ids = {}
        self.last_product_task = {}
        self.dock_waiting = set()
        self.resource_stall_since = None
        self.status, self.reason, self.outcome = 'running', '', 'running'
        self.finished = False
        self.production_completed_at = None
        self.final_parking = None
        self.queued_starts = 0
        self.last_motion_t = 0.0
        self._hist_len = {}
        self._dist_cache = {}
        self.wall_elapsed = self.cpu_elapsed = 0.0
        self._every = {name: max(1, round(p / cfg.dt)) for name, p in
                       (('lcr', cfg.lcr_period), ('factory', cfg.factory_period), ('bypass', 0.2))}
        period = cfg.planning_period or getattr(self.allocator, 'planning_period_s', 0.0)  # policy's own default
        self._plan_every = round(period / cfg.dt) if period > 0 else 0
        self._node_near = {}
        if callable(getattr(self.allocator, 'attach', None)):     # event-driven allocation policies observe the bus
            self.allocator.attach(self.bus)
        self.continuous = ContinuousProduction(self) if cfg.arrival_mode else None

    # ------------------------------------------------------------------ helpers
    @contextlib.contextmanager
    def _quiet(self):
        with contextlib.redirect_stdout(_Sink(self.core_log)):
            yield

    def emit(self, _kind, **data):
        return self.bus.emit(self.t, _kind, **data)

    def _later(self, dt, kind, name, **payload):
        self._seq += 1
        self.delayed.append((round(self.t + dt, 6), self._seq, kind, name, payload))

    @property
    def stress_test_unavailable(self):
        if len(self.agvs) != INITIAL_FLEET:
            return 'Requires exactly 15 AGVs'
        if self.fleet_failure is not None or self._failure_requested:
            return 'Stress test already activated'
        if self.finished or self.final_parking is not None or self.production_completed_at is not None:
            return 'Requires ongoing production'
        if self.k == 0:
            return 'Start production to enable'
        if sum(a.stage not in (OFFLINE, 'UNRESOLVED') for a in self.agvs.values()) < FAILED_FLEET:
            return 'Fewer than five operational AGVs remain'
        return None

    def request_fleet_failure(self):
        """Queue the experiment for the next authoritative step, once per run."""
        if self.stress_test_unavailable is not None:
            return False
        self._failure_requested = True
        return True

    def stress_test_readout(self):
        return self.fleet_failure.readout(self) if self.fleet_failure is not None else None

    def abort(self, reason, *, outcome='unrecoverable'):
        if self.status == 'running':
            if self.final_parking is not None:
                self.emit('final_parking_failed', reason=reason, outcome=outcome, homes=self.final_parking.parked)
                for a in self.agvs.values():
                    pid = a.park_id
                    if pid is not None and self.docks.owners.get(pid) == a.name:
                        if all(self.docks.held.get(bay) == pid for bay in self.docks.by_task.get(pid, ())):
                            self.docks.release(pid)
            self.status, self.reason, self.outcome = 'failed', reason, outcome
            self.finished = True
            self.emit('run_finished', status='failed', reason=reason, outcome=outcome)

    def _finish(self, reason):
        if self.fleet_failure is not None and self.fleet_failure.stranded:
            self.status, self.reason, self.finished = 'degraded', reason, True
            self.outcome = 'degraded'
            self.emit('run_finished', status='degraded', reason=reason, outcome='degraded')
            return
        self.status, self.reason, self.finished = 'completed', reason, True
        self.outcome = 'completed'
        self.emit('run_finished', status='completed', reason=reason)

    def _finish_window(self):
        """Continuous production without drain: the run ends at the arrival cutoff; unfinished work is reported."""
        self.status, self.reason, self.finished = 'completed', 'arrival_window_closed', True
        self.outcome = 'window_closed'
        self.emit('run_finished', status='completed', reason=self.reason, outcome=self.outcome)

    @property
    def production_phase(self):
        """'fixed' for the fixed-product workload, else the continuous-production phase (see continuous.PHASES)."""
        return 'fixed' if self.continuous is None else self.continuous.phase

    @property
    def parking_status(self):
        parking = self.final_parking
        if parking is None:
            return 'pending' if self.cfg.final_return_home else 'disabled'
        if parking.finished_at is not None:
            return 'fleet_parked'
        return 'failed' if self.finished else 'returning_home'

    # ------------------------------------------------------------------ public API for external algorithms
    def snapshot_agvs(self):
        out = {}
        for n, a in self.agvs.items():
            b = a.body
            p = b.path
            prog = (b.s / p.length) if (p is not None and p.length > 0 and a.phase == 'ROUTE') else 0.0
            remaining = (p.length - b.s) if (p is not None and a.phase == 'ROUTE' and a.goal_active) else 0.0
            eta = None
            if a.phase == 'ROUTE' and p is not None and a.goal_active:
                eta = route_timing(b, self.eta, self.t, a.goal_start_at)[1][-1]
            out[n] = AgvSnapshot(
                n, b.x, b.y, b.yaw, b.v, b.w, self.limits.v_max, self.limits.a_acc, self.limits.a_dec,
                self.limits.w_max, a.stage, a.phase, a.task_id, tuple(a.queue), a.target, a.dest_node,
                tuple(a.route_nodes), a.node_idx, prog, remaining, eta, a.inside or None,
                a.phase if a.phase in ('ENTER', 'EXIT', 'SETTLE') else None,
                self.lcr.mode(n) if self.lcr else 'FREE', a.paused, a.cm_action, a.edge_id, a.goal_id,
                a.t_task_assigned, a.t_leg_started, a.t_last_moved)
        return out

    def snapshot(self):
        return {'t': self.t, 'status': self.status, 'reason': self.reason, 'agvs': self.snapshot_agvs(),
                'stations': {s: (st.state, st.product_id) for s, st in self.factory.stations.items()},
                'docks': {'held': dict(self.docks.held), 'occupied': dict(self.docks.occupied),
                          'approaches': dict(self.docks.approaches)},
                'products': {p.product_id: (p.state, p.location, p.next_area) for p in self.factory.products.values()},
                'pending': list(self.manager.pending), 'blocked_edges': sorted(self.blocked),
                'lcr': self.lcr.arb.snapshot() if self.lcr else {},
                'parking_status': self.parking_status,
                'parked_homes': self.final_parking.parked if self.final_parking else {}}

    def active_conflicts(self):
        """Current LCR detections and active wait-for relationships, as unique robot pairs."""
        if self.lcr is None:
            return ()
        arb = self.lcr.arb
        pairs = {tuple(sorted(key[:2])) for key in arb.persist}
        for n, rec in arb.rec.items():
            if rec.mode in cr.STOPPED_MODES and rec.peer in self.agvs:
                pairs.add(tuple(sorted((n, rec.peer))))
        return tuple(sorted(pairs))

    def planning_view(self):
        return PlanningView(self)

    def prediction(self):
        routes, stationed = {}, {}
        for n, a in self.agvs.items():
            b = a.body
            if a.phase != 'ROUTE' or b.path is None or not a.goal_active:
                if abs(b.v) < 0.01:
                    node = self._at_node(b.xy, tol=self.collisions.r)
                    if node is not None:
                        stationed[n] = node.id
                continue
            arcs, times = route_timing(b, self.eta, self.t, a.goal_start_at)
            marks = [(self.graph.node(name).id, time_at_arc(s, arcs, times)) for s, name in b.path.marks]
            held = a.paused or (self.lcr is not None and self.lcr.mode(n) in cr.STOPPED_MODES) or a.cm_action == 1
            routes[n] = (marks, held, a.edge_id)
        return build_prediction(self.t, self.graph, routes, stationed, self.eta, self.collisions.r)

    def set_edge_penalty(self, edge_id, seconds):
        """Set an additive, nonnegative cost consumed by the time-based planners."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('edge penalty must be finite and nonnegative')
        self.edge_penalty[self.graph.edge_index[edge_id]] = seconds
        self.emit('routing_cost_changed', edge=edge_id, penalty_s=seconds)

    def block_edge(self, edge_id, both=True, blocked=True):
        e = self.graph.edges[self.graph.edge_index[edge_id]]
        ids = {edge_id} | ({int(e.meta['reverse_edge_id'])} if both and 'reverse_edge_id' in e.meta else set())
        (self.blocked.update if blocked else self.blocked.difference_update)(ids)
        if not blocked and self.fleet_failure is not None:
            self.blocked.update(self.fleet_failure.closed_edges)
        self.emit('blockage_changed', edges=sorted(ids), blocked=blocked)
        if blocked:
            for a in self.agvs.values():
                if a.goal_active and a.edge_id in ids:
                    a.closure_exit_edge = a.edge_id    # allow an AGV already on the edge to leave it
        if blocked and self.cfg.replan_on_blockage:
            for n, a in sorted(self.agvs.items()):
                if a.phase == 'ROUTE' and a.goal_active and a.route is not None:
                    remaining = self._remaining_edges(a)
                    if ids & set(remaining):
                        self.request_replan(n, 'blockage')

    def _remaining_edges(self, a):
        g = self.graph
        out = []
        names = a.route_nodes
        for k in range(max(a.node_idx, 1), len(names)):
            ei = _edge(g, names[k - 1], names[k])
            if ei is not None:
                out.append(g.edges[ei].id)
        return out

    def request_replan(self, name, reason='external', forbidden=(), starts=None):
        """Replan the active route from the next node (or turn back) with the current planner.
        forbidden: edge ids closed for this request only; starts: restrict the start candidates (node names)."""
        a = self.agvs[name]
        if a.phase != 'ROUTE' or not a.goal_active or a.dest_node is None:
            return None
        plan, prefix = self._plan_from_here(a, 'replan', tuple(forbidden), starts)
        if plan is None or not plan.ok:
            return None
        if plan.node_names == a.route_nodes[max(a.node_idx - 1, 0):] or plan.node_names == a.route_nodes[a.node_idx:]:
            return plan
        try:
            return self.replace_route(name, plan, reason, prefix=prefix)
        except ValueError as exc:
            self.emit('plan_invalidated', agv=name, reason=str(exc))
            return None

    def replace_route(self, name, plan, reason='external', prefix=()):
        """Route replacement during execution. plan must start at the AGV's next node or the node it came from."""
        a = self.agvs[name]
        if a.phase != 'ROUTE' or not a.goal_active:
            raise RuntimeError(f'{name}: no active route to replace')
        if not plan.ok or plan.agv_id != name or not plan.node_names:
            raise ValueError(f'{name}: replacement requires a successful plan for this AGV')
        nxt = a.route_nodes[a.node_idx] if a.node_idx < len(a.route_nodes) else None
        prv = a.route_nodes[a.node_idx - 1] if a.node_idx > 0 else None
        allowed = {nxt, prv} | {c for c, _ in self._start_candidates(a)}
        if plan.node_names[0] not in allowed or prefix:
            raise ValueError(f'{name}: replacement must start at one of {sorted(x for x in allowed if x)}')
        if plan.node_names[-1] != a.dest_node:
            raise ValueError(f'{name}: replacement must keep the goal {a.dest_node}')
        nodes = [self.graph.by_name.get(node) for node in plan.node_names]
        if (any(node is None for node in nodes) or [node.id for node in nodes] != list(plan.node_ids)
                or [node.xy for node in nodes] != [tuple(xy) for xy in plan.coords]
                or len(plan.node_eta) != len(nodes) or not all(math.isfinite(t) for t in plan.node_eta)
                or len(plan.edge_ids) != len(nodes) - 1):
            raise ValueError(f'{name}: inconsistent route geometry or timing')
        for eid, u, v in zip(plan.edge_ids, nodes, nodes[1:]):
            idx = self.graph.edge_index.get(eid)
            if idx is None or eid in self.blocked or (self.graph.edges[idx].start, self.graph.edges[idx].end) != (u.id, v.id):
                raise ValueError(f'{name}: invalid or blocked route edge {eid}')
        start = nodes[0].xy
        gap = math.dist(a.body.xy, start)
        if gap > 0.05 and not cr._poly_free(
                self.layout.freemap.free, [a.body.xy, start], self.collisions.r, spacing=0.05):
            raise ValueError(f'{name}: route connector lacks static clearance')
        if self.fleet_failure is not None and not self._clear_offline_connector(a, start):
            raise ValueError(f'{name}: route connector is blocked by an offline AGV')
        old = list(a.route_nodes[a.node_idx:])
        self._close_leg(a, 'replanned')
        self._install_route(a, plan, prefix=prefix, new_goal=False)
        self.metrics.route_changes[name] += 1
        self.emit('route_changed', agv=name, reason=reason, old=old, new=list(plan.node_names), planner=plan.planner)
        return plan

    def travel_estimates(self, queries):
        """Batch of traffic-aware travel estimates for allocation: queries [(agv, from_station | None, station, t | None)]
        -> [seconds or None (unreachable)], plus the provider name. One fleet-state build per batch when the routing
        planner offers estimate_many (dijkstra_ca, aco_2b); otherwise nominal estimates ('nominal')."""
        if not queries:
            return [], 'none'
        if not callable(getattr(self.planner, 'estimate_many', None)):
            return [self.travel_estimate(a, s, from_station=f) for a, f, s, _ in queries], 'nominal'
        q = []
        for agv, frm, station, t in queries:
            start = (self._start_candidates(self.agvs[agv])[0][0] if frm is None
                     else self.layout.station_node.get(frm, frm))
            q.append((start, self.layout.station_node.get(station, station), t, agv))
        res = self.planner.estimate_many(self.planning_view(), q)
        return [r['travel_s'] if r is not None else None for r in res], self.planner.name

    def travel_estimate(self, agv_id, station_id, *, from_station=None, traffic_aware=False, t=None):
        """Nominal (default) or traffic-aware (planner.estimate, when the planner provides it) travel time in s."""
        if traffic_aware and callable(getattr(self.planner, 'estimate', None)):
            start = (self._start_candidates(self.agvs[agv_id])[0][0] if from_station is None
                     else self.layout.station_node.get(from_station, from_station))
            goal = self.layout.station_node.get(station_id, station_id)
            est = self.planner.estimate(self.planning_view(), start, goal, agv=agv_id, t=t)
            return est['travel_s'] if est is not None else float('inf')
        if from_station is None:
            start, extra = self._start_candidates(self.agvs[agv_id])[0]
        else:
            start, extra = self.layout.station_node.get(from_station, from_station), 0.0
        goal = self.layout.station_node[station_id] if station_id in self.layout.station_node else station_id
        if start not in self._dist_cache:
            self._dist_cache[start] = self.graph.shortest_path(start)
        d = self._dist_cache[start][self.graph.node_index[self.graph.node(goal).id]]
        return (d + extra) / self.limits.v_cruise

    # ------------------------------------------------------------------ routing glue
    def _at_node(self, xy, tol=0.05):
        best = None
        for n in self.graph.nodes:
            d = math.hypot(n.x - xy[0], n.y - xy[1])
            if d <= tol and (best is None or d < best[0]):
                best = (d, n)
        return best[1] if best else None

    def _start_candidates(self, a):
        """[(start node name, link length)] in preference order."""
        b = a.body
        n = self._at_node((b.x, b.y))
        if n is not None:
            return [(n.name, 0.0)]
        out = []
        if a.route_nodes and 0 < a.node_idx < len(a.route_nodes):
            for m in (a.route_nodes[a.node_idx], a.route_nodes[a.node_idx - 1]):
                out.append((m, math.dist((b.x, b.y), self.graph.node(m).xy)))
        if not out:
            geo, model = self.layout.geo, self.layout.model
            cands = sorted((nd for nd in self.graph.nodes if not nd.service_point),
                           key=lambda nd: math.hypot(nd.x - b.x, nd.y - b.y))[:12]
            for nd in cands:
                prof = geo.segment_profile((b.x, b.y), nd.xy, model, step=0.05)
                if prof['min_clearance_m'] >= model['costmap_robot_radius_m'] + 0.05:
                    out.append((nd.name, math.dist((b.x, b.y), nd.xy)))
                    break
        if not out:
            nd = min(self.graph.nodes, key=lambda nd: math.hypot(nd.x - b.x, nd.y - b.y))
            out.append((nd.name, math.dist((b.x, b.y), nd.xy)))
        return out

    def _plan(self, a, start, goal, purpose, forbidden=()):
        req = RouteRequest(a.name, start, goal, self.t, purpose, a.task_id, (a.body.x, a.body.y, a.body.yaw),
                           tuple(forbidden))
        t0 = time.perf_counter()
        plan = self.planner.plan(req, self.planning_view())
        self.metrics.perf['planner'] += time.perf_counter() - t0
        self.metrics.planner_calls.append({'agv': a.name, 'purpose': purpose, 'planner': plan.planner,
                                           'compute_s': plan.compute_s, 'cost': plan.cost, 'status': plan.status,
                                           'length_m': plan.length_m if plan.ok else None, 't': self.t,
                                           'start': start, 'goal': goal, 'cost_units': plan.cost_units})
        return plan

    def _plan_from_here(self, a, purpose, forbidden=(), starts=None):
        best = None
        for start, link in self._start_candidates(a):
            if starts is not None and start not in starts:
                continue
            if self.final_parking is not None and a.leg == 'PARK' and link > 0.05:
                if not cr._poly_free(self.layout.freemap.free, [a.body.xy, self.graph.node(start).xy],
                                     self.collisions.r, spacing=0.05):
                    continue
            if self.fleet_failure is not None and not self._clear_offline_connector(a, self.graph.node(start).xy):
                continue
            plan = self._plan(a, start, a.dest_node, purpose, forbidden)
            if not plan.ok:
                continue
            total = (link / self.limits.v_cruise + plan.cost if plan.cost_units == 's' else link + plan.length_m)
            if best is None or total < best[0] - 1e-9:
                best = (total, plan)
        if best is None:
            return None, ()
        return best[1], ()

    def _clear_offline_connector(self, a, end):
        clearance = cr.Params().PASS_CLEAR
        for row in self.fleet_failure.robots.values():
            xy = row['pose'][:2]
            # A robot already inside the buffer can continue moving away from the parked body.
            initial = math.dist(xy, a.body.xy)
            if (segment_distance(xy, a.body.xy, end) < min(initial, clearance) - 1e-6
                    or math.dist(xy, end) < clearance):
                return False
        return True

    def _install_route(self, a, plan, prefix=(), new_goal=True):
        b = a.body
        pts = [(b.x, b.y)] + list(prefix) + list(plan.coords)
        path = PathLine(pts)
        marks = []
        for name, xy in zip(plan.node_names, plan.coords):
            s = path.project(xy, marks[-1][0] if marks else 0.0)[0]
            marks.append((s, name))
        path.marks = marks
        b.path, b.s, b.straight = path, 0.0, None
        goal = self.graph.node(plan.node_names[-1])
        gy = goal.meta.get('goal_yaw')
        b.goal_yaw = float(gy) if gy is not None else None
        a.route = plan
        a.route_nodes = list(plan.node_names)
        a.node_idx = 0
        a.edge_id = None
        a.closure_exit_edge = None
        a.path_t = self.t
        a.bypass = None
        if new_goal:
            a.goal_seq += 1
            a.goal_id = f'{a.name}_g{a.goal_seq:04d}'
            a.goal_active, a.goal_t0 = True, self.t
            a.goal_start_at = self.t + self.cfg.goal_start_latency
            a.paused, a.braking = False, False
        nominal_end = route_timing(b, self.eta, self.t, a.goal_start_at)[1][-1]
        a.leg_rec = {'agv': a.name, 'task': a.task_id, 'leg': a.leg, 'purpose': plan.purpose,
                     'planner': plan.planner, 't_start': round(self.t, 3),
                     'eta': round(nominal_end, 3),
                     'length_m': round(path.length, 3)}
        a.leg_rec['est_s'] = round(a.leg_rec['eta'] - self.t, 3)
        if plan.meta.get('predicted_arrival_t') is not None:      # traffic-aware planners' own prediction
            a.leg_rec['planner_est_s'] = round(plan.meta['predicted_arrival_t'] - self.t, 3)

    # ------------------------------------------------------------------ executor (run_factory_v2 semantics)
    def send_goal(self, a, leg, target, retry=False):
        if a.stage == OFFLINE:
            return
        a.leg, a.target, a.stage = leg, target, leg
        if not retry:
            a.failures = 0
            a.recovery_rounds = 0
        a.t_leg_started = self.t
        if self.cfg.docking_mode == 'simplified':
            if self.docks.occupied.get(target) == a.name and self._at_node((a.body.x, a.body.y), 0.30) is not None \
                    and self._at_node((a.body.x, a.body.y), 0.30).name == self.layout.station_node[target]:
                self.complete_leg(a)
                return
            self.start_route(a, purpose=leg.lower())
            return
        if a.inside == target:
            self.complete_leg(a)
            return
        if a.inside:
            self._settle(a, 'EXIT')
        else:
            self.start_route(a, purpose=leg.lower())

    def _settle(self, a, nxt):
        a.phase, a.next_phase, a.phase_until = 'SETTLE', nxt, self.t + self.cfg.settle_s
        a.behavior = None

    def start_route(self, a, purpose):
        a.dest_node = self.layout.station_node[a.target]
        a.phase = 'ROUTE'
        plan, prefix = None, ()
        if a.target in self.docks.inaccessible and self.redirect_blocked_delivery(a):
            return
        if purpose == 'retry' and self.cfg.retry_costmap:
            forbidden = self._stationary_obstacle_edges(a)
            if forbidden:
                plan, prefix = self._plan_from_here(a, purpose, forbidden)
        if plan is None:
            plan, prefix = self._plan_from_here(a, purpose)
        if plan is None:
            a.phase = 'NONE'
            self.navigation_failed(a, f'no route to {a.dest_node}', 'invalid_goal')
            return
        self._install_route(a, plan, prefix)
        if purpose == 'pickup' and a.failures == 0:
            self.emit('task_started', agv=a.name, task=a.task_id, route=list(plan.node_names))
        elif purpose == 'retry':
            self.metrics.route_changes[a.name] += 1
            self.emit('route_changed', agv=a.name, reason='retry', new=list(plan.node_names), planner=plan.planner)

    def redirect_blocked_delivery(self, a):
        """Move a still-onboard delivery to another reachable bay of the same production area."""
        if self.fleet_failure is None or a.leg != 'DELIVERY':
            return False
        task = self.manager.tasks.get(a.task_id)
        if (task is None or task.state != 'IN_TRANSIT' or a.target not in self.docks.inaccessible
                or a.phase != 'ROUTE'):
            return False
        previous, old_node = a.target, a.dest_node
        for location in self.factory.destination_candidates(task.product_id):
            for bay in self.docks._options(location, a.body.xy):
                if bay == previous or self.docks.blockers(bay, a.name):
                    continue
                a.dest_node = self.layout.station_node[bay]
                plan, prefix = self._plan_from_here(a, 'fleet_failure_delivery')
                if plan is None:
                    continue
                if bay in self.factory.stations:
                    with self._quiet():
                        self.factory.move_destination_reservation(task.product_id, bay, in_transport=True)
                    task.destination = bay
                    self._sync_station_outages()
                if not self.docks.move_delivery(task.task_id, bay, a.name):
                    raise RuntimeError(f'Lost replacement delivery bay {bay}')
                a.target, a.docks = bay, (a.docks[0], bay)
                self.task_times[task.task_id]['delivery_bay'] = bay
                self._close_leg(a, 'replanned')
                self._install_route(a, plan, prefix)
                self.metrics.route_changes[a.name] += 1
                self.emit('reservation_released', agv=a.name, task=task.task_id, bays=[previous])
                self.emit('route_changed', agv=a.name, reason='fleet_failure_delivery', old_target=previous,
                          target=bay, new=list(plan.node_names), planner=plan.planner)
                return True
        a.dest_node = old_node
        return False

    def _start_straight(self, a, phase):
        b = a.body
        bay_id = a.target if phase in ('ENTER', 'RETREAT_BAY') else a.inside
        bay = self.docks.get(bay_id)
        a.maneuver_t = self.t
        if phase == 'RETREAT_BAY':        # runner 'RETREAT': back out of a partially entered bay to its approach
            ap = bay['approach']
            dist = math.dist((b.x, b.y), (ap['x'], ap['y']))
            b.straight, a.behavior = (b.x, b.y, b.yaw, -dist, self.limits.dock_speed), 'backup'
            b.straight_s, b.path = 0.0, None
            a.phase = phase
            self.emit('docking_started', agv=a.name, bay=bay_id, maneuver=phase, task=a.task_id)
            return
        if phase == 'ENTER':
            dist = math.dist((b.x, b.y), (bay['x'], bay['y']))
            b.straight, a.behavior = (b.x, b.y, b.yaw, dist, self.limits.dock_speed), 'drive_on_heading'
        else:
            ap = bay['approach']
            dist = math.dist((b.x, b.y), (ap['x'], ap['y']))
            b.straight, a.behavior = (b.x, b.y, b.yaw, -dist, self.limits.dock_speed), 'backup'
        b.straight_s, b.path = 0.0, None
        a.phase = phase
        self.emit('docking_started', agv=a.name, bay=bay_id, maneuver=phase, task=a.task_id)

    def verify_route_arrival(self, a):
        """Goal succeeded at the access node (APPROACH / SERVICE)."""
        a.goal_active = False
        self._close_leg(a)
        self.docks.clear_approaches(a.name, (a.body.x, a.body.y))
        if self.cfg.docking_mode == 'simplified' or 'approach' not in self.layout.stations[a.target]:
            # simplified docking, or a service-point station (Home): the route ends on the station pose itself
            clear_service_occupancy(self.docks, a.name, (a.body.x, a.body.y, a.body.yaw), release_distance=0.65)
            a.phase = 'NONE'
            self.complete_leg(a)
        else:
            self._settle(a, 'ENTER')

    def _close_leg(self, a, outcome='arrived'):
        if a.leg_rec is not None:
            a.leg_rec['outcome'] = outcome
            a.leg_rec['t_end'] = round(self.t, 3)
            if outcome == 'arrived':
                a.leg_rec['t_arrive'] = round(self.t, 3)
                a.leg_rec['actual_s'] = round(self.t - a.leg_rec['t_start'], 3)
            self.metrics.legs.append(a.leg_rec)
            a.leg_rec = None

    def finish_exit(self, a):
        bay = a.inside
        a.reentries = 0
        self.docks.confirm_exit(bay, a.name)
        a.inside = ''
        a.dock_exits += 1
        a.behavior = None
        self.emit('docking_finished', agv=a.name, bay=bay, maneuver='EXIT', task=a.task_id)
        self._settle(a, 'ROUTE')

    def complete_leg(self, a):
        name = a.name
        if a.leg == 'PARK':
            self._complete_park(a)
            return
        task = self.manager.tasks.get(a.task_id)
        expected = {'PICKUP': 'ASSIGNED', 'DELIVERY': 'IN_TRANSIT'}.get(a.leg)
        if (task is None or expected is None or task.state != expected or self.manager.agvs[name] != a.task_id
                or task.agv_id != name or not self.docks.occupy(a.task_id, a.target, name)):
            self.abort(f'Invalid arrival ownership: {name} {a.task_id} {a.target}')
            return
        xy = (a.body.x, a.body.y)
        with self._quiet():
            if self.cfg.docking_mode == 'simplified':
                clear_service_occupancy(self.docks, name, (xy[0], xy[1], a.body.yaw), release_distance=0.65)
            else:
                self.docks.clear_departed(name, xy, a.target)
            if a.leg == 'PICKUP':
                self.manager.confirm_pickup(name)
                self._sync_station_outages()
                self.task_times[a.task_id]['pickup'] = self.t
                self.emit('pickup_confirmed', agv=name, task=a.task_id, bay=a.target, product=task.product_id)
                self.send_goal(a, 'DELIVERY', a.docks[1])
                return
            task = self.manager.confirm_delivery(name, a.task_id)
        self.task_times[task.task_id]['delivery'] = self.t
        self.last_product_task[task.product_id] = task.task_id
        product = self.factory.products[task.product_id]
        self.emit('delivery_confirmed', agv=name, task=task.task_id, bay=a.target, product=product.product_id,
                  product_state=product.state)
        if product.state in TERMINAL:
            self.completed_at[product.product_id] = self.t
            self.active_product_ids.pop(product.product_id, None)
        self.emit('task_completed', agv=name, task=task.task_id, product=product.product_id)
        a.tasks_done += 1
        arrival = a.target
        a.task_id, a.docks, a.leg, a.target, a.stage, a.phase = None, (), None, None, 'WAITING', 'NONE'
        a.dest_node = None
        a.t_task_assigned = None
        a.available_since = self.t
        self.emit('robot_available', agv=name, at=arrival)
        if not self._start_from_queue(a):
            self.dispatch(preferred=a, trigger='robot_available')

    def navigation_failed(self, a, reason, category='action'):
        a.failures += 1
        a.recovery_reason = reason
        self.metrics.retries[a.name] += 1
        if a.leg == 'PARK' and (a.failures > self.cfg.retries or category == 'invalid_goal'):
            self._abandon_park(a, reason)
            return
        if (a.failures > self.cfg.retries and category != 'invalid_goal' and self.cfg.recovery
                and a.recovery_rounds < self.cfg.recovery_rounds):
            # F3 runner side: a bounded recovery round (longer backoff, then a costmap-aware replan) instead of
            # UNRESOLVED at the first exhausted retry budget. Never unbounded: recovery_rounds per leg.
            a.recovery_rounds += 1
            a.failures = 1
            a.stage = 'RETRY'
            a.retry_at = self.t + self.cfg.recovery_backoff * a.recovery_rounds
            self.metrics.recoveries[a.name] += 1
            self.emit('retry', agv=a.name, task=a.task_id, reason=reason, attempt=a.failures,
                      retry_at=a.retry_at, recovery_round=a.recovery_rounds)
            return
        if (a.failures > self.cfg.retries and category != 'invalid_goal' and self.cfg.recovery
                and a.leg == 'PICKUP' and a.task_id is not None):
            self._requeue_before_pickup(a, reason)
            return
        if a.failures > self.cfg.retries or category == 'invalid_goal':
            a.stage = 'UNRESOLVED'
            a.phase = 'NONE'
            self.emit('unresolved', agv=a.name, task=a.task_id, leg=a.leg, target=a.target, reason=reason)
            return
        a.stage = 'RETRY'
        a.retry_at = self.t + self.cfg.retry_backoff * min(max(1, a.failures), 3)
        self.emit('retry', agv=a.name, task=a.task_id, reason=reason, attempt=a.failures, retry_at=a.retry_at)

    def _requeue_before_pickup(self, a, reason):
        """Recovery exhausted before the product was picked up: the task returns to PENDING (TaskManager
        .retry_before_pickup), its dock pair is released, and the empty robot is relocated to a free Home when a
        route exists (else it stays, explicitly UNRESOLVED without a task)."""
        tid = a.task_id
        a.nav_stuck_xy = (a.body.x, a.body.y)
        with self._quiet():
            self.manager.retry_before_pickup(a.name)
        self.docks.release(tid)
        self.metrics.requeued[a.name] += 1
        self.emit('unresolved', agv=a.name, task=tid, leg='PICKUP', target=a.target, reason=reason,
                  recovery='task_requeued')
        a.task_id, a.docks, a.leg, a.target, a.dest_node, a.queue = None, (), None, None, None, []
        a.failures, a.recovery_rounds, a.retry_at = 0, 0, None
        a.failed_maneuver = None    # the failed bay manoeuvre belonged to the requeued leg (stale value crashed a
                                    # later PARK retry: RETREAT_BAY on a Home, which has no approach)
        a.goal_active, a.phase, a.stage = False, 'NONE', 'WAITING'
        a.available_since = self.t
        if not self._relocate(a):
            a.stage = 'UNRESOLVED'
            self.emit('unresolved', agv=a.name, task=None, leg='RELOCATE', target=None, reason='no_free_home_route')
        self.dispatch(trigger='task_available')

    def _relocate(self, a):
        n = a.name
        for home in self._free_homes(a)[:1]:
            pid = f'{PARK_PREFIX}{n}:{self.t:.2f}'
            self.docks.held[home] = pid
            self.docks.by_task[pid] = (home,)
            self.docks.owners[pid] = n
            a.park_id = pid
            self.emit('park_started', agv=n, bay=home, from_bay=a.inside or None, reason='relocate')
            self.send_goal(a, 'PARK', home)
            a.stage = 'PARKING'
            return True
        return False

    def recover(self, a):
        a.stage = 'PARKING' if a.leg == 'PARK' else a.leg
        fm, a.failed_maneuver = a.failed_maneuver, None
        a.retry_at = None
        if fm == 'EXIT' and a.inside:          # runner RESUME_EXIT: finish backing out (remaining distance)
            self._settle(a, 'EXIT')
            return
        if fm in ('ENTER', 'RETREAT_BAY'):    # runner RETREAT: back out to the approach, then approach again
            self._settle(a, 'RETREAT_BAY')
            return
        a.retry_at = None
        self.start_route(a, purpose='retry')

    # ------------------------------------------------------------------ CM-lock escape (F3 runner side)
    def _in_bay(self, xy):
        for bay in self.layout.bays.values():
            if math.dist(xy, (bay['x'], bay['y'])) < 0.55:
                return True
        return False

    def lock_escape_tick(self):
        """A robot CM-stopped for lock_escape_t s by a specific peer: that peer (else the stopped robot) makes one short
        straight move away (BackUp first: the only motion the straight_reverse stop polygon permits at close range).
        Sweep map-free, >= PHYS_CLEAR from every other robot, away from the partner, never in/into a bay. A robot with
        an active goal has it cancelled and retried normally afterwards. Bounded per robot."""
        P_ = cr.Params()
        for n, a in sorted(self.agvs.items()):
            b = a.body
            if a.cm_action != 1 or a.cm_since is None or self.t - a.cm_since < self.cfg.lock_escape_t:
                continue
            if abs(b.v) > 0.01:
                continue
            lockers = []
            for m, o in sorted(self.agvs.items()):
                if m == n or math.dist(b.xy, o.body.xy) > 1.0:
                    continue
                act, _, _ = self.cm.evaluate((b.x, b.y, b.yaw), b.v_cmd, b.w_cmd, [(o.body.x, o.body.y, o.body.yaw)])
                if act == 1:
                    lockers.append(o)
            if len(lockers) != 1:
                continue
            o = lockers[0]
            for e, away in ((o, a), (a, o)):
                if self._try_escape(e, away, P_):
                    break

    def _try_escape(self, e, away, P_):
        if e.stage == OFFLINE:
            return False
        if self.final_parking is not None and e.name in self.final_parking.parked:
            return False
        b = e.body
        if e.phase in ('ENTER', 'EXIT', 'RETREAT_BAY', 'ESCAPE', 'SETTLE') or e.inside or e.retreat is not None:
            return False
        if self._in_bay(b.xy) or abs(b.v) > 0.01:
            return False
        e.escapes = [t for t in e.escapes if self.t - t < self.cfg.lock_escape_window]
        if len(e.escapes) >= self.cfg.lock_escape_max:
            return False
        others = [o for o in self.agvs.values() if o is not e and o is not away]
        q = away.body.xy
        for sign in (-1.0, 1.0):
            ux, uy = sign * math.cos(b.yaw), sign * math.sin(b.yaw)
            if ux * (q[0] - b.x) + uy * (q[1] - b.y) >= 0.0:
                continue                                   # would not move away from the partner
            act, _, _ = self.cm.evaluate((b.x, b.y, b.yaw), sign * 0.08, 0.0,
                                         [(o.body.x, o.body.y, o.body.yaw) for o in self.agvs.values() if o is not e])
            if act == 1:
                continue                                   # the Collision Monitor would not let it move
            for d in P_.RETREAT_D:
                pts = [(b.x + ux * d * k / 8, b.y + uy * d * k / 8) for k in range(1, 9)]
                if any(self.layout.geo.clearance(x, y) < 0.31 for x, y in pts):
                    continue
                if any(math.dist(pt, o.body.xy) < self._clear(P_) for pt in pts for o in others):
                    continue
                if self._in_bay(pts[-1]):
                    continue
                if self.pol['escape_path_check']:
                    hit = self._escape_enters_path(e, pts)
                    if hit is not None:
                        self.metrics.escape_rejects[e.name] += 1
                        key = (e.name, away.name, sign * d, hit)
                        if self._esc_log.get(key, -1e9) < self.t - 10.0:     # one event per candidate per 10 s
                            self._esc_log[key] = self.t
                            self.emit('lcr_event', event='escape_rejected', robot=e.name, partner=away.name,
                                      d=round(sign * d, 2), why=f'enters_path_of_{hit}')
                        continue
                self._start_escape(e, sign * d, away)
                return True
        return False

    ESCAPE_PATH_L = 1.5     # = Params.CYCLE_PATH_L: the immediate path a goal robot is about to drive

    def _clear(self, P_):
        """Physical clearance of escape checks: PHYS_CLEAR (historical) or the CM stop reach (H1b)."""
        return CM_CLEAR if self.pol['lcr_cm_clearance'] else P_.PHYS_CLEAR

    def _escape_enters_path(self, e, pts):
        """E1: name of a goal robot (partner included) whose next ESCAPE_PATH_L m of plan the escape sweep would enter:
        a sweep sample closer than PHYS_CLEAR to that path AND closer than the robot is now (an escape may leave a
        path it already stands on, never move onto or along one). The end pose is a sweep sample, so the configuration
        left behind is checked too. None if the sweep keeps clear."""
        P_ = cr.Params()
        b = e.body
        for n, o in sorted(self.agvs.items()):
            if o is e or not o.goal_active or o.phase != 'ROUTE' or o.body.path is None:
                continue
            ob = o.body
            path = _truncate(ob.path.remaining(ob.s, (ob.x, ob.y)), self.ESCAPE_PATH_L)
            if len(path) < 2:
                continue
            d0 = min(_seg_dist((b.x, b.y), u, v) for u, v in zip(path, path[1:]))
            lim = min(self._clear(P_), d0) - 0.02
            if any(min(_seg_dist(q, u, v) for u, v in zip(path, path[1:])) < lim for q in pts):
                return n
        return None

    def _exit_blocker(self, a):
        """K2: name of a robot the emulated Collision Monitor would stop a's bay EXIT (BackUp to the approach pose)
        for, else None. Checked against every other robot's CURRENT hull at every 0.05 m sweep sample (exactly the
        straight_reverse polygon the CM will apply), and against the poses a moving goal robot passes before it could
        stop or that is FREE and about to move (next max(stop distance, ESCAPE_PATH_L) m of its plan): such a robot
        is let through first; robots further away are left to F1 (they yield). Waiting inside the bay blocks nobody's
        motion."""
        P_ = cr.Params()
        b = a.body
        bay = self.docks.get(a.inside)
        ap = bay['approach']
        dist = math.dist((b.x, b.y), (ap['x'], ap['y']))
        c, s_ = math.cos(b.yaw), math.sin(b.yaw)
        n_s = max(1, int(math.ceil(dist / 0.05)))
        poses = [(b.x - c * dist * k / n_s, b.y - s_ * dist * k / n_s, b.yaw) for k in range(n_s + 1)]
        for n, o in sorted(self.agvs.items()):
            if o is a or math.dist(b.xy, o.body.xy) > dist + 1.6:
                continue
            ob = o.body
            cand = [(ob.x, ob.y, ob.yaw)]
            v = abs(ob.v)
            free = self.lcr is None or self.lcr.mode(n) == 'FREE'
            if (o.goal_active and o.phase == 'ROUTE' and ob.path is not None and not o.paused and free):
                # a FREE robot that is moving OR about to move (resume, goal start): its next EXIT_LOOKAHEAD m of plan
                # (the E1 look-ahead), at least its stopping distance.
                d_stop = v * P_.T_LAT + v * v / (2 * P_.A_DEC) + P_.STOP_MARGIN
                pts = _truncate(ob.path.remaining(ob.s, (ob.x, ob.y)), max(d_stop, self.ESCAPE_PATH_L))
                for u, w_ in zip(pts, pts[1:]):
                    yaw = math.atan2(w_[1] - u[1], w_[0] - u[0])
                    seg = math.dist(u, w_)
                    for k in range(1, max(1, int(seg / 0.05)) + 1):
                        f = k / max(1, int(seg / 0.05))
                        cand.append((u[0] + f * (w_[0] - u[0]), u[1] + f * (w_[1] - u[1]), yaw))
            for q in cand:
                for pz in poses:
                    if self.cm.evaluate(pz, -0.08, 0.0, [q])[0] == 1:
                        return n
        return None

    REENTER_MAX = 2        # K3: re-entries per bay stay (each one follows a failed / blocked exit)

    def _try_reenter(self, a, blk):
        """K3: a is part-way out of its bay (> 0.10 m from the bay pose) and its exit is gated by blk, which the
        Collision Monitor keeps stopped (stationary, CM STOP) - typically BECAUSE of a: a circular wait K2 alone
        cannot break. a drives straight forward back to its bay pose (DriveOnHeading; the bay is a's own, so its
        interior is free), which releases blk; the exit then restarts through the K2 gate. Only if the emulated CM
        would let a drive forward there; at most REENTER_MAX per bay stay. True if started."""
        o = self.agvs[blk]
        b = a.body
        bay = self.docks.get(a.inside)
        d = math.dist((b.x, b.y), (bay['x'], bay['y']))
        if d < 0.10 or a.reentries >= self.REENTER_MAX or o.cm_action != 1 or abs(o.body.v) > 0.01:
            return False
        if self.cm.evaluate((b.x, b.y, b.yaw), 0.08, 0.0,
                            [(q.body.x, q.body.y, q.body.yaw) for q in self.agvs.values() if q is not a])[0] == 1:
            return False                               # the CM would not let it move forward
        a.reentries += 1
        a.reenter = True
        a.next_phase = None
        a.maneuver_t = self.t
        b.straight, a.behavior = (b.x, b.y, b.yaw, d, self.limits.dock_speed), 'drive_on_heading'
        b.straight_s, b.path = 0.0, None
        a.phase = 'ENTER'
        self.metrics.reentries[a.name] += 1
        self.emit('docking_started', agv=a.name, bay=a.inside, maneuver='REENTER', task=a.task_id, blocker=blk)
        return True

    def _start_escape(self, e, dist, away):
        b = e.body
        had_goal = e.phase == 'ROUTE' and e.goal_active
        if had_goal:                         # cancel the goal (LCR sees goal_ended); normal retry afterwards
            e.goal_active, b.path = False, None
            self._close_leg(e, 'lock_escape')
            if self.lcr is not None and self.lcr.mode(e.name) == 'RETREATING':
                pass
            e.failures += 1
            e.recovery_reason = 'cm_lock_escape'
            e.stage = 'RETRY'
            e.retry_at = self.t + abs(dist) / 0.08 + 3.0
            self.metrics.retries[e.name] += 1
        e.escapes.append(self.t)
        e.paused = False
        e.maneuver_t = self.t
        b.straight, b.straight_s = (b.x, b.y, b.yaw, dist, 0.08), 0.0
        e.behavior = 'backup' if dist < 0 else 'drive_on_heading'
        e.phase = 'ESCAPE'
        self.metrics.escapes[e.name] += 1
        self.emit('lcr_event', event='lock_escape', robot=e.name, partner=away.name, d=round(dist, 2),
                  had_goal=had_goal, stage=e.stage)

    # ------------------------------------------------------------------ parking (extension, documented)
    def _park_candidates(self):
        return self.layout.homes

    def _free_homes(self, a):
        """Park / relocation targets in preference order. The robot's OWN Home (its spawn pose) needs only that Home
        free: the spawn configuration itself has every Home occupied side by side. Other Homes must also pass the
        DockingManager neighbour-conflict rule."""
        n, d = a.name, self.docks
        out = []
        h = a.home
        if (h is not None and h not in d.inaccessible and d.occupied.get(h) in (None, n) and h not in d.held
                and d.approaches.get(h) in (None, n)):
            out.append(h)
        others = [x for x in self._park_candidates() if x != h and not d.blockers(x, n) and x not in d.held]
        out += sorted(others, key=lambda x: (self.travel_estimate(n, x), x))
        return out

    def park_tick(self):
        """Idle AGVs inside a bay they no longer need return to a free Home (park_policy 'terminal': Dispatch /
        Rejected bays, where nothing is ever picked up; 'all': any non-Home bay). The runner has no such behaviour
        (robots stay in their last bay), which deadlocks once idle robots fill every terminal bay (> 6 AGVs)."""
        pol = self.cfg.park_policy
        if pol == 'none' or self.production_finished():
            return
        for n, a in sorted(self.agvs.items()):
            if not self.move_budget():
                break
            if (a.stage not in AVAILABLE or a.task_id or a.queue or not a.inside or a.phase != 'NONE'
                    or self.manager.agvs[n] is not None):
                continue
            area = area_of(a.inside)
            if area == 'Home' or (pol == 'terminal' and area not in ('Dispatch', 'Rejected')):
                continue
            if self.t - (a.available_since if a.available_since is not None else self.t) < self.cfg.park_delay:
                continue
            free = self._free_homes(a)
            if not free:
                continue
            home = free[0]
            pid = f'{PARK_PREFIX}{n}:{self.t:.2f}'
            # same bookkeeping as DockingManager.reserve for a single-bay 'task' (no factory task involved)
            self.docks.held[home] = pid
            self.docks.by_task[pid] = (home,)
            self.docks.owners[pid] = n
            a.park_id = pid
            self.emit('park_started', agv=n, bay=home, from_bay=a.inside)
            self.send_goal(a, 'PARK', home)
            a.stage = 'PARKING'

    def _complete_park(self, a):
        parking = self.final_parking
        if parking is not None and not parking.at_pose(a, a.target, at_rest=self.park_arrival_at_rest):
            self._abandon_park(a, 'arrival outside Home pose tolerance')
            return
        try:
            occupied = self.docks.occupy(a.park_id, a.target, a.name)
        except RuntimeError:
            if parking is None:
                raise
            occupied = False
        if not occupied:
            self.abort(f'Invalid park ownership: {a.name} {a.target}',
                       outcome='parking_failed' if parking is not None else 'unrecoverable')
            return
        if self.cfg.docking_mode == 'simplified':
            clear_service_occupancy(self.docks, a.name, (a.body.x, a.body.y, a.body.yaw), release_distance=0.65)
        else:
            self.docks.clear_departed(a.name, (a.body.x, a.body.y), a.target)
        self.emit('park_finished', agv=a.name, bay=a.target)
        self._end_park(a)

    def _abandon_park(self, a, reason):
        if self.final_parking is not None:
            self.final_parking.attempt_failed(a, reason)
        if a.park_id in self.docks.by_task:
            try:
                if self.final_parking is not None and self.docks.owners.get(a.park_id) != a.name:
                    raise RuntimeError('reservation owner changed')
                self.docks.release(a.park_id)
            except RuntimeError as exc:
                if self.final_parking is None:
                    raise
                self.abort(f'Invalid park ownership: {a.name} {a.target} ({exc})', outcome='parking_failed')
                return
        self.emit('park_finished', agv=a.name, bay=a.target, failed=reason)
        a.nav_stuck_xy = (a.body.x, a.body.y)
        self._end_park(a)

    def _end_park(self, a):
        a.park_id, a.leg, a.target, a.stage, a.phase, a.dest_node = None, None, None, 'WAITING', 'NONE', None
        a.goal_active = False
        a.available_since = self.t
        self.emit('robot_available', agv=a.name, at=a.inside or None)
        self.dispatch(preferred=a, trigger='robot_available')

    # ------------------------------------------------------------------ allocation
    def _nav_blocked(self, a):
        """T1: True while a robot whose last leg failed for good (task requeued before pickup, or relocation abandoned)
        has not moved STUCK_MOVE since AND another robot still stands within 1 m (the blocking configuration persists).
        Such a robot is not offered new tasks (they would be cancelled in place again and taken from mobile robots);
        it becomes assignable again as soon as its neighbourhood clears or it has moved."""
        if not self.pol['skip_stuck_assign'] or a.nav_stuck_xy is None:
            return False
        b = a.body
        if math.dist((b.x, b.y), a.nav_stuck_xy) >= cr.Params().STUCK_MOVE:
            a.nav_stuck_xy = None
            return False
        return any(o is not a and math.dist((b.x, b.y), (o.body.x, o.body.y)) < 1.0 for o in self.agvs.values())

    def move_budget(self):
        active = sum(a.stage not in (*AVAILABLE, 'UNRESOLVED', OFFLINE) for a in self.agvs.values())
        return max(0, self.max_moving - active)

    def layout_bays(self):
        if getattr(self, '_bays', None) is None:
            out = {}
            for bay in sorted(self.layout.station_node):
                out.setdefault(area_of(bay), []).append(bay)
            self._bays = {k: tuple(v) for k, v in out.items()}
        return self._bays

    def allocation_view(self, trigger='external'):
        return AllocationView(self, trigger, [a.name for a in self.agvs.values() if a.stage in AVAILABLE
                                              and not self._nav_blocked(a)])

    def _reserve(self, task_id, agv_id):
        task = self.manager.tasks.get(task_id)
        if task is None or task.state != 'PENDING' or task_id not in self.manager.pending:
            return None
        a = self.agvs[agv_id]
        if a.stage == OFFLINE:
            return None
        dest = self.factory.destination_candidates(task.product_id)
        reachable = None
        if self.fleet_failure is not None:
            if a.inside in self.docks.inaccessible:
                return None
            starts = ((self.layout.station_node[a.inside],) if a.inside else
                      tuple(n for n, _ in self._start_candidates(a)))
            def reachable(pickup, delivery):
                return (any(self._can_reach(n, pickup) for n in starts)
                        and self._can_reach(self.layout.station_node[pickup], delivery))
        return self.docks.reserve(task, a.body.xy, agv_id, destinations=dest, reachable=reachable)

    def _can_reach(self, start, bay):
        key = (start, frozenset(self.blocked))
        if key not in self._failure_distances:
            self._failure_distances[key] = self.graph.shortest_path(
                start, banned_edges=[self.graph.edge_index[e] for e in self.blocked])
        goal = self.graph.node(self.layout.station_node[bay]).id
        return math.isfinite(self._failure_distances[key][self.graph.node_index[goal]])

    def _commit(self, a, task_id, pair, source):
        try:
            destination = pair[1] if pair[1] in self.factory.stations else None
            with self._quiet():
                self.manager.assign_task(a.name, task_id, destination=destination)
        except Exception:
            self.docks.release(task_id)
            raise
        a.task_id, a.docks = task_id, pair
        a.t_task_assigned = self.t
        self.task_times.setdefault(task_id, {}).update(assigned=self.t, pickup_bay=pair[0], delivery_bay=pair[1])
        self.emit('task_assigned', agv=a.name, task=task_id, pickup=pair[0], delivery=pair[1], source=source)
        failure = self.fleet_failure
        if failure is not None and task_id in failure.recoverable:
            self.emit('task_reassigned', agv=a.name, task=task_id, reason='fleet_failure')
        self.send_goal(a, 'PICKUP', pair[0])

    def _start_from_queue(self, a):
        if a.queue and not self.move_budget():
            return True
        while a.queue:
            tid = a.queue[0]
            task = self.manager.tasks.get(tid)
            if task is None or task.state != 'PENDING' or tid not in self.manager.pending:
                a.queue.pop(0)
                self.emit('plan_invalidated', agv=a.name, task=tid, reason='task_no_longer_pending')
                continue
            pair = self._reserve(tid, a.name)
            if pair is None:
                if a.queue_since is None:
                    a.queue_since = self.t
                if self.t - a.queue_since > self.cfg.queue_timeout:
                    self.emit('plan_invalidated', agv=a.name, task=tid, reason='queue_timeout', queue=list(a.queue))
                    a.queue.clear()
                    a.queue_since = None
                return bool(a.queue)
            a.queue.pop(0)
            a.queue_since = None
            self.queued_starts += 1
            self._commit(a, tid, pair, 'queue')
            return True
        return False

    def request_allocation(self, reason='external'):
        """Re-evaluate candidates and commitments synchronously at the current simulation time."""
        self.dispatch(trigger=reason, replan=True)

    def dispatch(self, preferred=None, trigger='tick', *, replan=False):
        if self.finished or self.final_parking is not None:
            return
        robots = sorted(self.agvs.values(), key=lambda r: r.name)
        if preferred is not None:
            robots.remove(preferred)
            robots.insert(0, preferred)
        for r in robots:  # AGVs with an allocator-planned sequence start it first
            if (not replan and r.stage in AVAILABLE and self.manager.agvs[r.name] is None and r.queue
                    and not self._nav_blocked(r)):
                self._start_from_queue(r)
        available = [r.name for r in robots if r.stage in AVAILABLE and self.manager.agvs[r.name] is None
                     and not self._nav_blocked(r)
                     and (replan or not r.queue)]
        if not replan and (not self.manager.pending or not available):
            return
        view = AllocationView(self, trigger, available, reserve_enabled=True)
        t0 = time.perf_counter()
        committed = rejected = updates = 0
        proposals = set()
        try:
            decisions = self.allocator.allocate(view)
            dt_alloc = time.perf_counter() - t0
            self.metrics.perf['allocator'] += dt_alloc
            if getattr(self.allocator, 'atomic_plans', False):
                # negotiated plans are exchanged atomically: a task moving between two AGVs that both receive a new
                # sequence in this call is first removed from the old owner's (uncommitted) queue
                deciding = {asg.agv_id for asg in decisions}
                for asg in decisions:
                    moved = set(asg.task_ids)
                    for peer in robots:
                        if peer.name != asg.agv_id and peer.name in deciding and moved & set(peer.queue):
                            peer.queue = [tid for tid in peer.queue if tid not in moved]
            for asg in decisions:
                a = self.agvs.get(asg.agv_id)
                seq = list(asg.task_ids)
                if (a is None or a.stage in ('UNRESOLVED', OFFLINE) or a.name in proposals
                        or len(seq) != len(set(seq)) or self._nav_blocked(a)):
                    rejected += 1
                    continue
                proposals.add(a.name)
                queued_elsewhere = {tid for peer in robots if peer is not a for tid in peer.queue}
                if set(seq) & queued_elsewhere or any(tid not in self.manager.pending for tid in seq):
                    rejected += 1
                    continue
                busy = a.stage not in AVAILABLE or self.manager.agvs[a.name] is not None
                if seq and not busy and self.move_budget():
                    first = seq[0]
                    tent = view.tentative.get(first)
                    pair = tent[1] if tent and tent[0] == a.name else None
                    if tent is None:
                        pair = self._reserve(first, a.name)
                    if pair is None:
                        rejected += 1
                        continue
                    view.tentative.pop(first, None)
                    a.queue = [tid for tid in a.queue if tid != first]
                    self._commit(a, first, pair, asg.meta.get('policy', self.allocator.name))
                    seq = seq[1:]
                    committed += 1
                queue = seq if asg.replace_queue else list(dict.fromkeys(a.queue + seq))
                if a.queue != queue:
                    a.queue, a.queue_since = queue, None
                    self.emit('plan_updated', agv=a.name, tasks=list(queue), policy=self.allocator.name)
                    updates += 1
        finally:
            for tid in list(view.tentative):
                view.release(tid)
        self.metrics.alloc_calls.append({'t': self.t, 'trigger': trigger, 'compute_s': dt_alloc,
                                         'decisions': len(decisions), 'committed': committed, 'rejected': rejected, 'updates': updates})
        pending = set(self.manager.pending)
        blocked = {t.task_id for t in view.pending if t.task_id in pending} if available else set()
        self.dock_waiting = (self.dock_waiting & pending) | blocked
        if replan:
            for a in robots:
                if a.stage in AVAILABLE and self.manager.agvs[a.name] is None and not self._nav_blocked(a):
                    self._start_from_queue(a)

    # ------------------------------------------------------------------ factory tick (runner tick)
    def generation_finished(self):
        if self.continuous is not None:
            return self.continuous.generation_finished() and not self.events_due and not self.orders
        return self.production.boundary(self.factory.time, self.generated_base) and not self.events_due and not self.orders

    def task_priority(self, task):
        return self.task_priorities.get(task.task_id, self.product_priorities.get(task.product_id, 0))

    def _sync_station_outages(self):
        for sid in sorted(self.station_outages):
            station = self.factory.stations[sid]
            if station.state == 'AVAILABLE':
                station.state = 'UNAVAILABLE'
                self.emit('station_unavailable', station=sid)

    def _apply_scenario_events(self):
        while self.events_due and self.events_due[0]['at'] <= self.t:
            event = self.events_due.popleft()
            kind = event['kind']
            if kind == 'order':
                self.orders.append((event, event.get('count', 1)))
                self.emit('order_received', variant=event['variant'], count=event.get('count', 1),
                          priority=event.get('priority', 0))
            elif kind == 'priority':
                task, product = event.get('task'), event.get('product')
                if task:
                    applied = task in self.manager.pending
                    if applied:
                        self.task_priorities[task] = event['priority']
                else:
                    applied = product in self.active_product_ids
                    if applied:
                        self.product_priorities[product] = event['priority']
                self.emit('priority_changed', task=task, product=product, priority=event['priority'], applied=applied)
            elif kind == 'station_unavailable':
                sid = event['station']
                self.station_outages.add(sid)
                self.emit('station_outage_requested', station=sid, state=self.factory.stations[sid].state)
            elif kind == 'station_restored':
                sid = event['station']
                state = self.factory.stations[sid]
                active = state.state == 'UNAVAILABLE'
                self.station_outages.discard(sid)
                if active:
                    state.state = 'AVAILABLE'
                self.emit('station_restored', station=sid, was_unavailable=active)
            elif kind == 'warehouse_unavailable':
                self.emit('warehouse_unavailable', was_unavailable=self.warehouse_closed)
                self.warehouse_closed = True
            elif kind == 'warehouse_restored':
                self.emit('warehouse_restored', was_unavailable=self.warehouse_closed)
                self.warehouse_closed = False
        self._sync_station_outages()

    def admission_blocked(self):
        return (len(self.active_product_ids) >= self.cfg.max_in_system
                or bool(self.cfg.max_pending_tasks and len(self.manager.pending) >= self.cfg.max_pending_tasks)
                or self.warehouse_closed)

    def production_finished(self):
        f, m, d = self.factory, self.manager, self.docks
        retired = self.continuous.retired if self.continuous is not None else ()   # saturated: unused stock
        return (self.generation_finished() and not self.active_product_ids
                and all(p.state in (*TERMINAL, STRANDED) or p.product_id in retired for p in f.products.values())
                and all(s.state in ('AVAILABLE', 'UNAVAILABLE') for s in f.stations.values())
                and all(not p.station_id and not p.reserved_station_id for p in f.products.values())
                and all(s.product_id is None and s.finish_at is None for s in f.stations.values())
                and not m.pending and not m.active_products
                and all(t.state in ('COMPLETED', STRANDED) for t in m.tasks.values())
                and all(v is None for v in m.agvs.values())
                and all((r.stage in (*AVAILABLE, OFFLINE, 'PARKING')
                         or (self.cfg.final_return_home and r.stage == 'RETRY' and r.leg == 'PARK')) and not r.task_id
                        for r in self.agvs.values())
                and not [k for k in d.by_task if not str(k).startswith(PARK_PREFIX)]
                and not [k for k in d.held.values() if not str(k).startswith(PARK_PREFIX)])

    def spawn_products(self):
        if self.continuous is not None:
            if self.orders and not self.admission_blocked():     # scheduled scenario orders keep their own queue
                order, remaining = self.orders[0]
                self._create_product(order['variant'], order.get('quality', 'OK'), order.get('priority', 0))
                if remaining == 1:
                    self.orders.popleft()
                else:
                    self.orders[0] = (order, remaining - 1)
            self.continuous.tick()
            return
        stopped = self.production.boundary(self.factory.time, self.generated_base)
        if self.admission_blocked():
            return
        if self.orders:
            order, remaining = self.orders[0]
            self._create_product(order['variant'], order.get('quality', 'OK'), order.get('priority', 0))
            if remaining == 1:
                self.orders.popleft()
            else:
                self.orders[0] = (order, remaining - 1)
        if stopped or self.factory.time < self.next_product_time or self.admission_blocked():
            return
        variant, quality = self.production.product(self.generated_base)
        self._create_product(variant, quality)
        self.generated_base += 1
        jitter = self.arrivals.uniform(-self.cfg.arrival_jitter, self.cfg.arrival_jitter) if self.cfg.arrival_jitter else 0
        self.next_product_time = self.factory.time + self.cfg.interval + jitter
        self.generation_finished()

    def _create_product(self, variant, quality, priority=0, order=None):
        with self._quiet():
            pid = self.factory.create_product(variant, quality)
        self.created_at[pid] = self.factory.time
        self.active_product_ids[pid] = self.factory.products[pid]
        if priority:
            self.product_priorities[pid] = priority
        self.created += 1
        if order is None:
            self.emit('product_created', product=pid, variant=variant, quality=quality)
        else:
            self.emit('product_created', product=pid, variant=variant, quality=quality, order=order)
        return pid

    def check_resource_stall(self):
        retired = self.continuous.retired if self.continuous is not None else ()
        ready = [p for p in self.factory.products.values() if p.state == 'READY_FOR_PICKUP'
                 and p.product_id not in retired]
        unresolved = [r for r in self.agvs.values() if r.stage == 'UNRESOLVED']
        processing = any(s.state == 'PROCESSING' for s in self.factory.stations.values())
        if (unresolved and all(r.stage in (*AVAILABLE, OFFLINE, 'UNRESOLVED') for r in self.agvs.values())
                and not processing and (self.generation_finished() or self.admission_blocked()
                                        or len(unresolved) == len(self.agvs))):
            self.abort('unresolved_navigation: ' + '; '.join(f'{r.name} {r.task_id}: {r.recovery_reason}'
                                                             for r in unresolved))
            return
        restoring = any(e['kind'] == 'station_restored' and e['station'] in self.station_outages
                        and any(p.next_area == self.factory.stations[e['station']].area for p in ready)
                        for e in self.events_due)
        if (not ready or restoring or any(r.stage not in (*AVAILABLE, OFFLINE) for r in self.agvs.values()) or processing
                or (not self.generation_finished() and not self.admission_blocked())):
            self.resource_stall_since = None
            return
        if self.resource_stall_since is None:
            self.resource_stall_since = self.factory.time
        elif self.factory.time - self.resource_stall_since >= RESOURCE_STALL_S:
            self.abort('resource_stall: ' + ', '.join(f'{p.product_id} {p.location} -> {p.next_area}' for p in ready)
                       + f'; occupied={self.docks.occupied}, reserved={self.docks.held}, '
                         f'approaches={self.docks.approaches}', outcome='resource_stall')

    def factory_tick(self):
        if self.final_parking is not None:
            if self.cfg.lock_escape and self.cm is not None:
                self.lock_escape_tick()
            self.final_parking.tick()
            return
        dt = self.t - self.factory.time
        if dt > 0:
            for station in self.factory.stations.values():
                if station.state == 'PROCESSING':
                    self.metrics.station_busy[station.station_id] += min(dt, station.finish_at - self.factory.time)
            with self._quiet():
                self.factory.advance_time(dt)
        for p in self.factory.products.values():
            n0 = self._hist_len.get(p.product_id, 0)
            for h in p.history[n0:]:
                if h['event'] == 'processing_finished':
                    self.emit('processing_finished', product=p.product_id, station=h['station'],
                              next_area=h['next_area'])
            self._hist_len[p.product_id] = len(p.history)
        self._apply_scenario_events()
        self.spawn_products()
        if self.continuous is not None and self.continuous.end_check():
            return
        self.park_tick()
        if self.cfg.lock_escape and self.cm is not None:
            self.lock_escape_tick()
        if (self.production.stopped_at is not None and self.production.drain_timeout
                and self.factory.time - self.production.stopped_at >= self.production.drain_timeout
                and not self.production_finished()):
            self.abort('drain_timeout', outcome='timeout')
            return
        candidates = (self.active_product_ids.values()
                      if self.production.mode == 'continuous' or self.continuous is not None else None)
        if self.warehouse_closed:       # existing Warehouse tasks drain; no new pickups from a closed Warehouse
            candidates = [p for p in (self.factory.products.values() if candidates is None else candidates)
                          if p.location != 'Warehouse']
        with self._quiet():
            new = self.manager.discover_tasks(self.cfg.max_pending_tasks, candidates)
        for tid in new:
            self.task_times[tid] = {'created': self.t}
            t = self.manager.tasks[tid]
            self.emit('task_available', task=tid, product=t.product_id, pickup=t.pickup, destination=t.destination)
        self.dispatch(trigger='task_available' if new else 'tick')
        if not self.production_finished():
            self.check_resource_stall()
            return
        self.production_completed_at = self.t
        if self.continuous is not None:
            self.continuous.on_production_finished()
        if self.cfg.final_return_home:
            self.emit('production_completed', makespan_s=max(self.completed_at.values(), default=None))
            self.final_parking = FinalParking(self)
            self.emit('final_parking_started', homes=self.final_parking.parked)
            self.final_parking.tick()
        else:
            self._finish('production_finished')

    # ------------------------------------------------------------------ LCR / detours
    def lcr_tick(self):
        cmds, _ = self.lcr.step(self.t, self.agvs)
        for c in cmds:
            kind, n = c['cmd'], c.get('robot')
            if kind == 'event':
                ev = c['event']
                self.emit('lcr_event', **ev)
                name = ev.get('event')
                if name == 'yield':
                    self.emit('conflict_detected', kind='yield', yielder=ev.get('yielder'), priority=ev.get('priority'))
                    self.emit('yield_started', agv=ev.get('yielder'), priority=ev.get('priority'))
                elif name in ('no_safe_stop', 'cm_lock', 'maneuver_pass'):
                    self.emit('conflict_detected', kind=name, pair=ev.get('pair') or [ev.get('a'), ev.get('b')])
                elif name == 'resumed':
                    self.emit('resumed', agv=ev.get('robot'))
                continue
            a = self.agvs[n]
            if kind == 'pause':
                self.lcr.arb.on_pause_result(n, True)
                self._later(self.cfg.pause_latency, 'pause', n)
            elif kind == 'resume':
                self.lcr.arb.on_resume_result(n, True)
                self._later(self.cfg.resume_latency, 'resume', n)
            elif kind == 'cancel_goal':
                if not any(d[2] == 'cancel' and d[3] == n for d in self.delayed):
                    self._later(self.cfg.cancel_latency, 'cancel', n, goal_id=c.get('goal_id'))
            elif kind == 'retreat':
                self._start_retreat(a, c['d'], c['speed'])
            elif kind == 'cancel_retreat':
                self._end_retreat(a, False)
            elif kind == 'bypass_query':
                self._later(self.cfg.bypass_latency, 'bypass', n, around=c['around'])

    def _start_retreat(self, a, d, speed):
        b = a.body
        if a.retreat is not None or b.path is None:
            self.lcr.arb.on_retreat_result(a.name, False)
            return
        a.retreat = (self.t, d / speed + 5.0)
        a.behavior = 'backup'
        a.saved_s = b.s
        b.straight, b.straight_s = (b.x, b.y, b.yaw, -d, speed), 0.0

    def _end_retreat(self, a, ok):
        if a.retreat is None:
            return
        b = a.body
        a.retreat, a.behavior = None, None
        b.straight = None
        if b.path is not None:      # re-anchor the paused route at the new pose (Nav2 replans from the pose)
            self._reanchor(a)
        self.lcr.arb.on_retreat_result(a.name, ok)

    def _reanchor(self, a):
        b = a.body
        p = b.path
        s_proj, _ = p.project((b.x, b.y), max(0.0, b.s - 1.0))
        new = PathLine(p.remaining(s_proj, (b.x, b.y)))
        new.marks = [(new.project(p.at(s), 0.0)[0], m) for s, m in p.marks if s > s_proj + 1e-6]
        b.path, b.s = new, 0.0
        a.path_t = self.t

    def _apply_delayed(self):
        due = [d for d in self.delayed if d[0] <= self.t + 1e-9]
        if not due:
            return
        self.delayed = [d for d in self.delayed if d[0] > self.t + 1e-9]
        for _, _, kind, n, pl in sorted(due):
            a = self.agvs[n]
            if kind == 'pause':
                if a.goal_active:
                    a.paused = True
            elif kind == 'resume':
                a.paused = False
            elif kind == 'cancel':
                if a.goal_active and (pl.get('goal_id') in (None, a.goal_id)):
                    a.goal_active, a.paused, a.braking = False, False, True
                    self._close_leg(a, 'cancelled')
                    if a.retreat is not None:
                        self._end_retreat(a, False)
                    self.lcr.arb.on_cancel_result(n, True)
                    self.navigation_failed(a, 'lcr_cancel_goal', 'traffic')
                else:
                    self.lcr.arb.on_cancel_result(n, True)
            elif kind == 'bypass':
                self._bypass_query(a, pl['around'])

    def _others(self, a, exclude=()):
        return [(o.body.x, o.body.y) for o in self.agvs.values() if o is not a and o.name not in exclude]

    def _bypass_query(self, a, around):
        o = self.agvs.get(around)
        b = a.body
        if o is None or b.path is None or not a.goal_active:
            a.bypass = (self.t, False, 0.0, around)
            return
        res, new, clear = plan_detour(b.path, b.s, (b.x, b.y), (o.body.x, o.body.y), self.layout.geo,
                                      self._others(a, (around,)), segment_check=self.detour_segments)
        if res == 'detour' and self.cfg.detours:
            self._set_detour(a, new)
        a.bypass = (self.t, res in ('clear', 'detour'), clear, around)

    def _set_detour(self, a, new):
        a.body.path, a.body.s = new, 0.0
        a.path_t = self.t
        self.metrics.detours[a.name] += 1

    def detour_tick(self):
        """Nav2 replans around a STATIONARY peer (>= 0.5 s stopped) that the remaining path passes too close to."""
        pass_clear = cr.Params().PASS_CLEAR
        for n, a in sorted(self.agvs.items()):
            b = a.body
            # paused robots included: their (held) plan is the last NavFn plan, computed with the stationary peer
            # already in the global costmap.
            if a.phase != 'ROUTE' or not a.goal_active or b.path is None or a.retreat is not None:
                continue
            if a.paused and not self.cfg.detour_paused:
                continue
            look = b.s + self.cfg.detour_lookahead
            for m, o in sorted(self.agvs.items()):
                if m == n:
                    continue
                held = self.lcr is not None and self.lcr.mode(m) in cr.STOPPED_MODES
                if not held and (abs(o.body.v) > 0.05 or abs(o.body.w) > 0.1):
                    continue           # a moving peer is the LCR's business; stopped / held peers are in the costmap
                q = (o.body.x, o.body.y)
                if math.hypot(q[0] - b.x, q[1] - b.y) > self.cfg.detour_lookahead + 1.0:
                    continue
                s_q, d_q = b.path.project(q, b.s)
                if s_q > look or d_q >= pass_clear:
                    continue
                if s_q <= b.s + 0.05:
                    h = b.path.heading(b.s)
                    if h is None or (q[0] - b.x) * math.cos(h) + (q[1] - b.y) * math.sin(h) <= 0.0:
                        continue       # peer behind (projection clamped at the robot): not on the way
                prev = a.detour_around.get(m)
                if (prev is not None and math.dist(prev[0], q) < 0.10 and prev[1] is b.path
                        and (prev[3] != 'blocked' or self.t - prev[2] < 1.0)):
                    continue           # same unmoved peer, same path: the last answer still holds
                res, new, _ = plan_detour(b.path, b.s, (b.x, b.y), q, self.layout.geo,
                                          self._others(a, (m,)), projection=(s_q, d_q),
                                          segment_check=self.detour_segments)
                if res == 'detour':
                    self._set_detour(a, new)
                    a.detour_around[m] = (q, new, self.t, res)
                    break
                a.detour_around[m] = (q, b.path, self.t, res)
                if res == 'blocked' and self.cfg.costmap_replan and self._costmap_replan(a, o, q):
                    break

    def _stationary_obstacle_edges(self, a):
        """Edges that pass within PASS_CLEAR + R_BODY of a robot NavFn would see as a static obstacle (held /
        terminated / unresolved / parked, or not moved for costmap_replan_still_s). Edges at the robot's own
        position are kept (it must be able to leave)."""
        P = cr.Params()
        r = P.PASS_CLEAR + P.R_BODY
        g = self.graph
        pts = []
        for m, o in sorted(self.agvs.items()):
            if o is a:
                continue
            held = self.lcr is not None and self.lcr.mode(m) in cr.STOPPED_MODES
            still = self.t - o.t_last_moved >= self.cfg.costmap_replan_still_s
            if held or still or o.stage in ('UNRESOLVED', OFFLINE):
                pts.append((o.body.x, o.body.y))
        if not pts:
            return ()
        me = (a.body.x, a.body.y)
        out = []
        for e in g.edges:
            pa, pb = g.node(e.start).xy, g.node(e.end).xy
            if _seg_dist(me, pa, pb) < 0.3:
                continue
            if any(_seg_dist(q, pa, pb) < r for q in pts):
                out.append(e.id)
        return tuple(out)

    def _costmap_replan(self, a, o, q):
        """NavFn global replanning around a stationary / held peer that blocks the corridor (no local detour fits):
        replan on the graph with every edge passing within PASS_CLEAR + R_BODY of the peer closed for this request.
        Rate-limited per robot; keeps the old route when no alternative exists."""
        if self.t - a.costmap_replan_t < self.cfg.costmap_replan_period:
            return False
        held = self.lcr is not None and self.lcr.mode(o.name) in cr.STOPPED_MODES
        if not held and o.stage != OFFLINE and self.t - o.t_last_moved < self.cfg.costmap_replan_still_s:
            return False
        a.costmap_replan_t = self.t
        P = cr.Params()
        r = P.PASS_CLEAR + P.R_BODY
        g = self.graph
        dest = g.node(a.dest_node).xy
        if math.dist(dest, q) < r:
            return False                     # the goal itself is blocked: wait (LCR / retries handle it)
        forbidden = []
        for e in g.edges:
            if _seg_dist(q, g.node(e.start).xy, g.node(e.end).xy) < r:
                forbidden.append(e.id)
        starts = None
        b = a.body
        if 0 < a.node_idx < len(a.route_nodes):
            nxt = a.route_nodes[a.node_idx]
            if _seg_dist(q, (b.x, b.y), g.node(nxt).xy) < r:
                starts = (a.route_nodes[a.node_idx - 1],)          # turn back
        old = list(a.route_nodes[a.node_idx:])
        plan = self.request_replan(a.name, f'costmap_blocked_by_{o.name}', forbidden, starts)
        changed = plan is not None and list(a.route_nodes[a.node_idx:]) != old
        if changed:
            self.metrics.costmap_replans[a.name] += 1
        return changed

    # ------------------------------------------------------------------ physics step
    def _control(self, a):
        b = a.body
        if a.retreat is not None:
            return b.control_straight(False)
        if a.phase == 'ROUTE':
            if not a.goal_active:
                return 0.0, 0.0, False                  # cancelled: brake along the path
            if (self.t < a.goal_start_at
                    or (a.edge_id in self.blocked and a.edge_id != a.closure_exit_edge)):
                return 0.0, 0.0, False
            return b.control_path(a.paused)
        if a.phase in ('ENTER', 'EXIT', 'RETREAT_BAY', 'ESCAPE'):
            return b.control_straight(False)
        return 0.0, 0.0, False

    def step(self):
        if self.finished:
            return False
        w0, c0 = time.perf_counter(), time.process_time()
        cfg = self.cfg
        self.k += 1
        self.t = round(self.k * cfg.dt, 6)
        scheduled = self._scheduled_failure is not None and self.t >= self._scheduled_failure - 1e-9
        if self._failure_requested or scheduled:
            self._failure_requested = False
            self._scheduled_failure = None
            reason = self.stress_test_unavailable
            if reason is None:
                activate(self)
            else:
                self.emit('fleet_failure_unavailable', reason=reason)
        if self.delayed:
            self._apply_delayed()
        agvs = sorted(self.agvs.values(), key=lambda r: r.name)
        cmds = {a.name: self._control(a) for a in agvs}
        caps = {}
        tp = time.perf_counter()
        if self.cm is not None:
            poses = {a.name: (a.body.x, a.body.y, a.body.yaw) for a in agvs}
            for a in agvs:
                if a.stage == OFFLINE:
                    continue
                v_c, w_c, _ = cmds[a.name]
                b = a.body
                v_int = b.v_sm if abs(v_c) < 1e-9 else v_c
                peers = [poses[o.name] for o in agvs if o is not a]   # (x, y, yaw)
                act, scale, cap = self.cm.evaluate((b.x, b.y, b.yaw), v_int, w_c if abs(w_c) > 0 else b.w_sm, peers)
                if act != a.cm_action:
                    if act in (1, 2):
                        self.metrics.cm_episodes[a.name]['stop' if act == 1 else 'slow'] += 1
                    a.cm_since = self.t if act == 1 else None
                    a.cm_action = act
                if act == 1:
                    self.metrics.cm_time[a.name]['stop'] += cfg.dt
                elif act == 2:
                    self.metrics.cm_time[a.name]['slow'] += cfg.dt
                caps[a.name] = (scale, cap) if (scale != 1.0 or cap is not None) else None
        self.metrics.perf['collision_monitor'] += time.perf_counter() - tp
        tp = time.perf_counter()
        moving_any = False
        m = self.metrics
        for a in agvs:
            if a.stage == OFFLINE:
                continue
            b = a.body
            odo0 = b.odo
            v_c, w_c, _ = cmds[a.name]
            b.apply(v_c, w_c, cfg.dt, self.t, caps.get(a.name))
            if b.straight is not None:
                b.integrate_straight(cfg.dt)
            elif b.path is not None and a.phase == 'ROUTE':
                b.integrate_path(cfg.dt)
            else:
                b.v = 0.0
                b.integrate_free(cfg.dt)
            if abs(b.v) > 0.01 or abs(b.w) > 0.02:
                a.t_last_moved = self.t
                moving_any = True
            # observers only (fleet metrics): loaded odometry and the longest standstill under an active goal
            if b.odo > odo0 and a.task_id is not None:
                task = self.manager.tasks.get(a.task_id)
                if task is not None and task.state == 'IN_TRANSIT':
                    m.loaded_m[a.name] += b.odo - odo0
            if a.goal_active:
                still = self.t - max(a.t_last_moved, a.goal_t0)
                if still > m.max_standstill[a.name]:
                    m.max_standstill[a.name] = still
        if moving_any:
            self.last_motion_t = self.t
        self.metrics.perf['kinematics'] += time.perf_counter() - tp
        tp = time.perf_counter()
        n_coll = len(self.collisions.collisions)
        n_static = len(self.collisions.static_hits)
        self.collisions.check(self.t, cfg.dt, self.agvs)
        for c in self.collisions.collisions[n_coll:]:
            self.emit('collision', a=c[1], b=c[2], distance=c[3])
            if cfg.stop_on_collision or self.final_parking is not None:
                self.abort(f'collision {c[1]}-{c[2]} at {c[0]} s', outcome='collision')
        for t, name, clearance in self.collisions.static_hits[n_static:]:
            self.emit('static_contact', agv=name, clearance=clearance)
            if cfg.stop_on_collision or self.final_parking is not None:
                self.abort(f'map clearance contact {name} at {t} s', outcome='collision')
        self.metrics.perf['collision_check'] += time.perf_counter() - tp
        tp = time.perf_counter()
        for a in agvs:
            if self.finished:
                break
            if a.stage != OFFLINE:
                self._advance(a)
            self._account(a)
        self.metrics.observe_corridors(self.t, cfg.dt, self.agvs, self.graph)
        self.metrics.perf['executor'] += time.perf_counter() - tp
        if self.lcr is not None and self.k % self._every['lcr'] == 0 and not self.finished:
            tp = time.perf_counter()
            self.lcr_tick()
            self.metrics.perf['lcr'] += time.perf_counter() - tp
        if cfg.detours and self.k % self._every['bypass'] == 0 and not self.finished:
            tp = time.perf_counter()
            self.detour_tick()
            self.metrics.perf['detours'] += time.perf_counter() - tp
        if self.k % self._every['factory'] == 0 and not self.finished:
            tp = time.perf_counter()
            self.factory_tick()
            self.metrics.perf['factory'] += time.perf_counter() - tp
        if (self._coordinates and not self.finished and self.final_parking is None
                and self.planner.coordination_due(self.t)):
            tp = time.perf_counter()
            self.planner.coordinate(CoordinationView(self))
            self.metrics.perf['coordination'] += time.perf_counter() - tp
        if self._plan_every and self.k % self._plan_every == 0 and not self.finished and self.final_parking is None:
            self.emit('planning_tick')
            if hasattr(self.planner, 'on_planning_tick'):
                self.planner.on_planning_tick(self)
            self.request_allocation('planning_tick')
        if not self.finished:
            if self.final_parking is not None:
                if self.t - self.final_parking.started_at >= cfg.final_parking_timeout - 1e-9:
                    self.abort(f'Final parking exceeded {cfg.final_parking_timeout:g} simulated seconds',
                               outcome='parking_timeout')
            elif self.t >= cfg.max_time:
                self.abort(f'max_time {cfg.max_time:g} s reached', outcome='timeout')
            elif (self.t - self.last_motion_t >= cfg.gridlock_s
                  and any(r.task_id for r in self.agvs.values())):
                self.abort(f'gridlock: no AGV moved for {cfg.gridlock_s:.0f} s with active tasks', outcome='deadlock')
        self.wall_elapsed += time.perf_counter() - w0
        self.cpu_elapsed += time.process_time() - c0
        return not self.finished

    def _advance(self, a):
        b = a.body
        if a.retreat is not None:
            if b.straight_s >= abs(b.straight[3]) - 1e-3 and abs(b.v) < 0.01:
                self._end_retreat(a, True)
            elif self.t - a.retreat[0] > a.retreat[1]:
                self._end_retreat(a, False)
            return
        if a.stage == 'RETRY' and a.retry_at is not None and self.t >= a.retry_at - 1e-9 and a.phase != 'ESCAPE':
            if abs(b.v) < 0.01:
                a.braking = False
                self.recover(a)
            return
        if a.phase == 'ROUTE' and b.path is not None:
            while b.path.marks and b.path.marks[0][0] <= b.s + 0.02 and a.goal_active:
                s_m, node = b.path.marks.pop(0)
                if a.node_idx < len(a.route_nodes) and a.route_nodes[a.node_idx] == node:
                    a.node_idx += 1
                elif node in a.route_nodes[a.node_idx:]:
                    a.node_idx = a.route_nodes.index(node, a.node_idx) + 1
                if a.node_idx >= 2:
                    ei = _edge(self.graph, a.route_nodes[a.node_idx - 1], a.route_nodes[a.node_idx]) \
                        if a.node_idx < len(a.route_nodes) else None
                else:
                    ei = _edge(self.graph, a.route_nodes[0], a.route_nodes[1]) if len(a.route_nodes) > 1 else None
                a.edge_id = self.graph.edges[ei].id if ei is not None else None
                if a.edge_id != a.closure_exit_edge:
                    a.closure_exit_edge = None
                self.emit('waypoint_reached', agv=a.name, node=node, task=a.task_id)
            if not a.goal_active:
                if a.braking and abs(b.v) < 0.01:
                    a.braking = False
                return
            if self.t - a.goal_t0 > self.cfg.goal_timeout:
                a.goal_active = False
                self._close_leg(a, 'timeout')
                if self.lcr is not None:
                    self.lcr.arb.on_cancel_result(a.name, True)
                self.navigation_failed(a, 'goal_timeout', 'action')
                return
            if self.t >= a.goal_start_at and not a.paused:
                _, _, done = b.control_path(False)
                if done and b.path.length - b.s <= 1e-3:
                    a.edge_id = None
                    self.verify_route_arrival(a)
            return
        if a.phase == 'SETTLE' and self.t >= a.phase_until - 1e-9:
            nxt = a.next_phase
            if nxt == 'EXIT' and self.pol['exit_gate'] and self.cm is not None and a.inside:
                blk = self._exit_blocker(a)
                if blk is not None and self.pol['exit_reenter'] and self._try_reenter(a, blk):
                    return
                if blk is not None:                # K2: stay settled inside the bay; re-checked every tick
                    if a.exit_wait_since is None:
                        a.exit_wait_since = self.t
                        self.metrics.exit_gate_waits[a.name] += 1
                        self.emit('exit_gated', agv=a.name, bay=a.inside, blocker=blk)
                    self.metrics.exit_gate_s[a.name] += self.cfg.dt
                    return
                if a.exit_wait_since is not None:
                    w = self.t - a.exit_wait_since
                    self.metrics.exit_gate_max_s = max(self.metrics.exit_gate_max_s, w)
                    self.emit('exit_released', agv=a.name, bay=a.inside, waited_s=round(w, 2))
                    a.exit_wait_since = None
            a.next_phase = None
            if nxt in ('ENTER', 'EXIT', 'RETREAT_BAY'):
                self._start_straight(a, nxt)
            else:
                self.start_route(a, purpose=(a.leg or 'route').lower())
            return
        if (a.phase in ('ENTER', 'EXIT', 'RETREAT_BAY') and b.straight is not None
                and self.t - a.maneuver_t > self.cfg.maneuver_time_allowance
                and not (b.straight_s >= abs(b.straight[3]) - 1e-3)):
            # DriveOnHeading / BackUp time_allowance exceeded (physical_docking: 30 s): the action fails where it is
            ph = a.phase
            if a.reenter:                                   # K3 re-entry failed: the robot is still leaving its bay
                ph, a.reenter = 'EXIT', False
            b.straight, a.behavior = None, None
            a.failed_maneuver = ph
            self.emit('docking_finished', agv=a.name, bay=a.target if ph != 'EXIT' else a.inside, maneuver=ph,
                      task=a.task_id, failed='time_allowance')
            a.phase = 'NONE'
            self.navigation_failed(a, f'{ph} time_allowance exceeded', 'docking')
            return
        if a.phase == 'ESCAPE' and b.straight is not None:
            done = b.straight_s >= abs(b.straight[3]) - 1e-3 and abs(b.v) < 0.01
            if done or self.t - a.maneuver_t > self.cfg.maneuver_time_allowance:
                b.straight, a.behavior, a.phase = None, None, 'NONE'
                self.docks.clear_approaches(a.name, (b.x, b.y))
                self.emit('docking_finished', agv=a.name, bay=None, maneuver='ESCAPE', task=a.task_id,
                          failed=None if done else 'time_allowance')
            return
        if a.phase == 'RETREAT_BAY' and b.straight is not None:
            if b.straight_s >= abs(b.straight[3]) - 1e-3 and abs(b.v) < 0.01:
                b.straight, a.behavior = None, None
                self.emit('docking_finished', agv=a.name, bay=a.target, maneuver='RETREAT_BAY', task=a.task_id)
                self._settle(a, 'ROUTE')
            return
        if a.phase in ('ENTER', 'EXIT') and b.straight is not None:
            if b.straight_s >= abs(b.straight[3]) - 1e-3 and abs(b.v) < 0.01:
                b.straight = None
                if a.phase == 'ENTER' and a.reenter:          # K3: back at the bay pose; exit again through K2
                    a.reenter, a.behavior = False, None
                    self.emit('docking_finished', agv=a.name, bay=a.inside, maneuver='REENTER', task=a.task_id)
                    self._settle(a, 'EXIT')
                elif a.phase == 'ENTER':
                    a.inside = a.target
                    a.dock_entries += 1
                    a.behavior = None
                    a.phase = 'NONE'
                    self.emit('docking_finished', agv=a.name, bay=a.target, maneuver='ENTER', task=a.task_id)
                    self.complete_leg(a)
                else:
                    self.finish_exit(a)

    def _account(self, a):
        b = a.body
        if a.stage == OFFLINE:
            c = 'offline'
        elif a.stage == 'UNRESOLVED':
            c = 'unresolved'
        elif a.stage == 'RETRY':
            c = 'retry'
        elif a.retreat is not None:
            c = 'retreat'
        elif a.phase == 'ESCAPE':
            c = 'retreat'
        elif a.phase in ('SETTLE', 'ENTER', 'EXIT', 'RETREAT_BAY'):
            c = 'docking'
        elif a.phase == 'ROUTE':
            if abs(b.v) > 0.01 or abs(b.w) > 0.02:
                c = 'travel'
            elif a.paused or (self.lcr is not None and self.lcr.mode(a.name) in cr.STOPPED_MODES):
                c = 'held'
            elif a.cm_action == 1:
                c = 'cm_stop'
            elif self.t < a.goal_start_at:
                c = 'start'
            else:
                c = 'blocked'
        elif a.task_id:
            c = 'task_wait'
        else:
            c = 'idle'
        self.metrics.robot_time[a.name][c] += self.cfg.dt

    # ------------------------------------------------------------------ run
    def run(self, max_steps=None):
        n = 0
        while self.step():
            n += 1
            if max_steps is not None and n >= max_steps:
                break
        return self.status


_EDGES = WeakKeyDictionary()


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    f = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(a[0] + f * dx - p[0], a[1] + f * dy - p[1])


def _edge(graph, u_name, v_name):
    cache = _EDGES.setdefault(graph, {})
    key = (u_name, v_name)
    if key not in cache:
        u, v = graph.node(u_name), graph.node(v_name)
        found = None
        for ei, vi in graph.out_edges(graph.node_index[u.id]):
            if vi >= 0 and graph.nodes[vi].id == v.id:
                found = ei
                break
        cache[key] = found
    return cache[key]
