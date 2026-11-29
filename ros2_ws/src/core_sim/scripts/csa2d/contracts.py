"""Data contracts shared by the engine, routing, allocation, GUI and future algorithms (ACO Phase 2B, Rolling Horizon).

Everything an external algorithm sees is a plain dataclass snapshot of the single engine state; algorithms never
mutate the engine directly, they return decisions (RoutePlan, Assignment) or call the documented engine API
(Simulation.replace_route / block_edge / request_replan).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

# ------------------------------------------------------------------------------------------------ events
EVENT_KINDS = (
    'product_created', 'task_available', 'task_assigned', 'task_started', 'waypoint_reached', 'docking_started',
    'docking_finished', 'pickup_confirmed', 'delivery_confirmed', 'processing_finished', 'robot_available',
    'conflict_detected', 'yield_started', 'resumed', 'route_changed', 'task_completed', 'planning_tick',
    # extra, explicit outcomes
    'lcr_event', 'retry', 'unresolved', 'collision', 'blockage_changed', 'plan_invalidated', 'run_finished',
    'park_started', 'park_finished', 'production_completed', 'final_parking_started',
    'fleet_parked', 'final_parking_attempt_failed', 'final_parking_failed', 'order_received', 'priority_changed', 'station_outage_requested',
    'station_unavailable', 'station_restored', 'plan_updated', 'routing_cost_changed', 'static_contact',
    # time-based continuous production (csa2d/continuous.py)
    'arrival_window_closed', 'drain_completed', 'warehouse_unavailable', 'warehouse_restored', 'stock_retired',
    'demand_phase_changed',
    'fleet_failure_started', 'fleet_failure_unavailable', 'agv_offline', 'task_requeued', 'task_reassigned',
    'product_stranded', 'reservation_released', 'resource_inaccessible', 'fleet_failure_route_inaccessible',
)


@dataclass(frozen=True)
class Event:
    t: float
    kind: str
    data: dict


class EventBus:
    """Synchronous, ordered pub/sub. Subscribers run inside the engine step (deterministic)."""

    def __init__(self, keep=True):
        self.subs: dict[str, list[Callable[[Event], Any]]] = defaultdict(list)
        self.log: list[Event] = [] if keep else None
        self.counts: dict[str, int] = defaultdict(int)

    def subscribe(self, kind: str, fn: Callable[[Event], Any]):
        if kind != '*' and kind not in EVENT_KINDS:
            raise ValueError(f'unknown event kind {kind}')
        self.subs[kind].append(fn)
        return fn

    def emit(self, _t, _kind, **data):
        t, kind = _t, _kind
        ev = Event(round(t, 3), kind, data)
        self.counts[kind] += 1
        if self.log is not None:
            self.log.append(ev)
        for fn in self.subs.get(kind, ()):
            fn(ev)
        for fn in self.subs.get('*', ()):
            fn(ev)
        return ev


# ------------------------------------------------------------------------------------------------ AGV snapshot
@dataclass(frozen=True)
class AgvSnapshot:
    id: str
    x: float
    y: float
    yaw: float
    v: float
    w: float
    v_max: float
    a_acc: float
    a_dec: float
    w_max: float
    stage: str                 # IDLE | WAITING | PICKUP | DELIVERY | PARKING | RETRY | UNRESOLVED
    phase: str                 # NONE | START | ROUTE | SETTLE | ENTER | EXIT | RETREAT
    task_id: str | None
    queue: tuple               # allocator-planned future task ids (multi-task sequence)
    target: str | None         # bay / station the current leg goes to
    destination_node: str | None
    route_nodes: tuple         # node names of the active route (incl. passed ones)
    route_index: int           # index of the next node in route_nodes
    progress: float            # 0..1 along the active route polyline
    remaining_m: float
    eta: float | None          # sim time of predicted arrival at destination_node
    inside: str | None         # bay the robot body is inside
    docking: str | None        # ENTER | EXIT | SETTLE (docking manoeuvre state)
    hold: str                  # LCR mode: FREE | PAUSING | YIELDING | ...
    paused: bool
    cm: int                    # emulated Collision Monitor action (0 none, 1 stop, 2 slow, 3 approach)
    edge_id: int | None        # graph edge currently traversed
    goal_id: str | None
    t_task_assigned: float | None
    t_leg_started: float | None
    t_last_moved: float


# ------------------------------------------------------------------------------------------------ routing
@dataclass(frozen=True)
class RouteRequest:
    agv_id: str
    start_node: str            # graph node the route starts at (attach / current next node)
    goal_node: str
    t: float
    purpose: str               # pickup | delivery | retry | replan | park | estimate
    task_id: str | None = None
    start_pose: tuple | None = None
    forbidden_edges: tuple = ()


@dataclass
class RoutePlan:
    agv_id: str
    planner: str
    status: str                 # ok | unreachable | no_route_found
    node_ids: list
    edge_ids: list
    node_names: list
    coords: list
    cost: float
    cost_units: str
    node_eta: list              # predicted arrival sim time at every node (same length as node_ids)
    compute_s: float
    created_t: float
    purpose: str
    meta: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == 'ok'

    @property
    def length_m(self):
        return sum(math.dist(a, b) for a, b in zip(self.coords, self.coords[1:]))


@dataclass
class EdgeWindow:
    agv_id: str
    edge_id: int
    corridor: str
    t_in: float
    t_out: float
    held: bool                  # robot currently held by the LCR / CM: times are lower bounds


@dataclass
class TrafficPrediction:
    """Predicted edge / node occupancy from all active routes and their ETAs (input for traffic-aware ACO)."""
    t: float
    edge_windows: dict          # edge id -> [EdgeWindow]
    corridor_windows: dict      # corridor -> [EdgeWindow] (both directions)
    node_windows: dict          # node id -> [(agv, t_arrive, t_leave)]
    agv_windows: dict           # agv -> [EdgeWindow] in route order
    reverse_edges: dict = field(default_factory=dict)

    def node_occupancy(self, node_id, t0, t1, exclude=None):
        return [w for w in self.node_windows.get(node_id, ()) if w[0] != exclude and w[1] < t1 and w[2] > t0]

    def node_conflicts(self):
        return [(node, a, b) for node, windows in self.node_windows.items()
                for i, a in enumerate(windows) for b in windows[i + 1:]
                if a[0] != b[0] and a[1] < b[2] and b[1] < a[2]]


    def occupancy(self, edge_id, t0, t1, exclude=None):
        return [w for w in self.edge_windows.get(edge_id, ()) if w.agv_id != exclude and w.t_in < t1 and w.t_out > t0]

    def corridor_load(self, corridor, t0, t1, exclude=None):
        return [w for w in self.corridor_windows.get(corridor, ()) if w.agv_id != exclude and w.t_in < t1 and w.t_out > t0]

    def head_on_conflicts(self):
        """Pairs of windows on the same corridor in opposite directions that overlap in time."""
        out = []
        for corridor, ws in self.corridor_windows.items():
            for i, a in enumerate(ws):
                for b in ws[i + 1:]:
                    if a.agv_id != b.agv_id and self.reverse_edges.get(a.edge_id) == b.edge_id and a.t_in < b.t_out and b.t_in < a.t_out:
                        out.append((corridor, a, b))
        return out


class PlanningContext(Protocol):
    """What a planner may read (implemented by engine.PlanningView)."""
    t: float
    graph: Any                  # aco_graph.NavGraph (static topology)
    agvs: dict                  # id -> AgvSnapshot
    active_routes: dict         # id -> RoutePlan
    blocked_edges: frozenset    # dynamic blockages (edge ids)
    edge_penalty_s: Any         # numpy array, dynamic penalty per edge index (congestion, operator, ...)
    congestion: dict            # edge id -> number of AGVs currently on it
    conflicts: tuple             # active LCR robot pairs

    def prediction(self) -> TrafficPrediction: ...
    def cost_provider(self, base: str = 'distance', forbidden=()): ...


class Planner(Protocol):
    name: str

    def plan(self, req: RouteRequest, ctx: PlanningContext) -> RoutePlan: ...


# ------------------------------------------------------------------------------------------------ allocation
@dataclass(frozen=True)
class TaskView:
    task_id: str
    product_id: str
    variant: str
    pickup: str                 # station id or area (Warehouse)
    destination: str            # reserved station id or terminal area
    next_area: str
    candidates: tuple           # destinations the dock reservation may use (reserved first)
    created_t: float
    queued_by: str | None       # AGV whose planned sequence already contains this task
    priority: int = 0
    processing_s: float = 0.0   # destination processing before the next transport becomes eligible
    predecessor: str | None = None


@dataclass(frozen=True)
class Commitment:
    agv_id: str
    task_id: str
    state: str                 # ASSIGNED or IN_TRANSIT
    pickup: str
    destination: str



@dataclass
class Assignment:
    agv_id: str
    task_ids: list              # executed in order; task_ids[0] starts now if the AGV is available
    replace_queue: bool = True
    meta: dict = field(default_factory=dict)


class AllocationContext(Protocol):
    t: float
    trigger: str                # tick | robot_available | task_available | planning_tick
    agvs: dict                  # id -> AgvSnapshot
    available: list             # AGV ids that can start a task now (preferred first)
    pending: list               # [TaskView] FIFO order
    max_new: int                # remaining start budget under --max-moving
    commitments: dict           # AGV -> Commitment
    stations: dict              # processing station -> (state, product, finish time)
    reservations: dict          # bay -> committed task or parking id
    occupied: dict              # bay -> AGV id
    completed: frozenset        # finished task IDs

    def reserve(self, task_id: str, agv_id: str): ...      # tentative dock pair (pickup, delivery) or None
    def release(self, task_id: str): ...
    def travel_estimate(self, agv_id: str, station_id: str, *, from_station: str | None = None) -> float: ...


class Allocator(Protocol):
    name: str

    def allocate(self, ctx: AllocationContext) -> list[Assignment]: ...
