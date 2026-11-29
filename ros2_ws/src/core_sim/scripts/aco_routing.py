#!/usr/bin/env python3
"""ACO Phase 2A: offline Ant Colony System (ACS) route planner on the Phase 1 WP03 navigation graph.

No ROS imports. Reuses aco_graph.NavGraph (nodes, directed edges, CSR adjacency, Dijkstra) and
aco_graph.DynamicLayer; it does not define another graph model.

Layering (kept separate on purpose):
  graph         static topology and geometry           aco_graph.NavGraph (unchanged)
  cost provider per-edge costs, closures, route costs  CostProvider subclasses below
  transit rule  which station access nodes may be passed through        TransitPolicy
  pheromone     ACO memory, keyed by goal node          PheromoneStore
  algorithm     Ant Colony System route construction   plan_route / AcoRouter

Variant: Ant Colony System (Dorigo & Gambardella 1997) applied to single-pair routing:
  * pseudo-random proportional rule: with probability q0 take the best candidate (tau^alpha * eta^beta),
    otherwise sample proportionally (the Ant System rule);
  * local update on every traversed edge: tau <- (1 - xi) tau + xi tau0;
  * global update on the best-so-far route only: tau <- (1 - rho) tau + rho / C_best.
ACS is chosen over the plain Ant System because the best-so-far update and the local update bound the
pheromone between tau0 and 1/C_best, which converges with few ants and has fewer parameters to tune.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import random
import time

import numpy as np

from aco_graph import INF, NavGraph, DynamicLayer

EPS = 1e-9
TRANSIT_POLICIES = ('forbid', 'penalize', 'allow')


# ----------------------------------------------------------------------------------------------
# Cost providers (no ACO logic in here)
# ----------------------------------------------------------------------------------------------
class CostProvider:
    """Per-directed-edge costs for one planning query.

    edge_costs() returns an array indexed like graph.edges: finite >= 0, or +inf for a blocked edge.
    route_cost() is the hook for route-dependent costs; the default is the plain sum. The ACO evaluates
    every complete ant with route_cost(), so a route-dependent provider works without algorithm changes.
    Dijkstra can only be an exact reference when route_cost() is the plain sum (route_dependent False).
    """
    units = 'cost'
    label = 'base'
    synthetic = False
    route_dependent = False

    def edge_costs(self, graph: NavGraph) -> np.ndarray:
        raise NotImplementedError

    def route_cost(self, graph: NavGraph, edge_indices, costs: np.ndarray) -> float:
        return float(sum(costs[i] for i in edge_indices))


class DistanceCost(CostProvider):
    """Static baseline: physical edge length in metres (Phase 1 length_m)."""
    units = 'm'
    label = 'distance'

    def edge_costs(self, graph):
        return np.array([e.length for e in graph.edges], dtype=np.float64)


class TravelTimeCost(CostProvider):
    """Static nominal travel time in seconds (Phase 1 nominal_time_s, V_NOMINAL 0.5 m/s, uncalibrated)."""
    units = 's'
    label = 'nominal_time'

    def edge_costs(self, graph):
        return np.asarray(graph.static_time, dtype=np.float64).copy()


class AdjustedCost(CostProvider):
    """Base provider + additive per-edge penalties + closed edges. Penalties are supplied externally."""

    def __init__(self, base: CostProvider, penalty=None, closed=None, label='adjusted', synthetic=False):
        self.base = base
        self.penalty = penalty
        self.closed = closed
        self.units = base.units
        self.label = label
        self.synthetic = synthetic

    def edge_costs(self, graph):
        c = np.asarray(self.base.edge_costs(graph), dtype=np.float64).copy()
        if self.penalty is not None:
            c = c + np.asarray(self.penalty, dtype=np.float64)
        if self.closed is not None:
            c = np.where(np.asarray(self.closed, dtype=bool), INF, c)
        return c


class LayerCost(CostProvider):
    """Adapter for the Phase 1 aco_graph.DynamicLayer (static time + penalty_s, closures as inf)."""
    units = 's'
    label = 'dynamic_layer'

    def __init__(self, layer: DynamicLayer):
        self.layer = layer

    def edge_costs(self, graph):
        if self.layer.graph is not graph:
            raise ValueError('DynamicLayer belongs to a different graph')
        return np.asarray(self.layer.weights(), dtype=np.float64)


def checked_costs(graph: NavGraph, provider: CostProvider) -> np.ndarray:
    c = np.asarray(provider.edge_costs(graph), dtype=np.float64)
    if c.shape != (len(graph.edges),):
        raise ValueError(f'cost provider returned shape {c.shape}, expected ({len(graph.edges)},)')
    if np.isnan(c).any():
        raise ValueError('cost provider returned NaN')
    if (c < 0).any():
        raise ValueError('cost provider returned negative edge costs')
    return c


# ----------------------------------------------------------------------------------------------
# Station transit policy (shared by ACO and the Dijkstra reference)
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TransitPolicy:
    """How routes may pass THROUGH station access / home nodes that are neither start nor goal.

    forbid   (default) such nodes are never intermediate nodes. Start and goal are always allowed.
    penalize entering such a node as an intermediate adds `penalty` (provider units).
    allow    no restriction (what the Nav2 Route Server does).
    """
    mode: str = 'forbid'
    penalty: float = 0.0

    def __post_init__(self):
        if self.mode not in TRANSIT_POLICIES:
            raise ValueError(f'transit mode must be one of {TRANSIT_POLICIES}')
        if not (math.isfinite(self.penalty) and self.penalty >= 0):
            raise ValueError('transit penalty must be finite and >= 0')


def query_weights(graph: NavGraph, costs: np.ndarray, policy: TransitPolicy, goal_idx: int) -> np.ndarray:
    """Edge weights for one query, including the 'penalize' transit penalty (never on the goal entry)."""
    if policy.mode != 'penalize' or policy.penalty == 0:
        return costs
    w = costs.copy()
    for ei, e in enumerate(graph.edges):
        v = graph.node_index.get(e.end, -1)
        if v >= 0 and v != goal_idx and graph.nodes[v].service_point:
            w[ei] += policy.penalty
    return w


def dijkstra_reference(graph, start, goal, provider=None, policy=None):
    """Exact deterministic optimum under the same costs and transit policy the ACO receives."""
    provider = provider or DistanceCost()
    policy = policy or TransitPolicy()
    costs = checked_costs(graph, provider)
    s, t = graph.node(start), graph.node(goal)
    t_idx = graph.node_index[t.id]
    w = query_weights(graph, costs, policy, t_idx)
    cost, nodes, edges = graph.shortest_path(s.id, t.id, weights=w,
                                             transit_service_points=policy.mode != 'forbid')
    return cost, nodes, edges


# ----------------------------------------------------------------------------------------------
# Pheromone memory
# ----------------------------------------------------------------------------------------------
class PheromoneStore:
    """Pheromone per goal node (AntNet-style: an edge that is good towards A can be bad towards B).

    Passing a store to plan_route warm-starts later queries to the same goal (future dynamic replanning).
    Without a store every query starts from tau0.
    """

    def __init__(self, graph: NavGraph):
        self.graph = graph
        self.tau = {}
        self.tau0 = {}

    def get(self, goal_id, tau0):
        if goal_id not in self.tau:
            self.tau[goal_id] = [tau0] * len(self.graph.edges)
            self.tau0[goal_id] = tau0
        return self.tau[goal_id], self.tau0[goal_id]

    def reset(self, goal_id=None):
        if goal_id is None:
            self.tau.clear()
            self.tau0.clear()
        else:
            self.tau.pop(goal_id, None)
            self.tau0.pop(goal_id, None)


# ----------------------------------------------------------------------------------------------
# Config and result
# ----------------------------------------------------------------------------------------------
@dataclass
class AcoConfig:
    n_ants: int = 10
    max_iterations: int = 100
    patience: int = 30          # stop after this many iterations without improving the best-so-far
    alpha: float = 1.0          # pheromone exponent (ACS uses 1)
    beta: float = 2.0           # heuristic exponent
    q0: float = 0.5             # exploitation probability (ACS rule); 0.9 converged prematurely on WP03
    rho: float = 0.1            # global evaporation / deposit weight
    xi: float = 0.1             # local update weight
    heuristic: str = 'goal'     # 'goal': eta = 1/(c_ij + h_j); 'edge': eta = 1/c_ij
    tau0_mode: str = 'greedy'   # 'greedy': tau0 = 1/C_greedy; 'acs': 1/(n C_greedy), n = greedy edges
    max_steps: int = 0          # 0 = number of nodes
    seed: int = 0
    keep_history: bool = True

    def validate(self):
        if self.n_ants < 1 or self.max_iterations < 1 or self.patience < 1:
            raise ValueError('n_ants, max_iterations and patience must be >= 1')
        if not (0 <= self.q0 <= 1 and 0 < self.rho <= 1 and 0 <= self.xi <= 1):
            raise ValueError('q0 in [0,1], rho in (0,1], xi in [0,1]')
        if self.alpha < 0 or self.beta < 0:
            raise ValueError('alpha and beta must be >= 0')
        if self.heuristic not in ('goal', 'edge'):
            raise ValueError("heuristic must be 'goal' or 'edge'")
        if self.tau0_mode not in ('greedy', 'acs'):
            raise ValueError("tau0_mode must be 'greedy' or 'acs'")


@dataclass
class RouteResult:
    status: str                       # ok | unreachable | no_route_found
    start_id: int
    goal_id: int
    node_ids: list = field(default_factory=list)
    edge_ids: list = field(default_factory=list)
    coordinates: list = field(default_factory=list)   # [(x, y)] map frame, one per node
    total_cost: float = INF
    cost_units: str = ''
    transit_penalty: float = 0.0
    stats: dict = field(default_factory=dict)
    executor: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == 'ok'

    def to_dict(self):
        d = asdict(self)
        d['total_cost'] = None if not math.isfinite(self.total_cost) else self.total_cost
        return d


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def _usable_nodes(graph, s_idx, t_idx, w, policy):
    """Nodes from which the goal is reachable over finite edges, honouring the forbid rule.

    Pure feasibility (no costs): ants only step onto these nodes, so construction never walks into a
    region that cannot reach the goal. Under 'forbid' a station node other than start/goal is never usable.
    """
    n = len(graph.nodes)
    preds = [[] for _ in range(n)]
    for u in range(n):
        for ei, v in graph.out_edges(u):
            if v >= 0 and math.isfinite(w[ei]):
                preds[v].append(u)
    usable = [False] * n
    usable[t_idx] = True
    stack = [t_idx]
    while stack:
        v = stack.pop()
        for u in preds[v]:
            if usable[u]:
                continue
            if policy.mode == 'forbid' and u != s_idx and graph.nodes[u].service_point:
                continue
            usable[u] = True
            if u != s_idx:
                stack.append(u)
    return usable


def _lower_bound_rate(graph, w):
    """Smallest cost per metre over finite edges: makes the straight-line heuristic a lower bound."""
    rate = INF
    for ei, e in enumerate(graph.edges):
        if math.isfinite(w[ei]) and e.length > EPS:
            rate = min(rate, w[ei] / e.length)
    return 0.0 if not math.isfinite(rate) else rate


def key_waypoints(graph, node_ids, min_turn_deg=20.0):
    """Start, nodes with a heading change > min_turn_deg, and goal (viapoint candidates for an executor)."""
    pts = [graph.node(i).xy for i in node_ids]
    keep = [node_ids[0]] if node_ids else []
    for k in range(1, len(pts) - 1):
        h1 = math.atan2(pts[k][1] - pts[k - 1][1], pts[k][0] - pts[k - 1][0])
        h2 = math.atan2(pts[k + 1][1] - pts[k][1], pts[k + 1][0] - pts[k][0])
        if abs(math.remainder(h2 - h1, math.tau)) > math.radians(min_turn_deg):
            keep.append(node_ids[k])
    if len(node_ids) > 1:
        keep.append(node_ids[-1])
    return keep


def executor_metadata(graph, node_ids, edge_ids):
    """What a future route executor needs; nothing here commands a robot."""
    nodes = [graph.node(i) for i in node_ids]
    edges = [graph.edges[graph.edge_index[e]] for e in edge_ids]
    corridors = []
    for e in edges:
        c = e.meta.get('corridor')
        if c and (not corridors or corridors[-1] != c):
            corridors.append(c)
    goal = nodes[-1] if nodes else None
    goal_pose = None
    if goal is not None:
        yaw = goal.meta.get('goal_yaw')
        if yaw is None and len(nodes) > 1:
            yaw = math.atan2(goal.y - nodes[-2].y, goal.x - nodes[-2].x)
        goal_pose = {'x': goal.x, 'y': goal.y, 'yaw': yaw}
    return {
        'frame': graph.header.get('frame', 'map'),
        'graph_generated_utc': graph.header.get('generated_utc'),
        'start_station': nodes[0].meta.get('station') if nodes else None,
        'goal_station': goal.meta.get('station') if goal else None,
        'goal_pose': goal_pose,
        'goal_docking': goal.meta.get('docking') if goal else None,
        'length_m': sum(e.length for e in edges),
        'nominal_time_s': sum(float(e.meta.get('nominal_time_s', 0.0)) for e in edges),
        'corridors': corridors,
        'key_waypoint_ids': key_waypoints(graph, node_ids),
        'waypoints': [{'id': n.id, 'name': n.name, 'kind': n.kind, 'x': n.x, 'y': n.y} for n in nodes],
        'transited_service_points': [n.name for n in nodes[1:-1] if n.service_point],
        'priority_runtime_edges': [e.id for e in edges if e.meta.get('nav2_runtime_test') == 'priority'],
    }


def validate_route(graph, node_ids, edge_ids, start, goal, costs=None, policy=None):
    """Return a list of problems (empty = valid): connectivity, endpoints, simple path, blocked, transit."""
    policy = policy or TransitPolicy()
    problems = []
    s, t = graph.node(start).id, graph.node(goal).id
    if not node_ids or node_ids[0] != s or node_ids[-1] != t:
        problems.append('wrong endpoints')
    if len(edge_ids) != max(len(node_ids) - 1, 0):
        problems.append('node/edge count mismatch')
    if len(set(node_ids)) != len(node_ids):
        problems.append('repeated node (loop)')
    for k, eid in enumerate(edge_ids):
        if eid not in graph.edge_index:
            problems.append(f'unknown edge {eid}')
            continue
        e = graph.edges[graph.edge_index[eid]]
        if k + 1 < len(node_ids) and (e.start != node_ids[k] or e.end != node_ids[k + 1]):
            problems.append(f'edge {eid} does not join {node_ids[k]}->{node_ids[k + 1]}')
        if costs is not None and not math.isfinite(costs[graph.edge_index[eid]]):
            problems.append(f'blocked edge {eid} used')
    if policy.mode == 'forbid':
        for nid in node_ids[1:-1]:
            if graph.node(nid).service_point:
                problems.append(f'transit through station node {graph.node(nid).name}')
    return problems


# ----------------------------------------------------------------------------------------------
# Ant Colony System
# ----------------------------------------------------------------------------------------------
def plan_route(graph: NavGraph, start, goal, cost_provider: CostProvider | None = None,
               config: AcoConfig | None = None, policy: TransitPolicy | None = None,
               pheromone: PheromoneStore | None = None) -> RouteResult:
    """Plan one route start -> goal (node id or name) with ACS. Deterministic for a given config.seed."""
    t_begin = time.perf_counter()
    provider = cost_provider or DistanceCost()
    cfg = config or AcoConfig()
    cfg.validate()
    policy = policy or TransitPolicy()
    s_node, t_node = graph.node(start), graph.node(goal)     # KeyError for unknown nodes
    s, t = graph.node_index[s_node.id], graph.node_index[t_node.id]
    costs = checked_costs(graph, provider)
    w = query_weights(graph, costs, policy, t)
    wl = w.tolist()
    result = RouteResult('no_route_found', s_node.id, t_node.id, cost_units=provider.units)
    base_stats = {'algorithm': 'ACS', 'config': asdict(cfg), 'transit_policy': asdict(policy),
                  'cost_label': provider.label, 'cost_synthetic': provider.synthetic}

    if s == t:
        result.status, result.node_ids, result.coordinates, result.total_cost = 'ok', [s_node.id], [s_node.xy], 0.0
        result.stats = {**base_stats, 'iterations': 0, 'runtime_s': time.perf_counter() - t_begin}
        result.executor = executor_metadata(graph, result.node_ids, [])
        return result

    usable = _usable_nodes(graph, s, t, wl, policy)
    if not any(usable[v] for ei, v in graph.out_edges(s) if v >= 0 and math.isfinite(wl[ei])):
        result.status = 'unreachable'
        result.stats = {**base_stats, 'iterations': 0, 'runtime_s': time.perf_counter() - t_begin}
        return result

    # Heuristic attractiveness per edge for this goal: eta = 1 / (c_ij + h_j), h_j a lower bound.
    if cfg.heuristic == 'goal':
        rate = _lower_bound_rate(graph, wl)
        tx, ty = t_node.xy
        h = [rate * math.hypot(n.x - tx, n.y - ty) for n in graph.nodes]
    else:
        h = [0.0] * len(graph.nodes)
    attract = [0.0] * len(graph.edges)
    for ei, e in enumerate(graph.edges):
        v = graph.node_index.get(e.end, -1)
        if v >= 0 and math.isfinite(wl[ei]):
            attract[ei] = (1.0 / (wl[ei] + h[v] + EPS)) ** cfg.beta

    rng = random.Random(cfg.seed)
    n_nodes = len(graph.nodes)
    max_steps = cfg.max_steps or n_nodes
    offsets, adj_edge, adj_target = graph.offsets, graph.adj_edge, graph.adj_target

    def construct(tau, tau0, greedy=False):
        visited = bytearray(n_nodes)
        visited[s] = 1
        u, path_e, total = s, [], 0.0
        for _ in range(max_steps):
            cand, score = [], []
            for k in range(offsets[u], offsets[u + 1]):
                v = adj_target[k]
                if v < 0 or visited[v] or not usable[v]:
                    continue
                ei = adj_edge[k]
                if attract[ei] <= 0.0:
                    continue
                cand.append(k)
                tv = tau[ei] if cfg.alpha == 1.0 else tau[ei] ** cfg.alpha
                score.append(tv * attract[ei])
            if not cand:
                return None, INF                        # dead end (all neighbours visited)
            if greedy or rng.random() < cfg.q0:
                j = max(range(len(cand)), key=score.__getitem__)   # first max = lowest edge id on ties
            else:
                r, acc, j = rng.random() * sum(score), 0.0, len(cand) - 1
                for idx, sc in enumerate(score):
                    acc += sc
                    if r <= acc:
                        j = idx
                        break
            k = cand[j]
            ei, v = adj_edge[k], adj_target[k]
            if not greedy:
                tau[ei] = (1.0 - cfg.xi) * tau[ei] + cfg.xi * tau0     # ACS local update
            path_e.append(ei)
            total += wl[ei]
            visited[v] = 1
            u = v
            if u == t:
                return path_e, total
        return None, INF

    def evaluate(path_e):
        """Route cost from the provider (route-dependent hook) plus the transit penalty."""
        penalty = sum(w[ei] - costs[ei] for ei in path_e)
        return provider.route_cost(graph, path_e, costs) + penalty, penalty

    # tau0. 'greedy' (default): 1/C_greedy. 'acs': 1/(n C_greedy), n = greedy route edge count, the path
    # analogue of ACS's 1/(n L_nn). Measured on WP03 (report section 5): 'acs' lets the colony concentrate
    # but locks in early on some queries; 'greedy' keeps pheromone weak and gave the best route quality.
    greedy_path, _ = construct([1.0] * len(graph.edges), 1.0, greedy=True)
    greedy_cost = evaluate(greedy_path)[0] if greedy_path else None
    ref_cost = greedy_cost if greedy_cost else n_nodes * float(np.mean(costs[np.isfinite(costs)]))
    n_scale = (len(greedy_path) if greedy_path else n_nodes) if cfg.tau0_mode == 'acs' else 1
    tau0_new = 1.0 / max(n_scale * ref_cost, EPS)
    if pheromone is not None:
        tau, tau0 = pheromone.get(t_node.id, tau0_new)
    else:
        tau, tau0 = [tau0_new] * len(graph.edges), tau0_new

    best_path, best_cost, best_pen, best_iter = None, INF, 0.0, -1
    history, ants_valid, ants_failed, stall, stop_reason, it = [], 0, 0, 0, 'max_iterations', 0
    for it in range(cfg.max_iterations):
        it_best_path, it_best_cost, it_costs = None, INF, []
        for _ in range(cfg.n_ants):
            path_e, _ = construct(tau, tau0)
            if path_e is None:
                ants_failed += 1
                continue
            ants_valid += 1
            c, pen = evaluate(path_e)
            it_costs.append(c)
            if c < it_best_cost - 1e-12:
                it_best_path, it_best_cost, it_best_pen = path_e, c, pen
        improved = it_best_path is not None and it_best_cost < best_cost - 1e-12
        if improved:
            best_path, best_cost, best_pen, best_iter = it_best_path, it_best_cost, it_best_pen, it
            stall = 0
        else:
            stall += 1
        if best_path is not None:                       # ACS global update on the best-so-far route
            deposit = cfg.rho / max(best_cost, EPS)
            for ei in best_path:
                tau[ei] = (1.0 - cfg.rho) * tau[ei] + deposit
        if cfg.keep_history:
            history.append({'iteration': it, 'best_so_far': best_cost if best_path else None,
                            'iteration_best': it_best_cost if it_best_path else None,
                            'iteration_mean': (sum(it_costs) / len(it_costs)) if it_costs else None,
                            'valid_ants': len(it_costs)})
        if best_path is not None and stall >= cfg.patience:
            stop_reason = 'patience'
            break

    stats = {**base_stats, 'iterations': it + 1, 'ants_total': ants_valid + ants_failed,
             'ants_valid': ants_valid, 'ants_failed': ants_failed, 'best_iteration': best_iter,
             'stop_reason': stop_reason, 'tau0': float(tau0),
             'greedy_cost': None if greedy_cost is None else float(greedy_cost),
             'warm_start': pheromone is not None, 'history': history,
             'runtime_s': time.perf_counter() - t_begin}
    result.stats = stats
    if best_path is None:
        return result                                    # status stays no_route_found
    result.status = 'ok'
    result.edge_ids = [graph.edges[ei].id for ei in best_path]
    result.node_ids = [s_node.id] + [graph.edges[ei].end for ei in best_path]
    result.coordinates = [graph.node(i).xy for i in result.node_ids]
    result.total_cost, result.transit_penalty = best_cost, best_pen
    result.executor = executor_metadata(graph, result.node_ids, result.edge_ids)
    return result


class AcoRouter:
    """Convenience wrapper: one graph, optional persistent pheromone. router.plan_route(start, goal, ...)."""

    def __init__(self, graph: NavGraph, config: AcoConfig | None = None, policy: TransitPolicy | None = None,
                 persistent_pheromone=False):
        self.graph = graph
        self.config = config or AcoConfig()
        self.policy = policy or TransitPolicy()
        self.pheromone = PheromoneStore(graph) if persistent_pheromone else None

    def plan_route(self, start_node, goal_node, cost_provider=None, config=None):
        return plan_route(self.graph, start_node, goal_node, cost_provider, config or self.config,
                          self.policy, self.pheromone)
