"""ACO Phase 2B and congestion-aware Dijkstra: temporal model, colonies, coordination and engine integration."""
from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import replace

import pytest

from csa2d.aco_phase2b import Aco2bPlanner, JointColony, SpaceTimeColony, _usable
from csa2d.cli import parse_config
from csa2d.contracts import RouteRequest
from csa2d.coordination import CongestionDijkstraPlanner
from csa2d.engine import CoordinationView, SimConfig, Simulation
from csa2d.layout import load_layout
from csa2d.routing import EtaModel, make_planner
from csa2d.temporal import (ReservationTable, RouteTimer, TemporalParams, TimedRoute, pair_cost, static_model,
                            td_dijkstra)


@pytest.fixture(scope='module')
def lay():
    return load_layout('wp03_plus')


@pytest.fixture(scope='module')
def sm(lay):
    return static_model(lay.graph, 1.0)


def scenario(**kwargs):
    return replace(SimConfig(layout='wp03_plus', stop_on_collision=True, lcr_f3=True), **kwargs)


def idx(g, name):
    return g.node_index[g.node(name).id]


def static_path(g, a, b):
    _, nodes, edges = g.shortest_path(a, b, weights=g.static_time)
    return [g.node_index[n] for n in nodes], [g.edge_index[e] for e in edges]


def timed(sm, timer, p, agv, nodes, edges, t0, now=0.0):
    return timer.time_route(agv, nodes, edges, t0, None, 0.0).build(sm, p, now)


# ------------------------------------------------------------------------------------------------ temporal model
def test_zones_are_symmetric_and_cover_docking_access(sm, lay):
    g = lay.graph
    for u, zone in enumerate(sm.zone):
        assert u in zone
        for v in zone:
            assert u in sm.zone[v]
    acc = g.node('ACC_Warehouse_03')
    near = [g.nodes[v].kind for v in sm.zone[idx(g, acc.name)]]
    assert 'staging' in near        # a robot docking at an access node interferes with the aisle in front of it


def test_corridor_ids_pair_reverse_edges(sm, lay):
    g = lay.graph
    for ei, e in enumerate(g.edges):
        rev = g.edge_index[int(e.meta['reverse_edge_id'])]
        assert sm.corr[ei] == sm.corr[rev] and sm.dir[ei] == -sm.dir[rev]


def test_pair_cost_is_space_time(sm, lay):
    """Opposite traversals of one corridor conflict only when their time windows overlap."""
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    a, b = 'N_WOUT', 'S_WOUT'
    n1, e1 = static_path(g, a, b)
    n2, e2 = static_path(g, b, a)
    A = timed(sm, timer, p, 'a', n1, e1, 0.0)
    B_now = timed(sm, timer, p, 'b', n2, e2, 0.0)
    B_late = timed(sm, timer, p, 'b', n2, e2, A.t_arr[-1] + 30.0)
    assert pair_cost(A, B_now, sm, p) > p.f_head
    assert pair_cost(A, B_late, sm, p) == 0.0
    assert pair_cost(A, B_now, sm, p) == pytest.approx(pair_cost(B_now, A, sm, p))


def test_occupied_now_free_later_and_empty_now_busy_later(sm, lay):
    """A corridor occupied now is free when the robot arrives later, and vice versa."""
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    n, e = static_path(g, 'N_WOUT', 'S_WOUT')
    other = timed(sm, timer, p, 'other', list(reversed(n)), [g.edge_index[int(g.edges[x].meta['reverse_edge_id'])]
                                                            for x in reversed(e)], 40.0)
    table = ReservationTable(sm, p, 0.0)
    table.add_route(other)
    early = timed(sm, timer, p, 'me', n, e, 0.0)
    meets = timed(sm, timer, p, 'me', n, e, 40.0)
    assert table.route_cost(early, {'me'}) == 0.0
    assert table.route_cost(meets, {'me'}) > 0.0


def test_uncertainty_margin_grows_with_lookahead(sm, lay):
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    n, e = static_path(g, 'N_WOUT', 'S_WOUT')
    near = timed(sm, timer, p, 'a', n, e, 0.0)
    far = timed(sm, timer, p, 'a', n, e, 30.0)
    w_near = near.node_iv[0][2] - near.node_iv[0][1]
    w_far = far.node_iv[0][2] - far.node_iv[0][1]
    assert w_far > w_near
    assert far.node_iv[0][3] < near.node_iv[0][3]          # lower confidence further ahead


def test_td_dijkstra_avoids_predicted_conflict_only_when_it_coincides(sm, lay):
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    s, t = idx(g, 'S_WIN'), idx(g, 'N_WIN')
    closed = [False] * len(g.edges)
    empty = ReservationTable(sm, p, 0.0)
    base = td_dijkstra(sm, timer, empty, p, s, t, 0.0, None, closed, set())
    n_rev, e_rev = list(reversed(base[1])), [g.edge_index[int(g.edges[x].meta['reverse_edge_id'])]
                                             for x in reversed(base[2])]
    busy = ReservationTable(sm, p, 0.0)
    busy.add_route(timed(sm, timer, p, 'other', n_rev, e_rev, 0.0))
    avoided = td_dijkstra(sm, timer, busy, p, s, t, 0.0, None, closed, set())
    assert avoided[1] != base[1]
    later = ReservationTable(sm, p, 0.0)
    later.add_route(timed(sm, timer, p, 'other', n_rev, e_rev, 200.0))
    assert td_dijkstra(sm, timer, later, p, s, t, 0.0, None, closed, set())[1] == base[1]


# ------------------------------------------------------------------------------------------------ colonies
def _planner(**params):
    pl = Aco2bPlanner(seed=3, params=params)
    pl.sm = None
    return pl


def _solve(pl, lay, table, start, goal, closed=None, seed=1):
    g = lay.graph
    pl.sm = static_model(g, pl.tp.zone_radius_m)
    timer = RouteTimer(pl.sm, EtaModel())
    closed = closed or [False] * len(g.edges)
    return pl.colony.solve('me', timer, table, idx(g, start), idx(g, goal), 0.0, None, closed, {'me'}, 5.0,
                           random.Random(seed))


def test_level1_routes_are_valid_distinct_and_deterministic(lay, sm):
    g = lay.graph
    table = ReservationTable(sm, TemporalParams(), 0.0)
    closed = [False] * len(g.edges)
    closed[g.edge_index[g.edges[0].id]] = True          # the only access edge into ACC_Dispatch_01
    none, info = _solve(_planner(), lay, table, 'ACC_Warehouse_01', 'ACC_Dispatch_01', closed)
    assert none == [] and info['failure'] == 'unreachable'
    closed = [False] * len(g.edges)
    _, path = static_path(g, 'ACC_Warehouse_01', 'ACC_Dispatch_01')
    aisle = next(ei for ei in path if g.edges[ei].meta['kind'] == 'aisle')
    closed[aisle] = True
    a, info = _solve(_planner(), lay, table, 'ACC_Warehouse_01', 'ACC_Dispatch_01', closed)
    b, _ = _solve(_planner(), lay, table, 'ACC_Warehouse_01', 'ACC_Dispatch_01', closed)
    assert [c.signature for c in a] == [c.signature for c in b]
    assert len({c.signature for c in a}) == len(a) >= 2
    for c in a:
        assert len(set(c.nodes)) == len(c.nodes)
        for k, ei in enumerate(c.edges):
            assert sm.start[ei] == c.nodes[k] and sm.end[ei] == c.nodes[k + 1] and not closed[ei]
        assert not any(sm.service[u] for u in c.nodes[1:-1])
    assert a[0].meta['J'] <= min(c.meta['J'] for c in a)
    assert info['iterations'] >= 1


def test_level1_without_seed_finds_alternative_under_congestion(lay, sm):
    """Pure ant search (no Dijkstra seed) still moves away from a predicted head-on conflict."""
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    s, t = 'S_WIN', 'N_WIN'
    nodes, edges = static_path(g, s, t)
    rev_e = [g.edge_index[int(g.edges[x].meta['reverse_edge_id'])] for x in reversed(edges)]
    busy = ReservationTable(sm, p, 0.0)
    busy.add_route(timed(sm, timer, p, 'other', list(reversed(nodes)), rev_e, 0.0))
    free = ReservationTable(sm, p, 0.0)
    pl = _planner(seed_td=False)
    c_free, _ = _solve(pl, lay, free, s, t)
    pl2 = _planner(seed_td=False)
    c_busy, _ = _solve(pl2, lay, busy, s, t)
    assert c_free[0].nodes == nodes
    assert c_busy[0].nodes != nodes
    assert c_busy[0].penalty < busy.route_cost(timed(sm, timer, p, 'me', nodes, edges, 0.0), {'me'})


def test_joint_colony_matches_exhaustive_optimum_and_beats_independent_choice():
    """Synthetic coupled problem: each robot's individually best candidate conflicts with the other's."""
    pl = _planner()
    ext = [[10.0, 12.0, 30.0], [10.0, 13.0, 25.0], [9.0, 11.0, 20.0]]
    conflict = {(0, 0, 1, 0): 15.0, (0, 0, 2, 0): 9.0, (1, 0, 2, 0): 12.0, (0, 1, 1, 1): 4.0, (1, 1, 2, 1): 3.0}

    def pair(i, k, j, l):
        key = (i, k, j, l) if i < j else (j, l, i, k)
        return conflict.get(key, 0.0)

    class Fake:
        def __init__(self, s):
            self.signature = s

    cands = [[Fake((i, k)) for k in range(3)] for i in range(3)]
    choice, J, J_cur, _ = JointColony(pl).solve(['a', 'b', 'c'], cands, ext, pair, random.Random(7))

    def total(c):
        return sum(ext[i][c[i]] for i in range(3)) + sum(pair(i, c[i], j, c[j]) for i in range(3) for j in range(i + 1, 3))

    optimum = min(total(c) for c in itertools.product(range(3), repeat=3))
    assert J == pytest.approx(optimum)
    assert J_cur == total([0, 0, 0]) and J < J_cur
    assert choice != [0, 0, 0]


# ------------------------------------------------------------------------------------------------ engine integration
def test_planner_registry_cli_and_parameters():
    _, cfg, _ = parse_config(['--planner', 'aco_2b', '--planner-param', 'n_ants=4', '--planner-param',
                              'joint=false', '--out-dir', '/tmp/x'])
    sim = Simulation(cfg)
    assert sim.planner.name == 'aco_2b' and sim.planner.ap.n_ants == 4 and sim.planner.ap.joint is False
    assert isinstance(make_planner('dijkstra_ca'), CongestionDijkstraPlanner)
    assert make_planner('aco_2a').name == 'aco'
    with pytest.raises(ValueError, match='unknown planner parameter'):
        make_planner('aco_2b', params={'bogus': 1})
    with pytest.raises(ValueError):
        make_planner('dijkstra', params={'n_ants': 1})


@pytest.mark.parametrize('planner', ['aco_2b', 'dijkstra_ca'])
def test_traffic_planners_complete_small_fleet(planner):
    sim = Simulation(scenario(agvs=3, products=3, planner=planner))
    sim.run()
    assert sim.status == 'completed', sim.reason
    assert not sim.collisions.collisions and not sim.collisions.static_hits
    calls = sim.metrics.planner_calls
    assert calls and all(c['planner'] == planner and c['cost_units'] == 's' for c in calls if c['status'] == 'ok')
    stats = sim.planner.stats()
    assert stats['requests'] == len(calls) and stats['coordination_rounds'] > 0


def test_aco_2b_is_deterministic():
    runs = []
    for _ in range(2):
        sim = Simulation(scenario(agvs=4, products=3, planner='aco_2b'))
        sim.run()
        runs.append([(e.t, e.kind, json.dumps(e.data, sort_keys=True, default=str)) for e in sim.bus.log])
    assert runs[0] == runs[1]


def test_request_time_coupling_avoids_known_route(lay):
    """The second robot's request sees the first robot's timed route and picks a conflict-free alternative."""
    sim = Simulation(scenario(agvs=2, products=1, planner='aco_2b'))
    g = sim.graph
    r1, r2 = sim.agvs['agv_01'], sim.agvs['agv_02']
    r1.body.x, r1.body.y = g.node('S_WOUT').xy
    r1.stage, r1.phase, r1.dest_node = 'PICKUP', 'ROUTE', 'N_WOUT'
    sim._install_route(r1, sim._plan(r1, 'S_WOUT', 'N_WOUT', 'pickup'))
    alone = make_planner('aco_2b').plan(RouteRequest('agv_02', 'N_WOUT', 'S_WOUT', sim.t, 'pickup'),
                                        Simulation(scenario(agvs=2, products=1)).planning_view())
    r2.body.x, r2.body.y = g.node('N_WOUT').xy
    coupled = sim.planner.plan(RouteRequest('agv_02', 'N_WOUT', 'S_WOUT', sim.t, 'pickup'), sim.planning_view())
    shared = set(alone.edge_ids)
    rev = {int(g.edges[g.edge_index[e]].meta['reverse_edge_id']) for e in r1.route.edge_ids}
    assert shared & rev                        # alone, it would drive head-on into agv_01's lane
    assert not (set(coupled.edge_ids) & rev)   # coupled, it takes another lane
    assert coupled.meta['predicted_conflict_s'] < 1.0


def test_coordination_reroutes_existing_route_through_validated_interface():
    """A route created WITHOUT knowledge of the other robot is repaired by a coordination round."""
    sim = Simulation(scenario(agvs=2, products=1, planner='aco_2b', max_time=300))
    g = sim.graph
    dij = make_planner('dijkstra')
    for name, src, dst in (('agv_01', 'S_WOUT', 'N_WOUT'), ('agv_02', 'N_WOUT', 'S_WOUT')):
        r = sim.agvs[name]
        r.body.x, r.body.y = g.node(src).xy
        r.body.yaw = math.atan2(g.node(dst).y - r.body.y, g.node(dst).x - r.body.x)
        r.stage, r.phase, r.leg, r.dest_node = 'PICKUP', 'ROUTE', 'PICKUP', dst
        sim._install_route(r, dij.plan(RouteRequest(name, src, dst, 0.0, 'pickup'), sim.planning_view()))
    sim.manager.agvs = {n: None for n in sim.agvs}
    before = {n: list(a.route_nodes) for n, a in sim.agvs.items()}
    for _ in range(200):
        sim.planner.coordinate(CoordinationView(sim))
        if sim.planner.stats_c['route_changes']:
            break
        sim.step()
    changed = [e for e in sim.bus.log if e.kind == 'route_changed' and e.data['reason'] == 'aco2b_coordination']
    assert changed, sim.planner.rounds
    agv = changed[0].data['agv']
    assert sim.agvs[agv].route_nodes != before[agv]
    assert sim.agvs[agv].route_nodes[-1] == before[agv][-1]


def test_explicit_fallback_is_logged(monkeypatch):
    pl = make_planner('aco_2b')
    monkeypatch.setattr(pl, '_solve', lambda *a, **k: (None, {'failure': 'forced'}))
    sim = Simulation(scenario(agvs=1, products=1), planner=pl)
    plan = pl.plan(RouteRequest('agv_01', 'N_WOUT', 'S_WOUT', 0.0, 'pickup'), sim.planning_view())
    assert plan.ok and plan.meta['fallback'] is True and plan.meta['source'] == 'fallback_static'
    assert pl.stats()['fallbacks'] == 1 and pl.fallbacks[0]['reason'] == 'forced'


def test_traffic_aware_travel_estimate_for_allocation():
    sim = Simulation(scenario(agvs=2, products=1, planner='aco_2b'))
    nominal = sim.travel_estimate('agv_01', 'Warehouse_01')
    aware = sim.travel_estimate('agv_01', 'Warehouse_01', traffic_aware=True)
    assert math.isfinite(aware) and aware >= nominal * 0.95
    est = sim.planner.estimate(sim.planning_view(), 'N_WOUT', 'ACC_Dispatch_01')
    assert est['travel_s'] > 0 and est['nodes'][0] == 'N_WOUT' and est['nodes'][-1] == 'ACC_Dispatch_01'
    # planners without estimate() keep the nominal estimate
    sim2 = Simulation(scenario(agvs=2, products=1))
    assert sim2.travel_estimate('agv_01', 'Warehouse_01', traffic_aware=True) == nominal


def test_requeue_clears_failed_maneuver_before_relocation():
    """Regression (engine): a failed RETREAT_BAY must not leak into the relocation PARK leg's recovery."""
    sim = Simulation(scenario(agvs=1, products=1))
    a = sim.agvs['agv_01']
    while a.task_id is None and sim.t < 30:
        sim.step()
    assert a.task_id is not None and a.leg == 'PICKUP'
    a.failed_maneuver = 'RETREAT_BAY'
    sim._requeue_before_pickup(a, 'test')
    assert a.failed_maneuver is None
    assert a.leg == 'PARK' or a.stage == 'UNRESOLVED'
