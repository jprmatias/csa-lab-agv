"""LCR hold memory (temporal.HoldMemory) and the planners that use it: dijkstra_ca_hm and aco_2c."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from csa2d.aco_phase2b import Aco2bPlanner, Aco2cPlanner
from csa2d.cli import parse_config
from csa2d.coordination import CongestionDijkstraHoldMemoryPlanner, CongestionDijkstraPlanner
from csa2d.engine import SimConfig, Simulation
from csa2d.layout import load_layout
from csa2d.routing import PLANNERS, EtaModel, make_planner
from csa2d.temporal import HoldMemory, ReservationTable, RouteTimer, TemporalParams, static_model, td_dijkstra


@pytest.fixture(scope='module')
def lay():
    return load_layout('wp03_plus')


@pytest.fixture(scope='module')
def sm(lay):
    return static_model(lay.graph, 1.0)


def idx(g, name):
    return g.node_index[g.node(name).id]


def snap(g, node, route, k, hold='FREE', phase='ROUTE', goal='g1'):
    x, y = g.node(node).xy
    return SimpleNamespace(x=x, y=y, phase=phase, hold=hold, route_nodes=tuple(route), route_index=k, goal_id=goal)


def ctx(g, t, **agvs):
    return SimpleNamespace(t=t, graph=g, agvs=agvs)


def route3(g):
    _, nodes, _ = g.shortest_path('S_WIN', 'N_WIN', weights=g.static_time)
    return [g.node(n).name for n in nodes]


# ------------------------------------------------------------------------------------------------ HoldMemory
def test_hold_memory_counts_passes_and_credits_held_time(lay, sm):
    g = lay.graph
    p = TemporalParams(hold_memory=True, hm_prior_passes=0.0, hm_tau_s=1e9)
    hm = HoldMemory(p)
    r = route3(g)
    hm.observe(ctx(g, 0.0, a=snap(g, r[1], r, 2)), sm)                  # reached r[1] (route_index 2)
    for t in (1.0, 2.0, 3.0):                                            # held at r[1] for 3 s
        hm.observe(ctx(g, t, a=snap(g, r[1], r, 2, hold='YIELDING')), sm)
    hm.observe(ctx(g, 4.0, a=snap(g, r[3], r, 4)), sm)                  # moved on: r[2], r[3] passed
    u = idx(g, r[1])
    assert hm.held == pytest.approx({u: 3.0})
    assert hm.passes[u] == pytest.approx(1.0)
    assert all(hm.passes[idx(g, n)] == pytest.approx(1.0) for n in r[2:4])
    e = hm.expected(len(g.nodes))
    assert e[u] == pytest.approx(3.0) and e[idx(g, r[2])] == 0.0


def test_hold_memory_ignores_free_robots_docking_and_long_gaps(lay, sm):
    g = lay.graph
    p = TemporalParams(hold_memory=True, hm_tau_s=1e9)
    hm = HoldMemory(p)
    r = route3(g)
    hm.observe(ctx(g, 0.0, a=snap(g, r[1], r, 2)), sm)
    hm.observe(ctx(g, 1.0, a=snap(g, r[1], r, 2)), sm)                                   # FREE: no credit
    hm.observe(ctx(g, 2.0, a=snap(g, r[1], r, 2, hold='YIELDING', phase='ENTER')), sm)   # not routing
    assert hm.total_held_s == 0.0
    hm.observe(ctx(g, 30.0, a=snap(g, r[1], r, 2, hold='PAUSING')), sm)                  # 28 s gap -> max_gap
    assert hm.total_held_s == pytest.approx(p.hm_max_gap_s)


def test_hold_memory_decays_shrinks_and_caps(lay, sm):
    g = lay.graph
    p = TemporalParams(hold_memory=True, hm_tau_s=100.0, hm_prior_passes=3.0)
    hm = HoldMemory(p)
    r = route3(g)
    u = idx(g, r[1])
    hm.observe(ctx(g, 0.0, a=snap(g, r[1], r, 2)), sm)
    hm.observe(ctx(g, 2.0, a=snap(g, r[1], r, 2, hold='YIELDING')), sm)
    first = hm.expected(len(g.nodes))[u]
    assert first == pytest.approx(2.0 / (math.exp(-0.02) + 3.0))        # 1 (decayed) pass + 3 pseudo passes
    hm.observe(ctx(g, 102.0, a=snap(g, r[1], r, 2)), sm)                # 100 s later: held and passes decay alike
    assert hm.held[u] == pytest.approx(2.0 * math.exp(-1.0))
    assert hm.expected(len(g.nodes))[u] < first                          # the prior does not decay: estimate fades
    big = HoldMemory(replace(p, hm_prior_passes=0.0, hm_weight=100.0))
    big.observe(ctx(g, 0.0, a=snap(g, r[1], r, 2)), sm)
    big.observe(ctx(g, 2.0, a=snap(g, r[1], r, 2, hold='YIELDING')), sm)
    assert big.expected(len(g.nodes))[u] == p.max_wait_s


def test_hold_between_nodes_is_attributed_to_the_next_route_node(lay, sm):
    g = lay.graph
    hm = HoldMemory(TemporalParams(hold_memory=True))
    e = max(g.edges, key=lambda e: math.dist(g.node(e.start).xy, g.node(e.end).xy))     # longest edge
    a, b = g.node(e.start), g.node(e.end)
    assert math.dist(a.xy, b.xy) >= 2.0
    s = snap(g, a.name, [a.name, b.name], 1, hold='YIELDING')
    s.x, s.y = (a.xy[0] + b.xy[0]) / 2, (a.xy[1] + b.xy[1]) / 2
    assert hm._attribute(s, sm, g) == idx(g, b.name)


# ------------------------------------------------------------------------------------------------ cost model
def test_hold_memory_is_an_expected_wait_not_an_added_cost(lay, sm):
    g = lay.graph
    p = TemporalParams()
    timer = RouteTimer(sm, EtaModel())
    s, t = idx(g, 'S_WIN'), idx(g, 'N_WIN')
    closed = [False] * len(g.edges)
    base = td_dijkstra(sm, timer, ReservationTable(sm, p, 0.0), p, s, t, 0.0, None, closed, set())
    zero = ReservationTable(sm, p, 0.0)
    zero.hm = [0.0] * len(g.nodes)
    assert td_dijkstra(sm, timer, zero, p, s, t, 0.0, None, closed, set())[:3] == base[:3]
    # a large expected hold at an interior node of the base route makes the search avoid it (if it can)
    hot = ReservationTable(sm, p, 0.0)
    hot.hm = [0.0] * len(g.nodes)
    for u in base[1][1:-1]:
        hot.hm[u] = p.max_wait_s
    avoided = td_dijkstra(sm, timer, hot, p, s, t, 0.0, None, closed, set())
    assert avoided[1] != base[1]
    # the predicted wait (occupancy model) and the remembered hold are combined by max, never summed
    tr = ReservationTable(sm, p, 0.0)
    u, ei = base[1][1], base[2][1]
    w0 = timer._wait(tr, u, ei, 0.0, 1.0, set(), p)
    tr.hm = [0.0] * len(g.nodes)
    tr.hm[u] = 3.0
    assert timer._wait(tr, u, ei, 0.0, 1.0, set(), p) == pytest.approx(max(w0, 3.0))


# ------------------------------------------------------------------------------------------------ planners
def test_registry_defaults_and_overrides():
    assert {'dijkstra_ca_hm', 'aco_2c'} <= set(PLANNERS)
    assert isinstance(make_planner('aco_2c'), Aco2cPlanner) and make_planner('aco_2c').tp.hold_memory
    assert isinstance(make_planner('dijkstra_ca_hm'), CongestionDijkstraHoldMemoryPlanner)
    assert make_planner('dijkstra_ca_hm').tp.hold_memory
    assert not make_planner('aco_2b').tp.hold_memory and make_planner('aco_2b').hmem is None
    assert not make_planner('dijkstra_ca').tp.hold_memory
    pl = make_planner('aco_2c', params={'hm_weight': '2', 'hm_tau_s': 60})
    assert pl.tp.hm_weight == 2.0 and pl.tp.hm_tau_s == 60.0 and pl.ap.n_ants == Aco2bPlanner().ap.n_ants
    assert make_planner('aco_2c', params={'hold_memory': 'false'}).hmem is None
    _, cfg, _ = parse_config(['--planner', 'aco_2c', '--planner-param', 'hm_weight=2', '--out-dir', '/tmp/x'])
    assert cfg.planner == 'aco_2c' and cfg.planner_params == {'hm_weight': '2'}
    assert issubclass(CongestionDijkstraHoldMemoryPlanner, CongestionDijkstraPlanner)


def scenario(**kw):
    return replace(SimConfig(layout='wp03_plus', stop_on_collision=True, lcr_f3=True), **kw)


@pytest.mark.parametrize('planner', ['aco_2c', 'dijkstra_ca_hm'])
def test_hold_memory_planners_complete_small_fleet_and_report(planner):
    sim = Simulation(scenario(agvs=4, products=4, planner=planner))
    sim.run()
    assert sim.status == 'completed', sim.reason
    assert not sim.collisions.collisions and not sim.collisions.static_hits
    st = sim.planner.stats()['hold_memory']
    assert st['observations'] > 0 and st['observed_passes'] > 0


def test_aco_2c_is_deterministic():
    runs = []
    for _ in range(2):
        sim = Simulation(scenario(agvs=4, products=3, planner='aco_2c'))
        sim.run()
        runs.append([(e.t, e.kind, json.dumps(e.data, sort_keys=True, default=str)) for e in sim.bus.log])
    assert runs[0] == runs[1]


def test_hold_memory_off_reproduces_the_baseline_exactly():
    """aco_2c with hold_memory=false IS aco_2b: same events (only the planner name differs)."""
    logs = []
    for planner, params in (('aco_2b', {}), ('aco_2c', {'hold_memory': False})):
        sim = Simulation(scenario(agvs=4, products=3, planner=planner, planner_params=params))
        sim.run()
        logs.append([(e.t, e.kind, json.dumps(e.data, sort_keys=True, default=str).replace('aco_2c', 'aco_2b')
                      .replace('aco_phase2c', 'aco_phase2b')) for e in sim.bus.log])
    assert logs[0] == logs[1]
