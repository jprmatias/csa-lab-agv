"""Fleet scalability: WP03+ XL layout (30 Homes), fleet initialisation 5..30, fair spawn pools, the two layout-gated
corrections (final-parking arrival check, continuous detour check), fleet metrics, workload identity across fleet
sizes, end-to-end 20/30-AGV production with Final Return-to-Home, GUI selection and the benchmark harness."""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import replace

import pytest
import yaml

from csa2d import LAYOUTS, SCRIPTS
from csa2d.cli import parse_config
from csa2d.continuous import schedule_digest
from csa2d.engine import SimConfig, Simulation
from csa2d.layout import load_layout, validate_layout
from csa2d.metrics import summarise
from csa2d.plant import PathLine
from csa2d.traffic import plan_detour

FLEETS = (5, 10, 15, 20, 25, 30)
PROFILE = (('N', 'normal', 60.0, 120.0), ('P', 'overload', 60.0, 360.0))


@pytest.fixture(scope='module')
def xl():
    return load_layout('wp03_plus_xl')


@pytest.fixture(scope='module')
def plus():
    return load_layout('wp03_plus')


def cfg(**kw):
    base = dict(layout='wp03_plus_xl', agvs=5, stop_on_collision=True, lcr_f3=True, planner='dijkstra_ca')
    base.update(kw)
    return SimConfig(**base)


# ---------------------------------------------------------------------------------------------------- layout
def test_xl_layout_validates_and_keeps_the_wp03_plus_production_area(xl, plus):
    rep = validate_layout(xl)
    assert rep['ok'], [c for c in rep['checks'] if not c['ok']]
    assert xl.counts == dict(plus.counts, Home=30)
    for sid, st in plus.stations.items():                      # every WP03+ station / Home pose unchanged
        assert xl.stations[sid] == st, sid
    assert (xl.path / 'map.pgm').read_bytes() == (plus.path / 'map.pgm').read_bytes()
    man = xl.manifest
    assert man['graph']['validation'] == 'PASS' and man['home_access_all_enter_exit_both_sides']
    assert man['home_lane_distances_ok'] and man['final_parking_arrival_check'] == 'pose'
    assert man['detour_check'] == 'segments' and not man['gazebo_validated']
    # WP03+ itself is unchanged by the XL generator (historical layout, no XL keys)
    assert len(plus.homes) == 16 and 'detour_check' not in plus.manifest


def test_xl_routes_between_all_wp03_plus_stations_cost_exactly_the_same(xl, plus):
    ids = list(plus.stations)
    for s, t in itertools.permutations(ids, 2):
        a = plus.graph.shortest_path(plus.station_node[s], plus.station_node[t])[0]
        b = xl.graph.shortest_path(xl.station_node[s], xl.station_node[t])[0]
        assert a == pytest.approx(b, abs=1e-9), (s, t)


def test_every_home_reaches_every_station_both_ways_without_transiting_a_home(xl):
    for h in xl.homes:
        for sid in xl.stations:
            if sid == h:
                continue
            c1, nodes1, _ = xl.graph.shortest_path(xl.station_node[h], xl.station_node[sid])
            c2, nodes2, _ = xl.graph.shortest_path(xl.station_node[sid], xl.station_node[h])
            assert math.isfinite(c1) and math.isfinite(c2), (h, sid)
            for nodes in (nodes1, nodes2):            # no Home / station node is used as a waypoint
                assert not any(xl.graph.node(n).service_point for n in list(nodes)[1:-1]), (h, sid)


def test_home_geometry_separation_and_independent_access(xl):
    man = xl.manifest['home_access']
    homes = [(h, xl.stations[h]['x'], xl.stations[h]['y']) for h in xl.homes]
    assert len(homes) == 30 and len({(x, y) for _, x, y in homes}) == 30
    min_sep = min(math.dist(a[1:], b[1:]) for a, b in itertools.combinations(homes, 2))
    assert min_sep >= 0.84 - 1e-9                             # same pitch as WP03 (physical clearance 0.60 m)
    for h, x, y in homes:
        rec = man[h]
        assert rec['corridor_both_sides'] and rec['enter_exit_both_sides'], h
        assert {s['staging'][:1] for s in rec['sides'].values()} == {'W' if x < 0 else 'E'}
        assert xl.geo.clearance(x, y) >= xl.model['costmap_robot_radius_m']
        if int(h.split('_')[1]) > 16:
            assert rec['min_distance_to_other_lanes_m'] >= 0.90, h
    assert [(s['x'], s['y']) for s in xl.spawns] == [(xl.stations[f'Home_{i:02d}']['x'],
                                                     xl.stations[f'Home_{i:02d}']['y']) for i in range(1, 31)]


# ------------------------------------------------------------------------------------------ fleet initialisation
@pytest.mark.parametrize('n', FLEETS)
def test_fleet_initialisation(xl, n):
    sim = Simulation(cfg(agvs=n), layout=xl)
    assert list(sim.agvs) == [f'agv_{i:02d}' for i in range(1, n + 1)]
    assert len({id(a) for a in sim.agvs.values()}) == n and len({id(a.body) for a in sim.agvs.values()}) == n
    for i, (name, a) in enumerate(sim.agvs.items(), 1):
        assert a.home == f'Home_{i:02d}'                        # agv_NN at Home_NN for every fleet size
        assert (a.body.x, a.body.y) == (xl.stations[a.home]['x'], xl.stations[a.home]['y'])
    pts = [a.body.xy for a in sim.agvs.values()]
    assert min((math.dist(p, q) for p, q in itertools.combinations(pts, 2)), default=9) >= 0.60
    assert len(sim.manager.agvs) == n and sim.max_moving == n             # Task Manager slots, no movement cap
    snap = sim.snapshot()
    assert set(snap['agvs']) == set(sim.agvs)
    assert sim.collisions.collisions == [] and sim.collisions.static_hits == []


def test_fleet_sizes_beyond_the_layout_are_rejected(xl, plus):
    with pytest.raises(ValueError, match='1..16'):
        Simulation(replace(cfg(agvs=20), layout='wp03_plus'), layout=plus)
    with pytest.raises(ValueError, match='1..30'):
        Simulation(cfg(agvs=31), layout=xl)
    with pytest.raises(SystemExit):
        parse_config(['--agvs', '31'])
    _, c, _ = parse_config(['--layout', 'wp03_plus_xl', '--agvs', '30'])
    assert (c.layout, c.agvs) == ('wp03_plus_xl', 30)


def test_spawn_pool_fleet_permutes_ids_over_the_same_homes(xl, plus):
    occupied = {}
    for seed in (1, 2, 3):
        sim = Simulation(cfg(agvs=20, shuffle_spawns=True, spawn_pool='fleet', seed=seed), layout=xl)
        occupied[seed] = {a.name: a.home for a in sim.agvs.values()}
        assert set(occupied[seed].values()) == {f'Home_{i:02d}' for i in range(1, 21)}
    assert len({tuple(sorted(o.items())) for o in occupied.values()}) == 3     # the seed changes the id mapping
    again = Simulation(cfg(agvs=20, shuffle_spawns=True, spawn_pool='fleet', seed=2, planner='aco_2b'), layout=xl)
    assert {a.name: a.home for a in again.agvs.values()} == occupied[2]        # independent of the algorithm
    # historical pool unchanged: sample from every spawn
    hist = Simulation(SimConfig(layout='wp03_plus', agvs=15, shuffle_spawns=True, seed=42), layout=plus)
    import random
    expected = random.Random('csa2d-spawns:42').sample(plus.spawns, 15)
    assert [(a.body.x, a.body.y) for a in hist.agvs.values()] == [(s['x'], s['y']) for s in expected]


# ------------------------------------------------------------------------------------- layout-gated corrections
def test_layout_gated_corrections_resolve_from_the_manifest(xl, plus):
    assert Simulation(cfg(), layout=xl).park_arrival_at_rest is False
    assert Simulation(cfg(), layout=xl).detour_segments is True
    hist = Simulation(SimConfig(layout='wp03_plus'), layout=plus)
    assert hist.park_arrival_at_rest is True and hist.detour_segments is False
    forced = Simulation(cfg(park_arrival_check='at_rest', detour_check='samples'), layout=xl)
    assert forced.park_arrival_at_rest is True and forced.detour_segments is False
    with pytest.raises(ValueError):
        Simulation(cfg(detour_check='bogus'), layout=xl)


def test_final_parking_arrival_check_pose_vs_at_rest(xl):
    from csa2d.final_parking import FinalParking
    sim = Simulation(cfg(agvs=1, final_return_home=True), layout=xl)
    fp = FinalParking(sim)
    a = sim.agvs['agv_01']
    a.body.v = 0.2                          # route ended ON the pose with the approach speed of that step
    assert fp.at_pose(a, 'Home_01', at_rest=False) and not fp.at_pose(a, 'Home_01')
    a.body.x += 0.02
    assert not fp.at_pose(a, 'Home_01', at_rest=False)


class _ThinWall:
    """Map stub: free everywhere except a 4 cm thin obstacle between the path and its lateral detour."""
    resolution = 0.05

    def clearance(self, x, y):
        return 0.0 if (0.30 <= x <= 0.35 and -0.08 <= y <= -0.02) else 2.0


def test_detour_segment_check_rejects_a_chord_through_an_obstacle():
    path = PathLine([(0.0, 0.0), (0.0, -6.0)])
    q = (0.0, -0.35)                          # stationary peer right ahead: short lateral ramp from the robot
    res_s, new_s, _ = plan_detour(path, 0.0, (0.0, 0.0), q, _ThinWall(), [], segment_check=False)
    res_g, new_g, _ = plan_detour(path, 0.0, (0.0, 0.0), q, _ThinWall(), [], segment_check=True)
    assert res_s == 'detour' and res_g == 'detour'

    def crosses(p):
        pts = p.pts
        return any(_ThinWall().clearance(x0 + (x1 - x0) * k / 50, y0 + (y1 - y0) * k / 50) == 0.0
                   for (x0, y0), (x1, y1) in zip(pts, pts[1:]) for k in range(51))
    assert crosses(new_s)                     # historical sample-only check: the chord cuts the obstacle
    assert not crosses(new_g)                 # segment check: the other side, obstacle-free
    assert new_s.pts[1][0] > 0 > new_g.pts[1][0]


# ------------------------------------------------------------------------------- workload identity, metrics, e2e
def test_dynamic_workload_identical_across_fleet_sizes(xl):
    digests, mixes = set(), set()
    for n in (5, 15, 30):
        sim = Simulation(cfg(agvs=n, arrival_mode='dynamic', demand_profile=PROFILE, production_duration=120.0,
                             max_time=200.0, shuffle_spawns=True, spawn_pool='fleet', seed=n), layout=xl)
        while sim.t < 121.0 and not sim.finished:
            sim.step()
        orders = list(sim.continuous.orders.values())
        assert len(orders) == len(sim.continuous.generator.schedule())
        digests.add(schedule_digest(orders))
        mixes.add(tuple((o.order_id, o.variant, o.quality) for o in orders))
    assert len(digests) == 1 and len(mixes) == 1


@pytest.fixture(scope='module')
def run30(xl):
    """30 AGVs, saturated 240 s window, FIFO + Dijkstra CA, drain + Final Return-to-Home; invariants every tick."""
    sim = Simulation(cfg(agvs=30, arrival_mode='saturated', production_duration=240.0, max_drain_time=1800.0,
                         final_return_home=True, max_time=2400.0), layout=xl)
    names = set(sim.agvs)
    max_moving = 0
    while not sim.finished:
        sim.step()
        if sim.k % 20 == 0:
            assert set(sim.agvs) == names                                         # no phantom / dropped AGVs
            prods = list(sim.factory.products)
            assert len(prods) == len(set(prods))
            owners = [t.agv_id for t in sim.manager.tasks.values() if t.state in ('ASSIGNED', 'IN_TRANSIT')]
            assert len(owners) == len(set(owners))                               # one active task per AGV
            pts = [a.body.xy for a in sim.agvs.values()]
            assert min(math.dist(p, q) for p, q in itertools.combinations(pts, 2)) > 0.30
            max_moving = max(max_moving, sum(abs(a.body.v) > 0.01 for a in sim.agvs.values()))
    return sim, summarise(sim), max_moving


def test_thirty_agvs_end_to_end_production_and_return_home(run30):
    sim, m, max_moving = run30
    assert m['run']['outcome'] == 'completed', m['run']['reason']
    assert m['traffic']['collision_count'] == 0 and m['traffic']['static_contact_count'] == 0
    assert m['traffic']['unresolved'] == []
    c = m['continuous']
    assert c['counts']['unfinished'] == 0 and c['counts']['products_terminal'] > 0
    assert m['final_parking']['parked_agvs'] == 30 == m['final_parking']['required_agvs']
    assert sorted(m['final_parking']['homes'].values()) == sorted(f'Home_{i:02d}' for i in range(1, 31))
    assert sim.max_moving == 30 and max_moving > 5                              # no movement cap below the fleet


def test_fleet_metrics_are_consistent(run30):
    sim, m, _ = run30
    fl = m['fleet']
    robots = m['robots']
    assert fl['agvs'] == 30 == len(robots)
    assert fl['distance_m'] == pytest.approx(sum(r['distance_m'] for r in robots.values()), abs=0.05)
    assert fl['loaded_distance_m'] + fl['empty_distance_m'] == pytest.approx(fl['distance_m'], abs=0.05)
    assert 0 < fl['loaded_distance_m'] < fl['distance_m']
    assert fl['tasks_completed']['total'] == sum(t.state == 'COMPLETED' for t in sim.manager.tasks.values())
    assert 0 <= fl['longest_standstill_s'] <= sim.t
    assert m['performance']['peak_rss_mb'] > 0
    for r in robots.values():
        assert r['loaded_distance_m'] <= r['distance_m'] + 1e-6


def test_twenty_agvs_dynamic_demand_with_rolling_horizon_and_aco(xl):
    sim = Simulation(cfg(agvs=20, arrival_mode='dynamic', demand_profile=PROFILE, production_duration=120.0,
                         max_drain_time=1800.0, final_return_home=True, max_time=2400.0, planner='aco_2b',
                         allocator='rolling_horizon', shuffle_spawns=True, spawn_pool='fleet', seed=3), layout=xl)
    sim.run()
    m = summarise(sim)
    assert m['run']['outcome'] == 'completed', m['run']['reason']
    assert m['traffic']['collision_count'] == 0 and m['traffic']['static_contact_count'] == 0
    assert m['final_parking']['parked_agvs'] == 20
    pol = m['algorithms']['allocation_policy']
    assert pol and m['algorithms']['allocator']['committed'] > 0
    awarded = [e.data for e in sim.bus.log if e.kind == 'task_assigned']
    assert len({d['task'] for d in awarded}) == len(awarded)                     # no duplicated award


# --------------------------------------------------------------------------------------------- GUI / harness
def test_gui_fleet_selection_drives_the_engine_and_matches_headless(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp
    pg.display.init()
    pg.font.init()
    try:
        c = cfg(agvs=20, arrival_mode='dynamic', demand_profile=PROFILE, production_duration=120.0,
                max_drain_time=1200.0, final_return_home=True, max_time=1800.0)
        headless = Simulation(c)
        headless.run()
        app = FactoryApp(pg.display.set_mode((1100, 700)), c, paused=True)
        app.action('Play')
        count = 0
        for key in ('Labels', 'Traffic', 'Routes'):
            app.action(key)
        while not app.sim.finished:
            app.advance((.013, .071, .05)[count % 3], wall_budget=None)
            if count % 15 == 0:
                app.draw()
            count += 1
        app.draw()
        assert app.sim.bus.log == headless.bus.log and app.sim.snapshot() == headless.snapshot()
        assert len(app.sim.agvs) == 20
        app.selected = 'agv_20'                                   # every AGV selectable / drawable
        app.draw()
    finally:
        pg.quit()


def test_benchmark_harness_matrix_and_commands():
    sys.path.insert(0, str(SCRIPTS / 'experiments'))
    import fleet_scalability as fs
    main = fs.suite('main')
    assert len(main) == 240 == len(set(main))
    assert {j[1] for j in main} == set(FLEETS) and {j[0] for j in main} == {'SAT', 'DYN'}
    assert {j[3] for j in main} == {'fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b'} and {j[4] for j in main} == {25}
    dirs = {fs.run_dir('/tmp/x', *j) for j in main + fs.suite('reference') + fs.suite('wip')}
    assert len(dirs) == 240 + 60 + 18
    cmd = fs.command('DYN', 30, 4, 'rh_aco2b', 25, '/tmp/x')
    for flag in ('--layout wp03_plus_xl', '--agvs 30', '--arrival-mode dynamic', '--spawn-pool fleet',
                 '--planner aco_2b', '--allocator rolling_horizon', '--max-in-system 25', '--final-return-home',
                 '--max-drain-time 3600'):
        assert flag in ' '.join(cmd), flag
    # the only difference between two fleet sizes of a matched comparison is --agvs
    a, b = fs.command('SAT', 5, 1, 'fifo_dca', 25, 'o'), fs.command('SAT', 30, 1, 'fifo_dca', 25, 'o')
    assert [x for x, y in zip(a, b) if x != y] == ['5']
