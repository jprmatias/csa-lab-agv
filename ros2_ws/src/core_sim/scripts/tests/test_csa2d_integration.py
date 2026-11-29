"""End-to-end acceptance of the CSA 2D runner and extension interfaces (A–J)."""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from conflict_resolution import ConflictArbiter
from generate_wp03_plus import home_access_report
from csa2d import SCRIPTS
from csa2d.allocation import SequenceMockAllocator
from csa2d.contracts import Assignment, RouteRequest
from csa2d.engine import SimConfig, Simulation
from csa2d.layout import area_of, load_layout, validate_layout
from csa2d.metrics import export
from csa2d.routing import AcoPlanner, DijkstraPlanner


def scenario(**kwargs):
    return replace(SimConfig(layout='wp03_plus', stop_on_collision=True, lcr_f3=True), **kwargs)


def step_until(sim, condition, limit):
    while not condition() and not sim.finished and sim.t < limit:
        sim.step()
    assert condition(), (sim.t, sim.reason)


def events(sim, kind):
    return [e for e in sim.bus.log if e.kind == kind]


def assert_success(sim, products, tasks=None):
    assert sim.status == 'completed', sim.reason
    assert sim.outcome == 'completed'
    assert len(sim.completed_at) == products
    assert not sim.collisions.collisions
    assert not sim.collisions.static_hits
    assert all(a.stage != 'UNRESOLVED' and not a.task_id for a in sim.agvs.values())
    assert all(p.state in ('COMPLETED', 'REJECTED') and p.reserved_station_id is None
               and p.station_id is None for p in sim.factory.products.values())
    assert all(t.state == 'COMPLETED' for t in sim.manager.tasks.values())
    if tasks is not None:
        assert len(sim.manager.tasks) == tasks
    assert all(task.startswith('park:') for task in sim.docks.by_task)
    assert all(task.startswith('park:') for task in sim.docks.held.values())
    assert set(sim.docks.owners) == set(sim.docks.by_task)
    for bay, tid in sim.docks.held.items():
        assert bay in sim.docks.by_task[tid]
        assert sim.docks.owners[tid] in sim.agvs
    assert len(events(sim, 'run_finished')) == 1


@pytest.fixture(scope='module')
def fleet5():
    sim = Simulation(scenario())
    sim.run()
    return sim


def test_a_dijkstra_production_and_quality(fleet5):
    assert_success(fleet5, 5, 17)
    assert isinstance(fleet5.planner, DijkstraPlanner)
    assert [p.state for p in fleet5.factory.products.values()] == [
        'COMPLETED', 'COMPLETED', 'REJECTED', 'COMPLETED', 'COMPLETED']
    assert fleet5.factory.products['P002'].reworked
    assert len(events(fleet5, 'task_available')) == len(events(fleet5, 'task_assigned')) == 17
    assert len(events(fleet5, 'pickup_confirmed')) == len(events(fleet5, 'delivery_confirmed')) == 17
    assert events(fleet5, 'processing_finished') and events(fleet5, 'waypoint_reached')


def test_b_aco_phase2a_executes_real_routes():
    sim = Simulation(scenario(agvs=1, products=1, planner='aco'))
    assert isinstance(sim.planner, AcoPlanner)
    a = sim.agvs['agv_01']
    step_until(sim, lambda: a.goal_active, 10)
    plan = a.route
    assert plan.meta['algorithm'] == 'aco_phase2a'
    assert plan.ok and plan.edge_ids
    for eid, u, v in zip(plan.edge_ids, plan.node_ids, plan.node_ids[1:]):
        edge = sim.graph.edges[sim.graph.edge_index[eid]]
        assert (edge.start, edge.end) == (u, v)
    sim.run()
    assert_success(sim, 1, 3)
    traversed = [e.data['node'] for e in events(sim, 'waypoint_reached') if e.data['agv'] == a.name]
    assert traversed[:len(plan.node_names)] == plan.node_names
    assert all(call['planner'] == 'aco' for call in sim.metrics.planner_calls)


def test_c_sequence_candidates_commitments_dependencies_and_updates():
    class UpdatingAllocator(SequenceMockAllocator):
        def __init__(self):
            super().__init__(k=3)
            self.revised = False
            self.saw_dependency = False

        def allocate(self, ctx):
            for task in ctx.pending:
                if task.predecessor:
                    assert task.predecessor in ctx.completed
                    self.saw_dependency = True
                assert task.processing_s >= 0
            for agv, commitment in ctx.commitments.items():
                assert ctx.agvs[agv].task_id == commitment.task_id
                assert ctx.reservations[commitment.destination] == commitment.task_id
                assert commitment.state in ('ASSIGNED', 'IN_TRANSIT')
            for agv in ctx.agvs.values():
                if len(agv.queue) >= 2 and agv.task_id and not self.revised:
                    assert set(agv.queue) <= {task.task_id for task in ctx.pending}
                    assert not set(agv.queue) & set(ctx.reservations.values())
                    assert math.isfinite(ctx.travel_estimate(agv.id, 'Assembly_01', from_station='Warehouse_01'))
                    self.revised = True
                    return [Assignment(agv.id, agv.queue[::-1]), Assignment(agv.id, [agv.queue[0]])]
            return super().allocate(ctx)

    allocator = UpdatingAllocator()
    sim = Simulation(scenario(agvs=2, products=5, interval=0.5, planning_period=1, max_moving=1),
                     allocator=allocator)
    while not sim.finished:
        sim.step()
        assert sum(a.task_id is not None for a in sim.agvs.values()) <= 1
        queued = [tid for a in sim.agvs.values() for tid in a.queue]
        assert len(queued) == len(set(queued))
        assert not set(queued) & set(sim.docks.by_task)
    assert_success(sim, 5, 17)
    assert allocator.revised and allocator.saw_dependency
    assert sim.queued_starts and events(sim, 'plan_updated')
    assert sum(c['rejected'] for c in sim.metrics.alloc_calls) >= 1
    assert len({e.data['task'] for e in events(sim, 'task_assigned')}) == 17


def test_d_external_planning_closure_and_route_replacement():
    sim = Simulation(scenario(agvs=1, products=1, route_cost='time'))
    a = sim.agvs['agv_01']
    step_until(sim, lambda: a.goal_active and a.body.v > 0.1 and 0 < a.node_idx < len(a.route_nodes), 8)
    old = a.route
    start = a.route_nodes[a.node_idx]
    req = RouteRequest(a.name, start, a.dest_node, sim.t, 'external', a.task_id)
    future = sim.planner.plan(req, sim.planning_view())
    assert len(future.edge_ids) > 2
    edge = future.edge_ids[1]
    sim.set_edge_penalty(edge, 1000)
    ctx = sim.planning_view()
    assert ctx.agvs[a.name].v > 0 and ctx.active_routes[a.name].node_names == old.node_names
    assert ctx.edge_penalty_s[ctx.graph.edge_index[edge]] == 1000
    assert ctx.prediction().agv_windows[a.name] and ctx.congestion
    assert ctx.conflicts == ()

    class PredictionAwareMock:
        def plan(self, req, ctx):
            resources = ctx.prediction()
            assert resources.node_windows and resources.corridor_windows
            return DijkstraPlanner(cost='time').plan(req, ctx)

    plan = PredictionAwareMock().plan(req, ctx)
    assert plan.ok and edge not in plan.edge_ids
    before = (a.body.xy, a.body.yaw, a.goal_id)
    with pytest.raises(ValueError, match='geometry'):
        sim.replace_route(a.name, replace(plan, coords=[(100, 100)] + plan.coords[1:]))
    assert sim.replace_route(a.name, plan) is plan
    assert (a.body.xy, a.body.yaw, a.goal_id) == before
    sim.set_edge_penalty(edge, 0)
    blocked = next(e for e in plan.edge_ids if e not in future.edge_ids)
    sim.block_edge(blocked)
    assert blocked in sim.planning_view().blocked_edges
    assert blocked not in a.route.edge_ids
    assert sim.request_replan(a.name) is not None
    assert a.route.node_names[-1] == a.dest_node
    sim.run()
    assert_success(sim, 1, 3)


def test_e_traffic_prediction_vs_movement():
    sim = Simulation(scenario(agvs=1, products=1))
    a = sim.agvs['agv_01']
    step_until(sim, lambda: a.goal_active and a.body.v > .4 and a.edge_id is not None, 12)
    initial = sim.snapshot_agvs()[a.name]
    pred = sim.prediction()
    windows = pred.agv_windows[a.name]
    assert initial.remaining_m > 0 and initial.eta > sim.t and len(windows) > 2
    current = windows[0]
    assert current.edge_id == initial.edge_id and current.t_in == sim.t
    assert pred.occupancy(current.edge_id, sim.t, current.t_out) == [current]
    assert pred.corridor_load(current.corridor, sim.t, current.t_out) == [current]
    destination = sim.graph.node(initial.destination_node).id
    assert pred.node_occupancy(destination, initial.eta - .01, initial.eta + .01)
    assert not pred.head_on_conflicts()
    step_until(sim, lambda: a.goal_id != initial.goal_id or a.phase != 'ROUTE', 100)
    actual = {edge: (enter, leave) for name, edge, enter, leave in sim.metrics.edge_traversals if name == a.name}
    assert actual[current.edge_id][0] <= current.t_in
    assert abs(actual[current.edge_id][1] - current.t_out) < 1.0
    assert abs(sim.t - initial.eta) < 8.0
    print(f'Traffic prediction errors: first edge exit {actual[current.edge_id][1] - current.t_out:+.3f} s, '
          f'pickup approach ETA {sim.t - initial.eta:+.3f} s')


def test_e_traffic_prediction_recognises_head_on_and_node_overlap():
    sim = Simulation(scenario(agvs=2, products=1))
    g = sim.graph
    edge = next(e for e in g.edges if e.length > 2 and 'reverse_edge_id' in e.meta)
    for i, (u, v) in enumerate(((edge.start, edge.end), (edge.end, edge.start)), start=1):
        robot = sim.agvs[f'agv_{i:02d}']
        src, dst = g.node(u), g.node(v)
        robot.body.x, robot.body.y = src.xy
        robot.body.yaw = math.atan2(dst.y - src.y, dst.x - src.x)
        robot.stage, robot.phase = 'PICKUP', 'ROUTE'
        route = sim.planner.plan(RouteRequest(robot.name, src.name, dst.name, 0, 'pickup'), sim.planning_view())
        assert len(route.edge_ids) == 1
        sim._install_route(robot, route)
    pred = sim.prediction()
    assert len(pred.head_on_conflicts()) == 1
    _, first, second = pred.head_on_conflicts()[0]
    assert pred.reverse_edges[first.edge_id] == second.edge_id
    # A stopped AGV at a planned destination produces a persistent occupancy and a node conflict.
    sim.agvs['agv_02'].goal_active = False
    pred = sim.prediction()
    assert [n for n, _, _ in pred.node_conflicts()] == [edge.end]


def test_f_shared_lcr_cycles_docking_and_recovery(fleet5):
    assert isinstance(fleet5.lcr.arb, ConflictArbiter)
    trace = [e.data['event'] for e in events(fleet5, 'lcr_event')]
    assert {'paused', 'yield', 'cycle_detected', 'cycle_release', 'resumed'} <= set(trace)
    assert {e.data['maneuver'] for e in events(fleet5, 'docking_finished')} >= {'ENTER', 'EXIT'}
    assert len({e.data['agv'] for e in events(fleet5, 'yield_started')}) > 1

    sim = Simulation(scenario(agvs=1, products=1, retries=0, recovery=False))
    a = sim.agvs['agv_01']
    step_until(sim, lambda: a.stage == 'DELIVERY' and a.goal_active, 100)
    task = sim.manager.tasks[a.task_id]
    a.goal_active = False
    sim.navigation_failed(a, 'injected exhausted delivery', 'traffic')
    sim.run()
    assert sim.outcome == 'unrecoverable'
    assert task.state == 'IN_TRANSIT' and task.agv_id == a.name
    assert sim.factory.products[task.product_id].state == 'IN_TRANSPORT'


def test_g_pygame_controls_and_headless_equivalence(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp

    cfg = scenario(agvs=2, products=2, arrival_jitter=0.3, shuffle_spawns=True)
    headless = Simulation(cfg)
    headless.run()
    pg.display.init()
    pg.font.init()
    try:
        app = FactoryApp(pg.display.set_mode((1200, 800), pg.RESIZABLE), cfg, paused=True)
        app.draw()
        app.advance(.1)
        assert app.sim.t == 0
        for key in ('Graph', 'Routes', 'Conflicts', 'Labels', 'Traffic'):
            old = app.flags[key]
            button = next(rect for rect, name in app.buttons if name == key)
            app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=button.center))
            assert app.flags[key] != old
        point = app.camera.screen(app.sim.agvs['agv_01'].body.xy)
        for kind in (pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP):
            app.handle(pg.event.Event(kind, button=1, pos=point))
        assert app.selected == 'agv_01'
        center = app.camera.viewport.center
        xy = app.camera.world(center)
        app.camera.zoom(1.5, center)
        assert app.camera.world(center) == pytest.approx(xy)
        app.camera.pan(10, -5)
        assert app.camera.world(center) != xy
        app.screen = pg.display.set_mode((900, 600), pg.RESIZABLE)
        app.draw()
        # since the GUI redesign the monitoring sidebar is on the LEFT: the map viewport starts at its right edge
        assert 0 < app.camera.viewport.left == app.panel.rect.right and app.camera.viewport.right == 900
        app.action('Settings')                    # structural settings are edited in a draft ...
        app.draw()
        assert app.settings.is_open and app.sim.cfg == cfg and app.sim.t == 0
        app.action('Settings')                    # ... and closing without Apply leaves the run untouched
        assert not app.settings.is_open and app.sim.cfg == cfg
        app.action('Play')
        app.action('+')
        app.advance(.021, wall_budget=None)
        assert app.sim.t > 0
        app.action('Reset')
        assert app.sim.t == 0 and not app.sim.bus.log
        frames = (.01, .073, .024, .059)
        count = 0
        while not app.sim.finished:
            app.advance(frames[count % len(frames)], wall_budget=None)
            if count % 11 == 0:
                app.draw()
            count += 1
        assert_success(app.sim, 2)
        assert app.sim.snapshot() == headless.snapshot()
        assert app.sim.bus.log == headless.bus.log
    finally:
        pg.quit()


def test_h_15_agv_acceptance_and_exports(tmp_path):
    sim = Simulation(scenario(agvs=15, products=15))
    sim.run()
    assert_success(sim, 15, 51)
    assert sim.t == 781.75
    assert not sim.collisions.near_misses
    summary = export(sim, tmp_path)
    assert summary['production']['completed'] == 12 and summary['production']['rejected'] == 3
    assert summary['production']['makespan_s'] == 781.75
    assert summary['run']['config']['seed'] == 42
    assert json.loads((tmp_path / 'metrics.json').read_text()) == summary
    rows = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert rows[-1]['data']['status'] == 'completed'
    assert any(e['kind'] == 'conflict_detected' and 'kind' in e['data'] for e in rows)
    for file, expected in [('robots.csv', 15), ('products.csv', 15), ('tasks.csv', 51)]:
        with (tmp_path / file).open() as stream:
            assert len(list(csv.DictReader(stream))) == expected
    assert (tmp_path / 'edges.csv').stat().st_size > 100
    assert (tmp_path / 'legs.csv').stat().st_size > 100
    assert (tmp_path / 'planner.csv').stat().st_size > 100


@pytest.mark.parametrize('layout,homes,nodes,edges', [('wp03', 8, 138, 336), ('wp03_plus', 16, 162, 400)])
def test_i_layout_geometry(layout, homes, nodes, edges):
    lay = load_layout(layout)
    result = validate_layout(lay)
    assert result['ok'], result['checks']
    assert (len(lay.homes), result['nodes'], result['edges']) == (homes, nodes, edges)
    assert len(lay.bays) == 42
    assert all(e.start != e.end and e.length > 0 for e in lay.graph.edges)
    assert all(any(s.kind == 'zone' and area.lower() in s.name.lower() for s in lay.shapes)
               for area in {area_of(n) for n in lay.bays})
    if layout == 'wp03_plus':
        g = lay.graph
        assert sum(lay.stations[n]['x'] < 0 for n in lay.homes) == 8
        assert sum(lay.stations[n]['x'] > 0 for n in lay.homes) == 8
        geometry = [dict(n.meta, name=n.name, kind=n.kind, x=n.x, y=n.y) for n in g.nodes]
        corridors = [(g.node(e.start).name, g.node(e.end).name, e.meta['kind'], e.meta['area'])
                     for e in g.edges if e.id < e.meta['reverse_edge_id']]
        report, ok = home_access_report(geometry, corridors, lay.geo, lay.model)
        assert ok and len(report) == 16
        walls = [s for s in lay.shapes if s.kind == 'wall']
        assert len(walls) == 4
        from generate_aco_graph import _point_segment_distance
        assert min(_point_segment_distance(n.xy, a, b)
                   for wall in walls for a, b in zip(wall.corners(), wall.corners()[1:] + wall.corners()[:1])
                   for n in g.nodes) >= 1.60 - 1e-6


def test_j_seed_variation_and_dynamic_factory():
    schedule = json.loads((SCRIPTS / 'test_data/csa2d_dynamic.json').read_text())
    cfg = scenario(agvs=2, products=2, interval=1, arrival_jitter=.3, product_distribution={'A': 2, 'B': 1},
                   scenario_events=schedule)
    first, second = Simulation(cfg), Simulation(cfg)
    for sim in (first, second):
        sim.run()
        assert_success(sim, 3)
        assert sim.factory.products['P002'].state == 'REJECTED'
        assert events(sim, 'priority_changed')[0].data['applied']
        assert events(sim, 'station_unavailable') and events(sim, 'station_restored')[0].data['was_unavailable']
        assert not any(e.t < 6 and e.data['delivery'] == 'Assembly_01' for e in events(sim, 'task_assigned'))
    assert first.snapshot() == second.snapshot()
    assert first.bus.log == second.bus.log
    changed = Simulation(replace(cfg, seed=43, shuffle_spawns=True))
    step_until(changed, lambda: changed.created == 3, 10)
    assert [(e.t, e.data['variant']) for e in events(changed, 'product_created')] != [
        (e.t, e.data['variant']) for e in events(first, 'product_created')]
    assert Simulation(replace(cfg, shuffle_spawns=True)).agvs['agv_01'].body.xy !=         Simulation(replace(cfg, shuffle_spawns=True, seed=43)).agvs['agv_01'].body.xy


def test_headless_reports_timeout_without_importing_pygame(tmp_path):
    script = ('import sys; from csa2d.cli import main; result = main(sys.argv[1:]); '
              'assert "pygame" not in sys.modules; raise SystemExit(result)')
    result = subprocess.run([sys.executable, '-c', script, '--max-time', '0.1', '--out-dir', str(tmp_path)],
                            cwd=SCRIPTS, capture_output=True, text=True, env={**os.environ, 'SDL_VIDEODRIVER': 'invalid'})
    assert result.returncode == 3, result.stderr
    assert 'TIMEOUT' in result.stdout
    assert json.loads((tmp_path / 'metrics.json').read_text())['run']['outcome'] == 'timeout'


def test_j_priority_ordering_and_late_production():
    schedule = [
        {'at': .5, 'kind': 'station_unavailable', 'station': 'Assembly_01'},
        {'at': 4, 'kind': 'priority', 'task': 'T003', 'priority': 10},
        {'at': 700, 'kind': 'order', 'variant': 'D'},
        {'at': 701, 'kind': 'station_restored', 'station': 'Assembly_01'},
    ]
    sim = Simulation(scenario(agvs=1, products=3, interval=1, scenario_events=schedule))
    step_until(sim, lambda: sim.t >= 4, 5)
    view = sim.allocation_view()
    assert view.pending[0].task_id == 'T003' and view.pending[0].priority == 10
    assert view.stations['Assembly_01'][0] == 'RESERVED'
    assert events(sim, 'station_outage_requested')[0].data['state'] == 'RESERVED'
    sim.run()
    assert_success(sim, 4, 12 + 2)
    assert events(sim, 'station_unavailable')[0].t > .5
    assert events(sim, 'order_received')[0].t == 700
    assert events(sim, 'station_restored')[0].data['was_unavailable']
    assert sim.factory.products['P004'].variant == 'D'


@pytest.fixture(scope='module')
def fleet15_home():
    sim = Simulation(scenario(agvs=15, products=15, final_return_home=True))
    sim.run()
    return sim


def test_final_return_home_15_agv_acceptance(fleet15_home, tmp_path):
    sim = fleet15_home
    assert_success(sim, 15, 51)
    assert sim.reason == 'fleet_parked'
    assert sim.production_completed_at == 781.75 < sim.t
    assert not sim.collisions.near_misses
    homes = sim.final_parking.parked
    assert homes == {name: a.home for name, a in sim.agvs.items()}
    assert len(set(homes.values())) == 15 and not sim.docks.held
    assert sim.docks.occupied == {home: name for name, home in homes.items()}
    assert not sim.docks.approaches
    for name, home in homes.items():
        a, pose = sim.agvs[name], sim.layout.stations[home]
        assert math.dist(a.body.xy, (pose['x'], pose['y'])) <= 0.01
        assert abs(math.remainder(a.body.yaw - pose['yaw'], math.tau)) <= sim.limits.yaw_tol
        assert abs(a.body.v) < 0.01 and abs(a.body.w) <= 0.02

    phase_events = {'production_completed', 'final_parking_started', 'fleet_parked', 'run_finished'}
    assert [e.kind for e in sim.bus.log if e.kind in phase_events] == [
        'production_completed', 'final_parking_started', 'fleet_parked', 'run_finished']
    completed_tasks = events(sim, 'task_completed')
    new_parks = [e for e in events(sim, 'park_started') if e.data.get('reason') == 'final_return_home']
    assert new_parks and min(e.t for e in new_parks) >= max(e.t for e in completed_tasks)
    summary = export(sim, tmp_path)
    assert summary['production']['makespan_s'] == 781.75
    assert summary['production']['throughput_per_h'] == round(15 * 3600 / 781.75, 2)
    result = summary['final_parking']
    assert result['status'] == 'fleet_parked' and result['parked_agvs'] == 15
    assert result['duration_s'] == pytest.approx(sim.t - 781.75)
    assert result['fleet_shutdown_time_s'] == sim.t
    assert json.loads((tmp_path / 'metrics.json').read_text())['final_parking'] == result


def test_final_return_home_gui_equivalence(fleet15_home, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp

    pg.display.init()
    pg.font.init()
    try:
        app = FactoryApp(pg.display.set_mode((1200, 800)), fleet15_home.cfg, paused=True)
        app.draw()
        # Final Return-to-Home is always on in GUI runs (csa2d.gui.gui_config): no toggle, no H key
        assert 'Final Home' not in [name for _, name in app.buttons]
        app.handle(pg.event.Event(pg.KEYDOWN, key=pg.K_h))
        assert app.sim.cfg == fleet15_home.cfg
        app.action('Play')
        app.action('+')
        app.action('+')
        drawn = []
        text = app.text

        def capture(message, *args, **kwargs):
            drawn.append(message)
            return text(message, *args, **kwargs)

        monkeypatch.setattr(app, 'text', capture)
        previous_phase = 'pending'
        frames = (.031, .087, .02, .054)
        i = 0
        while not app.sim.finished:
            app.advance(frames[i % len(frames)], wall_budget=None)
            phase = app.sim.parking_status
            if phase != previous_phase or i % 133 == 0:
                app.draw()
            previous_phase = phase
            i += 1
        assert 'Production Completed' in drawn
        assert any(msg.startswith('Returning Home') for msg in drawn)
        assert any(msg.startswith('Fleet Parked') for msg in drawn)
        assert 'Parked AGVs     15 / 15' in drawn
        assert app.sim.snapshot() == fleet15_home.snapshot()
        assert app.sim.bus.log == fleet15_home.bus.log
    finally:
        pg.quit()


def test_final_return_home_uses_free_home_when_original_is_reserved():
    sim = Simulation(scenario(agvs=1, products=1, final_return_home=True))
    a = sim.agvs['agv_01']
    original = a.home
    reservation = 'park:external'

    def reserve_original(_):
        assert sim.docks.reserve_service(reservation, original, 'operator')

    sim.bus.subscribe('final_parking_started', reserve_original)
    sim.run()
    assert sim.reason == 'fleet_parked'
    alternate = sim.final_parking.parked[a.name]
    assert alternate != original
    assert sim.docks.occupied[alternate] == a.name
    assert sim.docks.held == {original: reservation}
    assert not sim.collisions.collisions and not sim.collisions.static_hits


def test_final_return_home_unreachable_homes_fail_explicitly():
    sim = Simulation(scenario(agvs=1, products=1, final_return_home=True))
    nodes = {sim.graph.node(sim.layout.station_node[home]).id for home in sim.layout.homes}

    def close_homes(_):
        for e in sim.graph.edges:
            if e.end in nodes:
                sim.block_edge(e.id)

    sim.bus.subscribe('final_parking_started', close_homes)
    sim.run()
    assert sim.status == 'failed' and sim.outcome == 'parking_failed'
    assert 'No reachable free Home' in sim.reason and 'no route to' in sim.reason
    assert len(sim.final_parking.failed_attempts['agv_01']) == 16
    assert not sim.final_parking.parked and not sim.docks.held
    assert sim.final_parking.finished_at is None
    assert len(sim.completed_at) == 1 and events(sim, 'final_parking_failed')


def test_final_return_home_fails_if_arrival_reservation_is_lost():
    sim = Simulation(scenario(agvs=1, products=1, final_return_home=True))
    a = sim.agvs['agv_01']
    step_until(sim, lambda: sim.final_parking is not None and a.park_id is not None, 200)
    sim.docks.release(a.park_id)
    assert sim.docks.reserve_service('park:external', a.target, 'operator')
    sim.run()
    assert sim.outcome == 'parking_failed'
    assert 'Invalid park ownership' in sim.reason
    assert sim.docks.held == {a.target: 'park:external'}
    assert not sim.final_parking.parked
    assert not events(sim, 'fleet_parked')


def test_final_return_home_timeout_cli_keeps_the_production_result(tmp_path):
    options = ['--agvs', '1', '--products', '1', '--final-return-home', '--final-parking-timeout', '0.5',
               '--out-dir', str(tmp_path)]
    result = subprocess.run([sys.executable, str(SCRIPTS / 'run_csa2d.py'), *options],
                            cwd=SCRIPTS, capture_output=True, text=True)
    assert result.returncode == 9, result.stdout + result.stderr
    data = json.loads((tmp_path / 'metrics.json').read_text())
    assert data['run']['outcome'] == 'parking_timeout'
    assert data['production']['terminal'] == 1 and data['production']['tasks_completed'] == 3
    assert data['production']['makespan_s'] is not None
    assert data['final_parking']['elapsed_s'] == 0.5
    assert data['final_parking']['fleet_shutdown_time_s'] is None
    assert 'Parked 0/1 AGVs' in result.stdout


def test_final_return_home_option_and_wp03_scope():
    from csa2d.cli import parse_config

    _, enabled, _ = parse_config(['--final-parking'])
    assert enabled.final_return_home
    _, disabled, _ = parse_config(['--final-return-home', '--no-final-return-home', '--layout', 'wp03'])
    assert not disabled.final_return_home
    Simulation(disabled)
    with pytest.raises(ValueError, match=r'requires WP03\+'):
        Simulation(replace(disabled, final_return_home=True))


def test_final_return_home_waits_for_later_orders():
    sim = Simulation(scenario(agvs=2, products=1, final_return_home=True,
                              scenario_events=[{'at': 200, 'kind': 'order', 'variant': 'D'}]))
    step_until(sim, lambda: sim.t >= 199, 200)
    assert set(sim.completed_at) == {'P001'}
    assert sim.parking_status == 'pending'
    sim.run()
    assert_success(sim, 2, 6)
    assert sim.reason == 'fleet_parked'
    assert len(sim.final_parking.parked) == 2
    assert sim.production_completed_at >= sim.completed_at['P002'] > 200
