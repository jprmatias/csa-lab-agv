"""Fleet failure at physical step boundaries, including real dock/transport states."""
from dataclasses import replace
import json
import math
import random
import time

import pytest

from csa2d.engine import SimConfig, Simulation
from csa2d.metrics import export, summarise


def cfg(**kwargs):
    return replace(SimConfig(layout='wp03_plus_xl', agvs=15, products=4, interval=8,
                             planner='dijkstra_ca', lcr_policy='v6', cm_forward_polygon=True,
                             final_return_home=True, max_time=950, stop_on_collision=True), **kwargs)


def until(sim, predicate, end=200):
    while not predicate() and not sim.finished and sim.t < end:
        sim.step()
    assert predicate(), (sim.t, sim.reason)


def selected(seed):
    return set(random.Random(seed).sample([f'agv_{i:02d}' for i in range(1, 16)], 5))


def seed_for(*names):
    return next(seed for seed in range(1000) if set(names) <= selected(seed))


def offline(sim):
    return {n: a for n, a in sim.agvs.items() if a.stage == 'OFFLINE'}


def pose(robot):
    return robot.body.x, robot.body.y, robot.body.yaw


def test_seed_boundary_and_frozen_physical_bodies():
    a = Simulation(cfg(stress_test_seed=29, stress_test_at=1.021))
    b = Simulation(a.cfg)
    for sim in (a, b):
        until(sim, lambda: sim.t == 1)
        expected = {n: pose(sim.agvs[n]) for n in selected(29)}
        sim.step()
        assert sim.fleet_failure.t == 1.05
        assert {n: pose(r) for n, r in offline(sim).items()} == expected
        assert {e.t for e in sim.bus.log if e.kind == 'agv_offline'} == {1.05}
        assert not sim.request_fleet_failure()
        for r in offline(sim).values():
            assert not r.goal_active and r.body.path is None and r.body.straight is None
            assert (r.body.v, r.body.w, r.body.v_sm, r.body.w_sm) == (0, 0, 0, 0)
            sim.send_goal(r, 'PARK', r.home)
            assert not sim._try_escape(r, next(x for x in sim.agvs.values() if x is not r), None)
        for _ in range(40):
            sim.step()
        assert {n: pose(r) for n, r in offline(sim).items()} == expected
        assert not (set(sim.lcr.arb.states) & expected.keys())
        assert set(sim.lcr.agvs) == set(sim.agvs)
        assert set(sim.allocation_view().agvs) == sim.agvs.keys() - expected.keys()
        assert not (set(sim.planning_view().active_routes) & expected.keys())
    assert a.bus.log == b.bus.log
    # Place a probe at the body's exact pose. Both independent sensors still see the offline body.
    victim = next(iter(offline(a).values()))
    probe = next(r for r in a.agvs.values() if r.stage != 'OFFLINE')
    px, py, yaw = pose(victim)
    peers = [(px, py, yaw)]
    assert a.cm.evaluate((px - .30, py, 0), .2, 0, peers)[0] == 1
    probe.body.x, probe.body.y, probe.body.yaw = pose(victim)
    a.collisions.check(a.t, a.cfg.dt, a.agvs)
    assert any({hit[1], hit[2]} == {probe.name, victim.name} for hit in a.collisions.collisions)


@pytest.mark.parametrize('phase,state', [
    ('ROUTE', 'ASSIGNED'), ('ENTER', 'ASSIGNED'), ('EXIT', 'IN_TRANSIT'), ('ENTER', 'IN_TRANSIT'),
])
def test_natural_failure_states_preserve_task_product_and_docks(phase, state):
    sim = Simulation(cfg())
    def matches(a):
        task = sim.manager.tasks.get(a.task_id)
        return a.phase == phase and task is not None and task.state == state and abs(a.body.v) > .01
    until(sim, lambda: any(matches(a) for a in sim.agvs.values()))
    victim = next(a for a in sim.agvs.values() if matches(a))
    start, task_id = pose(victim), victim.task_id
    task = sim.manager.tasks[task_id]
    product = sim.factory.products[task.product_id]
    orig_location, orig_station = product.location, product.reserved_station_id
    held_bays = sim.docks.by_task[task_id]
    phys_bay = victim.inside
    sim.cfg.stress_test_seed = seed_for(victim.name)
    assert sim.request_fleet_failure()
    sim.step()
    fault = sim.fleet_failure
    assert victim.stage == 'OFFLINE' and pose(victim) == start
    assert fault.robots[victim.name]['phase'] == phase
    assert not any(sim.docks.held.get(bay) == task_id for bay in held_bays if task.agv_id == victim.name)
    assert sim.manager.agvs[victim.name] is None
    if phase == 'ENTER':
        assert victim.name in sim.docks.inaccessible[held_bays[0]]
    if phase == 'EXIT':
        assert sim.docks.occupied[phys_bay] == victim.name
        assert sim.docks.blockers(phys_bay, victim.name)
    if state == 'ASSIGNED':
        assert product.state == 'READY_FOR_PICKUP' and product.location == orig_location
        assert task_id in fault.recoverable and task.agv_id != victim.name
        assert any(e.kind == 'task_requeued' and e.data['task'] == task_id for e in sim.bus.log)
    else:
        assert task.state == product.state == 'STRANDED' and product.location == victim.name
        assert task.agv_id == victim.name and product.product_id not in sim.active_product_ids
        assert product.reserved_station_id is None
        if orig_station is not None:
            assert sim.factory.stations[orig_station].product_id != product.product_id
        assert product.product_id not in sim.completed_at
    assert not sim.collisions.collisions


@pytest.mark.parametrize('allocator', ['core_fifo', 'rolling_horizon'])
def test_allocators_reassign_without_offline_participants(allocator):
    sim = Simulation(cfg(allocator=allocator, products=3, interval=30))
    until(sim, lambda: any(a.stage == 'PICKUP' and a.phase == 'ROUTE' for a in sim.agvs.values()))
    out = next(a for a in sim.agvs.values() if a.stage == 'PICKUP' and a.phase == 'ROUTE')
    task_id = out.task_id
    sim.cfg.stress_test_seed = seed_for(out.name)
    sim.request_fleet_failure()
    sim.step()
    until(sim, lambda: task_id in sim.fleet_failure.reassigned, end=150)
    now_offline = set(offline(sim))
    assert not any(e.data['agv'] in now_offline for e in sim.bus.log
                   if e.kind == 'task_assigned' and e.t >= sim.fleet_failure.t)
    if allocator == 'rolling_horizon':
        assert not now_offline.intersection(sim.allocator.plans())
        assert all(award.agv not in now_offline for award in sim.allocator.board.awards.values())
        assert all(not now_offline.intersection(bids) for bids in sim.allocator.board.bids.values())
        assert sim.allocator.trigger_counts['fleet_failure'] == 1
    assert not sim.collisions.collisions


def test_failed_robot_queue_releases_pending_work():
    sim = Simulation(cfg(products=3, interval=40))
    until(sim, lambda: bool(sim.manager.pending) or sim.generated_base == 1)
    sim._create_product('A', 'OK')
    with sim._quiet():
        queued = sim.manager.discover_tasks()
    assert queued
    robot = next(a for a in sim.agvs.values() if a.stage == 'PICKUP')
    robot.queue.extend(queued)
    sim.cfg.stress_test_seed = seed_for(robot.name)
    sim.request_fleet_failure()
    sim.step()
    assert robot.stage == 'OFFLINE' and not robot.queue
    assert set(queued) <= sim.fleet_failure.recoverable
    assert set(queued) <= set(sim.manager.pending) | sim.fleet_failure.reassigned.keys()
    assert all(sim.manager.tasks[tid].agv_id != robot.name for tid in queued)


def test_shutdown_after_delivery_retains_occupancy_and_completed_work():
    sim = Simulation(cfg(products=2, interval=120))
    until(sim, lambda: any(a.stage == 'WAITING' and a.tasks_done and a.inside for a in sim.agvs.values()))
    victim = next(a for a in sim.agvs.values() if a.stage == 'WAITING' and a.tasks_done and a.inside)
    bay = victim.inside
    deliveries = {task.task_id for task in sim.manager.tasks.values()
                  if task.state == 'COMPLETED' and task.agv_id == victim.name}
    assert deliveries
    sim.cfg.stress_test_seed = seed_for(victim.name)
    sim.request_fleet_failure()
    sim.step()
    record = sim.fleet_failure.robots[victim.name]
    assert record['task'] is None and record['product'] is None
    assert sim.docks.occupied[bay] == victim.name
    assert all(sim.manager.tasks[tid].state == 'COMPLETED' for tid in deliveries)


def test_operational_carrier_redirects_to_same_area_without_redelivery():
    from csa2d.fleet_failure import FleetFailure
    sim = Simulation(cfg(products=1))
    until(sim, lambda: any(a.stage == 'DELIVERY' and a.phase == 'ROUTE' for a in sim.agvs.values()))
    robot = next(a for a in sim.agvs.values() if a.stage == 'DELIVERY' and a.phase == 'ROUTE')
    original = robot.target
    task = sim.manager.tasks[robot.task_id]
    product = sim.factory.products[task.product_id]
    sim.fleet_failure = FleetFailure(sim.t, 7)
    sim.docks.inaccessible[original] = ('sealed-approach',)
    assert sim.redirect_blocked_delivery(robot)
    assert robot.target != original and sim.factory.stations[robot.target].area == product.next_area
    assert product.state == 'IN_TRANSPORT' and task.state == 'IN_TRANSIT'
    assert sim.factory.stations[original].state == 'AVAILABLE'
    assert sim.docks.held[robot.target] == task.task_id and original not in sim.docks.held
    until(sim, lambda: task.state == 'COMPLETED')
    assert sim.task_times[task.task_id]['delivery_bay'] != original


def test_continue_and_park_operational_fleet_after_stranding(tmp_path):
    sim = Simulation(cfg(products=4, interval=20))
    until(sim, lambda: any(a.stage == 'DELIVERY' and a.phase == 'EXIT' for a in sim.agvs.values()))
    victim = next(a for a in sim.agvs.values() if a.stage == 'DELIVERY' and a.phase == 'EXIT')
    sim.cfg.stress_test_seed = seed_for(victim.name)
    sim.request_fleet_failure()
    sim.run()
    assert sim.outcome == 'degraded', sim.reason
    summary = export(sim, tmp_path)
    assert summary['fleet_failure']['terminal_after'] > 0
    assert summary['production']['unfinished'] == summary['production']['stranded'] > 0
    assert summary['production']['makespan_s'] is None
    assert summary['final_parking']['parked_agvs'] == summary['final_parking']['required_agvs'] == 10
    assert not (sim.final_parking.parked.keys() & offline(sim).keys())
    assert all(sim.final_parking.at_pose(sim.agvs[n], bay) for n, bay in sim.final_parking.parked.items())
    assert not sim.collisions.collisions and not sim.collisions.static_hits
    assert json.loads((tmp_path / 'metrics.json').read_text())['run']['outcome'] == 'degraded'


def test_sealed_access_and_local_bypass_use_existing_graph():
    from csa2d.fleet_failure import FleetFailure, block_obstacles, segment_distance
    from csa2d.plant import PathLine
    from csa2d.traffic import plan_detour
    from conflict_resolution import Params

    sim = Simulation(cfg())
    g, radius = sim.graph, Params().PASS_CLEAR
    bay = 'Assembly_02'
    node = g.node(sim.layout.station_node[bay])
    entry = next(e for e in g.edges if e.end == node.id)
    wide = None
    for edge in g.edges:
        start, end = g.node(edge.start).xy, g.node(edge.end).xy
        if math.dist(start, end) < 2 or segment_distance(node.xy, start, end) < 2:
            continue
        midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        if segment_distance(midpoint, start, end) < radius and plan_detour(
                PathLine([start, end]), 0, start, midpoint, sim.layout.geo, [], segment_check=True)[0] == 'detour':
            wide = edge, midpoint
            break
    assert wide is not None
    failure = FleetFailure(0, 1, robots={'agv_01': {'pose': (*node.xy, 0)},
                                         'agv_02': {'pose': (*wide[1], 0)}})
    sim.fleet_failure = failure
    block_obstacles(sim, failure)
    assert entry.id in sim.planning_view().blocked_edges
    assert bay in sim.docks.inaccessible
    assert wide[0].id not in sim.planning_view().blocked_edges
    assert not sim._can_reach('HOME_15', bay)


@pytest.mark.parametrize('execution', ['sync', 'process'])
def test_gui_button_worker_headless_equivalence_and_reset(monkeypatch, execution, tmp_path):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp
    pg.display.init()
    pg.font.init()
    config = cfg(stress_test_seed=29, products=1)
    app = FactoryApp(pg.display.set_mode((1366, 768)), config, execution=execution, paused=True,
                     out_dir=tmp_path / 'gui')
    def poll(condition):
        deadline = time.monotonic() + 20
        while not condition():
            app.advance(.05)
            assert time.monotonic() < deadline, app.notice
            time.sleep(.005)
    def button():
        app.draw()
        return next((r for r, name in app.buttons if name == 'Stress Test'), None)
    try:
        assert button() is not None and app.stress_test_unavailable
        app.speed_index = 1
        app.action('Play')
        poll(lambda: app.stress_test_unavailable is None)
        app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=button().center))
        poll(lambda: app.failure_time is not None and app.stress_test_readout() is not None)
        failure_time = app.failure_time
        result = app.stress_test_readout()
        assert set(result['robots']) == selected(29) and app.playing
        headless = Simulation(replace(config, stress_test_at=failure_time))
        until(headless, lambda: headless.t == failure_time)
        assert headless.fleet_failure.robots == result['robots']
        assert str(app.stress_test_unavailable) == 'Stress test already activated'
        app.select(next(iter(result['robots'])), show=True)
        app.draw()
        app.set_tab('fleet')
        app.panel.click('fleet_filter', 'offline')
        app.draw()
        assert len([w for w in app.panel.widgets if w[1] == 'select_agv']) == 5
        app.speed_index = 6
        headless.run()
        export(headless, tmp_path / 'headless')
        poll(lambda: app.sim.finished)
        assert app.sim.outcome == headless.outcome
        if execution == 'sync':
            export(app.sim, tmp_path / 'gui')
        assert (tmp_path / 'headless/events.jsonl').read_bytes() == (tmp_path / 'gui/events.jsonl').read_bytes()
        app.action('Play')
        app.action('Reset')
        poll(lambda: app.failure_time is None)
        assert len(app.sim.agvs) == 15 and not offline(app.sim)
        app.reset(cfg(agvs=10))
        assert button() is None
    finally:
        app.close()
        pg.quit()


def test_unavailable_for_wrong_fleet_and_insufficient_eligible():
    with pytest.raises(ValueError, match='exactly 15'):
        Simulation(cfg(agvs=10, stress_test_at=10))
    sim = Simulation(cfg())
    sim.step()
    for robot in list(sim.agvs.values())[:11]:
        robot.stage = 'UNRESOLVED'
    assert sim.stress_test_unavailable == 'Fewer than five operational AGVs remain'
    assert not sim.request_fleet_failure()
    assert 'fleet_failure' not in summarise(sim)
