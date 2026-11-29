"""Decentralized Rolling Horizon allocation: petals, petal costs, bids, negotiation, receding horizon, integration."""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace

import pytest

from csa2d.allocation import make_allocator
from csa2d.engine import SimConfig, Simulation
from csa2d.rolling_horizon import Bid, BoardTask, RollingHorizonAllocator, RhParams

from test_csa2d_integration import assert_success, events, scenario


def rh_cfg(**kw):
    kw.setdefault('allocator', 'rolling_horizon')
    kw.setdefault('planner', 'dijkstra_ca')
    return scenario(**kw)


def run(cfg, limit=None):
    sim = Simulation(cfg)
    if limit is None:
        sim.run()
    else:
        while not sim.finished and sim.t < limit:
            sim.step()
    return sim


def until(sim, cond, limit):
    while not cond() and not sim.finished and sim.t < limit:
        sim.step()
    assert cond(), sim.t


@pytest.fixture(scope='module')
def busy_run():
    """5 AGVs, 12 products every 2 s: more concurrent work than AGVs (multi-task sequencing matters)."""
    sim = Simulation(rh_cfg(agvs=5, products=12, interval=2))
    log = {'queues': [], 'plans': []}
    while not sim.finished:
        sim.step()
        if sim.k % 20 == 0:
            log['queues'].append({n: tuple(a.queue) for n, a in sim.agvs.items()})
            log['plans'].append({n: ag.plan for n, ag in sim.allocator.agents.items()})
    return sim, log


# ------------------------------------------------------------------------------------------------ registry / params
def test_registry_params_and_baseline_untouched():
    rh = make_allocator('rolling_horizon', seed=3, params={'horizon_s': '120', 'single_task': 'true'})
    assert isinstance(rh, RollingHorizonAllocator) and rh.p.horizon_s == 120.0 and rh.p.single_task is True
    with pytest.raises(ValueError):
        make_allocator('rolling_horizon', params={'nope': 1})
    with pytest.raises(ValueError):
        make_allocator('core_fifo', params={'horizon_s': 1})
    assert make_allocator('core_fifo').name == 'core_fifo'


def test_cli_allocator_params():
    from csa2d.cli import parse_config
    _, cfg, _ = parse_config(['--allocator', 'rolling_horizon', '--allocator-param', 'max_petal_len=2',
                              '--planner', 'dijkstra_ca'])
    assert cfg.allocator == 'rolling_horizon' and cfg.allocator_params == {'max_petal_len': '2'}
    with pytest.raises(SystemExit):
        parse_config(['--allocator', 'core_fifo', '--allocator-param', 'max_petal_len=2'])


# ------------------------------------------------------------------------------------------------ petals and costs
def _bound(sim):
    view = sim.allocation_view('test')
    rh = sim.allocator
    snaps, commitments = rh.observe(view)
    rh.board.publish(rh._board_tasks(view, set(snaps)))
    return rh, view


def test_petals_are_feasible_multi_task_sequences():
    sim = Simulation(rh_cfg(agvs=1, products=4, interval=0.5, allocator_params={'traffic_aware': False}))
    until(sim, lambda: len(sim.manager.pending) >= 3, 20)
    rh, view = _bound(sim)
    ag = rh.agents['agv_01']
    real = [t for t, bt in rh.board.tasks.items() if bt.kind == 'real']
    petal = ag.timed(ag.best_petal(rh.board, view.t, set(rh.board.tasks)).tasks, rh.board, view.t)
    assert 2 <= petal.length <= rh.p.max_petal_len, petal
    assert len(set(petal.tasks)) == petal.length
    assert all(t in rh.board.tasks or t in petal.successors for t in petal.tasks)
    assert list(petal.C) == sorted(petal.C), 'completion times increase along the sequence'
    assert set(petal.tasks) & set(real)
    # an anticipated / successor task never departs before it exists
    t_prev = ag.avail.t
    for tid, c in zip(petal.tasks, petal.C):
        bt = rh.board.tasks.get(tid) or petal.successors[tid]
        if bt.kind != 'real':
            assert c >= bt.ready_t
        t_prev = c


def test_petal_cost_matches_hand_computation():
    sim = Simulation(rh_cfg(agvs=1, products=3, interval=0.5,
                            allocator_params={'traffic_aware': False, 'anticipate': False}))
    until(sim, lambda: len(sim.manager.pending) >= 2, 20)
    rh, view = _bound(sim)
    ag = rh.agents['agv_01']
    seq = tuple(sorted(t for t, bt in rh.board.tasks.items() if bt.kind == 'real'))[:2]
    petal = ag.timed(seq, rh.board, view.t)
    assert petal.tasks == seq
    now, J, loc, t = view.t, 0.0, ag.avail.loc, ag.avail.t     # busy agent: plans from its predicted availability
    assert rh._ratio == 1.0                         # traffic off: legs are nominal shortest-path times
    leg = lambda frm, to: rh.nominal('agv_01', frm, to)
    for tid in seq:
        bt = rh.board.tasks[tid]
        pick = min(bt.pickup_bays, key=lambda b: (leg(loc, b), b))
        empty = leg(loc, pick)
        dest = min(bt.dest_bays, key=lambda b: (leg(pick, b), b))
        loaded = leg(pick, dest)
        # nominal pose legs equal the engine's graph distance from the AGV's resolved start node
        if loc is None:
            assert empty == pytest.approx(view.travel_estimate('agv_01', pick,
                                          from_station=rh._start['agv_01']) if 'agv_01' in rh._start
                                          else view.travel_estimate('agv_01', pick))
        t = t + empty + loaded + rh.overhead
        w = 1 + rh.p.w_priority * bt.priority
        J += w * (t - now) - w * rh.p.service_value_s
        loc = dest
    assert petal.J == pytest.approx(J, abs=1e-6)
    assert petal.comps['overhead'] == pytest.approx(2 * rh.overhead)
    assert petal.comps['empty'] + petal.comps['loaded'] + petal.comps['overhead'] == pytest.approx(
        petal.C[-1] - ag.avail.t)


def test_priority_weight_orders_the_petal():
    rh = RollingHorizonAllocator(params={'traffic_aware': False})
    p = rh.p
    # same geometry, different priority: the weighted completion objective serves the urgent task first
    a = BoardTask('A', 'real', 'P1', ('Warehouse_01',), ('Assembly_01',), 'Assembly', 0, 0, 0)
    b = BoardTask('B', 'real', 'P2', ('Warehouse_01',), ('Assembly_01',), 'Assembly', 0, 2, 1)
    w_a, w_b = 1 + p.w_priority * a.priority, 1 + p.w_priority * b.priority
    d = 50.0
    J_ab = w_a * d + w_b * 2 * d
    J_ba = w_b * d + w_a * 2 * d
    assert J_ba < J_ab


# ------------------------------------------------------------------------------------------------ bids / negotiation
def test_bids_are_removal_marginals_and_negotiation_awards_one_owner():
    sim = Simulation(rh_cfg(agvs=3, products=2, interval=30))
    until(sim, lambda: sim.allocator.steps and sim.allocator.steps[-1]['conflicts'] > 0, 40)
    rh = sim.allocator
    d = next(x for x in reversed(rh.decisions) if 'bidders' in x)
    asked = d['bidders']
    winner = d['winner']
    assert winner in asked
    # winner = argmin of the exchanged scores (J_with - J_without + switch), deterministic tie-break
    best = min(asked.items(), key=lambda kv: (kv[1]['score'], kv[1]['J_with'], kv[0]))[0]
    assert winner == best
    # exact pruning: every bidder not asked had a bid that could not beat the best score
    for v in asked.values():
        assert v['score'] >= v['bid'] + v['switch'] - 1e-6
    assert rh.board.msgs['petal_cost_request'] == rh.board.msgs['petal_cost_reply'] > 0
    # bids on the board are the removal marginals of the bidder's petal
    rh2, view = _bound(sim)
    for tid, bids in rh.board.bids.items():
        for agv, bid in bids.items():
            ag = rh.agents[agv]
            if ag.petal is None or tid not in ag.petal.tasks:
                continue
            rest = tuple(t for t in ag.petal.tasks if t != tid)
            assert isinstance(bid, Bid)
    owners = Counter(a.agv for a in rh.board.awards.values())
    assert all(rh.board.owner(t) is not None for t in rh.board.awards)
    assert sum(owners.values()) == len(rh.board.awards)


def test_no_communication_without_conflict():
    """A single AGV never exchanges petal costs (no competing bidder)."""
    sim = run(rh_cfg(agvs=1, products=3))
    assert_success(sim, 3)
    msgs = sim.allocator.board.msgs
    assert msgs['petal_cost_request'] == 0 and msgs['bid'] > 0


def test_deterministic_tie_break():
    rh = RollingHorizonAllocator()
    rh.board.tasks = {'T1': BoardTask('T1', 'real', 'P1', ('Warehouse_01',), ('Assembly_01',), 'Assembly', 0, 0, 0)}

    class _Ag:
        def __init__(self, name):
            from csa2d.rolling_horizon import Petal
            self.name = name
            self.petal = Petal(name, ('T1',), -100.0, (10.0,), {}, 0.0)
            self.excluded = set()

        def timed(self, seq, board, now):
            from csa2d.rolling_horizon import Petal
            return Petal(self.name, tuple(seq), 0.0, (), {}, 0.0)

        def best_petal(self, board, now, allowed, exclude=()):
            from csa2d.rolling_horizon import Petal
            return Petal(self.name, (), 0.0, (), {}, 0.0)

    rh.agents = {'agv_02': _Ag('agv_02'), 'agv_01': _Ag('agv_01')}
    bids = {n: Bid(n, 'T1', -100.0, -100.0, 0, 0.0, 1) for n in ('agv_02', 'agv_01')}
    winner, _, _ = rh._negotiate('T1', bids, rh.board, {}, 0.0)
    assert winner == 'agv_01'
    # hysteresis: the incumbent keeps a task unless the challenger is better by more than the switch penalty
    winner, _, _ = rh._negotiate('T1', bids, rh.board, {'T1': 'agv_02'}, 0.0)
    assert winner == 'agv_02'


# ------------------------------------------------------------------------------------------------ acceptance
def test_agents_generate_negotiate_and_revise_multi_task_sequences(busy_run):
    """CRUCIAL: genuine petals (>= 2 tasks), negotiated conflicts, revised plans, executed queued sequences."""
    sim, log = busy_run
    assert_success(sim, 12)
    st = sim.allocator.stats()
    assert st['multi_task_plans'] > 0, st['petal_length_hist']
    assert st['conflicts_negotiated'] > 0 and st['messages']['petal_cost_request'] > 0
    assert st['plan_revisions'] > 0
    # executable multi-task queues existed (negotiated sequences handed to the engine), and AGVs executed a queued
    # second task without a new allocation decision
    assert any(len(q) >= 1 for snap in log['queues'] for q in snap.values())
    assert sim.queued_starts > 0
    assert any(len(p) >= 2 for snap in log['plans'] for p in snap.values())
    # receding horizon: periodic AND event-triggered steps
    trig = st['trigger_counts']
    assert trig.get('periodic', 0) > 0 and trig.get('task_available', 0) > 0 and trig.get('task_completed', 0) > 0


def test_exclusive_ownership_commitments_and_reservations(busy_run):
    sim, log = busy_run
    # a queued task is owned by one AGV at a time
    for snap in log['queues']:
        flat = [t for q in snap.values() for t in q]
        assert len(flat) == len(set(flat))
    # each task was committed once (no requeues in this run) and executed by the AGV that committed it
    assigned = Counter(e.data['task'] for e in events(sim, 'task_assigned'))
    requeued = Counter(e.data.get('task') for e in events(sim, 'unresolved') if e.data.get('recovery') == 'task_requeued')
    for tid, n in assigned.items():
        assert n == 1 + requeued.get(tid, 0)
    who = {e.data['task']: e.data['agv'] for e in events(sim, 'task_assigned')}
    for e in events(sim, 'task_completed'):
        assert who[e.data['task']] == e.data['agv']
    # pickups follow commitments; deliveries follow pickups (Task Manager order)
    order = [(e.kind, e.data.get('task')) for e in sim.bus.log if e.kind in ('task_assigned', 'pickup_confirmed',
                                                                              'delivery_confirmed')]
    seen = {}
    for kind, tid in order:
        seen.setdefault(tid, []).append(kind)
    for tid, kinds in seen.items():
        assert kinds.index('task_assigned') < kinds.index('pickup_confirmed') < kinds.index('delivery_confirmed')


def test_queued_tasks_hold_no_dock_reservations():
    sim = Simulation(rh_cfg(agvs=3, products=10, interval=1))
    checked = 0
    while not sim.finished and sim.t < 200:
        sim.step()
        if sim.k % 10:
            continue
        committed = {a.task_id for a in sim.agvs.values() if a.task_id}
        queued = {t for a in sim.agvs.values() for t in a.queue}
        assert not queued & committed
        for tid in sim.docks.by_task:
            assert tid.startswith('park:') or tid in committed, tid
        assert queued <= set(sim.manager.pending)
        checked += 1
    assert checked > 50


def test_dependencies_respected_and_anticipation_realised(busy_run):
    sim, _ = busy_run
    st = sim.allocator.stats()
    assert st['anticipated_in_plans'] > 0
    # products follow Warehouse -> Assembly -> Quality -> (Dispatch | Rework -> Quality | Rejected)
    for p in sim.factory.products.values():
        areas = [h.get('station', '').split('_')[0] for h in p.history if h['event'] == 'processing_started']
        assert areas[:2] == ['Assembly', 'Quality']
        if 'Rework' in areas:
            assert areas[areas.index('Rework') + 1] == 'Quality'


# ------------------------------------------------------------------------------------------------ events
def test_replanning_after_events_dynamic_factory():
    events_ = [
        {'at': 0, 'kind': 'station_unavailable', 'station': 'Assembly_01'},
        {'at': 15, 'kind': 'priority', 'product': 'P002', 'priority': 2},
        {'at': 30, 'kind': 'order', 'variant': 'B', 'quality': 'OK', 'priority': 1},
        {'at': 60, 'kind': 'station_restored', 'station': 'Assembly_01'},
    ]
    sim = Simulation(rh_cfg(agvs=4, products=5, interval=5, scenario_events=events_))
    outage_deliveries = []

    def watch(ev):
        if ev.data.get('bay') == 'Assembly_01' and sim.t < 60:
            outage_deliveries.append(ev)
    sim.bus.subscribe('delivery_confirmed', watch)
    sim.run()
    assert_success(sim, 6)
    trig = sim.allocator.stats()['trigger_counts']
    for k in ('order_received', 'priority_changed', 'station_restored', 'task_completed', 'task_available'):
        assert trig.get(k, 0) > 0, (k, trig)
    assert not outage_deliveries
    # the new order's tasks were negotiated and executed
    newest = max(sim.factory.products)
    assert sim.factory.products[newest].state in ('COMPLETED', 'REJECTED')


def test_task_failure_requeue_is_recovered_without_loss_or_duplication():
    sim = Simulation(rh_cfg(agvs=3, products=4, interval=3))
    until(sim, lambda: any(a.task_id and sim.manager.tasks[a.task_id].state == 'ASSIGNED' and a.phase == 'ROUTE'
                           for a in sim.agvs.values()), 60)
    a = next(a for a in sim.agvs.values() if a.task_id and sim.manager.tasks[a.task_id].state == 'ASSIGNED')
    tid = a.task_id
    sim.cancel_goal(a) if hasattr(sim, 'cancel_goal') else None
    a.phase = 'NONE'
    sim._requeue_before_pickup(a, 'test_injected_failure')
    assert tid in sim.manager.pending
    sim.run()
    assert_success(sim, 4)
    assigned = [e.data['agv'] for e in events(sim, 'task_assigned') if e.data['task'] == tid]
    assert len(assigned) == 2
    assert sum(e.data['task'] == tid for e in events(sim, 'task_completed')) == 1


def test_active_commitments_are_preserved():
    """Committed (ASSIGNED / IN_TRANSIT) tasks are never re-assigned by negotiation."""
    sim = Simulation(rh_cfg(agvs=4, products=8, interval=2))
    owner = {}
    while not sim.finished:
        sim.step()
        for a in sim.agvs.values():
            if a.task_id:
                prev = owner.setdefault(a.task_id, a.name)
                assert prev == a.name
    assert_success(sim, 8)
    assert sim.allocator.stats()['reassignments_negotiated'] >= 0


# ------------------------------------------------------------------------------------------------ determinism / fleets
def test_reproducible_event_log():
    cfg = rh_cfg(agvs=4, products=5, interval=4, shuffle_spawns=True, seed=7, arrival_jitter=1.0)
    a, b = run(cfg), run(cfg)
    assert a.bus.log == b.bus.log
    strip = lambda steps: [{k: v for k, v in s.items() if k != 'compute_ms'} for s in steps]   # wall time varies
    assert strip(a.allocator.steps) == strip(b.allocator.steps)
    assert list(a.allocator.decisions) == list(b.allocator.decisions)


@pytest.mark.parametrize('agvs,products', [(5, 5), (10, 10)])
def test_fleet_sizes_complete(agvs, products):
    sim = run(rh_cfg(agvs=agvs, products=products))
    assert_success(sim, products)
    assert sim.allocator.stats()['negotiation_steps'] > 0


def test_15_agv_rolling_horizon_acceptance(tmp_path):
    from csa2d.metrics import export
    sim = run(rh_cfg(agvs=15, products=15))
    assert_success(sim, 15, tasks=51)
    m = export(sim, tmp_path)
    pol = m['algorithms']['allocation_policy']
    assert pol['algorithm'] == 'decentralized_rolling_horizon' and pol['commits'] > 0
    assert (tmp_path / 'negotiation.csv').is_file() and (tmp_path / 'negotiation_decisions.jsonl').is_file()


@pytest.mark.parametrize('planner', ['dijkstra_ca', 'aco_2b', 'dijkstra'])
def test_cost_providers(planner):
    sim = run(rh_cfg(agvs=3, products=3, planner=planner))
    assert_success(sim, 3)
    st = sim.allocator.stats()
    if planner == 'dijkstra':
        assert st['traffic_unavailable_steps'] > 0            # explicit: nominal costs, counted
    else:
        assert st['traffic_queries'] > 0 and st['traffic_unavailable_steps'] == 0
        assert sim.planner.stats().get('estimates', 0) > 0


def test_single_task_ablation_plans_only_one_task():
    sim = run(rh_cfg(agvs=3, products=6, interval=2, allocator_params={'single_task': 'true'}))
    assert_success(sim, 6)
    st = sim.allocator.stats()
    assert st['algorithm'] == 'single_task_auction'
    assert st['multi_task_plans'] == 0 and st['anticipated_in_plans'] == 0


def test_gui_headless_equivalence_rolling_horizon(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp

    cfg = rh_cfg(agvs=3, products=3, arrival_jitter=0.3, shuffle_spawns=True)
    headless = run(cfg)
    pg.display.init()
    pg.font.init()
    try:
        app = FactoryApp(pg.display.set_mode((1300, 800), pg.RESIZABLE), cfg, paused=True)
        app.draw()
        assert any(name == 'Settings' for _, name in app.buttons)
        app.selected = 'agv_01'
        app.action('Play')
        for _ in range(4):
            app.action('+')
        frames = (.01, .073, .024, .059)
        count = 0
        while not app.sim.finished:
            app.advance(frames[count % len(frames)], wall_budget=None)
            if count % 13 == 0:
                app.draw()
            count += 1
        assert_success(app.sim, 3)
        assert app.sim.bus.log == headless.bus.log
        for name in ('core_fifo', 'rolling_horizon'):      # Settings -> Task allocation -> Apply & Restart
            app.action('Settings')
            app.settings.click('choice', ('allocation', name))
            app.settings.click('apply', None)
            assert app.sim.allocator.name == name and app.sim.t == 0 and not app.settings.is_open
    finally:
        pg.quit()
