"""Dynamic Demand production mode and the GUI Simulation Settings (csa2d/continuous.py, csa2d/gui_settings.py)."""
from __future__ import annotations

import csv
import json
import random
from dataclasses import replace

import pytest
import yaml

from csa2d import CORE_DIR
from csa2d.cli import main as cli_main, parse_config
from csa2d.continuous import (DEFAULT_DEMAND_PROFILE, ArrivalGenerator, DemandProfile, _Backlog, schedule_digest)
from csa2d.engine import SCENARIO, SimConfig, Simulation
from csa2d.metrics import export, summarise

CATALOGUE = yaml.safe_load((CORE_DIR / 'config/factory_core.yaml').read_text())['products']
# small profile for engine tests: backlog grows in the peak, falls in the recovery
SHORT = (('Normal', 'normal', 90.0, 40.0), ('Peak', 'overload', 120.0, 240.0), ('Recovery', 'recovery', 600.0, 6.0))


def dyn(**kw):
    base = dict(layout='wp03_plus', agvs=4, stop_on_collision=True, lcr_f3=True, planner='dijkstra_ca',
                arrival_mode='dynamic', demand_profile=SHORT, production_duration=810.0, arrival_interval=0.0,
                max_drain_time=1500.0, max_time=2400.0)
    base.update(kw)
    return SimConfig(**base)


def events(sim, kind):
    return [e for e in sim.bus.log if e.kind == kind]


# ------------------------------------------------------------------------------------------- schedule
def test_default_profile_is_the_specified_30_minute_profile():
    p = DemandProfile.default()
    assert [(ph.name, ph.kind, ph.duration_s, ph.rate_per_h) for ph in p.phases] == [
        ('Normal', 'normal', 300.0, 75.0), ('Overload peak 1', 'overload', 360.0, 180.0),
        ('Recovery 1', 'recovery', 420.0, 60.0), ('Overload peak 2', 'overload', 360.0, 150.0),
        ('Recovery 2', 'recovery', 360.0, 60.0)]
    assert [p.start_s(i) for i in range(5)] == [0, 300, 660, 1080, 1440] and p.total_s == 1800.0
    assert p.expected_orders == pytest.approx(52.25)
    assert [p.rate_at(t) for t in (0, 299.99, 300, 659.9, 660, 1080, 1440, 1799.9)] == \
        [75, 75, 180, 180, 60, 150, 60, 60]


def test_deterministic_schedule_counts_timestamps_and_boundaries():
    p = DemandProfile.default()
    ts = p.arrival_times()
    assert len(ts) == 53 and ts[0] == 0.0 and ts[-1] < 1800 and ts == sorted(ts)
    counts = [sum(p.start_s(i) <= t < p.end_s(i) for t in ts) for i in range(5)]
    assert counts == [7, 18, 7, 15, 6]
    for k, t in enumerate(ts):                       # order k arrives exactly when the cumulative demand reaches k
        assert p.cumulative(t) == pytest.approx(k, abs=1e-6)
    for i, ph in enumerate(p.phases):                # inside a phase the spacing is exactly 3600 / rate
        inside = [t for t in ts if p.start_s(i) <= t < p.end_s(i)]
        assert all(b - a == pytest.approx(3600 / ph.rate_per_h) for a, b in zip(inside, inside[1:]))
    assert ts[6:9] == [288.0, 315.0, 335.0]          # fractional remainder carried across the 300 s boundary
    # an arrival exactly on a boundary belongs to the new phase (half-open phases)
    q = DemandProfile([('a', 'normal', 60, 60), ('b', 'overload', 60, 120)])
    assert q.arrival_times() == [0.0, 60.0, 90.0] and q.index_at(60.0) == 1
    # a 0-rate phase generates nothing and the next phase continues the cumulative count
    g = DemandProfile([('a', 'normal', 100, 72), ('gap', 'recovery', 100, 0), ('b', 'overload', 100, 72)])
    assert g.arrival_times() == [0.0, 50.0, 200.0, 250.0]


def test_profile_validation_and_parsing(tmp_path):
    bad = [[], [('a', 'normal', 0, 10)], [('a', 'normal', 10, -1)], [('', 'normal', 10, 10)],
           [('a', 'peak', 10, 10)], [('a', 'normal', 10, 0)], [('a', 'normal', float('nan'), 10)],
           [('a', 'normal', '10', 10)]]
    for rows in bad:
        with pytest.raises(ValueError):
            DemandProfile(rows)
    spec = 'Warm up:normal:120:30,Rush:overload:60:300'
    p = DemandProfile.parse(spec)
    assert p.as_tuple() == (('Warm up', 'normal', 120.0, 30.0), ('Rush', 'overload', 60.0, 300.0))
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps({'phases': [{'name': n, 'type': k, 'duration_s': d, 'rate_per_h': r}
                                           for n, k, d, r in DEFAULT_DEMAND_PROFILE]}))
    assert DemandProfile.parse(str(path)).as_tuple() == DemandProfile.default().as_tuple()
    assert DemandProfile.parse('default').as_tuple() == DEFAULT_DEMAND_PROFILE
    for text in ('a:normal:10', 'a:normal:x:10', '[{"name": "a"}]'):
        with pytest.raises(ValueError):
            DemandProfile.parse(text)
    with pytest.raises(ValueError, match='must equal the demand profile total'):
        ArrivalGenerator('dynamic', 1000, 0, 1, SCENARIO, dict(SCENARIO), profile=DEFAULT_DEMAND_PROFILE)


def test_poisson_dynamic_arrivals_are_seeded_and_follow_the_profile():
    p = DemandProfile.default()
    a = p.arrival_times('poisson', random.Random('csa2d-continuous-times:7'))
    assert a == p.arrival_times('poisson', random.Random('csa2d-continuous-times:7'))
    assert a != p.arrival_times('poisson', random.Random('csa2d-continuous-times:8'))
    counts = [0] * 5
    reps = 400
    for seed in range(reps):
        for t in p.arrival_times('poisson', random.Random(seed)):
            counts[p.index_at(t)] += 1
    for i, ph in enumerate(p.phases):              # mean count per phase = rate x duration (within 4 sigma)
        expected = ph.rate_per_h * ph.duration_s / 3600
        assert abs(counts[i] / reps - expected) < 4 * (expected / reps) ** .5


def test_product_mix_is_the_same_stream_in_every_mode():
    dyn_gen = ArrivalGenerator('dynamic', 1800, 0, 3, SCENARIO, dict(SCENARIO), {'A': 1, 'B': 2, 'C': 1, 'D': 1},
                               profile=DEFAULT_DEMAND_PROFILE)
    per = ArrivalGenerator('periodic', 1800, 30, 3, SCENARIO, dict(SCENARIO), {'A': 1, 'B': 2, 'C': 1, 'D': 1})
    assert [dyn_gen.product(k) for k in range(60)] == [per.product(k) for k in range(60)]
    assert {v for v, _ in (dyn_gen.product(k) for k in range(60))} == {'A', 'B', 'C', 'D'}


# ------------------------------------------------------------------------------------------- CLI
def test_cli_dynamic_demand_configuration():
    _, cfg, _ = parse_config(['--arrival-mode', 'dynamic'])
    assert cfg.arrival_mode == 'dynamic' and cfg.production_duration == 1800.0
    assert cfg.demand_profile == DEFAULT_DEMAND_PROFILE and cfg.demand_arrivals == 'deterministic'
    assert cfg.max_drain_time == 1800.0 and cfg.max_time == 1800 + 1800 + 60
    _, cfg, _ = parse_config(['--arrival-mode', 'dynamic', '--demand-profile', 'a:normal:100:36,b:overload:50:72',
                              '--production-duration', '150', '--demand-arrivals', 'poisson'])
    assert cfg.production_duration == 150 and cfg.demand_arrivals == 'poisson' and len(cfg.demand_profile) == 2
    _, cfg, _ = parse_config(['--arrival-mode', 'periodic', '--production-duration', '60', '--arrival-interval', '10'])
    assert cfg.demand_profile is None
    for argv in (['--arrival-mode', 'dynamic', '--production-duration', '1700'],
                 ['--arrival-mode', 'dynamic', '--arrival-interval', '30'],
                 ['--arrival-mode', 'dynamic', '--arrival-rate', '120'],
                 ['--arrival-mode', 'dynamic', '--demand-profile', 'a:normal:-5:10'],
                 ['--arrival-mode', 'dynamic', '--demand-profile', '/nonexistent/profile.json'],
                 ['--arrival-mode', 'periodic', '--production-duration', '60', '--arrival-interval', '10',
                  '--demand-profile', 'default'],
                 ['--demand-arrivals', 'poisson']):
        with pytest.raises(SystemExit) as exc:
            parse_config(argv)
        assert exc.value.code == 2, argv
    with pytest.raises(ValueError):
        Simulation(SimConfig(arrival_mode='periodic', production_duration=60, demand_profile=SHORT, max_time=100))


# ------------------------------------------------------------------------------------------- engine
@pytest.fixture(scope='module')
def short_run():
    """SHORT profile, 6 AGVs, checked at every factory tick."""
    sim = Simulation(dyn(agvs=6))
    cp = sim.continuous
    trace = {'backlog': [], 'stock_checks': 0, 'waiting_max': 0}
    seen = 0
    while True:
        if sim.k % sim._every['factory'] == 0 and sim.k:
            s = cp.status()
            # no lost or duplicated orders; every product and task belongs to an arrived order
            assert s['orders_generated'] == len(cp.records) == s['orders_waiting_admission'] + len(cp.by_product)
            assert set(cp.by_product) == set(sim.factory.products)
            assert len(set(cp.by_product.values())) == len(cp.by_product)
            assert {t.product_id for t in sim.manager.tasks.values()} <= set(cp.by_product)
            assert s['products_admitted'] == s['products_in_progress'] + s['products_terminal']
            if cp.closed_at is None:
                assert cp.inventory == {b: 1 for b in cp.warehouse_bays}
                trace['stock_checks'] += 1
            for bay in cp.warehouse_bays:          # bay exclusivity (atomic dock reservations)
                assert len({tid for b, tid in sim.docks.held.items() if b == bay}) <= 1
                assert sum(a.inside == bay for a in sim.agvs.values()) <= 1
            trace['backlog'].append((sim.t, s['unfinished']))
            trace['waiting_max'] = max(trace['waiting_max'], s['orders_waiting_admission'])
        new = sim.bus.log[seen:]
        seen = len(sim.bus.log)
        assert not [e for e in new if e.kind == 'product_created' and not e.data.get('order')]
        if not sim.step():
            break
    return sim, trace


def test_dynamic_run_generates_real_orders_through_the_factory_core(short_run):
    sim, trace = short_run
    cp = sim.continuous
    assert sim.outcome == 'completed' and sim.reason == 'production_finished', sim.reason
    prof = DemandProfile(SHORT)
    expected = prof.arrival_times()
    assert [r['arrival_s'] for r in cp.records.values()] == expected
    assert [e.data['arrival_s'] for e in events(sim, 'order_received')] == expected
    assert all(e.data['source'] == 'dynamic' for e in events(sim, 'order_received'))
    assert len(events(sim, 'product_created')) == len(expected) == len(sim.factory.products)
    assert [(r['variant'], r['quality']) for r in cp.records.values()] == \
        [SCENARIO[k % len(SCENARIO)] for k in range(len(expected))]
    assert all(p.state in ('COMPLETED', 'REJECTED') for p in sim.factory.products.values())
    for p in sim.factory.products.values():          # Lab 1 processing times and Quality branching
        for h in p.history:
            if h['event'] == 'processing_started':
                assert h['duration_s'] == CATALOGUE[p.variant][sim.factory.stations[h['station']].area.lower()]
        visited = [sim.factory.stations[h['station']].area for h in p.history if h['event'] == 'processing_started']
        assert visited[:2] == ['Assembly', 'Quality']
        assert ('Rework' in visited) == (p.quality_result == 'REWORK')
    assert trace['stock_checks'] > 1500


def test_phase_transitions_are_exact_and_preserve_the_backlog(short_run):
    sim, trace = short_run
    cp = sim.continuous
    changes = events(sim, 'demand_phase_changed')
    assert [(e.t, e.data['phase'], e.data['type'], e.data['rate_per_h']) for e in changes] == [
        (0.25, 'Normal', 'normal', 40.0), (90.0, 'Peak', 'overload', 240.0), (210.0, 'Recovery', 'recovery', 6.0)]
    # entered at the first factory tick at or after the boundary (0.25 s ticks: boundaries on the grid are exact)
    m = summarise(sim)['continuous']['dynamic_demand']
    done = [sim.completed_at[r['product']] for r in cp.records.values()]
    B = _Backlog([r['arrival_s'] for r in cp.records.values()], done)
    assert [tr['observed_s'] for tr in m['transitions'][:3]] == [0.25, 90.0, 210.0]
    for tr in m['transitions'][:3]:
        # the live state at the transition equals the backlog carried over from the previous phase
        assert tr['order_backlog'] == B.before(tr['start_s'])
    assert m['transitions'][-1]['name'] == 'window end' and m['transitions'][-1]['observed_s'] == 810.0
    ph = m['phases']
    assert [x['orders_arrived'] for x in ph] == [1, 8, 1] and [x['expected_orders'] for x in ph] == [1, 8, 1]
    assert ph[0]['order_backlog_end'] == ph[1]['order_backlog_start']
    assert ph[1]['order_backlog_end'] > ph[1]['order_backlog_start']        # overload: backlog grows
    assert ph[1]['order_backlog_max'] >= 6
    assert ph[2]['order_backlog_end'] < ph[2]['order_backlog_max']           # recovery: backlog falls again
    assert ph[2]['order_backlog_end'] <= ph[1]['order_backlog_start']        # ... back to the pre-peak level
    assert m['order_backlog']['max'] == max(x['order_backlog_max'] for x in ph)
    # an overload is not a failure: the run completed, the drain finished, every order terminal
    assert m['final_status'] == {'outcome': 'completed', 'all_orders_completed': True, 'all_agvs_parked': None}
    assert sum(x['terminal_completed'] for x in ph) + summarise(sim)['continuous']['drain']['terminal_after_window'] \
        == len(cp.records)


def test_recovery_time_follows_the_documented_criterion(short_run):
    sim, _ = short_run
    cp = sim.continuous
    m = summarise(sim)['continuous']['dynamic_demand']
    arrivals = [r['arrival_s'] for r in cp.records.values()]
    done = [sim.completed_at[r['product']] for r in cp.records.values()]

    def backlog(t):                                   # brute force, right-continuous
        return sum(a <= t + 1e-9 for a in arrivals) - sum(c <= t + 1e-9 for c in done)

    peak = m['phases'][1]
    rec = peak['recovery']
    ref = sum(a < 90 - 1e-9 for a in arrivals) - sum(c < 90 - 1e-9 for c in done)
    assert rec['reference_backlog'] == ref and rec['deadline_s'] == 810.0
    instants = sorted({210.0, *(t for t in arrivals + done if 210.0 < t < 810.0)})
    hit = next((t for t in instants if backlog(t) <= ref), None)
    assert hit is not None and rec['status'] == 'complete'      # this profile leaves enough recovery capacity
    if hit is None:
        assert rec['status'] == 'incomplete' and rec['recovery_time_s'] is None
    else:
        assert rec['status'] == 'complete' and rec['recovered_at_s'] == pytest.approx(hit)
        assert rec['recovery_time_s'] == pytest.approx(hit - 210.0)
    assert m['phases'][0]['recovery'] is None and m['phases'][2]['recovery'] is None
    b = _Backlog([0, 1, 2, 5], [3, 4, 6])
    assert (b.before(3), b.at(3), b.maximum(0, 10), b.mean(0, 10)) == (3, 2, 3, pytest.approx(1.5))


def test_wip_limit_queues_dynamic_orders():
    sim = Simulation(dyn(max_in_system=2, agvs=3))
    cp = sim.continuous
    waiting = 0
    while sim.step():
        waiting = max(waiting, len(cp.backlog))
        assert len(sim.factory.products) - sum(p.state in ('COMPLETED', 'REJECTED')
                                               for p in sim.factory.products.values()) <= 2
    assert sim.outcome == 'completed', sim.reason
    assert waiting >= 3 and cp.admission_blocked_s > 0
    assert len(cp.records) == len(DemandProfile(SHORT).arrival_times()) == len(sim.factory.products)
    admitted = [r['product'] for r in cp.records.values()]
    assert admitted == sorted(admitted)                # FIFO: queued orders keep their arrival order


def test_same_schedule_and_completion_for_all_gui_algorithm_combinations():
    digests, waits = set(), {}
    profile = (('N', 'normal', 60.0, 60.0), ('P', 'overload', 60.0, 180.0), ('R', 'recovery', 60.0, 60.0))
    for planner in ('dijkstra_ca', 'aco_2b'):
        for allocator in ('core_fifo', 'rolling_horizon'):
            sim = Simulation(dyn(planner=planner, allocator=allocator, agvs=4, demand_profile=profile,
                                 production_duration=180.0, shuffle_spawns=True, seed=5))
            sim.run()
            assert sim.outcome == 'completed', (planner, allocator, sim.reason)
            m = summarise(sim)['continuous']
            digests.add(m['arrival']['schedule_sha256'])
            waits[(planner, allocator)] = m['times_s']['task_waiting']['mean_s']
            if allocator == 'rolling_horizon':
                assert 'order_received' in sim.allocator.trigger_counts or sim.allocator.steps
                assert m['dynamic_demand']['phases'][1]['rolling_horizon']['negotiation_steps'] >= 0
    assert len(digests) == 1


def test_identical_seed_is_reproducible(tmp_path):
    a, b = Simulation(dyn(agvs=3, shuffle_spawns=True, seed=9)), Simulation(dyn(agvs=3, shuffle_spawns=True, seed=9))
    a.run()
    b.run()
    assert a.bus.log == b.bus.log and a.snapshot() == b.snapshot()
    ma, mb = summarise(a)['continuous'], summarise(b)['continuous']
    assert ma['dynamic_demand']['phases'] == mb['dynamic_demand']['phases']


def test_drain_return_home_exports_and_final_status(tmp_path):
    rc = cli_main(['--agvs', '4', '--arrival-mode', 'dynamic', '--demand-profile',
                   'N:normal:60:60,P:overload:60:180,R:recovery:60:60', '--planner', 'dijkstra_ca',
                   '--final-return-home', '--out-dir', str(tmp_path)])
    assert rc == 0
    m = json.loads((tmp_path / 'metrics.json').read_text())
    c = m['continuous']
    dd = c['dynamic_demand']
    assert dd['final_status'] == {'outcome': 'completed', 'all_orders_completed': True, 'all_agvs_parked': True}
    assert c['phase'] == 'fleet_parked' and c['drain']['status'] == 'completed'
    assert dd['inventory']['restocks_in_window'] + dd['inventory']['pickups_after_cutoff'] == \
        dd['inventory']['warehouse_pickups'] == len([1 for _ in csv.DictReader(open(tmp_path / 'orders.csv'))])
    assert dd['inventory']['min_stock_in_window'] == 8
    kinds = [e['kind'] for e in map(json.loads, (tmp_path / 'events.jsonl').read_text().splitlines())
             if e['kind'] in ('arrival_window_closed', 'drain_completed', 'final_parking_started', 'fleet_parked')]
    assert kinds == ['arrival_window_closed', 'drain_completed', 'final_parking_started', 'fleet_parked']
    phases = list(csv.DictReader(open(tmp_path / 'demand_phases.csv')))
    assert [p['name'] for p in phases] == ['N', 'P', 'R'] and phases[1]['recovery_status'] in ('complete', 'incomplete')
    timeline = list(csv.DictReader(open(tmp_path / 'demand_timeline.csv')))
    assert timeline and {'demand_rate_per_h', 'order_backlog', 'throughput_last_300s_per_h', 'agvs_lcr_held',
                         'active_conflicts'} <= set(timeline[0])
    assert {float(r['demand_rate_per_h']) for r in timeline} == {60.0, 180.0, 0.0}
    orders = list(csv.DictReader(open(tmp_path / 'orders.csv')))
    assert [o['demand_phase'] for o in orders] == ['N', 'P', 'P', 'P', 'R']
    profile = json.loads((tmp_path / 'demand_profile.json').read_text())
    assert [p['start_s'] for p in profile['phases']] == [0, 60, 120]


def test_drain_timeout_is_reported_not_claimed_as_success(tmp_path):
    rc = cli_main(['--agvs', '2', '--arrival-mode', 'dynamic', '--demand-profile', 'P:overload:60:600',
                   '--max-drain-time', '15', '--out-dir', str(tmp_path)])
    assert rc == 3
    c = json.loads((tmp_path / 'metrics.json').read_text())['continuous']
    assert c['dynamic_demand']['final_status']['all_orders_completed'] is False
    assert c['failure']['likely_cause'] and c['unfinished']


def test_fixed_periodic_and_saturated_metrics_have_no_dynamic_section():
    sim = Simulation(dyn(arrival_mode='periodic', demand_profile=None, production_duration=40.0,
                         arrival_interval=20.0, agvs=2))
    sim.run()
    assert 'dynamic_demand' not in summarise(sim)['continuous'] and sim.continuous.inventory == {}


# ------------------------------------------------------------------------------------------- GUI
@pytest.fixture
def gui(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    pg.display.init()
    pg.font.init()
    yield pg
    pg.quit()


def test_gui_launch_configuration():
    from csa2d.gui import gui_config
    parser, cfg, _ = parse_config([], gui=True)
    cfg = gui_config(parser, cfg, [])
    assert (cfg.layout, cfg.agvs, cfg.arrival_mode, cfg.production_duration) == ('wp03_plus_xl', 15, 'dynamic', 1800.0)
    assert cfg.demand_profile == DEFAULT_DEMAND_PROFILE and cfg.final_return_home and cfg.drain_after_arrivals
    argv = ['--arrival-mode', 'periodic', '--production-duration', '600', '--arrival-interval', '20']
    parser, cfg, _ = parse_config(argv, gui=True)
    cfg = gui_config(parser, cfg, argv)
    assert (cfg.arrival_mode, cfg.arrival_interval, cfg.final_return_home) == ('periodic', 20.0, True)
    for n in (5, 10, 20, 25, 30):                           # validated fleet sizes are accepted by the GUI launcher
        parser, cfg, _ = parse_config(['--agvs', str(n)], gui=True)
        assert gui_config(parser, cfg, ['--agvs', str(n)]).agvs == n
    for argv in (['--agvs', '7'], ['--layout', 'wp03'], ['--layout', 'wp03_plus'], ['--planner', 'aco'],
                 ['--products', '5'],
                 ['--arrival-mode', 'stochastic', '--production-duration', '60', '--arrival-interval', '10'],
                 ['--no-final-return-home']):
        parser, cfg, _ = parse_config(argv, gui=True)
        with pytest.raises(SystemExit) as exc:
            gui_config(parser, cfg, argv)
        assert exc.value.code == 2, argv
    _, cfg, _ = parse_config(['--agvs', '5'])          # the headless CLI keeps every fleet size
    assert cfg.agvs == 5


def test_settings_expose_three_modes_routing_allocation_and_fleet_dropdown(gui):
    from csa2d.gui import FactoryApp
    from csa2d.gui_settings import GUI_FLEET_SIZES, GUI_PRODUCTION, GUI_ROUTING, GUI_ALLOCATION
    assert [label for label, _ in GUI_PRODUCTION] == ['Saturated', 'Periodic', 'Dynamic Demand']
    assert dict(GUI_ROUTING) == {'Dijkstra': 'dijkstra', 'Dijkstra CA': 'dijkstra_ca', 'ACO': 'aco_2c'}
    assert dict(GUI_ALLOCATION) == {'FIFO': 'core_fifo', 'Rolling Horizon': 'rolling_horizon'}
    assert GUI_FLEET_SIZES == (5, 10, 15, 20, 25, 30)
    app = FactoryApp(gui.display.set_mode((1300, 820)), dyn(agvs=15), paused=True)
    app.draw()
    assert [k for _, k in app.buttons] == ['Play', 'Reset', 'Settings', '-', '+', 'Fit', 'Graph', 'Routes',
                                           'Conflicts', 'Labels', 'Traffic', 'Stress Test', 'UI Scale']
    drawn = []
    text = app.text
    app.text = lambda message, *a, **k: (drawn.append(str(message)), text(message, *a, **k))[1]
    app.action('Settings')
    app.draw()
    choices = [p for _, kind, p in app.settings.widgets if kind == 'choice']
    assert {g for g, _ in choices} == {'routing', 'allocation', 'production'}     # fleet: closed dropdown
    assert sorted(v for g, v in choices if g == 'production') == ['dynamic', 'periodic', 'saturated']
    assert 'stochastic' not in str(choices) and ('routing', 'aco') not in choices
    assert {'WP03+ XL', '15 AGVs', 'Demand profile', 'Restore default profile'} <= set(drawn)
    assert not any('Final Home' in d for d in drawn)
    # the dropdown opens on click and lists exactly the validated sizes; its options win the click
    rect = next(r for r, kind, p in app.settings.widgets if kind == 'dropdown' and p == 'fleet')
    app.settings.handle(gui.event.Event(gui.MOUSEBUTTONDOWN, button=1, pos=rect.center))
    app.draw()
    options = [(r, p[1]) for r, kind, p in app.settings.widgets if kind == 'choice' and p[0] == 'fleet']
    assert [n for _, n in options] == [5, 10, 15, 20, 25, 30]
    r30 = next(r for r, n in options if n == 30)
    app.settings.handle(gui.event.Event(gui.MOUSEBUTTONDOWN, button=1, pos=r30.center))
    assert app.settings.draft.choice['fleet'] == 30 and app.settings.dropdown is None
    assert len(app.sim.agvs) == 15                     # the active run is untouched until Apply
    app.settings.click('choice', ('fleet', 7))         # not a validated size: ignored
    assert app.settings.draft.choice['fleet'] == 30
    assert app.settings.apply()
    assert len(app.sim.agvs) == 30 and app.sim.cfg.agvs == 30 and app.sim.layout.name == 'wp03_plus_xl'
    app.action('Reset')                                # Reset keeps the chosen fleet
    assert len(app.sim.agvs) == 30
    app.draw()


def test_periodic_arrival_interval_field(gui):
    from csa2d.gui import FactoryApp
    from csa2d.gui_settings import SettingsDraft
    app = FactoryApp(gui.display.set_mode((1200, 800)), dyn(agvs=15), paused=True)
    app.action('Settings')
    panel = app.settings
    panel.click('choice', ('production', 'periodic'))
    app.draw()
    assert 'interval' in panel.draft.fields() and panel.draft.values['interval'] == '30'
    fields = [p for _, kind, p in panel.widgets if kind == 'field']
    assert 'interval' in fields and 'duration' in fields
    for mode in ('saturated', 'dynamic'):
        panel.click('choice', ('production', mode))
        app.draw()
        assert 'interval' not in [p for _, kind, p in panel.widgets if kind == 'field']
    panel.click('choice', ('production', 'periodic'))
    for text, ok in (('', False), ('0', False), ('abc', False), ('-5', False), ('5000', False), ('10', True),
                     ('2.5', True)):
        panel.draft.values['interval'] = text
        assert ('interval' not in panel.draft.errors()) is ok, text
    # typing: digits only, Backspace edits, Enter applies (restarting the run)
    panel.draft.values['interval'] = '30'
    panel.click('field', 'interval')
    for _ in range(2):
        app.handle(gui.event.Event(gui.KEYDOWN, key=gui.K_BACKSPACE, mod=0))
    app.handle(gui.event.Event(gui.TEXTINPUT, text='1x0'))
    assert panel.draft.values['interval'] == '10'
    app.handle(gui.event.Event(gui.KEYDOWN, key=gui.K_RETURN, mod=0))       # leaves the field
    app.handle(gui.event.Event(gui.KEYDOWN, key=gui.K_RETURN, mod=0))       # applies
    assert not panel.is_open and app.sim.t == 0
    assert (app.sim.cfg.arrival_mode, app.sim.cfg.arrival_interval, app.sim.cfg.production_duration) == \
        ('periodic', 10.0, 1800.0)
    assert SettingsDraft(app.sim.cfg).values['interval'] == '10'


def test_demand_profile_editor(gui):
    from csa2d.gui import FactoryApp
    from csa2d.gui_settings import SettingsDraft
    d = SettingsDraft(dyn(agvs=15, demand_profile=DEFAULT_DEMAND_PROFILE, production_duration=1800.0))
    assert len(d.phases) == 5 and d.duration() == 1800.0 and d.phase_starts()[0] == [0, 300, 660, 1080, 1440]
    d.phases[1]['duration'] = '0'
    d.phases[2]['rate'] = '-1'
    d.phases[3]['name'] = ' '
    e = d.errors()
    assert set(e) == {('phase', 1, 'duration'), ('phase', 2, 'rate'), ('phase', 3, 'name')}
    with pytest.raises(ValueError):
        d.to_config(dyn())
    d.restore_default_profile()
    assert not d.errors()
    d.add_phase()
    assert d.duration() == 2100.0 and d.profile().total_s == 2100.0
    d.cycle_kind(5)
    assert d.phases[5]['kind'] == 'overload'
    d.remove_phase(5)
    d.phases[0]['rate'] = '0'
    d.phases[1]['duration'] = '400'
    cfg = d.to_config(dyn(agvs=15))
    assert cfg.production_duration == 1840.0 and cfg.demand_profile[1] == ('Overload peak 1', 'overload', 400.0, 180.0)
    for ph in d.phases:
        ph['rate'] = '0'
    assert 'profile' in d.errors()
    # the panel: invalid draft cannot be applied; the active run is untouched
    app = FactoryApp(gui.display.set_mode((900, 600)), dyn(agvs=15), paused=True)
    app.action('Play')
    for _ in range(40):
        app.sim.step()
    t0, cfg0 = app.sim.t, app.sim.cfg
    app.action('Settings')
    app.settings.draft.phases[0]['duration'] = '-3'
    app.draw()
    assert not app.settings.apply() and app.settings.message and app.sim.t == t0 and app.sim.cfg is cfg0
    app.settings.click('restore', None)
    app.settings.click('choice', ('routing', 'aco_2c'))
    app.sim.step()                                    # the run continues while settings are being edited
    assert app.sim.cfg is cfg0 and app.sim.t > t0
    app.settings.click('cancel', None)
    assert app.sim.cfg is cfg0
    app.action('Settings')
    app.settings.click('choice', ('allocation', 'rolling_horizon'))
    app.settings.click('apply', None)
    assert app.sim.t == 0 and app.sim.cfg.allocator == 'rolling_horizon' and app.sim.cfg.final_return_home
    assert app.sim.cfg.demand_profile == SHORT and app.sim.cfg.agvs == 15     # cancelled edits were discarded
    app.action('Settings')                             # the editor scrolls at small window sizes
    app.draw()
    assert app.settings.content_h > app.settings.body.height


def test_gui_dynamic_demand_matches_headless(gui):
    from csa2d.gui import FactoryApp
    profile = (('N', 'normal', 60.0, 60.0), ('P', 'overload', 60.0, 180.0), ('R', 'recovery', 60.0, 60.0))
    cfg = dyn(agvs=4, demand_profile=profile, production_duration=180.0, final_return_home=True, shuffle_spawns=True)
    headless = Simulation(cfg)
    headless.run()
    app = FactoryApp(gui.display.set_mode((1200, 800)), cfg, paused=True)
    drawn = []
    text = app.text
    app.text = lambda message, *a, **k: (drawn.append(str(message)), text(message, *a, **k))[1]
    app.action('Play')
    frames = (.013, .071, .027, .05)
    count, phases = 0, set()
    while not app.sim.finished:
        app.advance(frames[count % len(frames)], wall_budget=None)
        if count % 9 == 0:
            app.draw()
        if count == 40:                       # visual controls and an unapplied settings view never change the run
            for key in ('Graph', 'Routes', 'Traffic', 'Settings', '+', 'Settings'):
                app.action(key)
            app.handle(gui.event.Event(gui.MOUSEWHEEL, x=0, y=-3))
        phases.add(app.sim.production_phase)
        count += 1
    app.draw()
    assert app.sim.bus.log == headless.bus.log and app.sim.snapshot() == headless.snapshot()
    assert {'receiving_orders', 'draining_backlog', 'returning_home', 'fleet_parked'} <= phases
    for label in ('Phase', 'Demand', 'Throughput', 'Backlog', 'Warehouse', 'Congestion', 'Waiting', 'AGVs'):
        assert label in drawn
    assert any(d.endswith('orders/h') for d in drawn) and any('/h actual' in d for d in drawn)
    assert any(d.startswith('180 orders/h') for d in drawn)
    assert 'all completed' in ' '.join(drawn) and any('4/4 AGVs at Home' in d for d in drawn)
