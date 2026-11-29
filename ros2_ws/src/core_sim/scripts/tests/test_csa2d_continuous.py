"""Time-based continuous production in CSA 2D (csa2d/continuous.py and the engine hooks)."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from csa2d import CORE_DIR
from csa2d.cli import main as cli_main, parse_config
from csa2d.continuous import ArrivalGenerator, schedule_digest
from csa2d.engine import SCENARIO, SimConfig, Simulation
from csa2d.metrics import export, summarise

CATALOGUE = yaml.safe_load((CORE_DIR / 'config/factory_core.yaml').read_text())['products']
LAB1_TIMES = {'A': (10, 6, 8), 'B': (8, 4, 6), 'C': (16, 10, 12), 'D': (12, 6, 8)}   # assembly, quality, rework


def cont(**kw):
    base = dict(layout='wp03_plus', agvs=3, stop_on_collision=True, lcr_f3=True, planner='dijkstra',
                arrival_mode='periodic', production_duration=120.0, arrival_interval=20.0, max_drain_time=1500.0,
                max_time=2000.0)
    base.update(kw)
    return SimConfig(**base)


def run(cfg, check=None):
    sim = Simulation(cfg)
    while sim.step():
        if check is not None and sim.k % sim._every['factory'] == 0:
            check(sim)
    return sim


def events(sim, kind):
    return [e for e in sim.bus.log if e.kind == kind]


def assert_conserved(sim):
    """Every generated order is either waiting for admission or an admitted Factory Core product."""
    cp = sim.continuous
    s = cp.status()
    assert s['orders_generated'] == len(cp.orders) == len(cp.records)
    assert s['orders_generated'] == s['orders_waiting_admission'] + sum(
        1 for r in cp.records.values() if r['product'] is not None)
    assert s['products_admitted'] == s['products_in_progress'] + s['products_terminal']
    assert [r['product'] for r in cp.records.values() if r['product']] == sorted(
        r['product'] for r in cp.records.values() if r['product'])           # FIFO admission
    for r in cp.records.values():
        if r['admitted_s'] is not None:
            assert r['admitted_s'] >= r['arrival_s'] - 1e-9


# ------------------------------------------------------------------------------------------- generator
def test_lab1_processing_times_are_the_authoritative_catalogue():
    for variant, (a, q, r) in LAB1_TIMES.items():
        assert CATALOGUE[variant] == {'assembly': a, 'quality': q, 'rework': r}


@pytest.mark.parametrize('duration, interval, expected', [(1800, 30, 60), (900, 30, 30), (100, 30, 4), (90, 30, 3),
                                                          (900, 45, 20), (1800, 60, 30)])
def test_periodic_counts_and_timestamps(duration, interval, expected):
    gen = ArrivalGenerator('periodic', duration, interval, 1, SCENARIO, dict(SCENARIO))
    orders = gen.schedule()
    assert len(orders) == expected
    assert [o.t_arrival for o in orders] == [k * interval for k in range(expected)]
    assert all(o.t_arrival < duration for o in orders)
    assert [o.order_id for o in orders] == [f'O{k + 1:04d}' for k in range(expected)]
    assert [(o.variant, o.quality) for o in orders] == [SCENARIO[k % len(SCENARIO)] for k in range(expected)]


def test_stochastic_schedule_is_seeded_poisson():
    a = ArrivalGenerator('stochastic', 1800, 30, 7, SCENARIO, dict(SCENARIO)).schedule()
    b = ArrivalGenerator('stochastic', 1800, 30, 7, SCENARIO, dict(SCENARIO)).schedule()
    c = ArrivalGenerator('stochastic', 1800, 30, 8, SCENARIO, dict(SCENARIO)).schedule()
    assert a == b and schedule_digest(a) == schedule_digest(b)
    assert schedule_digest(a) != schedule_digest(c)
    times = [o.t_arrival for o in a]
    assert times == sorted(times) and 0 < times[0] and times[-1] < 1800
    long = ArrivalGenerator('stochastic', 360000, 30, 3, SCENARIO, dict(SCENARIO)).arrival_times()
    assert abs(len(long) - 12000) < 4 * math.sqrt(12000)                 # Poisson count, rate 1/30 s
    gaps = [t1 - t0 for t0, t1 in zip(long, long[1:])]
    assert sum(gaps) / len(gaps) == pytest.approx(30, rel=0.03)
    assert sum(g > 30 for g in gaps) / len(gaps) == pytest.approx(math.exp(-1), abs=0.02)   # exponential tail


def test_product_mix_is_independent_of_arrival_intensity_and_mode():
    weights = {'A': 2, 'B': 1, 'C': 1, 'D': 1}
    mixes = []
    for mode, interval in (('periodic', 30), ('periodic', 60), ('stochastic', 45), ('saturated', 0)):
        gen = ArrivalGenerator(mode, 3600, interval, 11, SCENARIO, dict(SCENARIO), weights)
        mixes.append([gen.product(k) for k in range(40)])
    assert all(m == mixes[0] for m in mixes)
    assert {v for v, _ in mixes[0]} == set('ABCD')
    assert all(q == dict(SCENARIO)[v] for v, q in mixes[0])


def test_generator_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ArrivalGenerator('bursty', 100, 10, 1, SCENARIO, dict(SCENARIO))
    with pytest.raises(ValueError):
        ArrivalGenerator('periodic', 0, 10, 1, SCENARIO, dict(SCENARIO))
    with pytest.raises(ValueError):
        ArrivalGenerator('stochastic', 100, 0, 1, SCENARIO, dict(SCENARIO))


# ------------------------------------------------------------------------------------------- CLI
@pytest.mark.parametrize('argv', [
    ['--arrival-mode', 'periodic', '--arrival-interval', '30'],                       # no window
    ['--production-duration', '100'],                                                  # continuous flag in fixed mode
    ['--arrival-mode', 'periodic', '--production-duration', '100'],                    # no interval / rate
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--arrival-rate', '120'],
    ['--arrival-mode', 'saturated', '--production-duration', '100', '--arrival-interval', '30'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--saturation-target', '3'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--products', '5'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--interval', '10'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--arrival-jitter', '1'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30',
     '--no-drain-after-arrivals', '--max-drain-time', '50'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30',
     '--no-drain-after-arrivals', '--final-return-home'],
    ['--production-mode', 'fixed', '--arrival-mode', 'periodic', '--production-duration', '100'],
    ['--arrival-mode', 'periodic', '--production-duration', '100', '--arrival-interval', '30', '--max-time', '50'],
    ['--arrival-mode', 'saturated', '--production-duration', '100', '--saturation-target', '8'],   # no such option
])
def test_cli_rejects_incompatible_settings(argv):
    with pytest.raises(SystemExit) as exc:
        parse_config(argv)
    assert exc.value.code == 2


def test_cli_fixed_mode_defaults_are_unchanged():
    _, cfg, _ = parse_config(['--agvs', '15', '--products', '15'])
    assert (cfg.arrival_mode, cfg.products, cfg.interval, cfg.arrival_jitter, cfg.max_time, cfg.max_in_system) == \
        ('', 15, 10.0, 0.0, 7200.0, 25)
    defaults = SimConfig()
    for f in ('production_duration', 'arrival_interval', 'arrival_seed', 'drain_after_arrivals', 'max_drain_time'):
        assert getattr(cfg, f) == getattr(defaults, f)
    _, cfg, _ = parse_config([])
    assert (cfg.products, cfg.interval) == (5, 10.0)


def test_cli_continuous_resolution():
    _, cfg, _ = parse_config(['--production-mode', 'continuous', '--production-duration', '1800',
                              '--arrival-rate', '120'])
    assert (cfg.arrival_mode, cfg.arrival_interval, cfg.drain_after_arrivals, cfg.max_drain_time, cfg.max_time) == \
        ('periodic', 30.0, True, 1800.0, 1800 + 1800 + 60)
    _, cfg, _ = parse_config(['--arrival-mode', 'saturated', '--production-duration', '900', '--no-drain-after-arrivals'])
    assert (cfg.arrival_mode, cfg.drain_after_arrivals, cfg.max_drain_time, cfg.max_time) == \
        ('saturated', False, 0.0, 960.0)
    _, cfg, _ = parse_config(['--arrival-mode', 'stochastic', '--production-duration', '900', '--arrival-interval', '20',
                              '--arrival-seed', '5', '--max-drain-time', '0', '--max-time', '5000'])
    assert (cfg.arrival_seed, cfg.max_drain_time, cfg.max_time) == (5, 0.0, 5000.0)


def test_engine_rejects_invalid_continuous_configs():
    for bad in (dict(production_duration=0.0), dict(arrival_mode='bursty'), dict(production_mode='continuous'),
                dict(max_time=100.0), dict(drain_after_arrivals=False, final_return_home=True),
                dict(drain_after_arrivals=False, max_drain_time=10.0)):
        with pytest.raises(ValueError):
            Simulation(cont(**bad))


# ------------------------------------------------------------------------------------------- production rules
def test_periodic_run_counts_timestamps_capacity_and_processing_times():
    stations_by_area = {}
    for sid, st in Simulation(cont()).factory.stations.items():
        stations_by_area.setdefault(st.area, set()).add(sid)

    def invariants(sim):
        # one product per station; a product occupies at most its source station (until pickup) plus one
        # reserved destination (Factory Core reserves the next station while the product waits at the source)
        holders = {}
        for sid, st in sim.factory.stations.items():
            if st.product_id is not None:
                p = sim.factory.products[st.product_id]
                assert sid in (p.station_id, p.reserved_station_id)
                holders.setdefault(st.product_id, []).append(sid)
        for pid, sids in holders.items():
            p = sim.factory.products[pid]
            assert sorted(sids) == sorted(x for x in (p.station_id, p.reserved_station_id) if x)
        for area, ids in stations_by_area.items():
            assert sum(sim.factory.stations[s].product_id is not None for s in ids) <= len(ids)
        for p in sim.factory.products.values():
            for sid in (p.station_id, p.reserved_station_id):
                if sid is not None:
                    assert sim.factory.stations[sid].product_id == p.product_id
        assert_conserved(sim)

    sim = run(cont(), invariants)
    assert sim.outcome == 'completed' and sim.reason == 'production_finished', sim.reason
    cp = sim.continuous
    assert [r['arrival_s'] for r in cp.records.values()] == [0, 20, 40, 60, 80, 100]
    assert [e.data['arrival_s'] for e in events(sim, 'order_received')] == [0, 20, 40, 60, 80, 100]
    assert all(r['admitted_s'] - r['arrival_s'] <= sim.cfg.factory_period + 1e-9 for r in cp.records.values())
    assert len(sim.factory.products) == 6 and len(sim.completed_at) == 6
    assert [e.data['order'] for e in events(sim, 'product_created')] == [f'O{k:04d}' for k in range(1, 7)]
    assert len(events(sim, 'arrival_window_closed')) == 1 and len(events(sim, 'drain_completed')) == 1
    # product-specific processing times and quality branching
    seen = set()
    for p in sim.factory.products.values():
        starts = [h for h in p.history if h['event'] == 'processing_started']
        ends = [h for h in p.history if h['event'] == 'processing_finished']
        assert len(starts) == len(ends)
        for s, e in zip(starts, ends):
            area = sim.factory.stations[s['station']].area
            assert s['duration_s'] == CATALOGUE[p.variant][area.lower()]
            assert s['duration_s'] - 1e-9 <= e['sim_time_s'] - s['sim_time_s'] <= s['duration_s'] + 0.25 + 1e-9
            seen.add((p.variant, area))
        areas = [sim.factory.stations[s['station']].area for s in starts]
        expect = {'OK': ['Assembly', 'Quality'], 'REWORK': ['Assembly', 'Quality', 'Rework', 'Quality'],
                  'REJECTED': ['Assembly', 'Quality']}[p.quality_result]
        assert areas == expect
        assert p.state == ('REJECTED' if p.quality_result == 'REJECTED' else 'COMPLETED')
    assert {('B', 'Rework'), ('C', 'Assembly'), ('D', 'Quality')} <= seen
    m = summarise(sim)['continuous']
    assert m['counts']['orders_generated'] == 6 and m['counts']['unfinished'] == 0
    assert m['window']['terminal_in_window'] + m['drain']['terminal_after_window'] == 6
    assert m['drain']['status'] == 'completed'
    assert m['total_time_to_complete_s'] == pytest.approx(max(120.0, max(sim.completed_at.values())))


def test_orders_survive_warehouse_and_station_unavailability():
    events_ = [{'at': 30, 'kind': 'warehouse_unavailable'}, {'at': 90, 'kind': 'warehouse_restored'},
               *({'at': 0, 'kind': 'station_unavailable', 'station': f'Assembly_{k:02d}'} for k in range(2, 10)),
               *({'at': 150, 'kind': 'station_restored', 'station': f'Assembly_{k:02d}'} for k in range(2, 10))]
    snaps = {}

    def watch(sim):
        if sim.t in (50.0, 89.75, 120.0):
            snaps[sim.t] = sim.continuous.status()
        assert_conserved(sim)
        if sim.warehouse_closed:
            assert not [t for t in sim.manager.tasks.values()
                        if t.pickup == 'Warehouse' and sim.task_times[t.task_id]['created'] > 30.0]

    sim = run(cont(arrival_interval=10.0, scenario_events=events_), watch)
    assert sim.outcome == 'completed', sim.reason
    cp = sim.continuous
    # orders kept arriving during the outage and waited for admission with their original timestamps
    assert snaps[50.0]['orders_waiting_admission'] == 3 and snaps[89.75]['orders_waiting_admission'] == 6
    assert snaps[120.0]['orders_waiting_admission'] == 0
    blocked = [r for r in cp.records.values() if 30 <= r['arrival_s'] < 90]
    assert [r['arrival_s'] for r in blocked] == [30, 40, 50, 60, 70, 80]
    assert all(r['admitted_s'] == 90.0 for r in blocked)
    assert len(cp.records) == 12 and len(sim.completed_at) == 12
    assert not any(e.data['product'] for e in events(sim, 'product_created') if 30 <= e.t < 90)
    m = summarise(sim)['continuous']
    assert m['times_s']['admission_wait']['max_s'] == pytest.approx(60.0)
    assert m['window']['admission_blocked_s'] == pytest.approx(60.0)


def test_wip_cap_queues_orders_instead_of_dropping_them():
    def capped(sim):
        assert len(sim.active_product_ids) <= 2
        assert_conserved(sim)

    sim = run(cont(arrival_interval=10.0, max_in_system=2), capped)
    assert sim.outcome == 'completed', sim.reason
    m = summarise(sim)['continuous']
    assert m['counts']['orders_generated'] == 12 == len(sim.completed_at)
    assert m['window']['max_orders_waiting_admission'] > 0 and m['window']['admission_blocked_s'] > 0


# ------------------------------------------------------------------------------------------- end of production
def test_backlog_grows_then_drains_and_window_metrics_exclude_the_drain(tmp_path):
    sim = run(cont(agvs=3, arrival_interval=8.0, production_duration=64.0))
    assert sim.outcome == 'completed', sim.reason
    m = export(sim, tmp_path)['continuous']
    assert m['cutoff']['orders_generated'] == 8
    assert m['cutoff']['orders_waiting_admission'] + m['cutoff']['products_in_progress'] >= 6
    assert m['drain']['duration_s'] > 100 and m['drain']['terminal_after_window'] >= 6
    assert m['window']['terminal_in_window'] == sum(t <= 64 for t in sim.completed_at.values())
    assert m['window']['throughput_per_h'] == pytest.approx(m['window']['terminal_in_window'] * 3600 / 64, abs=0.01)
    assert m['overall_throughput_incl_drain_per_h'] == pytest.approx(8 * 3600 / max(sim.completed_at.values()), abs=0.01)
    series = [row[2] + row[3] for row in m['samples']]
    assert max(series) > series[0] and series[-1] == 0                # backlog grew, then drained
    rows = (tmp_path / 'orders.csv').read_text().splitlines()
    assert len(rows) == 9 and rows[0].startswith('order,arrival_s')
    assert len((tmp_path / 'backlog.csv').read_text().splitlines()) == len(m['samples']) + 1


def test_no_drain_stops_at_cutoff_and_reports_unfinished_work(tmp_path):
    rc = cli_main(['--agvs', '2', '--arrival-mode', 'periodic', '--production-duration', '80', '--arrival-interval', '8',
                   '--no-drain-after-arrivals', '--out-dir', str(tmp_path)])
    assert rc == 0
    m = json.loads((tmp_path / 'metrics.json').read_text())
    c = m['continuous']
    assert m['run']['outcome'] == 'window_closed' and m['run']['reason'] == 'arrival_window_closed'
    assert m['run']['sim_time_s'] == pytest.approx(80.0)
    assert c['phase'] == 'window_closed' and c['drain']['status'] == 'disabled'
    assert c['counts']['unfinished'] > 0 and len(c['unfinished']) == c['counts']['unfinished']
    assert c['total_time_to_complete_s'] is None


def test_drain_timeout_is_explicit_failure(tmp_path):
    rc = cli_main(['--agvs', '2', '--arrival-mode', 'periodic', '--production-duration', '80', '--arrival-interval', '8',
                   '--max-drain-time', '20', '--out-dir', str(tmp_path)])
    assert rc == 3
    m = json.loads((tmp_path / 'metrics.json').read_text())
    c = m['continuous']
    assert m['run']['outcome'] == 'timeout' and m['run']['reason'].startswith('drain_timeout')
    assert m['run']['sim_time_s'] == pytest.approx(100.0)
    assert c['drain']['status'] == 'timeout' and c['phase'] == 'failed'
    assert c['failure']['unfinished'] and 'blocked_resources' in c['failure']
    assert c['counts']['unfinished'] == len(c['unfinished']) > 0


def _stocked_warehouse_run(**kw):
    """Run a saturated (stocked Warehouse) scenario, checking the stock and bay invariants after EVERY step."""
    sim = Simulation(cont(arrival_mode='saturated', arrival_interval=0.0, **kw))
    cp = sim.continuous
    bays = cp.warehouse_bays
    log = {'restock_lag': [], 'max_bay_claims': 0, 'stock_checks': 0}
    seen = 0
    while True:
        open_window = cp.closed_at is None and sim.t < cp.duration - 1e-9
        wh = [p for p in sim.factory.products.values()
              if p.location == 'Warehouse' and p.product_id not in cp.retired]
        if open_window:
            # every bay holds exactly one distinct, unpicked product
            assert sorted(cp.bay_stock) == sorted(bays)
            assert len(set(cp.bay_stock.values())) == len(bays)
            assert all(sim.factory.products[q].state == 'READY_FOR_PICKUP'
                       and sim.factory.products[q].location == 'Warehouse' for q in cp.bay_stock.values())
            assert {p.product_id for p in wh} == set(cp.bay_stock.values())
            log['stock_checks'] += 1
        # bay exclusivity: one reservation, one AGV heading for / inside each Warehouse bay
        for bay in bays:
            claims = [a for a in sim.agvs.values()
                      if (a.docks and a.docks[0] == bay and sim.manager.tasks[a.task_id].state == 'ASSIGNED')
                      or a.inside == bay]
            assert len(claims) <= 1, (sim.t, bay, [a.name for a in claims])
            log['max_bay_claims'] = max(log['max_bay_claims'], len(claims))
            holders = {tid for b, tid in sim.docks.held.items() if b == bay}
            assert len(holders) <= 1
        # restock happens in the same step as the pickup confirmation, at the same bay
        new = sim.bus.log[seen:]
        seen = len(sim.bus.log)
        for i, e in enumerate(new):
            if e.kind == 'pickup_confirmed' and e.data['bay'] in bays and e.t < cp.duration - 1e-9:
                follow = [f for f in new[i + 1:] if f.kind == 'order_received' and f.data.get('bay') == e.data['bay']]
                assert follow and follow[0].t == e.t, (e, follow[:1])
                log['restock_lag'].append(follow[0].t - e.t)
        if not sim.step():
            break
    return sim, log


def test_saturated_warehouse_is_an_unlimited_stocked_source():
    sim, log = _stocked_warehouse_run(production_duration=150.0, agvs=4)
    assert sim.outcome == 'completed' and sim.reason == 'production_finished', sim.reason
    cp = sim.continuous
    bays = cp.warehouse_bays
    assert len(bays) == 8 and log['stock_checks'] > 2000
    wh_pickups = [e for e in events(sim, 'pickup_confirmed') if e.data['bay'] in bays]
    in_window = [e for e in wh_pickups if e.t < 150.0]
    assert in_window and cp.restocks == len(in_window) and log['restock_lag'] == [0.0] * len(in_window)
    assert cp.generated == 8 + cp.restocks
    # initial stock at t = 0 in every bay; variants follow the A/B/C/D scenario mix
    first = [r for r in cp.records.values() if r['arrival_s'] == 0.0]
    assert sorted(r['bay'] for r in first) == sorted(bays)
    assert [(r['variant'], r['quality']) for r in cp.records.values()] == \
        [SCENARIO[k % len(SCENARIO)] for k in range(cp.generated)]
    # cutoff: no restock, no new Warehouse transport work; unused stock retired, committed work finishes
    close = events(sim, 'arrival_window_closed')[0].t
    assert not [e for e in events(sim, 'order_received') if e.t > close]
    assert not [e for e in events(sim, 'task_available') if e.t > close and e.data['pickup'] == 'Warehouse']
    retired = events(sim, 'stock_retired')
    assert len(retired) == len(cp.retired) and all(e.t == close for e in retired)
    assert all(sim.factory.products[p].state == 'READY_FOR_PICKUP' for p in cp.retired)
    non_retired = [p for p in sim.factory.products.values() if p.product_id not in cp.retired]
    assert all(p.state in ('COMPLETED', 'REJECTED') for p in non_retired)
    assert len(cp.retired) + len(non_retired) == cp.generated
    assert cp.bay_stock == {}                   # every listing cleared: picked up after the cutoff, or retired
    for p in non_retired:                       # Lab 1 processing times on every processed leg
        for h in p.history:
            if h['event'] == 'processing_started':
                assert h['duration_s'] == CATALOGUE[p.variant][sim.factory.stations[h['station']].area.lower()]
    m = summarise(sim)
    c = m['continuous']
    assert c['counts']['stock_retired'] == len(cp.retired) and c['counts']['unfinished'] == 0
    assert m['production']['generated'] == len(non_retired) == m['production']['terminal']
    assert c['bottleneck']['stations'] == {'Assembly': 9, 'Quality': 9, 'Rework': 5}


def test_saturated_stock_ignores_wip_limit_and_assembly_availability():
    outage = [*({'at': 0, 'kind': 'station_unavailable', 'station': f'Assembly_{k:02d}'} for k in range(1, 10)),
              *({'at': 60, 'kind': 'station_restored', 'station': f'Assembly_{k:02d}'} for k in range(1, 10))]
    sim, log = _stocked_warehouse_run(production_duration=120.0, agvs=3, max_in_system=1, scenario_events=outage)
    assert sim.outcome == 'completed', sim.reason
    cp = sim.continuous
    # Assembly unavailable: the stock stays complete, but nothing can be transported (Factory Core rule)
    assert not [e for e in events(sim, 'task_available') if e.t < 60.0]
    assert [e for e in events(sim, 'task_available') if 60.0 <= e.t < 120.0]
    assert cp.restocks >= 1 and log['stock_checks'] > 2000       # the invariant held with WIP limit 1
    assert sum(r['arrival_s'] == 0.0 for r in cp.records.values()) == 8 > sim.cfg.max_in_system


# ------------------------------------------------------------------------------------------- reproducibility
def test_identical_seed_is_reproducible_and_schedule_is_algorithm_independent():
    cfg = cont(arrival_mode='stochastic', arrival_interval=15.0, production_duration=100.0, seed=3)
    a, b = run(cfg), run(cfg)
    assert a.bus.log == b.bus.log and a.snapshot() == b.snapshot()
    sched = lambda s: [(o.order_id, o.t_arrival, o.variant, o.quality) for o in s.continuous.orders.values()]
    alt = run(replace(cfg, planner='dijkstra_ca', allocator='rolling_horizon', shuffle_spawns=True))
    assert sched(alt) == sched(a)
    assert summarise(alt)['continuous']['arrival']['schedule_sha256'] == summarise(a)['continuous']['arrival']['schedule_sha256']
    other_alg_seed = Simulation(replace(cfg, seed=99, arrival_seed=3))
    assert [o.t_arrival for o in other_alg_seed.continuous.future] == [o[1] for o in sched(a)]
    assert [o.t_arrival for o in Simulation(replace(cfg, arrival_seed=4)).continuous.future] != [o[1] for o in sched(a)]


@pytest.mark.parametrize('allocator, planner', [('core_fifo', 'dijkstra'), ('core_fifo', 'dijkstra_ca'),
                                                ('core_fifo', 'aco_2b'), ('rolling_horizon', 'dijkstra_ca'),
                                                ('rolling_horizon', 'aco_2b')])
def test_algorithm_compatibility(allocator, planner):
    sim = run(cont(agvs=4, allocator=allocator, planner=planner, arrival_interval=15.0, production_duration=90.0),
              assert_conserved)
    assert sim.outcome == 'completed', sim.reason
    assert len(sim.completed_at) == 6 and not sim.collisions.collisions
    if allocator == 'rolling_horizon':      # new orders reach RH through its existing event-driven triggers
        triggers = sim.allocator.stats()['trigger_counts']
        assert triggers.get('order_received', 0) >= 1 and triggers.get('task_available', 0) >= 1


def test_final_return_home_after_drain():
    sim = run(cont(final_return_home=True, production_duration=60.0))
    assert sim.outcome == 'completed' and sim.reason == 'fleet_parked', sim.reason
    m = summarise(sim)['continuous']
    assert m['phase'] == 'fleet_parked' and m['final_return_home_s'] > 0
    kinds = [e.kind for e in sim.bus.log if e.kind in ('arrival_window_closed', 'drain_completed',
                                                         'final_parking_started', 'fleet_parked')]
    assert kinds == ['arrival_window_closed', 'drain_completed', 'final_parking_started', 'fleet_parked']


# ------------------------------------------------------------------------------------------- GUI
def test_gui_continuous_mode_matches_headless(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp

    cfg = cont(arrival_mode='stochastic', arrival_interval=15.0, production_duration=80.0, final_return_home=True)
    headless = run(cfg)
    pg.display.init()
    pg.font.init()
    try:
        app = FactoryApp(pg.display.set_mode((1200, 800)), cfg, paused=True)
        app.action('Play')
        frames = (.013, .071, .027, .05)
        count, phases = 0, set()
        while not app.sim.finished:
            app.advance(frames[count % len(frames)], wall_budget=None)
            if count % 9 == 0:
                app.draw()
            phases.add(app.sim.production_phase)
            count += 1
        app.draw()
        assert app.sim.bus.log == headless.bus.log and app.sim.snapshot() == headless.snapshot()
        assert {'receiving_orders', 'draining_backlog', 'returning_home', 'fleet_parked'} <= phases
        # Settings: Saturated / Periodic / Dynamic Demand, each applied as a new run (stochastic stays CLI-only)
        seen = []
        for mode in ('saturated', 'periodic', 'dynamic'):
            app.action('Settings')
            app.settings.click('choice', ('production', mode))
            app.settings.click('apply', None)
            app.draw()
            seen.append(app.sim.cfg.arrival_mode)
            assert app.sim.t == 0 and app.sim.production_phase == 'receiving_orders'
        assert seen == ['saturated', 'periodic', 'dynamic']
        assert app.sim.cfg.final_return_home and app.sim.cfg.agvs == 15 and app.sim.cfg.production_duration == 1800
    finally:
        pg.quit()
