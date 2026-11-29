#!/usr/bin/env python3
"""Continuous-production benchmark harness (WP03+, 15 AGVs): FIFO vs Rolling Horizon under identical arrivals.

Suites
  smoke     P30 / 900 s, seed 1, every algorithm combination, Final Return-to-Home on (compatibility + RtH metric)
  eval      arrival windows 900 / 1800 s x demand {P60, P40, P30, X30, SAT} x {fifo_dca, rh_dca} x seeds 1-3
  aco       ACO Phase 2B compatibility: P30 and SAT, 1800 s, {fifo_aco2b, rh_aco2b} x seeds 1-3 (pairs with eval)

Demand
  P60 / P40 / P30   periodic, one order every 60 / 40 / 30 s (60 / 90 / 120 orders per hour)
  X30               stochastic (seeded Poisson), mean inter-arrival 30 s; the arrival seed is the run seed
  SAT               saturated: every Warehouse bay always stocked (8 products), restocked at each pickup;
                    measures the maximum sustainable throughput and the bottleneck under unlimited stock

The open-loop schedules (P*, X30) depend only on (mode, window, interval, arrival seed): for a given seed every
configuration receives byte-identical orders (`continuous.arrival.schedule_sha256`, verified by `report`).
Seeds vary the spawn poses (--shuffle-spawns) and the algorithms' own random streams.

  python experiments/cp_experiments.py run --suite eval --jobs 14
  python experiments/cp_experiments.py report --suite eval
  python experiments/cp_experiments.py list --suite aco
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import harness_stats as stats

HERE = stats.SCRIPTS
RUNNER = HERE / 'run_csa2d.py'
OUT = stats.RESULTS / 'continuous_production'

CONFIGS = {   # name -> (allocator, planner)
    'fifo_dijkstra': ('core_fifo', 'dijkstra'),
    'fifo_dca': ('core_fifo', 'dijkstra_ca'),
    'fifo_aco2b': ('core_fifo', 'aco_2b'),
    'rh_dca': ('rolling_horizon', 'dijkstra_ca'),
    'rh_aco2b': ('rolling_horizon', 'aco_2b'),
}
DEMAND = {
    'P60': ['--arrival-mode', 'periodic', '--arrival-interval', '60'],
    'P40': ['--arrival-mode', 'periodic', '--arrival-interval', '40'],
    'P30': ['--arrival-mode', 'periodic', '--arrival-interval', '30'],
    'X30': ['--arrival-mode', 'stochastic', '--arrival-interval', '30'],
    'SAT': ['--arrival-mode', 'saturated'],
}
SEEDS = (1, 2, 3)
WINDOWS = (900, 1800)


def suite(name):
    if name == 'smoke':
        return [('P30', 900, 1, c, ('--final-return-home',)) for c in CONFIGS]
    if name == 'eval':
        return [(d, w, s, c, ()) for w in WINDOWS for d in ('P60', 'P40', 'P30', 'X30', 'SAT')
                for s in SEEDS for c in ('fifo_dca', 'rh_dca')]
    if name == 'aco':
        return [(d, 1800, s, c, ()) for d in ('P30', 'SAT') for s in SEEDS for c in ('fifo_aco2b', 'rh_aco2b')]
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, demand, window, seed, config, extra):
    return Path(out) / f'{demand}_w{window}' / f'seed_{seed}' / (config + ('__home' if extra else ''))


def command(demand, window, seed, config, extra, out_dir):
    allocator, planner = CONFIGS[config]
    return [sys.executable, str(RUNNER), '--layout', 'wp03_plus', '--agvs', '15', '--production-duration', str(window),
            *DEMAND[demand], '--seed', str(seed), '--shuffle-spawns', '--planner', planner, '--allocator', allocator,
            *extra, '--out-dir', str(out_dir)]


def execute(job, out, force=False):
    d = run_dir(out, *job)
    if (d / 'metrics.json').is_file() and not force:
        return d, 'cached', 0.0
    d.mkdir(parents=True, exist_ok=True)
    cmd = command(*job, d)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


def row_from(d, demand, window, seed, config, extra):
    m = json.loads((d / 'metrics.json').read_text())
    c = m['continuous']
    cnt, cut, win, drain, times = c['counts'], c['cutoff'] or {}, c['window'], c['drain'], c['times_s']
    robots = list(m['robots'].values())
    tr = m['traffic']
    alg = m['algorithms']
    return {
        'demand': demand, 'window_s': window, 'seed': seed, 'config': config,
        'allocator': CONFIGS[config][0], 'routing': CONFIGS[config][1], 'final_home': bool(extra),
        'outcome': m['run']['outcome'], 'reason': m['run']['reason'][:120],
        'schedule_sha': c['arrival']['schedule_sha256'][:16], 'mix_sha': c['arrival']['mix_sha256'][:16],
        'orders': cnt['orders_generated'], 'admitted': cnt['products_admitted'],
        'terminal': cnt['products_terminal'], 'dispatched': cnt['completed'], 'rejected': cnt['rejected'],
        'unfinished': cnt['unfinished'],
        'completion_rate': round(cnt['products_terminal'] / cnt['orders_generated'], 4) if cnt['orders_generated'] else None,
        'window_terminal': win['terminal_in_window'], 'window_thr_h': win['throughput_per_h'],
        'window_dispatched_h': win['dispatched_per_h'], 'second_half_thr_h': win['second_half_throughput_per_h'],
        'orders_h': win['orders_per_h'], 'agv_active_frac': win['agv_active_fraction'],
        'cutoff_queue': cut.get('orders_waiting_admission', 0) + cut.get('at_warehouse', 0),
        'cutoff_in_progress': cut.get('products_in_progress'), 'cutoff_unfinished': cut.get('unfinished'),
        'max_backlog': win['max_backlog'], 'admission_blocked_s': win['admission_blocked_s'],
        'drain_status': drain['status'], 'drain_s': drain['duration_s'],
        'total_complete_s': c['total_time_to_complete_s'],
        'overall_thr_h': c['overall_throughput_incl_drain_per_h'], 'home_s': c['final_return_home_s'],
        'lead_mean_s': times['order_lead_time']['mean_s'], 'lead_median_s': times['order_lead_time']['median_s'],
        'lead_max_s': times['order_lead_time']['max_s'], 'flow_mean_s': times['flow_time']['mean_s'],
        'admission_wait_mean_s': times['admission_wait']['mean_s'],
        'first_pickup_wait_mean_s': times['first_pickup_wait']['mean_s'],
        'task_wait_mean_s': times['task_waiting']['mean_s'],
        'pickup_to_terminal_mean_s': times['first_pickup_to_terminal']['mean_s'],
        'restocks': c['arrival'].get('restocks'), 'stock_retired': c['arrival'].get('stock_retired_at_cutoff'),
        'free_assembly': (c['bottleneck'] or {}).get('mean_free_stations', {}).get('Assembly'),
        'free_quality': (c['bottleneck'] or {}).get('mean_free_stations', {}).get('Quality'),
        'free_rework': (c['bottleneck'] or {}).get('mean_free_stations', {}).get('Rework'),
        'no_free_assembly_frac': (c['bottleneck'] or {}).get('fraction_no_free_station', {}).get('Assembly'),
        **{f'asm_{k}': ((c['bottleneck'] or {}).get('mean_station_state', {}).get('Assembly') or {}).get(k)
           for k in ('reserved', 'processing', 'awaiting_pickup')},
        'pending_tasks_mean': (c['bottleneck'] or {}).get('mean_pending_tasks'),
        'agv_idle_frac': (c['bottleneck'] or {}).get('agv_idle_fraction'),
        'failure_cause': ((c.get('failure') or {}).get('likely_cause') or '')[:80],
        'utilisation': round(sum(r['utilisation'] or 0 for r in robots) / max(1, len(robots)), 4),
        'conflicts': tr['conflicts'], 'held_s': tr['held_time_s'],
        'cm_stops': tr['congestion']['cm_stop_episodes'],
        'corridor_multi_s': tr['congestion']['corridor_multi_occupancy_s'],
        'collisions': tr['collision_count'], 'unresolved_agvs': len(tr['unresolved']),
        'sim_s': m['run']['sim_time_s'], 'wall_s': m['performance']['wall_s'],
        'sim_per_wall': m['performance']['sim_to_wall_ratio'],
        'alloc_s': alg['allocator']['total_compute_s'], 'planner_s': alg['planner']['total_compute_s'],
        'lcr_s': alg['lcr']['compute_s_total'],
    }


def collect(out, jobs):
    return stats.collect_rows(out, jobs, run_dir, row_from)


KEYS = ('window_thr_h', 'second_half_thr_h', 'completion_rate', 'cutoff_queue', 'cutoff_in_progress', 'drain_s',
        'total_complete_s', 'lead_mean_s', 'pickup_to_terminal_mean_s', 'task_wait_mean_s', 'agv_active_frac',
        'free_assembly', 'pending_tasks_mean', 'conflicts', 'held_s', 'wall_s', 'alloc_s')
HEAD = ('thr/h', '2nd-half/h', 'compl.', 'cut queue', 'cut WIP', 'drain s', 'all done s', 'lead s',
        'pickup→done s', 'task wait s', 'AGV active', 'free Asm', 'pending tasks', 'conflicts', 'held s', 'wall s',
        'alloc s')


def report(rows, path=None):
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r['demand'], r['window_s'], r['config'])].append(r)
    out.append(f'# Continuous production — {len(rows)} runs\n')
    out.append('Means over seeds. thr/h = terminal products (dispatched + rejected) delivered inside the arrival '
               'window per hour of window; drain, total time and lead times include the post-window drain.\n')
    out.append('| demand | window | config | n | outcome | orders | ' + ' | '.join(HEAD) + ' |')
    out.append('|' + '---|' * (6 + len(HEAD)))
    for (d, w, c), rs in sorted(groups.items()):
        oc = ','.join(sorted({r['outcome'] for r in rs}))
        orders = stats.fmt(stats.mean([r['orders'] for r in rs]), 1)
        vals = [stats.fmt(stats.mean([r[k] for r in rs]), 3 if k in ('completion_rate', 'agv_active_frac', 'utilisation')
                          else 1) for k in KEYS]
        out.append(f'| {d} | {w} | {c} | {len(rs)} | {oc} | {orders} | ' + ' | '.join(vals) + ' |')
    # identical schedules across configurations (open-loop arrivals)
    sched = defaultdict(set)
    for r in rows:
        if not r['demand'].startswith('SAT'):
            sched[(r['demand'], r['window_s'], r['seed'])].add(r['schedule_sha'])
    bad = {k: v for k, v in sched.items() if len(v) != 1}
    out.append(f'\nOpen-loop arrival schedules identical across configurations: '
               f'{len(sched) - len(bad)}/{len(sched)} (demand, window, seed) groups' + (f'; MISMATCH {bad}' if bad else ''))
    # paired comparisons
    by = {(r['demand'], r['window_s'], r['seed'], r['config']): r for r in rows}
    for a, b in (('rh_dca', 'fifo_dca'), ('rh_aco2b', 'fifo_aco2b'), ('fifo_aco2b', 'fifo_dca'), ('rh_aco2b', 'rh_dca')):
        pairs = [(by[k[:3] + (a,)], by[k[:3] + (b,)]) for k in by if k[3] == b and k[:3] + (a,) in by]
        if not pairs:
            continue
        out.append(f'\n## {a} vs {b} ({len(pairs)} paired runs)\n')
        out.append('| metric | better | mean diff (a − b) | 95% CI | wins / losses / ties | sign p |')
        out.append('|---|---|---|---|---|---|')
        for key, higher in (('window_thr_h', True), ('second_half_thr_h', True), ('lead_mean_s', False),
                            ('total_complete_s', False), ('task_wait_mean_s', False), ('cutoff_queue', False),
                            ('completion_rate', True), ('conflicts', False), ('wall_s', False)):
            ds = [ra[key] - rb[key] for ra, rb in pairs if ra[key] is not None and rb[key] is not None]
            if not ds:
                continue
            wins = sum((x > 0) if higher else (x < 0) for x in ds)
            losses = sum((x < 0) if higher else (x > 0) for x in ds)
            lo, hi = stats.bootstrap_ci(ds)
            p = stats.sign_test_p(wins, losses)
            out.append(f'| {key} | {"higher" if higher else "lower"} | {stats.fmt(stats.mean(ds), 2)} | '
                       f'[{stats.fmt(lo, 2)}, {stats.fmt(hi, 2)}] | {wins} / {losses} / {len(ds) - wins - losses} | '
                       f'{stats.fmt(p, 3)} |')
    text = '\n'.join(out) + '\n'
    if path is not None:
        Path(path).write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='eval', choices=('smoke', 'eval', 'aco'))
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    jobs = suite(args.suite)
    if args.action == 'list':
        for j in jobs:
            print(' '.join(command(*j, run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        jobs_sorted = sorted(jobs, key=lambda j: (-j[1], 'aco' not in j[3], j[3] != 'rh_dca'))   # longest first
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out, args.force), jobs_sorted):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    rows = collect(args.out, jobs)
    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / f'{args.suite}_runs.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(report(rows, args.out / f'{args.suite}_summary.md'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
