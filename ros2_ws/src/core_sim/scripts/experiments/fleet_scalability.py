#!/usr/bin/env python3
"""CSA 2D fleet-scalability benchmark: 5 / 10 / 15 / 20 / 25 / 30 AGVs on ONE layout (WP03+ XL, 30 Homes).

Everything except the fleet size is fixed inside a matched comparison: layout, stations and capacities, processing
times, product mix (scenario A/B/C/D cycle), demand, window (1800 s), navigation model, LCR (F1/F2/F3), collision
checking, WIP limit (25), drain budget (3600 s) and Final Return-to-Home (on).

Suites (run directory: <out>/<MODE>/n<N>/seed_<s>/<config>[__wip<W>])
  smoke      SAT 300 s, fifo_dca, seed 1, every fleet size (initialisation, motion, tasks, metrics, Return-to-Home)
  pilot      SAT + DYN 1800 s, {fifo_dca, rh_aco2b}, seed 1, every fleet size
  main       SAT + DYN 1800 s x {fifo_dca, rh_dca, fifo_aco2b, rh_aco2b} x fleet {5,10,15,20,25,30} x seeds 1-5 (240)
  reference  plain Dijkstra + FIFO, SAT + DYN, every fleet size, seeds 1-5 (50; congestion-aware routing baseline)
  wip        WIP sensitivity (SEPARATE from main): SAT, fifo_dca, --max-in-system 40, every fleet size, seeds 1-3

Modes
  SAT  saturated production: every Warehouse bay stocked, restocked at each confirmed pickup during the window.
       A common MAXIMUM-SUPPLY POLICY: the admitted sequence depends on execution, so it is not an identical
       demand stream across fleet sizes.
  DYN  Dynamic Demand, default 30-minute profile (75 / 180 / 60 / 150 / 60 orders/h); deterministic arrivals:
       every run of every fleet size receives the same 53 orders (continuous.arrival.schedule_sha256 + mix_sha256).

Seeds: --shuffle-spawns --spawn-pool fleet. The occupied Homes are always Home_01..Home_N (same physical start
configuration for every seed and algorithm); the seed permutes which AGV id starts at which of those Homes (ids drive
FIFO / LCR tie-breaks) and seeds the algorithms' own random streams. The workload never depends on the seed here.

  python experiments/fleet_scalability.py run --suite main --jobs 14
  python experiments/fleet_scalability.py report --suite main
  python experiments/fleet_scalability.py list --suite pilot
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import harness_stats as stats

HERE = stats.SCRIPTS
RUNNER = HERE / 'run_csa2d.py'
OUT = stats.RESULTS / 'fleet_scalability'
LAYOUT = 'wp03_plus_xl'
FLEETS = (5, 10, 15, 20, 25, 30)
CONFIGS = {   # name -> (allocator, planner)
    'fifo_dca': ('core_fifo', 'dijkstra_ca'),
    'rh_dca': ('rolling_horizon', 'dijkstra_ca'),
    'fifo_aco2b': ('core_fifo', 'aco_2b'),
    'rh_aco2b': ('rolling_horizon', 'aco_2b'),
    'fifo_dijkstra': ('core_fifo', 'dijkstra'),
    # ACO / layout optimisation study (experiments/aco_layout_experiments.py): + LCR hold memory
    'fifo_dcahm': ('core_fifo', 'dijkstra_ca_hm'),
    'rh_dcahm': ('rolling_horizon', 'dijkstra_ca_hm'),
    'fifo_aco2c': ('core_fifo', 'aco_2c'),
    'rh_aco2c': ('rolling_horizon', 'aco_2c'),
    'fifo_dcahm_w2': ('core_fifo', 'dijkstra_ca_hm', ('hm_weight=2.0',)),
    'fifo_aco2c_w2': ('core_fifo', 'aco_2c', ('hm_weight=2.0',)),
}
MAIN_CONFIGS = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')
MODES = {
    'SAT': ['--arrival-mode', 'saturated', '--production-duration', '1800'],
    'DYN': ['--arrival-mode', 'dynamic'],                      # duration = profile total (1800 s)
    'SAT300': ['--arrival-mode', 'saturated', '--production-duration', '300'],
}
WINDOW = {'SAT': 1800.0, 'DYN': 1800.0, 'SAT300': 300.0}
SEEDS = (1, 2, 3, 4, 5)
WIP_DEFAULT = 25
DRAIN_BUDGET = 3600


def suite(name):
    if name == 'smoke':
        return [('SAT300', n, 1, 'fifo_dca', WIP_DEFAULT) for n in FLEETS]
    if name == 'pilot':
        return [(m, n, 1, c, WIP_DEFAULT) for m in ('SAT', 'DYN') for c in ('fifo_dca', 'rh_aco2b') for n in FLEETS]
    if name == 'main':
        return [(m, n, s, c, WIP_DEFAULT) for m in ('SAT', 'DYN') for c in MAIN_CONFIGS for n in FLEETS for s in SEEDS]
    if name == 'reference':
        return [(m, n, s, 'fifo_dijkstra', WIP_DEFAULT) for m in ('SAT', 'DYN') for n in FLEETS for s in SEEDS]
    if name == 'wip':
        return [('SAT', n, s, 'fifo_dca', 40) for n in FLEETS for s in (1, 2, 3)]
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, mode, n, seed, config, wip):
    return Path(out) / mode / f'n{n:02d}' / f'seed_{seed}' / (config + ('' if wip == WIP_DEFAULT else f'__wip{wip}'))


def command(mode, n, seed, config, wip, out_dir, layout=None):
    allocator, planner, *extra = CONFIGS[config]
    params = [a for kv in (extra[0] if extra else ()) for a in ('--planner-param', kv)]
    return [sys.executable, str(RUNNER), '--layout', layout or LAYOUT, '--agvs', str(n), *MODES[mode],
            '--seed', str(seed), '--shuffle-spawns', '--spawn-pool', 'fleet',
            '--planner', planner, *params, '--allocator', allocator, '--max-in-system', str(wip),
            '--final-return-home', '--max-drain-time', str(DRAIN_BUDGET), '--out-dir', str(out_dir)]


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
    (d / 'exit_code.txt').write_text(f'{proc.returncode}\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q
    lo = int(k)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo)


def _times(d):
    """Order lead time (arrival -> terminal) and product cycle time (admission -> terminal) from orders.csv."""
    lead, cycle = [], []
    with open(d / 'orders.csv') as fh:
        for o in csv.DictReader(fh):
            if o['terminal_s']:
                lead.append(float(o['lead_time_s']))
                cycle.append(float(o['terminal_s']) - float(o['admitted_s']))
    r = lambda x: round(x, 2) if x is not None else None
    return {'lead_mean_s': r(stats.mean(lead)), 'lead_median_s': r(_pct(lead, .5)), 'lead_p95_s': r(_pct(lead, .95)),
            'cycle_mean_s': r(stats.mean(cycle)), 'cycle_median_s': r(_pct(cycle, .5)),
            'cycle_p95_s': r(_pct(cycle, .95))}


def _first_unresolved(d):
    with open(d / 'events.jsonl') as fh:
        for line in fh:
            if '"unresolved"' in line:
                e = json.loads(line)
                if e['kind'] == 'unresolved':
                    return e['t']
    return None


def row_from(d, mode, n, seed, config, wip):
    m = json.loads((d / 'metrics.json').read_text())
    c = m['continuous']
    cnt, cut, win, drain = c['counts'], c['cutoff'] or {}, c['window'], c['drain']
    tr, alg, fl, perf = m['traffic'], m['algorithms'], m['fleet'], m['performance']
    lc = tr['lcr_counts']
    bott = c['bottleneck'] or {}
    W = WINDOW[mode]
    cols = c['samples_columns']
    win_samples = [s for s in c['samples'] if s[0] <= W]
    ip, act, held = cols.index('products_in_progress'), cols.index('agvs_active'), cols.index('agvs_lcr_held')
    first_unres = _first_unresolved(d)
    parking = m['final_parking']
    row = {
        'mode': mode, 'agvs': n, 'seed': seed, 'config': config, 'allocator': CONFIGS[config][0],
        'routing': CONFIGS[config][1], 'max_in_system': wip,
        'outcome': m['run']['outcome'], 'reason': m['run']['reason'][:140],
        'failure_cause': ((c.get('failure') or {}).get('likely_cause') or '')[:100],
        'collisions': tr['collision_count'], 'static_contacts': tr['static_contact_count'],
        'unresolved_where': ';'.join(f'{a}@{m["robots"][a]["final_pose"][0]:.1f},{m["robots"][a]["final_pose"][1]:.1f}'
                                     for a in tr['unresolved']),
        'unresolved_agvs': len(tr['unresolved']), 'first_unresolved_s': first_unres,
        'clean_window': first_unres is None or first_unres >= W,
        'all_completed': cnt['unfinished'] == 0, 'parked': parking['parked_agvs'], 'parking_required': parking['required_agvs'],
        'success': (m['run']['outcome'] == 'completed' and tr['collision_count'] == 0 and cnt['unfinished'] == 0
                    and parking['parked_agvs'] == n and not tr['unresolved']),
        'schedule_sha': c['arrival']['schedule_sha256'][:16], 'mix_sha': c['arrival']['mix_sha256'][:16],
        # production
        'orders': cnt['orders_generated'], 'admitted': cnt['products_admitted'], 'terminal': cnt['products_terminal'],
        'dispatched': cnt['completed'], 'rejected': cnt['rejected'], 'unfinished': cnt['unfinished'],
        'window_terminal': win['terminal_in_window'], 'window_thr_h': win['throughput_per_h'],
        'second_half_thr_h': win['second_half_throughput_per_h'], 'orders_h': win['orders_per_h'],
        'thr_per_agv_h': round(win['throughput_per_h'] / n, 3) if win['throughput_per_h'] is not None else None,
        'cutoff_unfinished': cut.get('unfinished'), 'cutoff_in_progress': cut.get('products_in_progress'),
        'cutoff_waiting': cut.get('orders_waiting_admission'),
        'drain_terminal': drain['terminal_after_window'], 'drain_status': drain['status'], 'drain_s': drain['duration_s'],
        'total_complete_s': c['total_time_to_complete_s'], 'home_s': c['final_return_home_s'],
        **_times(d),
        # admission / bottleneck
        'max_backlog': win['max_backlog'], 'admission_blocked_s': win['admission_blocked_s'],
        'wip_at_limit_frac': (round(sum(s[ip] >= wip for s in win_samples) / len(win_samples), 4)
                              if win_samples else None),
        'wip_mean': round(statistics.fmean(s[ip] for s in win_samples), 2) if win_samples else None,
        'wip_max': max((s[ip] for s in win_samples), default=None),
        'no_free_assembly_frac': bott.get('fraction_no_free_station', {}).get('Assembly'),
        'no_free_quality_frac': bott.get('fraction_no_free_station', {}).get('Quality'),
        'free_assembly': bott.get('mean_free_stations', {}).get('Assembly'),
        'pending_tasks_mean': bott.get('mean_pending_tasks'),
        # fleet
        'agv_active_frac': win['agv_active_fraction'],
        'agvs_active_max': max((s[act] for s in win_samples), default=None),
        'lcr_held_mean_agvs': (round(statistics.fmean(s[held] for s in win_samples), 3) if win_samples else None),
        'utilisation': round(statistics.fmean(r['utilisation'] or 0 for r in m['robots'].values()), 4),
        'idle_s_per_agv': round(fl['idle_s'] / n, 1), 'lcr_held_s': fl['lcr_held_s'],
        'lcr_held_s_per_agv': round(fl['lcr_held_s'] / n, 1), 'cm_stop_s': fl['cm_stop_s'],
        'distance_m': fl['distance_m'], 'loaded_m': fl['loaded_distance_m'], 'empty_m': fl['empty_distance_m'],
        'empty_frac': round(fl['empty_distance_m'] / fl['distance_m'], 4) if fl['distance_m'] else None,
        'tasks_total': fl['tasks_completed']['total'], 'tasks_per_agv_mean': fl['tasks_completed']['mean'],
        'tasks_per_agv_min': fl['tasks_completed']['min'], 'tasks_per_agv_max': fl['tasks_completed']['max'],
        'agvs_without_tasks': fl['tasks_completed']['agvs_without_tasks'],
        'longest_standstill_s': fl['longest_standstill_s'],
        # traffic / robustness
        'conflicts': tr['conflicts'], 'yields': tr['yields'],
        'f1_maneuver_yields': lc.get('maneuver_yields', 0), 'f1_maneuver_pass': lc.get('maneuver_pass', 0),
        'f2_joint_releases': lc.get('joint_releases', 0), 'f2_release_aborts': lc.get('release_aborts', 0),
        'f3_cycles_detected': lc.get('cycles_detected', 0), 'f3_cycle_releases': lc.get('cycle_releases', 0),
        'f3_cycle_terminations': lc.get('cycle_terminations', 0),
        'lcr_terminated': lc.get('terminated', 0), 'joint_unresolved': tr['deadlocks']['joint_unresolved'],
        'abs_timeouts': tr['deadlocks']['abs_timeout'], 'gridlock_abort': tr['deadlocks']['gridlock_abort'],
        'retries': tr['retries'], 'recovery_rounds': tr['recovery_rounds'], 'lock_escapes': tr['lock_escapes'],
        'route_changes': tr['route_changes'], 'detours': tr['detours'], 'costmap_replans': tr['costmap_replans'],
        'near_misses': tr['near_miss_count'], 'min_gap_m': tr['min_robot_gap_m'],
        # computation
        'sim_s': m['run']['sim_time_s'], 'wall_s': perf['wall_s'], 'sim_per_wall': perf['sim_to_wall_ratio'],
        'peak_rss_mb': perf.get('peak_rss_mb'),
        'lcr_s': alg['lcr']['compute_s_total'],
        'routing_s': round((alg['planner'].get('total_compute_s') or 0)
                           + ((alg.get('coordination') or {}).get('coordination_compute_s') or 0), 3),
        'rh_s': alg['allocator']['total_compute_s'],
        'cm_s': perf['subsystem_wall_s'].get('collision_monitor'),
        'collision_check_s': perf['subsystem_wall_s'].get('collision_check'),
    }
    dd = c.get('dynamic_demand')
    if dd:
        row.update({'peak_backlog': dd['order_backlog']['max'], 'mean_backlog': dd['order_backlog']['mean'],
                    'backlog_at_window_end': dd['order_backlog']['at_window_end']})
        for i, ph in enumerate(dd['phases'], 1):
            row[f'p{i}_thr_h'] = ph['throughput_per_h']
            row[f'p{i}_backlog_start'] = ph['order_backlog_start']
            row[f'p{i}_backlog_end'] = ph['order_backlog_end']
            row[f'p{i}_recovery'] = (ph.get('recovery') or {}).get('status')
    return row


def collect(out, jobs):
    return stats.collect_rows(out, jobs, run_dir, row_from)


# ------------------------------------------------------------------------------------------------------- report
def _ms(rs, key, nd=1):
    xs = [r[key] for r in rs if r.get(key) is not None]
    if not xs:
        return '—'
    m = statistics.fmean(xs)
    return f'{m:.{nd}f} ± {statistics.stdev(xs):.{nd}f}' if len(xs) > 1 else f'{m:.{nd}f}'


def _paired(lines, title, pairs, metrics):
    if not pairs:
        return
    lines.append(f'\n### {title} ({len(pairs)} paired runs)\n')
    lines.append('| metric | better | mean diff (a − b) | 95% CI | wins / losses / ties | sign p |')
    lines.append('|---|---|---|---|---|---|')
    for key, higher in metrics:
        ds = [a[key] - b[key] for a, b in pairs if a.get(key) is not None and b.get(key) is not None]
        if not ds:
            continue
        wins = sum((x > 0) if higher else (x < 0) for x in ds)
        losses = sum((x < 0) if higher else (x > 0) for x in ds)
        lo, hi = stats.bootstrap_ci(ds)
        lines.append(f'| {key} | {"higher" if higher else "lower"} | {stats.fmt(stats.mean(ds), 2)} | '
                     f'[{stats.fmt(lo, 2)}, {stats.fmt(hi, 2)}] | {wins} / {losses} / {len(ds) - wins - losses} | '
                     f'{stats.fmt(stats.sign_test_p(wins, losses), 3)} |')


def report(rows, path=None, suite_name=''):
    L = [f'# Fleet scalability — suite `{suite_name}`, {len(rows)} runs\n',
         f'Layout {LAYOUT}; window 1800 s; WIP limit as labelled; drain budget {DRAIN_BUDGET} s; Final Return-to-Home on. '
         'Values are mean ± sd over seeds. *success* = completed, all products terminal, all AGVs parked, zero '
         'collisions, no UNRESOLVED AGV. *clean* = no AGV UNRESOLVED before the window end.\n']
    groups = defaultdict(list)
    for r in rows:
        groups[(r['mode'], r['config'], r['max_in_system'], r['agvs'])].append(r)
    for mode in sorted({r['mode'] for r in rows}):
        L.append(f'\n## {mode}\n')
        L.append('| config | WIP | AGVs | n | success | clean | collisions | window thr/h | 2nd-half thr/h | thr/AGV/h | '
                 'cycle mean s | cycle p95 s | AGV active | LCR-held AGVs | idle s/AGV | empty travel | tasks/AGV '
                 '(min–max) | WIP at limit | no free Asm | wall s |')
        L.append('|' + '---|' * 20)
        for (md, cfg, wip, n), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], list(CONFIGS).index(kv[0][1]),
                                                                         kv[0][2], kv[0][3])):
            if md != mode:
                continue
            L.append(f'| {cfg} | {wip} | {n} | {len(rs)} | {sum(r["success"] for r in rs)} | '
                     f'{sum(r["clean_window"] for r in rs)} | {sum(r["collisions"] for r in rs)} | '
                     f'{_ms(rs, "window_thr_h")} | {_ms(rs, "second_half_thr_h")} | {_ms(rs, "thr_per_agv_h", 2)} | '
                     f'{_ms(rs, "cycle_mean_s", 0)} | {_ms(rs, "cycle_p95_s", 0)} | {_ms(rs, "agv_active_frac", 3)} | '
                     f'{_ms(rs, "lcr_held_mean_agvs", 2)} | {_ms(rs, "idle_s_per_agv", 0)} | {_ms(rs, "empty_frac", 3)} | '
                     f'{stats.fmt(stats.mean([r["tasks_per_agv_mean"] for r in rs]), 1)} '
                     f'({min(r["tasks_per_agv_min"] for r in rs)}–{max(r["tasks_per_agv_max"] for r in rs)}) | '
                     f'{_ms(rs, "wip_at_limit_frac", 3)} | {_ms(rs, "no_free_assembly_frac", 3)} | {_ms(rs, "wall_s", 0)} |')
        if mode == 'DYN':
            L.append('\n**Dynamic Demand, per phase (mean over seeds):** throughput /h by phase and order backlog at '
                     'the phase transitions.\n')
            L.append('| config | AGVs | n | P1 thr | P2 thr | P3 thr | P4 thr | P5 thr | backlog @5:00 | @11:00 | @18:00 | '
                     '@24:00 | @30:00 | peak | mean | recovered after P2 / P4 |')
            L.append('|' + '---|' * 16)
            for (md, cfg, wip, n), rs in sorted(groups.items(), key=lambda kv: (list(CONFIGS).index(kv[0][1]), kv[0][3])):
                if md != 'DYN':
                    continue
                rec = lambda i: f'{sum(r.get(f"p{i}_recovery") == "complete" for r in rs)}/{len(rs)}'
                L.append(f'| {cfg} | {n} | {len(rs)} | ' + ' | '.join(_ms(rs, f'p{i}_thr_h', 0) for i in range(1, 6))
                         + ' | ' + ' | '.join(_ms(rs, f'p{i}_backlog_start', 1) for i in range(2, 6))
                         + f' | {_ms(rs, "backlog_at_window_end", 1)} | {_ms(rs, "peak_backlog", 1)} | '
                         f'{_ms(rs, "mean_backlog", 1)} | {rec(2)} / {rec(4)} |')
            sched = {(r['schedule_sha'], r['mix_sha']) for r in rows if r['mode'] == 'DYN'}
            L.append(f'\nDynamic Demand workload identical across all {sum(r["mode"] == "DYN" for r in rows)} DYN runs '
                     f'(order ids, arrival times, variants, quality outcomes): '
                     f'{"yes" if len(sched) == 1 else "NO: " + str(sched)} (schedule_sha256 {next(iter(sched))[0]}…).\n')
    fails = [r for r in rows if not r['success']]
    L.append(f'\n## Runs that did not succeed ({len(fails)})\n')
    if fails:
        L.append('| mode | config | AGVs | seed | outcome | first UNRESOLVED s | unfinished | parked | cause |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for r in sorted(fails, key=lambda r: (r['mode'], r['config'], r['agvs'], r['seed'])):
            L.append(f'| {r["mode"]} | {r["config"]} | {r["agvs"]} | {r["seed"]} | {r["outcome"]} | '
                     f'{stats.fmt(r["first_unresolved_s"], 0)} | {r["unfinished"]} | {r["parked"]}/{r["agvs"]} | '
                     f'{(r["failure_cause"] or r["reason"])[:90]} |')
    # paired comparisons: fleet-size steps (same config, mode, seed) and algorithm pairs (same fleet, mode, seed)
    by = {(r['mode'], r['config'], r['max_in_system'], r['agvs'], r['seed']): r for r in rows}
    met = (('window_thr_h', True), ('second_half_thr_h', True), ('thr_per_agv_h', True), ('cycle_mean_s', False),
           ('lcr_held_s_per_agv', False), ('mean_backlog', False))
    L.append('\n## Paired comparisons (same mode, seed and WIP; clean runs only)\n')
    for mode in sorted({r['mode'] for r in rows}):
        for cfg in [c for c in CONFIGS if any(r['config'] == c and r['mode'] == mode for r in rows)]:
            for a, b in zip(FLEETS[1:], FLEETS[:-1]):
                pairs = [(by[k[:3] + (a, k[4])], r) for k, r in by.items()
                         if k[0] == mode and k[1] == cfg and k[3] == b and k[:3] + (a, k[4]) in by
                         and r['clean_window'] and by[k[:3] + (a, k[4])]['clean_window']]
                _paired(L, f'{mode} {cfg}: {a} vs {b} AGVs', pairs, met)
        for a, b in (('rh_dca', 'fifo_dca'), ('rh_aco2b', 'fifo_aco2b'), ('fifo_aco2b', 'fifo_dca'),
                     ('rh_aco2b', 'rh_dca'), ('fifo_dca', 'fifo_dijkstra')):
            for n in FLEETS:
                pairs = [(by[(k[0], a) + k[2:]], r) for k, r in by.items()
                         if k[0] == mode and k[1] == b and k[3] == n and (k[0], a) + k[2:] in by
                         and r['clean_window'] and by[(k[0], a) + k[2:]]['clean_window']]
                _paired(L, f'{mode} {n} AGVs: {a} vs {b}', pairs, met + (('conflicts', False), ('wall_s', False)))
    text = '\n'.join(L) + '\n'
    if path is not None:
        Path(path).write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='main', choices=('smoke', 'pilot', 'main', 'reference', 'wip'))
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
        order = sorted(jobs, key=lambda j: (-j[1], j[0] != 'SAT', 'aco' not in j[3]))     # biggest fleets first
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out, args.force), order):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    rows = collect(args.out, jobs)
    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / f'{args.suite}_runs.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(
                max(rows, key=len)).index(k) if k in max(rows, key=len) else 999))
            w.writeheader()
            w.writerows(rows)
        (args.out / f'{args.suite}_runs.json').write_text(json.dumps(rows, indent=1) + '\n')
        text = report(rows, args.out / f'{args.suite}_summary.md', args.suite)
        print(text[:4000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
