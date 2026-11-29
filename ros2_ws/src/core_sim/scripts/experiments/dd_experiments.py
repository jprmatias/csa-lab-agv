#!/usr/bin/env python3
"""Dynamic Demand evaluation harness (WP03+, 15 AGVs, default 30-minute demand profile, Final Return-to-Home on).

Suite
  eval      DYN (default profile: Normal 75/h, Overload 180/h, Recovery 60/h, Overload 150/h, Recovery 60/h)
            x {fifo_dca, rh_dca, fifo_aco2b, rh_aco2b} x seeds 1-5

The deterministic demand schedule depends only on the profile, so every configuration and every seed receives the
same 53 orders (verified with `continuous.arrival.schedule_sha256`).  Seeds vary the spawn poses (--shuffle-spawns)
and the algorithms' own random streams.  Runs reuse cp_experiments.execute / command.

  python experiments/dd_experiments.py run --jobs 14
  python experiments/dd_experiments.py report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cp_experiments as cp
import harness_stats as stats

OUT = stats.RESULTS / 'dynamic_demand'
cp.DEMAND['DYN'] = ['--arrival-mode', 'dynamic']
CONFIGS = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')
SEEDS = (1, 2, 3, 4, 5)
WINDOW = 1800
PHASE_KEYS = ('orders_arrived', 'terminal_completed', 'throughput_per_h', 'order_backlog_start', 'order_backlog_end',
              'order_backlog_max', 'order_backlog_mean', 'agv_utilisation', 'mean_agvs_lcr_held',
              'mean_active_conflicts')


def suite():
    return [('DYN', WINDOW, s, c, ('--final-return-home',)) for s in SEEDS for c in CONFIGS]


def row_from(d, demand, window, seed, config, extra):
    m = json.loads((d / 'metrics.json').read_text())
    c = m['continuous']
    dd = c['dynamic_demand']
    alg = m['algorithms']
    times = c['times_s']
    first_unresolved = None
    with open(d / 'events.jsonl') as fh:
        for line in fh:
            if '"unresolved"' in line:
                e = json.loads(line)
                if e['kind'] == 'unresolved':
                    first_unresolved = e['t']
                    break
    row = {
        'seed': seed, 'config': config, 'outcome': m['run']['outcome'], 'reason': m['run']['reason'][:120],
        'failure_cause': (c['failure'] or {}).get('likely_cause'),
        'schedule_sha': c['arrival']['schedule_sha256'][:16], 'orders': c['counts']['orders_generated'],
        'terminal': c['counts']['products_terminal'], 'unfinished': c['counts']['unfinished'],
        'all_completed': dd['final_status']['all_orders_completed'],
        'all_parked': dd['final_status']['all_agvs_parked'],
        'unresolved_agvs': len(m['traffic']['unresolved']), 'collisions': m['traffic']['collision_count'],
        'first_unresolved_s': first_unresolved,
        'clean_window': first_unresolved is None or first_unresolved >= WINDOW,
        'window_thr_h': c['window']['throughput_per_h'], 'peak_backlog': dd['order_backlog']['max'],
        'mean_backlog': dd['order_backlog']['mean'], 'backlog_at_window_end': dd['order_backlog']['at_window_end'],
        'drain_s': c['drain']['duration_s'], 'total_complete_s': c['total_time_to_complete_s'],
        'home_s': c['final_return_home_s'],
        'lead_mean_s': times['order_lead_time']['mean_s'], 'task_wait_mean_s': times['task_waiting']['mean_s'],
        'agv_active_frac': c['window']['agv_active_fraction'],
        'lcr_held_mean': (c['bottleneck'] or {}).get('mean_agvs_lcr_held'),
        'conflicts': m['traffic']['conflicts'], 'lcr_held_s': m['traffic']['held_time_s'],
        'planner_compute_s': round((alg['planner'].get('total_compute_s') or 0)
                                   + ((alg.get('coordination') or {}).get('coordination_compute_s') or 0), 3),
        'allocator_compute_s': alg['allocator']['total_compute_s'],
        'rh_reassignments': (alg.get('allocation_policy') or {}).get('reassignments_negotiated'),
        'wall_s': m['performance']['wall_s'],
    }
    for ph in dd['phases']:
        tag = f'p{ph["index"] + 1}'
        for k in PHASE_KEYS:
            row[f'{tag}_{k}'] = ph[k]
        rec = ph['recovery']
        if rec is not None:
            row[f'{tag}_recovery'] = rec['status']
            row[f'{tag}_recovery_s'] = rec['recovery_time_s']
            row[f'{tag}_recovery_excess'] = rec['excess_at_deadline']
    return row


def collect(out):
    return stats.collect_rows(out, suite(), cp.run_dir, row_from)


def report(rows, out):
    profile = json.loads((cp.run_dir(out, *suite()[0]) / 'demand_profile.json').read_text())['phases']
    lines = [f'# Dynamic Demand evaluation — {len(rows)} runs\n',
             'Default 30-minute profile, WP03+, 15 AGVs, Final Return-to-Home on. Means over seeds; backlog = '
             'orders arrived and not yet terminal. Throughput = terminal products per hour inside the phase.\n']
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[r['config']].append(r)
    lines.append('## Outcomes\n')
    lines.append('| config | n | outcomes | all completed | all parked | navigation failures | collisions | window thr/h | '
                 'peak backlog | backlog at 30:00 | drain s | all done s | lead s | task wait s | planner s | '
                 'allocator s | wall s |')
    lines.append('|' + '---|' * 17)
    for c in CONFIGS:
        rs = by_cfg.get(c, [])
        if not rs:
            continue
        m = lambda k, n=1: stats.fmt(stats.mean([r[k] for r in rs]), n)
        fails = sum(r['outcome'] != 'completed' for r in rs)
        lines.append(f'| {c} | {len(rs)} | {",".join(sorted({r["outcome"] for r in rs}))} | '
                     f'{sum(bool(r["all_completed"]) for r in rs)}/{len(rs)} | '
                     f'{sum(bool(r["all_parked"]) for r in rs)}/{len(rs)} | {fails} | '
                     f'{sum(r["collisions"] for r in rs)} | {m("window_thr_h")} | {m("peak_backlog")} | '
                     f'{m("backlog_at_window_end")} | {m("drain_s")} | {m("total_complete_s")} | {m("lead_mean_s")} | '
                     f'{m("task_wait_mean_s")} | {m("planner_compute_s", 2)} | {m("allocator_compute_s", 2)} | '
                     f'{m("wall_s")} |')
    lines.append('\nA run is *clean* when no AGV became UNRESOLVED before the window end (30:00); in the other runs '
                 'the later phases ran with fewer working AGVs. Per-phase tables and paired comparisons use clean runs '
                 'only; `runs.csv` holds every run.\n')
    lines.append('| config | clean runs | first UNRESOLVED AGV (s) in the other runs |')
    lines.append('|---|---|---|')
    for c in CONFIGS:
        rs = by_cfg.get(c, [])
        bad = sorted(r['first_unresolved_s'] for r in rs if not r['clean_window'])
        lines.append(f'| {c} | {sum(r["clean_window"] for r in rs)}/{len(rs)} | {", ".join(f"{t:.0f}" for t in bad) or "—"} |')
    by_cfg = {c: [r for r in rs if r['clean_window']] for c, rs in by_cfg.items()}
    lines.append('\n## Per phase (means over clean runs)\n')
    lines.append('| phase | type | demand /h | arrived | config | n | throughput /h | backlog start → end | max | mean | '
                 'AGV util | LCR-held | recovery |')
    lines.append('|' + '---|' * 13)
    for i, ph in enumerate(profile, 1):
        for c in CONFIGS:
            rs = by_cfg.get(c, [])
            if not rs:
                continue
            m = lambda k, n=1: stats.fmt(stats.mean([r[f'p{i}_{k}'] for r in rs]), n)
            rec = ''
            if f'p{i}_recovery' in rs[0]:
                done = [r for r in rs if r[f'p{i}_recovery'] == 'complete']
                rec = f'{len(done)}/{len(rs)} complete'
                if done:
                    rec += f' (mean {stats.fmt(stats.mean([r[f"p{i}_recovery_s"] for r in done]), 0)} s)'
                inc = [r for r in rs if r[f'p{i}_recovery'] != 'complete']
                if inc:
                    rec += f'; excess {stats.fmt(stats.mean([r[f"p{i}_recovery_excess"] for r in inc]), 1)}'
            lines.append(f'| {ph["name"]} | {ph["type"]} | {ph["rate_per_h"]:g} | {m("orders_arrived", 0)} | {c} | {len(rs)} | '
                         f'{m("throughput_per_h")} | {m("order_backlog_start")} → {m("order_backlog_end")} | '
                         f'{m("order_backlog_max")} | {m("order_backlog_mean")} | {m("agv_utilisation", 3)} | '
                         f'{m("mean_agvs_lcr_held", 2)} | {rec} |')
    shas = {r['schedule_sha'] for r in rows}
    lines.append(f'\nDemand schedule identical across all {len(rows)} runs: {"yes" if len(shas) == 1 else shas}\n')
    by = {(r['seed'], r['config']): r for r in rows if r['clean_window']}
    for a, b in (('rh_dca', 'fifo_dca'), ('rh_aco2b', 'fifo_aco2b'), ('fifo_aco2b', 'fifo_dca'), ('rh_aco2b', 'rh_dca')):
        pairs = [(by[(s, a)], by[(s, b)]) for s in SEEDS if (s, a) in by and (s, b) in by]
        if not pairs:
            continue
        lines.append(f'\n## {a} vs {b} ({len(pairs)} paired clean seeds)\n')
        lines.append('| metric | better | mean diff (a − b) | 95% CI | wins / losses / ties |')
        lines.append('|---|---|---|---|---|')
        for key, higher in (('window_thr_h', True), ('p2_throughput_per_h', True), ('p4_throughput_per_h', True),
                            ('peak_backlog', False), ('mean_backlog', False), ('backlog_at_window_end', False),
                            ('lead_mean_s', False), ('task_wait_mean_s', False), ('total_complete_s', False),
                            ('wall_s', False)):
            ds = [ra[key] - rb[key] for ra, rb in pairs if ra.get(key) is not None and rb.get(key) is not None]
            if not ds:
                continue
            wins = sum((x > 0) if higher else (x < 0) for x in ds)
            losses = sum((x < 0) if higher else (x > 0) for x in ds)
            lo, hi = stats.bootstrap_ci(ds)
            lines.append(f'| {key} | {"higher" if higher else "lower"} | {stats.fmt(stats.mean(ds), 2)} | '
                         f'[{stats.fmt(lo, 2)}, {stats.fmt(hi, 2)}] | {wins} / {losses} / {len(ds) - wins - losses} |')
    fails = [r for r in rows if r['outcome'] != 'completed']
    if fails:
        lines.append('\n## Runs that did not complete\n')
        for r in sorted(fails, key=lambda r: (r['config'], r['seed'])):
            lines.append(f'- {r["config"]} seed {r["seed"]}: {r["outcome"]} — {r["failure_cause"]} — {r["reason"]}')
    text = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(text)
    with open(out / 'runs.csv', 'w', newline='') as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    jobs = suite()
    if args.action == 'list':
        for j in jobs:
            print(' '.join(cp.command(*j, cp.run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: cp.execute(j, args.out, args.force),
                                          sorted(jobs, key=lambda j: 'rh' not in j[3])):
                print(f'{status:<7} {dt:6.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    print(report(collect(args.out), args.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
