#!/usr/bin/env python3
"""Benchmark harness of the ACO / layout optimisation study (docs/csa2d/CSA_ACO_LAYOUT_OPTIMIZATION_REPORT.md).

Same scenario and flags as experiments/fleet_scalability.py (WP03+ XL, --shuffle-spawns --spawn-pool fleet, WIP 25,
final return Home, drain budget 3600 s); only the routing planner changes:

  dca    dijkstra_ca         original Dijkstra CA (Phase 2B baseline)
  dcahm  dijkstra_ca_hm      Dijkstra CA + LCR hold memory           (improved cost, same search)
  aco2b  aco_2b              original ACO Phase 2B (baseline, unchanged)
  aco2c  aco_2c              ACO Phase 2B + LCR hold memory          (experimental)

Suites (seed sets are disjoint; parameters were chosen on `tune` only):
  tune      15 AGVs, SAT + DYN, FIFO, seeds 201-203, hm_weight 1 and 2          (parameter choice)
  paired    10 + 15 AGVs, SAT + DYN, FIFO + RH, seeds 1-5                        (initial comparison)
  holdout   20 AGVs, SAT + DYN, FIFO + RH, seeds 31-40 (never used before)       (claims)
  scale     5 + 25 + 30 AGVs, SAT + DYN, FIFO + RH, seeds 1-5                    (scalability / compute)

Baseline runs (dca / aco2b, seeds 1-5) already in results/fleet_scalability are reused through a symlink: they are
the same command, and re-running them was checked to give byte-identical events.jsonl.

  python experiments/aco_layout_experiments.py run --suite paired --jobs 14
  python experiments/aco_layout_experiments.py report --suite paired
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet_scalability as fs  # noqa: E402
import harness_stats as stats  # noqa: E402

OUT = stats.RESULTS / 'aco_layout'
PLANNERS = ('dca', 'dcahm', 'aco2b', 'aco2c')
LABEL = {'dca': 'Dijkstra CA', 'dcahm': 'Dijkstra CA + hold memory', 'aco2b': 'ACO 2B', 'aco2c': 'ACO 2C'}
BASELINE = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')


def cfg(alloc, planner):
    return f'{alloc}_{planner}'


def suite(name):
    both = [cfg(a, p) for a in ('fifo', 'rh') for p in PLANNERS]
    if name == 'tune':
        cs = ('fifo_dca', 'fifo_dcahm', 'fifo_dcahm_w2', 'fifo_aco2b', 'fifo_aco2c', 'fifo_aco2c_w2')
        return [(m, 15, s, c, fs.WIP_DEFAULT) for m in ('SAT', 'DYN') for s in (201, 202, 203) for c in cs]
    if name == 'paired':
        return [(m, n, s, c, fs.WIP_DEFAULT) for m in ('SAT', 'DYN') for n in (10, 15) for s in fs.SEEDS for c in both]
    if name == 'holdout':
        return [(m, 20, s, c, fs.WIP_DEFAULT) for m in ('SAT', 'DYN') for s in range(31, 41) for c in both]
    if name == 'scale':
        return [(m, n, s, c, fs.WIP_DEFAULT) for m in ('SAT', 'DYN') for n in (5, 25, 30) for s in fs.SEEDS
                for c in both]
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, mode, n, seed, config, wip):
    return fs.run_dir(Path(out) / 'runs', mode, n, seed, config, wip)


def execute(job, out):
    d = run_dir(out, *job)
    if (d / 'metrics.json').is_file():
        return d, 'cached', 0.0
    src = fs.run_dir(fs.OUT, *job)
    if job[3] in BASELINE and (src / 'metrics.json').is_file():
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.is_symlink():
            d.unlink()
        d.symlink_to(src.resolve(), target_is_directory=True)
        return d, 'reused', 0.0
    return fs.execute(job, Path(out) / 'runs')


def _terminal_times(d):
    with open(d / 'orders.csv') as fh:
        return [float(o['terminal_s']) for o in csv.DictReader(fh) if o['terminal_s']]


def row_from(d, mode, n, seed, config, wip):
    row = fs.row_from(d, mode, n, seed, config, wip)
    m = json.loads((d / 'metrics.json').read_text())
    W = fs.WINDOW[mode]
    alloc, planner = config.split('_')[0], config.split('_', 1)[1]
    row['planner'] = planner
    row['alloc'] = alloc
    # reliability-aware throughput: a failure stops the line (products terminal before the first UNRESOLVED only)
    stop = min(W, row['first_unresolved_s'] if row['first_unresolved_s'] is not None else W)
    row['thr_until_fail_h'] = round(sum(t <= stop for t in _terminal_times(d)) * 3600.0 / W, 2)
    te = m['algorithms']['travel_estimate']
    pp = te.get('planner_prediction') or {}
    amp = pp.get('actual_minus_predicted_s') or {}
    row['eta_mae_s'] = pp.get('mean_abs_error_s')
    row['eta_bias_s'] = amp.get('mean_s')
    row['eta_median_err_s'] = amp.get('median_s')
    co = m['algorithms'].get('coordination') or {}
    src = co.get('route_sources') or {}
    req = sum(v for k, v in src.items() if not k.startswith('coord:'))
    row['req_td_identical_frac'] = round(src.get('td_seed', 0) / req, 3) if req and 'aco' in planner else None
    row['coord_changes'] = co.get('coordination_route_changes')
    row['predicted_conflict_s'] = co.get('predicted_conflict_mean_s')
    row['request_compute_s'] = co.get('request_compute_s')
    row['coord_compute_s'] = co.get('coordination_compute_s')
    row['coord_round_max_s'] = co.get('coordination_round_max_s')
    hm = co.get('hold_memory') or {}
    row['hm_nodes'] = hm.get('nodes_with_hold')
    row['hm_top'] = ';'.join(f'{k}={v}' for k, v in list((hm.get('expected_hold_top_s') or {}).items())[:5])
    legs = row['tasks_total'] or 0
    row['lcr_held_s_per_task'] = round(row['lcr_held_s'] / legs, 2) if legs else None
    return row


def collect(out, jobs):
    return stats.collect_rows(out, jobs, run_dir, row_from)


# ------------------------------------------------------------------------------------------------------- report
def _paired_line(key, higher, pairs):
    ds = [a[key] - b[key] for a, b in pairs if a.get(key) is not None and b.get(key) is not None]
    if not ds:
        return None
    w = sum((x > 0) if higher else (x < 0) for x in ds)
    lo_ = sum((x < 0) if higher else (x > 0) for x in ds)
    lo, hi = stats.bootstrap_ci(ds)
    p = stats.sign_test_p(w, lo_)
    return (f'| {key} | {"↑" if higher else "↓"} | {len(ds)} | {stats.fmt(statistics.fmean(ds), 2)} | '
            f'{stats.fmt(statistics.median(ds), 2)} | [{stats.fmt(lo, 2)}, {stats.fmt(hi, 2)}] | {w} / {lo_} / '
            f'{len(ds) - w - lo_} | {stats.fmt(p, 3)} |')


ALL_METRICS = (('thr_until_fail_h', True), ('window_thr_h', True))
CLEAN_METRICS = (('window_thr_h', True), ('lcr_held_s', False), ('lcr_held_s_per_task', False),
                 ('cycle_mean_s', False), ('cycle_p95_s', False), ('distance_m', False), ('conflicts', False),
                 ('eta_mae_s', False), ('routing_s', False), ('wall_s', False))


def comparisons(rows, a, b, where=lambda r: True):
    """(all-attempt pairs, both-clean pairs) of planner a vs planner b, paired on (mode, n, seed, allocator)."""
    key = lambda r: (r['mode'], r['agvs'], r['seed'], r['alloc'])
    A = {key(r): r for r in rows if r['planner'] == a and where(r)}
    B = {key(r): r for r in rows if r['planner'] == b and where(r)}
    allp = [(A[k], B[k]) for k in sorted(A) if k in B]
    return allp, [(x, y) for x, y in allp if x['clean_window'] and y['clean_window']]


def paired_table(L, rows, a, b, where=lambda r: True, title=''):
    allp, clean = comparisons(rows, a, b, where)
    if not allp:
        return
    fa = sum(not x['clean_window'] for x, _ in allp)
    fb = sum(not y['clean_window'] for _, y in allp)
    L.append(f'\n#### {title}{LABEL[a]} − {LABEL[b]}: {len(allp)} pairs; failed runs {fa} vs {fb}; '
             f'both clean {len(clean)}\n')
    L.append('| metric | better | n | mean diff | median diff | 95% CI (mean) | wins / losses / ties | sign p |')
    L.append('|---|---|---|---|---|---|---|---|')
    for k, h in ALL_METRICS:
        x = _paired_line(k, h, allp)
        if x:
            L.append(x.replace(f'| {k} |', f'| {k} (all attempts) |', 1))
    for k, h in CLEAN_METRICS:
        x = _paired_line(k, h, clean)
        if x:
            L.append(x.replace(f'| {k} |', f'| {k} (both clean) |', 1))


def cell_table(L, rows):
    L.append('\n| mode | AGVs | alloc | planner | runs | clean | failed | clean thr/h mean (median) | all-attempt '
             'thr/h mean | LCR held s (clean) | ETA MAE s | ETA bias s | ACO req = td seed | routing s |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    cells = sorted({(r['mode'], r['agvs'], r['alloc']) for r in rows}, key=lambda k: (k[0] != 'SAT', k[1], k[2]))
    for mode, n, al in cells:
        for p in PLANNERS + ('dcahm_w2', 'aco2c_w2'):
            rs = [r for r in rows if (r['mode'], r['agvs'], r['alloc'], r['planner']) == (mode, n, al, p)]
            if not rs:
                continue
            cl = [r for r in rs if r['clean_window']]
            thr = [r['window_thr_h'] for r in cl]
            med = f'{statistics.fmean(thr):.1f} ({statistics.median(thr):.1f})' if thr else '—'
            L.append(f'| {mode} | {n} | {al} | {p} | {len(rs)} | {len(cl)} | {len(rs) - len(cl)} | {med} | '
                     f'{stats.fmt(stats.mean([r["thr_until_fail_h"] for r in rs]))} | '
                     f'{stats.fmt(stats.mean([r["lcr_held_s"] for r in cl]), 0)} | '
                     f'{stats.fmt(stats.mean([r["eta_mae_s"] for r in rs]))} | '
                     f'{stats.fmt(stats.mean([r["eta_bias_s"] for r in rs]))} | '
                     f'{stats.fmt(stats.mean([r["req_td_identical_frac"] for r in rs]), 2)} | '
                     f'{stats.fmt(stats.mean([r["routing_s"] for r in rs]))} |')


def report(rows, name):
    L = [f'# ACO / layout optimisation: suite `{name}` ({len(rows)} runs)', '',
         'clean = no AGV UNRESOLVED before the window end. all-attempt throughput (`thr_until_fail_h`) counts only '
         'products terminal before the first UNRESOLVED (a failure stops the line) and includes every run.', '']
    cell_table(L, rows)
    L.append('\n## Paired comparisons, pooled over the suite\n')
    planners = {r['planner'] for r in rows}
    pairs = [('dcahm', 'dca'), ('aco2c', 'aco2b'), ('aco2b', 'dca'), ('aco2c', 'dca'), ('aco2c', 'dcahm')]
    if name == 'tune':
        pairs += [('dcahm_w2', 'dca'), ('aco2c_w2', 'aco2b'), ('dcahm_w2', 'dcahm'), ('aco2c_w2', 'aco2c')]
        for p in ('dcahm_w2', 'aco2c_w2'):
            LABEL.setdefault(p, p.replace('_w2', ' (hm_weight 2)'))
    for a, b in pairs:
        if a in planners and b in planners:
            paired_table(L, rows, a, b)
    if name != 'tune':
        L.append('\n## Paired comparisons per mode / fleet\n')
        for mode in ('SAT', 'DYN'):
            for n in sorted({r['agvs'] for r in rows}):
                for a, b in (('dcahm', 'dca'), ('aco2c', 'aco2b'), ('aco2c', 'dca')):
                    paired_table(L, rows, a, b, lambda r, m=mode, k=n: r['mode'] == m and r['agvs'] == k,
                                 f'{mode} {n} AGVs: ')
        L.append('\n## Paired comparisons per allocator\n')
        for al in ('fifo', 'rh'):
            for a, b in (('dcahm', 'dca'), ('aco2c', 'aco2b')):
                paired_table(L, rows, a, b, lambda r, x=al: r['alloc'] == x, f'{al.upper()}: ')
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='paired', choices=('tune', 'paired', 'holdout', 'scale'))
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    jobs = suite(args.suite)
    if args.action == 'list':
        for j in jobs:
            print(' '.join(fs.command(*j, run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        order = sorted(jobs, key=lambda j: (-j[1], j[3].startswith('fifo'), j[0] != 'SAT'))
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out), order):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    rows = collect(args.out, jobs)
    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f'{args.suite}_runs.json').write_text(json.dumps(rows, indent=1) + '\n')
        keys = list(rows[0])
        with open(args.out / f'{args.suite}_runs.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        text = report(rows, args.suite)
        (args.out / f'{args.suite}_summary.md').write_text(text)
        print(text[:6000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
