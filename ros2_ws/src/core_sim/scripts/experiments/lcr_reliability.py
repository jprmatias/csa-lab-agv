#!/usr/bin/env python3
"""LCR reliability optimisation benchmark (docs/csa2d/CSA_LCR_RELIABILITY_OPTIMIZATION_REPORT.md).

Paired A/B comparison of LCR policies on WP03+ XL with the fleet-scalability workload (experiments/fleet_scalability.py
command line: SAT 1800 s / DYN default profile, WIP 25, drain 3600 s, Final Return-to-Home, --shuffle-spawns
--spawn-pool fleet, PYTHONHASHSEED=0). Only the LCR policy differs between the arms of a pair.

Policies (run directory <out>/<policy>/<MODE>/n<N>/seed_<s>/<config>)
  original   historical behaviour (--lcr-policy original; reproduces every recorded trace)
  v2         H1 + E1 + T1 (--lcr-policy v2)
  v3         v2 + S2 stalled-peer rule (--lcr-policy v3)
  v4         v3 + H1b CM-reach clearance 0.68 m (--lcr-policy v4)
  h1         original + H1 only (held-obstacle awareness)          [ablation]
  e1         original + E1 only (escape path check)                [ablation]
  v2_noh1    v2 without H1                                         [ablation]
  t1         original + T1 only (no task for a robot stuck in place) [ablation]

Suites
  pilot5     5 AGVs only, main configs, SAT + DYN, seeds 1-5, {original, v2}
  paired     main matrix (4 configs x 6 fleets x SAT/DYN) x seeds 1-5, {original, v2}
  holdout    main matrix x seeds 11-20 (never used during development), {original, v2}
  compat     {fifo_dcahm, rh_aco2c} x {10, 20, 30} AGVs x SAT/DYN x seeds 1-5, {original, v3}
  ablation   main matrix x seeds 1-5, {h1, e1}
  final      {fifo_dca, rh_aco2b} x 6 fleets x SAT/DYN x seeds 21-70 (50 seeds), {original, v2}

  python experiments/lcr_reliability.py run --suite paired --jobs 14
  python experiments/lcr_reliability.py report --suite paired
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fleet_scalability as fs
import harness_stats as stats

OUT = stats.RESULTS / 'lcr_reliability' / 'runs'
POLICIES = {
    'original': ['--lcr-policy', 'original'],
    'v2': ['--lcr-policy', 'v2'],
    'v3': ['--lcr-policy', 'v3'],
    'v4': ['--lcr-policy', 'v4'],
    'h1': ['--lcr-policy', 'original', '--lcr-held-obstacle'],
    'e1': ['--lcr-policy', 'original', '--escape-path-check'],
    'v2_noh1': ['--lcr-policy', 'v2', '--no-lcr-held-obstacle'],
    't1': ['--lcr-policy', 'original', '--skip-stuck-assign'],
}
MAIN = fs.MAIN_CONFIGS
MODES = ('SAT', 'DYN')


def suite(name):
    def grid(pols, configs, fleets, seeds):
        return [(p, m, n, s, c) for p in pols for m in MODES for c in configs for n in fleets for s in seeds]
    if name == 'pilot5':
        return grid(('original', 'v2', 'v3', 'v4'), MAIN, (5,), range(1, 6))
    if name == 'paired':
        return grid(('original', 'v2', 'v3', 'v4'), MAIN, fs.FLEETS, range(1, 6))
    if name == 'holdout':
        return grid(('original', 'v2', 'v3', 'v4'), MAIN, fs.FLEETS, range(11, 21))
    if name == 'compat':
        return grid(('original', 'v3'), ('fifo_dcahm', 'rh_aco2c'), (10, 20, 30), range(1, 6))
    if name == 'ablation':
        return grid(('h1', 'e1', 't1'), MAIN, fs.FLEETS, range(1, 6))
    if name == 'final':
        return grid(('original', 'v2'), ('fifo_dca', 'rh_aco2b'), fs.FLEETS, range(21, 71))
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, policy, mode, n, seed, config):
    return Path(out) / policy / mode / f'n{n:02d}' / f'seed_{seed}' / config


def command(policy, mode, n, seed, config, out_dir):
    return fs.command(mode, n, seed, config, fs.WIP_DEFAULT, out_dir) + POLICIES[policy]


def execute(job, out, force=False):
    d = run_dir(out, *job)
    if (d / 'metrics.json').is_file() and not force:
        return d, 'cached', 0.0
    d.mkdir(parents=True, exist_ok=True)
    cmd = command(*job, d)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=fs.HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    (d / 'exit_code.txt').write_text(f'{proc.returncode}\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


def _lcr_events(d):
    """Counts of selected LCR / runner events and the first failure (for mechanism statistics)."""
    keep = ('held_obstacle_yield', 'escape_rejected', 'lock_escape', 'cm_lock', 'maneuver_pass', 'maneuver_yields',
            'joint_release', 'cycle_release', 'cycle_unresolved', 'joint_unresolved', 'no_safe_stop', 'abs_timeout',
            'retreat', 'joint_retreat', 'retreat_infeasible', 'resolved', 'yield', 'terminated', 'stalled_peer')
    c = dict.fromkeys(keep, 0)
    first = None
    term = {}
    with open(d / 'events.jsonl') as fh:
        for line in fh:
            if '"lcr_event"' not in line and '"unresolved"' not in line:
                continue
            e = json.loads(line)
            if e['kind'] == 'lcr_event':
                ev = e['data'].get('event')
                if ev in c:
                    c[ev] += 1
                if ev == 'terminated':
                    r = e['data'].get('reason')
                    term[r] = term.get(r, 0) + 1
            elif e['kind'] == 'unresolved' and first is None and e['data'].get('recovery') != 'task_requeued':
                first = e['data'] | {'t': e['t']}
    return c, term, first


def row_from(d, policy, mode, n, seed, config):
    row = fs.row_from(d, mode, n, seed, config, fs.WIP_DEFAULT)
    m = json.loads((d / 'metrics.json').read_text())
    tr = m['traffic']
    c, term, first = _lcr_events(d)
    row.update(policy=policy, **{f'ev_{k}': v for k, v in c.items()},
               terminated_reasons=';'.join(f'{k}:{v}' for k, v in sorted(term.items())),
               escape_rejects=tr.get('escape_rejects', 0), cm_locks=tr['lcr_counts'].get('cm_locks', 0),
               first_perm_unresolved_s=first['t'] if first else None,
               first_perm_leg=first.get('leg') if first else None,
               first_perm_target=first.get('target') if first else None,
               robots_finished_home=m['final_parking']['parked_agvs'])
    return row


def collect(out, jobs):
    return stats.collect_rows(out, jobs, run_dir, row_from)


def write(rows, out, name):
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f'{name}_runs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / f'{name}_runs.json').write_text(json.dumps(rows, indent=1) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='paired')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--fleets', default='', help='comma list: restrict to these fleet sizes (progressive runs)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--policies', default='', help='comma list: restrict to these policies')
    args = ap.parse_args(argv)
    jobs = suite(args.suite)
    if args.fleets:
        keep = {int(x) for x in args.fleets.split(',')}
        jobs = [j for j in jobs if j[2] in keep]
    if args.policies:
        jobs = [j for j in jobs if j[0] in args.policies.split(',')]
    if args.action == 'list':
        for j in jobs:
            print(' '.join(command(*j, run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        order = sorted(jobs, key=lambda j: (j[2], -('aco' in j[4]), j[1], j[0], j[3]))   # smallest fleets first
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out, args.force), order):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    rows = collect(args.out, jobs)
    if rows:
        write(rows, args.out.parent, args.suite + (f'_n{args.fleets.replace(",", "-")}' if args.fleets else ''))
        print(f'{len(rows)} rows collected')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
