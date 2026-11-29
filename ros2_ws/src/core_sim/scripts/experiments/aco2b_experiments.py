#!/usr/bin/env python3
"""ACO Phase 2B benchmark harness: planners x scenarios x seeds on the CSA 2D headless runner.

Every run is a separate, single-threaded, deterministic process (PYTHONHASHSEED=0) of run_csa2d.py; runs execute in
parallel only across processes. Results are resumable (existing metrics.json files are reused).

  python aco2b_experiments.py run   --out ~/projects/csa_lab2/results/aco_phase2b/eval --suite eval  [--jobs 12]
  python aco2b_experiments.py report --out ~/projects/csa_lab2/results/aco_phase2b/eval --suite eval

Suites
  eval    the evaluation matrix of the report: 6 scenarios x (fixed original seed + seeds 1..5) x 5 planners
  tune    parameter sensitivity on SEPARATE tuning seeds (101..103), never used in the evaluation
  smoke   one fast run per planner
  perf    fixed-seed S15 and S15x30 per planner; run with --jobs 1 for uncontended timing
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

from harness_stats import RESULTS, SCRIPTS, bootstrap_ci, collect_rows, sign_test_p  # noqa: E402  (also sets sys.path)
from harness_stats import fmt as _fmt, mean as _mean  # noqa: E402,F401  (re-exported)

HERE = SCRIPTS                      # runner, test_data and csa2d live in scripts/
RUNNER = HERE / 'run_csa2d.py'
EVENTS = HERE / 'test_data' / 'csa2d_fleet_events.json'

PLANNERS = {
    'dijkstra': ('dijkstra', {}),
    'aco_2a': ('aco', {}),
    'dijkstra_ca': ('dijkstra_ca', {}),
    'aco_2b': ('aco_2b', {}),
    'aco_2b_nojoint': ('aco_2b', {'joint': 'false'}),
}
# model revision v2 variant (dock sweep + stop-duration holds), reported as an ablation on the hold-out seeds only
V2_VARIANT = ('aco_2b', {'hold_growth': 'true', 'dock_sweep': 'true'})
SCENARIOS = {
    'S05': ['--agvs', '5', '--products', '5'],
    'S10': ['--agvs', '10', '--products', '10'],
    'S15': ['--agvs', '15', '--products', '15'],
    'S15x30': ['--agvs', '15', '--products', '30'],
    'C11x30': ['--agvs', '11', '--products', '30'],
    'DYN15': ['--agvs', '15', '--products', '14', '--scenario-events', str(EVENTS)],
}
FIXED_SEED = 42
VARIED_SEEDS = (1, 2, 3, 4, 5)
TUNE_SEEDS = (101, 102, 103)
HOLDOUT_SEEDS = (6, 7, 8, 9, 10)
CONFIRM_SEEDS = tuple(range(11, 31))


def seed_args(scenario, seed):
    """'fixed' = the exact original scenario (seed 42, spawn order and arrivals of the accepted baselines).
    Other seeds vary spawn assignment and arrival times (+/- 3 s), identically for every planner."""
    if seed == 'fixed':
        return ['--seed', str(FIXED_SEED)] + (['--arrival-jitter', '0.25'] if scenario == 'DYN15' else [])
    return ['--seed', str(seed), '--shuffle-spawns', '--arrival-jitter', '3']


def suite(name):
    if name == 'smoke':
        return [('S05', 'fixed', p, {}) for p in PLANNERS]
    if name == 'perf':          # run with --jobs 1: wall-clock and planner CPU measured without contention
        return [(s, 'fixed', p, {}) for s in ('S15', 'S15x30') for p in PLANNERS]
    if name == 'eval':
        seeds = ['fixed', *VARIED_SEEDS]
        return [(s, seed, p, {}) for s in SCENARIOS for seed in seeds for p in PLANNERS]
    if name == 'tune':
        grid = {
            'base': {},
            'ants4': {'n_ants': '4', 'iterations': '6'}, 'ants16': {'n_ants': '16', 'iterations': '16'},
            'period1': {'period_s': '1'}, 'period4': {'period_s': '4'},
            'trigger3': {'trigger_cost_s': '3'}, 'trigger12': {'trigger_cost_s': '12'},
            'nocalib': {'calibrate': 'false'}, 'margin0': {'margin_rate': '0', 'margin0_s': '0.25'},
            'margin2x': {'margin_rate': '0.12', 'margin0_s': '1.5'},
            'nolcrtrig': {'lcr_trigger': 'false'}, 'group3': {'max_group': '3'}, 'group10': {'max_group': '10'},
            'noseed': {'seed_td': 'false'},
        }
        return [(s, seed, 'aco_2b', {'variant': v, **params}) for s in ('S15', 'S15x30') for seed in TUNE_SEEDS
                for v, params in grid.items()] + \
               [(s, seed, p, {}) for s in ('S15', 'S15x30') for seed in TUNE_SEEDS for p in ('dijkstra', 'dijkstra_ca')]
    if name == 'tune2':         # model revision v2 (stop-duration holds; docking sweep; edge blocking), tuning seeds
        on = {'hold_growth': 'true'}
        grid = {'v2_both': {**on, 'dock_sweep': 'true', 'edge_block': 'true'}, 'v2_sweep': {**on, 'dock_sweep': 'true'},
                'v2_block': {**on, 'edge_block': 'true'}, 'v2_none': on}
        return [(s, seed, 'aco_2b', {'variant': v, **params}) for s in ('S15', 'S15x30') for seed in TUNE_SEEDS
                for v, params in grid.items()]
    if name == 'holdout':       # final confirmation on seeds never used for tuning or development
        return ([(s, seed, p, {}) for s in ('S15', 'S15x30', 'C11x30') for seed in HOLDOUT_SEEDS for p in PLANNERS]
                + [(s, seed, 'aco_2b', {'variant': 'v2_sweep', **V2_VARIANT[1]})
                   for s in ('S15', 'S15x30', 'C11x30') for seed in HOLDOUT_SEEDS])
    if name == 'confirm':       # pre-registered decision run for the v2 docking-sweep model (report §8, §12)
        return [(s, seed, p, prm) for s in ('S15', 'S15x30', 'C11x30') for seed in CONFIRM_SEEDS
                for p, prm in (('dijkstra_ca', {}), ('aco_2b', {}),
                               ('aco_2b', {'variant': 'v2_sweep', **V2_VARIANT[1]}))]
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, scenario, seed, planner, extra):
    variant = extra.get('variant', '')
    return Path(out) / scenario / f'seed_{seed}' / (planner + (f'__{variant}' if variant else ''))


def command(scenario, seed, planner, extra, out_dir):
    cli_planner, params = PLANNERS[planner]
    params = {**params, **{k: v for k, v in extra.items() if k != 'variant'}}
    cmd = [sys.executable, str(RUNNER), '--layout', 'wp03_plus', *SCENARIOS[scenario], *seed_args(scenario, seed),
           '--planner', cli_planner, '--out-dir', str(out_dir)]
    for k, v in params.items():
        cmd += ['--planner-param', f'{k}={v}']
    return cmd


def execute(job, out, force=False):
    scenario, seed, planner, extra = job
    d = run_dir(out, scenario, seed, planner, extra)
    if (d / 'metrics.json').is_file() and not force:
        return d, 'cached', 0.0
    d.mkdir(parents=True, exist_ok=True)
    cmd = command(scenario, seed, planner, extra, d)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        log.write(' '.join(cmd) + '\n')
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------ metrics
def row_from(d, scenario, seed, planner, extra):
    m = json.loads((d / 'metrics.json').read_text())
    prod, tr, alg, run = m['production'], m['traffic'], m['algorithms'], m['run']
    robots = m['robots'].values()
    tsum = lambda k: sum(r['time_s'].get(k, 0.0) or 0.0 for r in robots)
    coord = alg.get('coordination') or {}
    lcr = tr['lcr_counts']
    return {
        'scenario': scenario, 'seed': seed, 'planner': planner, 'variant': extra.get('variant', ''),
        'outcome': run['outcome'], 'completed': int(run['outcome'] == 'completed'),
        'terminal': prod['terminal'], 'generated': prod['generated'],
        'tasks_done': prod['tasks_completed'], 'tasks': prod['tasks'],
        'makespan_s': prod['makespan_s'], 'end_s': run['sim_time_s'],
        'throughput_h': prod['throughput_per_h'],
        'distance_m': round(sum(r['distance_m'] or 0 for r in robots), 1),
        'travel_s': round(tsum('travel'), 1),
        'waiting_s': round(sum(r['waiting_s'] or 0 for r in robots), 1),
        'held_s': tr['held_time_s'], 'cm_stop_s': tr['congestion']['cm_stop_time_s'],
        'conflicts': tr['conflicts'], 'yields': tr['yields'],
        'lcr_cycles': lcr.get('cycles_detected', 0), 'lcr_terminated': lcr.get('terminated', 0),
        'cm_locks': lcr.get('cm_locks', 0),
        'deadlock': int(run['outcome'] == 'deadlock'),
        'retries': tr['retries'], 'recovery_rounds': tr['recovery_rounds'], 'requeued': tr['requeued_tasks'],
        'lock_escapes': tr['lock_escapes'],
        'corridor_multi_s': tr['congestion']['corridor_multi_occupancy_s'],
        'route_changes': tr['route_changes'], 'detours': tr['detours'], 'costmap_replans': tr['costmap_replans'],
        'coord_changes': coord.get('coordination_route_changes', 0),
        'fallbacks': coord.get('fallbacks', 0),
        'planner_calls': alg['planner']['calls'],
        'planner_s': alg['planner']['total_compute_s'],
        'coord_s': m['performance']['subsystem_wall_s'].get('coordination', 0.0),
        'planner_call_mean_ms': round(1000 * (alg['planner']['compute_s'].get('mean_s') or 0), 3),
        'planner_call_max_ms': round(1000 * (alg['planner']['compute_s'].get('max_s') or 0), 3),
        'coord_round_max_ms': round(1000 * coord.get('coordination_round_max_s', 0.0), 3),
        'wall_s': m['performance']['wall_s'], 'sim_wall_ratio': m['performance']['sim_to_wall_ratio'],
        'eta_abs_err_s': alg['travel_estimate']['mean_abs_error_s'],
        'eta_bias_s': alg['travel_estimate']['actual_minus_estimated_s'].get('mean_s'),
        'plan_eta_abs_err_s': (alg['travel_estimate'].get('planner_prediction') or {}).get('mean_abs_error_s'),
        'plan_eta_bias_s': ((alg['travel_estimate'].get('planner_prediction') or {})
                            .get('actual_minus_predicted_s') or {}).get('mean_s'),
        'collisions': tr['collision_count'], 'static_contacts': tr['static_contact_count'],
        'near_misses': tr['near_miss_count'], 'unresolved': len(tr['unresolved']),
        'sources': json.dumps(coord.get('route_sources', {}), sort_keys=True),
    }


def collect(out, jobs):
    return collect_rows(out, jobs, run_dir, row_from)


def report(rows, path=None):
    lines = []
    key = lambda r: (r['scenario'], r['planner'] + (f"[{r['variant']}]" if r['variant'] else ''))
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    lines.append('| Scenario | Planner | Runs | Completed | Terminal products | Makespan mean (completed) | '
                 'Held s | Distance m | Conflicts | LCR terminations | Deadlocks | Route changes | '
                 'Collisions | Near misses | Unresolved | Planner+coord CPU s | Sim/wall |')
    lines.append('|' + '---|' * 17)
    for (sc, pl), rs in sorted(groups.items()):
        done = [r for r in rs if r['completed']]
        lines.append(
            f"| {sc} | {pl} | {len(rs)} | {len(done)}/{len(rs)} | {sum(r['terminal'] for r in rs)}/"
            f"{sum(r['generated'] for r in rs)} | {_fmt(_mean([r['makespan_s'] for r in done]))} | "
            f"{_fmt(_mean([r['held_s'] for r in rs]))} | {_fmt(_mean([r['distance_m'] for r in rs]))} | "
            f"{_fmt(_mean([r['conflicts'] for r in rs]))} | {_fmt(_mean([r['lcr_terminated'] for r in rs]))} | "
            f"{sum(r['deadlock'] for r in rs)} | {_fmt(_mean([r['route_changes'] for r in rs]))} | "
            f"{sum(r['collisions'] for r in rs)} | {sum(r['near_misses'] for r in rs)} | "
            f"{sum(r['unresolved'] for r in rs)} | "
            f"{_fmt(_mean([(r['planner_s'] or 0) + (r['coord_s'] or 0) for r in rs]), 2)} | "
            f"{_fmt(_mean([r['sim_wall_ratio'] for r in rs]))} |")
    lines.append('')
    lines.append('Paired comparisons on identical (scenario, seed). Δ = A − B on makespan for pairs where both '
                 'completed; incomplete runs count as losses for the planner that failed. CI: bootstrap 95% of the '
                 'mean Δ. p: exact two-sided sign test.')
    lines.append('')
    lines.append('| Scenario | A vs B | Pairs | A better | B better | Ties | Mean Δ makespan s | 95% CI | p (sign) |'
                 ' Mean Δ held s |')
    lines.append('|' + '---|' * 10)
    by = {}
    for r in rows:
        by[(r['scenario'], r['seed'], r['planner'] + (f"[{r['variant']}]" if r['variant'] else ''))] = r
    names = sorted({k[2] for k in by})
    comparisons = [(a, b) for a, b in (('aco_2b', 'dijkstra_ca'), ('aco_2b', 'dijkstra'), ('aco_2b', 'aco_2a'),
                                       ('dijkstra_ca', 'dijkstra'), ('aco_2b', 'aco_2b_nojoint'))
                   if a in names and b in names]
    scenarios = sorted({k[0] for k in by})
    for a, b in comparisons:
        for sc in scenarios + ['ALL']:
            wins = losses = ties = 0
            diffs, held = [], []
            for (s, seed, p), ra in by.items():
                if p != a or (sc != 'ALL' and s != sc):
                    continue
                rb = by.get((s, seed, b))
                if rb is None:
                    continue
                if ra['completed'] and rb['completed']:
                    d = ra['makespan_s'] - rb['makespan_s']
                    diffs.append(d)
                    wins += d < -1e-6
                    losses += d > 1e-6
                    ties += abs(d) <= 1e-6
                elif ra['completed']:
                    wins += 1
                elif rb['completed']:
                    losses += 1
                else:
                    ties += 1
                held.append(ra['held_s'] - rb['held_s'])
            if wins + losses + ties == 0:
                continue
            lo, hi = bootstrap_ci(diffs)
            p = sign_test_p(wins, losses)
            lines.append(f"| {sc} | {a} vs {b} | {wins + losses + ties} | {wins} | {losses} | {ties} | "
                         f"{_fmt(_mean(diffs))} | {('[' + _fmt(lo) + ', ' + _fmt(hi) + ']') if lo is not None else '—'} | "
                         f"{_fmt(p, 3)} | {_fmt(_mean(held))} |")
    text = '\n'.join(lines) + '\n'
    if path is not None:
        Path(path).write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='eval', choices=('eval', 'tune', 'tune2', 'holdout', 'confirm', 'smoke', 'perf'))
    ap.add_argument('--out', type=Path, default=RESULTS / 'aco_phase2b')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--only-planner', action='append')
    ap.add_argument('--only-scenario', action='append')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    jobs = suite(args.suite)
    if args.only_planner:
        jobs = [j for j in jobs if j[2] in args.only_planner]
    if args.only_scenario:
        jobs = [j for j in jobs if j[0] in args.only_scenario]
    if args.action == 'list':
        for j in jobs:
            print(' '.join(command(*j, run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        # longest jobs first (15-AGV / 30-product) for better packing
        jobs.sort(key=lambda j: -int(SCENARIOS[j[0]][1]) * (2 if '30' in j[0] else 1))
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out, args.force), jobs):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s')
    rows = collect(args.out, jobs)
    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / f'{args.suite}_runs.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(report(rows, args.out / f'{args.suite}_summary.md'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
