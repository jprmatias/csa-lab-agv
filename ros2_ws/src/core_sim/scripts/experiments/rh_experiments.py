#!/usr/bin/env python3
"""Rolling Horizon benchmark harness: (allocation policy x routing planner) x scenarios x seeds on the CSA 2D runner.

Reuses the ACO Phase 2B harness (aco2b_experiments.py): one deterministic process per run (PYTHONHASHSEED=0),
parallel only across processes, resumable (existing metrics.json reused), paired statistics.

  python rh_experiments.py run    --suite eval --out ~/projects/csa_lab2/results/rolling_horizon/eval --jobs 14
  python rh_experiments.py report --suite eval --out ~/projects/csa_lab2/results/rolling_horizon/eval
  python rh_experiments.py list   --suite eval

Suites
  smoke    one short run per configuration
  tune     Rolling Horizon parameter variants on TUNING seeds 201-203 (never used for evaluation)
  eval     9 scenarios x (fixed original seed + seeds 1..5) x 6 configurations
  holdout  rich workloads x seeds 6..10 (run once, after every decision is frozen)
  perf     fixed seed, S15 and S15x30, run with --jobs 1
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

import harness_stats as stats
import aco2b_experiments as base   # row_from: metrics.json -> result row

HERE = stats.SCRIPTS                # runner, test_data and csa2d live in scripts/
RUNNER = HERE / 'run_csa2d.py'
EVENTS = HERE / 'test_data' / 'csa2d_fleet_events.json'
RH_EVENTS = HERE / 'test_data' / 'csa2d_rh_dynamic.json'

# name -> (allocator, planner, allocator params)
CONFIGS = {
    'fifo_dijkstra': ('core_fifo', 'dijkstra', {}),
    'fifo_dca': ('core_fifo', 'dijkstra_ca', {}),
    'fifo_aco2b': ('core_fifo', 'aco_2b', {}),
    'rh_dca': ('rolling_horizon', 'dijkstra_ca', {}),
    'rh_aco2b': ('rolling_horizon', 'aco_2b', {}),
    'single_dca': ('rolling_horizon', 'dijkstra_ca', {'single_task': 'true'}),   # ablation: no petals / lookahead
}
SCENARIOS = {
    'S05': ['--agvs', '5', '--products', '5'],
    'S10': ['--agvs', '10', '--products', '10'],
    'S15': ['--agvs', '15', '--products', '15'],
    'S15x30': ['--agvs', '15', '--products', '30'],
    'DYN15': ['--agvs', '15', '--products', '14', '--scenario-events', str(EVENTS)],
    'C11x30': ['--agvs', '11', '--products', '30'],
    # rich / staggered workloads (more concurrent tasks than idle AGVs: multi-task sequencing matters)
    'W05x20': ['--agvs', '5', '--products', '20', '--interval', '5'],
    'W10x40': ['--agvs', '10', '--products', '40', '--interval', '4'],
    'DYNRH15': ['--agvs', '15', '--products', '20', '--interval', '8', '--scenario-events', str(RH_EVENTS)],
}
RICH = ('S15x30', 'W05x20', 'W10x40', 'DYNRH15')
FIXED_SEED = 42
EVAL_SEEDS = (1, 2, 3, 4, 5)
TUNE_SEEDS = (201, 202, 203)
HOLDOUT_SEEDS = (6, 7, 8, 9, 10)

TUNE_GRID = {
    'base': {},
    'len1': {'max_petal_len': '1'}, 'len2': {'max_petal_len': '2'}, 'len4': {'max_petal_len': '4'},
    'h150': {'horizon_s': '150'}, 'h600': {'horizon_s': '600'},
    'noant': {'anticipate': 'false'}, 'nosucc': {'successors': 'false'},
    'switch0': {'switch_penalty_s': '0'}, 'switch20': {'switch_penalty_s': '20'},
    'period2': {'replan_period_s': '2'}, 'period10': {'replan_period_s': '10'},
    'notraffic': {'traffic_aware': 'false'}, 'wide': {'candidates': '10', 'beam_width': '10'},
    'nocalib': {'calib_ema': '0'},
}


def seed_args(scenario, seed):
    if seed == 'fixed':
        return ['--seed', str(FIXED_SEED)] + (['--arrival-jitter', '0.25'] if scenario.startswith('DYN') else [])
    return ['--seed', str(seed), '--shuffle-spawns', '--arrival-jitter', '3']


def suite(name):
    if name == 'smoke':
        return [('S05', 'fixed', c, {}) for c in CONFIGS]
    if name == 'perf':
        return [(s, 'fixed', c, {}) for s in ('S15', 'S15x30') for c in CONFIGS]
    if name == 'eval':
        return [(s, seed, c, {}) for s in SCENARIOS for seed in ('fixed', *EVAL_SEEDS) for c in CONFIGS]
    if name == 'tune':
        scen = ('S15x30', 'W10x40', 'DYNRH15')
        return ([(s, seed, 'rh_dca', {'variant': v, **prm}) for s in scen for seed in TUNE_SEEDS
                 for v, prm in TUNE_GRID.items()]
                + [(s, seed, c, {}) for s in scen for seed in TUNE_SEEDS for c in ('fifo_dca', 'single_dca')])
    if name == 'holdout':
        return [(s, seed, c, {}) for s in RICH + ('S15',) for seed in HOLDOUT_SEEDS for c in CONFIGS]
    raise SystemExit(f'unknown suite {name}')


def run_dir(out, scenario, seed, config, extra):
    variant = extra.get('variant', '')
    return Path(out) / scenario / f'seed_{seed}' / (config + (f'__{variant}' if variant else ''))


def command(scenario, seed, config, extra, out_dir):
    allocator, planner, params = CONFIGS[config]
    params = {**params, **{k: v for k, v in extra.items() if k != 'variant'}}
    cmd = [sys.executable, str(RUNNER), '--layout', 'wp03_plus', *SCENARIOS[scenario], *seed_args(scenario, seed),
           '--planner', planner, '--allocator', allocator, '--out-dir', str(out_dir)]
    for k, v in params.items():
        cmd += ['--allocator-param', f'{k}={v}']
    return cmd


def execute(job, out, force=False):
    d = run_dir(out, *job)
    if (d / 'metrics.json').is_file() and not force:
        return d, 'cached', 0.0
    d.mkdir(parents=True, exist_ok=True)
    cmd = command(*job, d)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        log.write(' '.join(cmd) + '\n')
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


def row_from(d, scenario, seed, config, extra):
    r = base.row_from(d, scenario, seed, config, extra)
    m = json.loads((d / 'metrics.json').read_text())
    robots = m['robots'].values()
    alloc = m['algorithms']['allocator']
    pol = m['algorithms'].get('allocation_policy') or {}
    msgs = pol.get('messages') or {}
    r.update({
        'config': config, 'allocator': CONFIGS[config][0], 'routing': CONFIGS[config][1],
        'utilisation': round(sum(x['utilisation'] or 0 for x in robots) / max(1, len(robots)), 4),
        'idle_s': round(sum(x['idle_s'] or 0 for x in robots), 1),
        'task_wait_s': round(sum(x['time_s'].get('task_wait', 0) or 0 for x in robots), 1),
        'lead_time_mean_s': m['production']['lead_time_s'].get('mean_s'),
        'alloc_calls': alloc['calls'], 'alloc_s': alloc['total_compute_s'],
        'alloc_committed': alloc['committed'], 'alloc_rejected': alloc['rejected'],
        'plan_updates': alloc['plan_updates'], 'queued_starts': alloc['queued_starts'],
        'rh_steps': pol.get('negotiation_steps'), 'rh_rounds': pol.get('negotiation_rounds'),
        'rh_conflicts': pol.get('conflicts_negotiated'), 'rh_messages': pol.get('messages_total'),
        'rh_bids': msgs.get('bid'), 'rh_petal_msgs': (msgs.get('petal_cost_request', 0) + msgs.get('petal_cost_reply', 0))
        if msgs else None,
        'rh_reassign': pol.get('reassignments_negotiated'), 'rh_multi_plans': pol.get('multi_task_plans'),
        'rh_blocked': pol.get('commit_blocked'), 'rh_step_ms': pol.get('step_compute_mean_ms'),
        'rh_step_max_ms': pol.get('step_compute_max_ms'),
        'rh_pred_mae_s': (pol.get('prediction') or {}).get('mean_abs_error_s'),
    })
    return r


def collect(out, jobs):
    return stats.collect_rows(out, jobs, run_dir, row_from)


COMPARISONS = (('rh_dca', 'fifo_dca'), ('rh_aco2b', 'fifo_aco2b'), ('rh_aco2b', 'rh_dca'), ('rh_dca', 'single_dca'),
               ('single_dca', 'fifo_dca'), ('rh_dca', 'fifo_dijkstra'), ('fifo_dca', 'fifo_dijkstra'),
               ('fifo_aco2b', 'fifo_dca'))


def name_of(r):
    return r['config'] + (f"[{r['variant']}]" if r['variant'] else '')


def paired(rows, a, b, scope=None):
    by = {(r['scenario'], r['seed'], name_of(r)): r for r in rows}
    wins = losses = ties = 0
    diffs, held, idle = [], [], []
    for (s, seed, n), ra in by.items():
        if n != a or (scope is not None and s not in scope):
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
        idle.append(ra['distance_m'] - rb['distance_m'])
    lo, hi = stats.bootstrap_ci(diffs)
    return {'pairs': wins + losses + ties, 'wins': wins, 'losses': losses, 'ties': ties,
            'mean_d': stats.mean(diffs), 'lo': lo, 'hi': hi, 'p': stats.sign_test_p(wins, losses),
            'held_d': stats.mean(held), 'dist_d': stats.mean(idle), 'n_both': len(diffs)}


def report(rows, path=None):
    f = stats.fmt
    lines = ['| Scenario | Config | Runs | Completed | Terminal | Makespan mean (completed) s | Throughput /h | '
             'Utilisation | Idle s | Held s | Distance m | Deadlocks | Unresolved | Collisions | Near misses | '
             'RH steps | Messages | Reassign | Alloc CPU s | Sim/wall |', '|' + '---|' * 20]
    groups = {}
    for r in rows:
        groups.setdefault((r['scenario'], name_of(r)), []).append(r)
    for (sc, cf), rs in sorted(groups.items()):
        done = [r for r in rs if r['completed']]
        m = lambda k, rr=rs: stats.mean([x[k] for x in rr])
        lines.append(f"| {sc} | {cf} | {len(rs)} | {len(done)}/{len(rs)} | {sum(r['terminal'] for r in rs)}/"
                     f"{sum(r['generated'] for r in rs)} | {f(m('makespan_s', done))} | {f(m('throughput_h', done))} | "
                     f"{f(m('utilisation'), 3)} | {f(m('idle_s'))} | {f(m('held_s'))} | {f(m('distance_m'))} | "
                     f"{sum(r['deadlock'] for r in rs)} | {sum(r['unresolved'] for r in rs)} | "
                     f"{sum(r['collisions'] for r in rs)} | {sum(r['near_misses'] for r in rs)} | {f(m('rh_steps'))} | "
                     f"{f(m('rh_messages'))} | {f(m('rh_reassign'))} | {f(m('alloc_s'), 2)} | {f(m('sim_wall_ratio'))} |")
    lines += ['', 'Paired on identical (scenario, seed). A completed run beats an incomplete one; makespan Δ = A − B '
              'only where both completed. CI: bootstrap 95% of mean Δ. p: exact two-sided sign test.', '',
              '| Scope | A vs B | Pairs | A better | B better | Ties | Mean Δ makespan s | 95% CI | p (sign) | '
              'Mean Δ held s | Mean Δ distance m |', '|' + '---|' * 11]
    names = {name_of(r) for r in rows}
    scen = sorted({r['scenario'] for r in rows})
    scopes = [(s, (s,)) for s in scen] + [('RICH', RICH), ('ALL', None)]
    for a, b in COMPARISONS:
        if a not in names or b not in names:
            continue
        for label, scope in scopes:
            q = paired(rows, a, b, scope)
            if not q['pairs']:
                continue
            ci = f"[{f(q['lo'])}, {f(q['hi'])}]" if q['lo'] is not None else '—'
            lines.append(f"| {label} | {a} vs {b} | {q['pairs']} | {q['wins']} | {q['losses']} | {q['ties']} | "
                         f"{f(q['mean_d'])} | {ci} | {f(q['p'], 3)} | {f(q['held_d'])} | {f(q['dist_d'])} |")
    text = '\n'.join(lines) + '\n'
    if path is not None:
        Path(path).write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'report', 'list'))
    ap.add_argument('--suite', default='eval', choices=('smoke', 'tune', 'eval', 'holdout', 'perf'))
    ap.add_argument('--out', type=Path, default=stats.RESULTS / 'rolling_horizon')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--only-config', action='append')
    ap.add_argument('--only-scenario', action='append')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    jobs = suite(args.suite)
    if args.only_config:
        jobs = [j for j in jobs if j[2] in args.only_config]
    if args.only_scenario:
        jobs = [j for j in jobs if j[0] in args.only_scenario]
    if args.action == 'list':
        for j in jobs:
            print(' '.join(command(*j, run_dir(args.out, *j))))
        return 0
    if args.action == 'run':
        t0 = time.perf_counter()
        weight = {'S15x30': 4, 'W10x40': 4, 'C11x30': 3, 'DYNRH15': 3, 'W05x20': 3}
        jobs.sort(key=lambda j: (-weight.get(j[0], 1), j[2] != 'rh_aco2b'))
        with ThreadPoolExecutor(args.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, args.out, args.force), jobs):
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
