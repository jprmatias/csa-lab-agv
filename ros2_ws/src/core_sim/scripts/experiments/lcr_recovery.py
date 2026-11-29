#!/usr/bin/env python3
"""LCR recovery & scaling campaign (docs/csa2d/CSA_LCR_RECOVERY_AND_SCALING_FINAL_REPORT.md).

Same workload / harness as experiments/lcr_reliability.py (fleet-scalability command line, PYTHONHASHSEED=0); only the
policy arguments differ between arms. Runs of the already-validated arms (original, v3) are READ from the previous
study (results/lcr_reliability/runs) - they are deterministic, so they are not re-run; every new arm is written to
results/lcr_recovery/runs/<policy>/<MODE>/n<N>/seed_<s>/<config>.

Arms (new)
  v3d1     v3 + D1 (--cm-forward-polygon: CSA 2D CM emulation straight_forward polygon; opt-in safety-model change)
  v3k2     v3 + K2 (--exit-gate: bay EXIT does not start while the emulated CM would stop it on its sweep)
  v3d1k2   v3 + D1 + K2
  v3p1     v3 + P1 (--lcr-aging-persist: aging survives a retry of the same navigation)
  v3d1p1   v3 + D1 + P1
  v3d1k2p1 v3 + D1 + K2 + P1                                            [P1 rejected after the holdout]
  v5       --lcr-policy v5 (= v3 + K2)
  v5d1     --lcr-policy v5 --cm-forward-polygon  (= v3d1k2 feature-for-feature)
  v5d1k3   v5d1 + K3 (--exit-reenter)
  v6d1     --lcr-policy v6 --cm-forward-polygon  (recommended; v6 = v5 + K3)
  (further arms are added here as candidates are implemented; rejected ones stay listed for reproducibility)

Suites
  focus:<file>   the (MODE n seed config) lines of <file> (e.g. the v3 failure list) x --policies
  paired         main matrix x 6 fleets x SAT/DYN x seeds 1-5            (development set)
  holdout        main matrix x seeds 11-20                                 (inspected in the previous study)
  unseen         main matrix x seeds 21-30                                 (never inspected; final confirmation)
  compat         {fifo_dcahm, rh_aco2c} x {10,20,30} x SAT/DYN x seeds 1-5
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import lcr_reliability as L
import fleet_scalability as fs

OUT = L.stats.RESULTS / 'lcr_recovery' / 'runs'
OLD = L.OUT
NEW = {
    'v3d1': ['--lcr-policy', 'v3', '--cm-forward-polygon'],
    'v3k2': ['--lcr-policy', 'v3', '--exit-gate'],
    'v3d1k2': ['--lcr-policy', 'v3', '--cm-forward-polygon', '--exit-gate'],
    'v3p1': ['--lcr-policy', 'v3', '--lcr-aging-persist'],
    'v3d1p1': ['--lcr-policy', 'v3', '--cm-forward-polygon', '--lcr-aging-persist'],
    'v3d1k2p1': ['--lcr-policy', 'v3', '--cm-forward-polygon', '--exit-gate', '--lcr-aging-persist'],
    'v5': ['--lcr-policy', 'v5'],
    'v5d1': ['--lcr-policy', 'v5', '--cm-forward-polygon'],
    'v5d1k3': ['--lcr-policy', 'v5', '--cm-forward-polygon', '--exit-reenter'],
    'v6d1': ['--lcr-policy', 'v6', '--cm-forward-polygon'],                 # recommended configuration
}
L.POLICIES.update(NEW)


def run_dir(policy, mode, n, seed, config):
    # validated arms of the previous study (seeds 1-20, compat) are read from it; unseen seeds (>= 21) are new runs
    old = policy in ('original', 'v3') and seed <= 20
    return L.run_dir(OLD if old else OUT, policy, mode, n, seed, config)


def suite(name, pols):
    def grid(configs, fleets, seeds):
        return [(p, m, n, s, c) for p in pols for m in L.MODES for c in configs for n in fleets for s in seeds]
    if name.startswith('focus:'):
        jobs = []
        for line in Path(name[6:]).read_text().split('\n'):
            if line.strip() and not line.startswith('#'):
                m, n, s, c = line.split()[:4]
                jobs += [(p, m, int(n), int(s), c) for p in pols]
        return jobs
    if name == 'paired':
        return grid(L.MAIN, fs.FLEETS, range(1, 6))
    if name == 'holdout':
        return grid(L.MAIN, fs.FLEETS, range(11, 21))
    if name == 'unseen':
        return grid(L.MAIN, fs.FLEETS, range(21, 31))
    if name == 'compat':
        return grid(('fifo_dcahm', 'rh_aco2c'), (10, 20, 30), range(1, 6))
    raise SystemExit(f'unknown suite {name}')


def execute(job, force=False):
    d = run_dir(*job)
    if (d / 'metrics.json').is_file() and not force:
        return d, 'cached', 0.0
    if job[0] in ('original', 'v3') and job[3] <= 20:
        raise SystemExit(f'missing validated run {d}: run it with experiments/lcr_reliability.py')
    import subprocess
    d.mkdir(parents=True, exist_ok=True)
    cmd = L.command(*job, d)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=fs.HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    (d / 'exit_code.txt').write_text(f'{proc.returncode}\n')
    return d, f'exit {proc.returncode}', time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('run', 'list', 'collect'))
    ap.add_argument('--suite', required=True)
    ap.add_argument('--policies', required=True, help='comma list of arms, e.g. v3,v3d1')
    ap.add_argument('--fleets', default='')
    ap.add_argument('--name', default='', help='output table name (default: suite + policies)')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    pols = a.policies.split(',')
    jobs = suite(a.suite, pols)
    if a.fleets:
        keep = {int(x) for x in a.fleets.split(',')}
        jobs = [j for j in jobs if j[2] in keep]
    if a.action == 'list':
        for j in jobs:
            print(' '.join(L.command(*j, run_dir(*j))))
        return 0
    if a.action == 'run':
        t0 = time.perf_counter()
        order = sorted(jobs, key=lambda j: (-j[2], -('aco' in j[4]), j[1], j[0], j[3]))   # longest first
        with ThreadPoolExecutor(a.jobs) as pool:
            for d, status, dt in pool.map(lambda j: execute(j, a.force), order):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'{len(jobs)} runs in {time.perf_counter() - t0:.0f} s', flush=True)
    rows = [L.row_from(run_dir(*j), *j) for j in jobs if (run_dir(*j) / 'metrics.json').is_file()]
    name = a.name or (Path(a.suite[6:]).stem if a.suite.startswith('focus:') else a.suite) + '_' + '-'.join(pols)
    if rows:
        L.write(rows, OUT.parent, name)
        print(f'{len(rows)} rows -> {OUT.parent / (name + "_runs.json")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
