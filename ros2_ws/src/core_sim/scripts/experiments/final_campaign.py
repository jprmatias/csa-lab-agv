#!/usr/bin/env python3
"""Final validation campaign: ACO 2C (5-30 AGVs) and the exploratory 35-AGV extension (resumable, deterministic).

Workload and LCR arm are those of experiments/lcr_recovery.py (fleet-scalability command + v6d1 =
--lcr-policy v6 --cm-forward-polygon). Runs that already exist in results/lcr_recovery/runs/v6d1 are READ, never
re-run or overwritten; new runs go to results/final_campaign/runs/v6d1/<MODE>/n<NN>/seed_<s>/<config>.
n = 35 uses experiments/virtual_homes.py (wp03_plus_xl + 5 temporary virtual Homes, derived layout outside layouts/).

Suites: gate, five (5 seeds), rest (seeds 11-30), hm5 / hm25 (Dijkstra CA + hold memory), v35base, v35hm, v35aco2c,
        iso30 (30 AGVs on the 35-Home derived layout: isolation check)
Usage:  python experiments/final_campaign.py <suite>[,<suite>...] [--jobs 14] [--list]
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import lcr_reliability as L
import lcr_recovery as R
import fleet_scalability as fs

ARM = R.NEW['v6d1']
OUT = L.stats.RESULTS / 'final_campaign' / 'runs' / 'v6d1'
OLD = R.OUT / 'v6d1'
ISO = L.stats.RESULTS / 'final_campaign' / 'runs' / 'iso30'
FLEETS = (5, 10, 15, 20, 25, 30)
DEV, REST = tuple(range(1, 6)), tuple(range(11, 31))
DEV35 = DEV + REST                           # seeds available at 35 AGVs (DCA+HM: DEV only)
TWO_C, HM = ('fifo_aco2c', 'rh_aco2c'), ('fifo_dcahm', 'rh_dcahm')
BASE35 = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')


def grid(configs, fleets, seeds):
    return [(m, n, s, c) for s in seeds for m in ('SAT', 'DYN') for c in configs for n in fleets]


SUITES = {
    'gate': grid(TWO_C, (5, 15, 30), (1, 2, 3)),
    'five': grid(TWO_C, FLEETS, DEV),
    'rest': grid(TWO_C, FLEETS, REST),
    'hm5': grid(HM, FLEETS, DEV),
    'hm25': grid(HM, FLEETS, REST),
    'v35base': grid(BASE35, (35,), DEV),
    'v35aco2c': grid(TWO_C, (35,), DEV),
    'v35hm': grid(HM, (35,), DEV),
    'v35rest': grid(BASE35 + TWO_C, (35,), REST),
}


def rel(mode, n, seed, config):
    return Path(mode) / f'n{n:02d}' / f'seed_{seed}' / config


def run_dir(mode, n, seed, config):
    old = OLD / rel(mode, n, seed, config)
    return old if (old / 'metrics.json').is_file() else OUT / rel(mode, n, seed, config)


def command(mode, n, seed, config, d, virtual):
    cmd = fs.command(mode, n, seed, config, 25, d) + ARM
    if virtual:                                  # same arguments, runner that adds the virtual Homes
        cmd[1] = str(Path(__file__).with_name('virtual_homes.py'))
    return cmd


def execute(job, d, virtual):
    if (d / 'metrics.json').is_file():
        return d, 'cached', 0.0
    d.mkdir(parents=True, exist_ok=True)
    cmd = command(*job, d, virtual)
    env = dict(os.environ, PYTHONHASHSEED='0', SDL_VIDEODRIVER='dummy')
    t0 = time.perf_counter()
    with open(d / 'stdout.log', 'w') as log:
        p = subprocess.run(['/usr/bin/time', '-f', 'TIME wall=%e user=%U sys=%S rss_kb=%M', '-o', str(d / 'time.txt'),
                            *cmd] if Path('/usr/bin/time').exists() else cmd,
                           stdout=log, stderr=subprocess.STDOUT, env=env, cwd=fs.HERE)
    (d / 'command.txt').write_text(' '.join(cmd) + '\n')
    (d / 'exit_code.txt').write_text(f'{p.returncode}\n')
    return d, f'exit {p.returncode}', time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('suites')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    t0 = time.perf_counter()
    for name in a.suites.split(','):
        if name == 'iso30':
            jobs = [(j, ISO / rel(*j), True) for j in grid(('fifo_dca', 'rh_aco2b'), (30,), (1, 2))]
        else:
            jobs = [(j, run_dir(*j), j[1] > 30) for j in SUITES[name]]
        # balanced order: whole seeds first, longest first inside a seed
        jobs.sort(key=lambda x: (x[0][2], -x[0][1], 'aco' not in x[0][3]))
        todo = [x for x in jobs if not (x[1] / 'metrics.json').is_file()]
        print(f'## {name}: {len(jobs)} runs, {len(todo)} to do', flush=True)
        if a.list:
            continue
        with ThreadPoolExecutor(a.jobs) as pool:
            for d, status, dt in pool.map(lambda x: execute(*x), todo):
                print(f'{status:8s} {dt:7.1f}s  {d}', flush=True)
        print(f'## {name} done at {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
