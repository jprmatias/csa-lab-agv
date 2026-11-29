"""Shared helpers for the CSA 2D benchmark harnesses (aco2b_experiments.py, rh_experiments.py).

Paired statistics used in the ACO Phase 2B and Rolling Horizon reports: mean of non-missing values, number
formatting, percentile bootstrap CI of a mean difference (seeded, 4000 resamples) and the exact two-sided sign test.
"""
from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]          # ros2_ws/src/core_sim/scripts (runner, csa2d, test_data)
WORKSPACE = SCRIPTS.parents[3]                          # ~/projects/csa_lab2
RESULTS = WORKSPACE / 'results'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def collect_rows(out, jobs, run_dir, row_from):
    """Rows for every job whose run directory already holds a metrics.json."""
    rows = []
    for job in jobs:
        d = run_dir(out, *job)
        if (d / 'metrics.json').is_file():
            rows.append(row_from(d, *job))
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt(x, n=1):
    if x is None:
        return '—'
    if isinstance(x, float):
        return f'{x:.{n}f}'
    return str(x)


def bootstrap_ci(diffs, n=4000, seed=0):
    if len(diffs) < 2:
        return None, None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def sign_test_p(wins, losses):
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
