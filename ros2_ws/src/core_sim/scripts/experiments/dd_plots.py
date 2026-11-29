#!/usr/bin/env python3
"""Figures for the Dynamic Demand report (reads results/dynamic_demand/DYN_w1800/seed_*/*/demand_timeline.csv).

Measured data only: every curve is the mean over the *clean* seeds of a configuration (no AGV UNRESOLVED before the
window end, see runs.csv `clean_window`); the shaded band is the min-max range across those seeds; the dashed step
is the *configured* demand rate.

  python experiments/dd_plots.py [--out ~/projects/csa_lab2/results/dynamic_demand]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import harness_stats as stats  # noqa: E402
from cp_plots import GRID, INK, INK2, SURFACE, style  # noqa: E402

PANELS = (('Dijkstra CA', ('fifo_dca', 'rh_dca')), ('ACO Phase 2B', ('fifo_aco2b', 'rh_aco2b')))
COLOUR = {'fifo': '#2a78d6', 'rh': '#eb6834'}
NAME = {'fifo': 'FIFO', 'rh': 'Rolling Horizon'}
KIND_SHADE = {'normal': '#f1f0ec', 'overload': '#f6e3d8', 'recovery': '#e3efe8'}
HORIZON = 2500.0             # the window plus the drain


def series(out, config, column, smooth=1):
    """t grid and per-seed values of `column` (10 s samples), optionally a centred moving average."""
    clean = {(r['seed'], r['config']) for r in csv.DictReader(open(out / 'runs.csv')) if r['clean_window'] == 'True'}
    runs = []
    for d in sorted((out / 'DYN_w1800').glob(f'seed_*/{config}__home')):
        if (d.parent.name.split('_')[1], config) not in clean:
            continue
        rows = list(csv.DictReader(open(d / 'demand_timeline.csv')))
        t = [float(r['t']) for r in rows]
        if column == 'throughput_last_300s_per_h':      # fixed 5-minute window from the exact completion times
            done = [float(o['terminal_s']) for o in csv.DictReader(open(d / 'orders.csv')) if o['terminal_s']]
            v = [sum(x - 300.0 < c <= x for c in done) * 12.0 for x in t]
        else:
            v = [float(r[column]) for r in rows]
        if smooth > 1:
            h = smooth // 2
            v = [sum(v[max(0, i - h):i + h + 1]) / len(v[max(0, i - h):i + h + 1]) for i in range(len(v))]
        runs.append(dict(zip(t, v)))
    grid = sorted({t for r in runs for t in r if t <= HORIZON})
    vals = [[r[t] for r in runs if t in r] for t in grid]
    keep = [i for i, v in enumerate(vals) if len(v) == len(runs)]        # only where every seed still runs
    grid = [grid[i] for i in keep]
    vals = [vals[i] for i in keep]
    return grid, [sum(v) / len(v) for v in vals], [min(v) for v in vals], [max(v) for v in vals], len(runs)


def phases(out):
    d = next((out / 'DYN_w1800').glob('seed_*/*__home'))
    return json.loads((d / 'demand_profile.json').read_text())['phases']


def shade(ax, prof, top):
    for ph in prof:
        ax.axvspan(ph['start_s'], ph['end_s'], color=KIND_SHADE[ph['type']], zorder=0, linewidth=0)
        ax.text((ph['start_s'] + ph['end_s']) / 2, top, ph['name'].replace('Overload peak', 'Peak'), ha='center',
                va='top', fontsize=7.5, color=INK2)
    ax.axvline(1800, color=INK2, linewidth=1, zorder=1)
    ax.text(1815, top * 0.03, 'window end: no new orders, drain', fontsize=7.5, color=INK2, va='bottom')


def figure(out, column, title, ylabel, path, smooth=1, scale=1.0, demand=False, ymax=None):
    prof = phases(out)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    peak = 0
    for ax, (label, configs) in zip(axes, PANELS):
        for c in configs:
            t, mean, lo, hi, n = series(out, c, column, smooth)
            if not t:
                continue
            key = c.split('_')[0]
            mean, lo, hi = ([x * scale for x in xs] for xs in (mean, lo, hi))
            ax.fill_between(t, lo, hi, color=COLOUR[key], alpha=.14, linewidth=0, zorder=2)
            ax.plot(t, mean, color=COLOUR[key], linewidth=2, label=f'{NAME[key]} (mean of {n} clean seeds)', zorder=3)
            peak = max(peak, max(hi))
        if demand:
            xs, ys = [], []
            for ph in prof:
                xs += [ph['start_s'], ph['end_s']]
                ys += [ph['rate_per_h'], ph['rate_per_h']]
            xs += [1800, HORIZON]
            ys += [0, 0]
            ax.plot(xs, ys, color=INK, linewidth=1.4, linestyle='--', label='configured demand rate', zorder=4)
            peak = max(peak, max(ys))
        style(ax, f'{title}: {label}', ylabel if ax is axes[0] else '', 'simulated time (s)')
    top = ymax or peak * 1.18
    for ax in axes:
        ax.set_ylim(0, top)
        ax.set_xlim(0, HORIZON)
        shade(ax, prof, top * 0.99)
        ax.legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(1.0, 0.93))
    fig.tight_layout()
    fig.savefig(out / path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=stats.RESULTS / 'dynamic_demand')
    args = ap.parse_args(argv)
    out = args.out
    figure(out, 'throughput_last_300s_per_h', 'Demand vs actual throughput', 'orders / products per hour',
           'fig_demand_vs_throughput.png', demand=True)
    figure(out, 'order_backlog', 'Order backlog', 'orders arrived, not yet terminal', 'fig_backlog.png')
    figure(out, 'agvs_active', 'AGV utilisation', 'share of the 15 AGVs with a task', 'fig_agv_utilisation.png',
           smooth=7, scale=1 / 15, ymax=1.18)
    figure(out, 'agvs_lcr_held', 'Congestion', 'AGVs held by the LCR (60 s average)', 'fig_lcr_held.png', smooth=7)
    print(f'figures in {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
