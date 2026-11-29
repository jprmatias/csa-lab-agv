#!/usr/bin/env python3
"""Figures for the continuous-production report (reads results/continuous_production/*_runs.csv and run exports).

  python experiments/cp_plots.py [--out ~/projects/csa_lab2/results/continuous_production]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import harness_stats as stats  # noqa: E402

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SERIES = {'fifo_dca': ('#2a78d6', 'FIFO + Dijkstra CA'), 'rh_dca': ('#eb6834', 'Rolling Horizon + Dijkstra CA')}
DEMANDS = ('P60', 'P40', 'P30', 'X30', 'SAT')
DEMAND_LABEL = {'P60': 'periodic\n60 /h', 'P40': 'periodic\n90 /h', 'P30': 'periodic\n120 /h',
                'X30': 'Poisson\n120 /h', 'SAT': 'saturated\n(Warehouse stocked)'}


def style(ax, title, ylabel, xlabel=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', color=INK, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def load(out, suite):
    path = out / f'{suite}_runs.csv'
    if not path.is_file():
        return []
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ('', 'None') else None
            except ValueError:
                pass
    return rows


def throughput_bars(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, facecolor=SURFACE)
    for ax, window in zip(axes, (900.0, 1800.0)):
        x = range(len(DEMANDS))
        for j, (cfg, (colour, label)) in enumerate(SERIES.items()):
            means = []
            for d in DEMANDS:
                vals = [r['window_thr_h'] for r in rows if r['demand'] == d and r['window_s'] == window
                        and r['config'] == cfg and r['window_thr_h'] is not None]
                means.append(statistics.fmean(vals) if vals else 0.0)
            pos = [i + (j - 0.5) * 0.36 for i in x]
            bars = ax.bar(pos, means, width=0.34, color=colour, label=label, edgecolor=SURFACE, linewidth=2)
            for b, m in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, m + 1.2, f'{m:.0f}', ha='center', va='bottom',
                        fontsize=7.5, color=INK2)
        offered = [60, 90, 120, 120, None]
        for i, o in enumerate(offered):
            if o:
                ax.plot([i - 0.42, i + 0.42], [o, o], color=INK2, linewidth=1.2, linestyle=(0, (3, 2)))
        ax.set_xticks(list(x), [DEMAND_LABEL[d] for d in DEMANDS])
        style(ax, f'Arrival window {window:.0f} s', 'terminal products per hour (inside window)' if window == 900 else '')
    axes[0].text(1.45, 92, 'dashed = offered demand', fontsize=7.5, color=INK2)
    axes[1].legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'fig_throughput_by_demand.png', dpi=150)
    plt.close(fig)


def timeline(out, demand='P30', window=1800, seed=1):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    for cfg, (colour, label) in SERIES.items():
        d = out / f'{demand}_w{window}' / f'seed_{seed}' / cfg
        if not (d / 'metrics.json').is_file():
            continue
        c = json.loads((d / 'metrics.json').read_text())['continuous']
        cols = c['samples_columns']
        rows = c['samples']
        t = [r[cols.index('t')] for r in rows]
        queue = [r[cols.index('orders_waiting_admission')] + r[cols.index('at_warehouse')] for r in rows]
        wip = [r[cols.index('products_in_progress')] for r in rows]
        done = [r[cols.index('products_terminal')] for r in rows]
        gen = [r[cols.index('orders_generated')] for r in rows]
        axes[0].plot(t, done, color=colour, linewidth=2, label=f'{label}: completed')
        axes[1].plot(t, wip, color=colour, linewidth=2, label=label)
        if cfg == 'fifo_dca':
            axes[0].plot(t, gen, color=INK2, linewidth=1.5, linestyle=(0, (3, 2)), label='orders generated')
        axes[0].annotate(f'{done[-1]:.0f}', (t[-1], done[-1]), xytext=(4, 0), textcoords='offset points',
                         fontsize=8, color=INK2, va='center')
    for ax in axes:
        ax.axvline(window, color=INK2, linewidth=1)
        ax.text(window + 15, 0.03, 'window end', fontsize=7.5, color=INK2, transform=ax.get_xaxis_transform())
    style(axes[0], f'{demand} (120 orders/h), {window} s window, seed {seed}', 'products', 'simulated time (s)')
    style(axes[1], 'Work in progress (admitted, not terminal)', 'products', 'simulated time (s)')
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[1].axhline(25, color=GRID, linewidth=1)
    axes[1].text(30, 25.3, 'WIP admission limit 25', fontsize=7.5, color=INK2)
    axes[1].legend(frameon=False, fontsize=8, loc='center right')
    fig.tight_layout()
    fig.savefig(out / f'fig_timeline_{demand}_w{window}_seed{seed}.png', dpi=150)
    plt.close(fig)


def bottleneck(out, window=1800, seed=1):
    """Stocked Warehouse: AGV activity and free Assembly stations over time (where is the constraint?)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE)
    for cfg, (colour, label) in SERIES.items():
        d = out / f'SAT_w{window}' / f'seed_{seed}' / cfg
        if not (d / 'metrics.json').is_file():
            continue
        c = json.loads((d / 'metrics.json').read_text())['continuous']
        cols = c['samples_columns']
        rows = [r for r in c['samples'] if r[0] <= window]
        t = [r[0] for r in rows]
        axes[0].plot(t, [r[cols.index('agvs_active')] for r in rows], color=colour, linewidth=2, label=label)
        axes[1].plot(t, [r[cols.index('pending_tasks')] for r in rows], color=colour, linewidth=2, label=label)
    style(axes[0], f'Stocked Warehouse ({window} s): AGVs busy (of 15)', 'AGVs', 'simulated time (s)')
    style(axes[1], 'Transport tasks waiting for an AGV', 'tasks', 'simulated time (s)')
    axes[0].set_ylim(0, 15.5)
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / f'fig_saturated_bottleneck_w{window}_seed{seed}.png', dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=stats.RESULTS / 'continuous_production')
    args = ap.parse_args(argv)
    ev = load(args.out, 'eval')
    if ev:
        throughput_bars(ev, args.out)
        timeline(args.out)
        timeline(args.out, demand='SAT', window=1800, seed=1)
        bottleneck(args.out)
    print('figures in', args.out)


if __name__ == '__main__':
    main()
