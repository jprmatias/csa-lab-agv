#!/usr/bin/env python3
"""Figures for the fleet-scalability report (reads results/fleet_scalability/main_runs.json [+ reference_runs.json]
and the per-run demand_timeline.csv files). Measured data only.

Points are the mean over the CLEAN seeds of a configuration (no AGV UNRESOLVED before the window end); error bars
are the min-max range over those seeds (the number of clean seeds per point is in the report tables).
Colour = task allocation (FIFO blue, Rolling Horizon orange), line style / marker = routing (Dijkstra CA solid
circle, ACO 2B dashed square); plain Dijkstra (reference) grey dotted.

  python experiments/fs_plots.py [--out ~/projects/csa_lab2/results/fleet_scalability]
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
from cp_plots import GRID, INK, INK2, SURFACE, style  # noqa: E402

FLEETS = (5, 10, 15, 20, 25, 30)
SERIES = {  # config -> (colour, linestyle, marker, label)
    'fifo_dca': ('#2a78d6', '-', 'o', 'FIFO + Dijkstra CA'),
    'rh_dca': ('#eb6834', '-', 'o', 'Rolling Horizon + Dijkstra CA'),
    'fifo_aco2b': ('#2a78d6', '--', 's', 'FIFO + ACO 2B'),
    'rh_aco2b': ('#eb6834', '--', 's', 'Rolling Horizon + ACO 2B'),
    'fifo_dijkstra': ('#8a8984', ':', '^', 'FIFO + Dijkstra (reference)'),
}
MODE_LABEL = {'SAT': 'Saturated production', 'DYN': 'Dynamic Demand (default profile)'}
RAMP = {5: '#bcd6f3', 10: '#8db8ea', 15: '#5c98de', 20: '#2a78d6', 25: '#1d559a', 30: '#0d2b50'}
KIND_SHADE = {'normal': '#f1f0ec', 'overload': '#f6e3d8', 'recovery': '#e3efe8'}


def load(out):
    rows = json.loads((out / 'main_runs.json').read_text())
    ref = out / 'reference_runs.json'
    if ref.is_file():
        rows += json.loads(ref.read_text())
    return [r for r in rows if r['max_in_system'] == 25]


def agg(rows, mode, config, key, clean=True, scale=None):
    xs, mean, lo, hi, ns = [], [], [], [], []
    for n in FLEETS:
        vals = [r[key] / (n if scale == 'per_agv' else 1) for r in rows
                if r['mode'] == mode and r['config'] == config and r['agvs'] == n and r.get(key) is not None
                and (r['clean_window'] or not clean)]
        if vals:
            xs.append(n)
            mean.append(statistics.fmean(vals))
            lo.append(min(vals))
            hi.append(max(vals))
            ns.append(len(vals))
    return xs, mean, lo, hi, ns


def lines(ax, rows, mode, key, configs, scale=None, annotate_n=False):
    for c in configs:
        xs, m, lo, hi, ns = agg(rows, mode, c, key, scale=scale)
        if not xs:
            continue
        col, ls, mk, lab = SERIES[c]
        ax.errorbar(xs, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]], color=col,
                    linestyle=ls, marker=mk, markersize=6, linewidth=2, capsize=3, elinewidth=1, label=lab,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        if annotate_n:
            for x, y, n in zip(xs, m, ns):
                if n < 5:
                    ax.annotate(f'n={n}', (x, y), textcoords='offset points', xytext=(5, -11), fontsize=6.5,
                                color=INK2)
    ax.set_xticks(FLEETS)


def grid_figure(rows, out, key, title, ylabel, path, configs, scale=None, ymin=0, note=None):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, mode in zip(axes, ('SAT', 'DYN')):
        lines(ax, rows, mode, key, configs, scale)
        style(ax, f'{title}: {MODE_LABEL[mode]}', ylabel if ax is axes[0] else '', 'number of AGVs')
        ax.set_ylim(bottom=ymin)
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(out / path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def cycle_figure(rows, out, configs):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for j, mode in enumerate(('SAT', 'DYN')):
        for i, (key, lab) in enumerate((('cycle_mean_s', 'mean'), ('cycle_p95_s', '95th percentile'))):
            ax = axes[i][j]
            lines(ax, rows, mode, key, configs, annotate_n=False)
            style(ax, f'Product cycle time ({lab}): {MODE_LABEL[mode]}', 'admission → terminal (s)' if j == 0 else '',
                  'number of AGVs' if i == 1 else None)
            ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fig5_cycle_time.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)


def backlog_figure(rows, out):
    configs = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')
    prof = None
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    top = 0
    series = {}
    for c in configs:
        for n in FLEETS:
            runs = []
            for r in rows:
                if r['mode'] != 'DYN' or r['config'] != c or r['agvs'] != n or not r['clean_window']:
                    continue
                d = out / 'DYN' / f'n{n:02d}' / f'seed_{r["seed"]}' / c
                if prof is None:
                    prof = json.loads((d / 'demand_profile.json').read_text())['phases']
                with open(d / 'demand_timeline.csv') as fh:
                    runs.append({float(x['t']): float(x['order_backlog']) for x in csv.DictReader(fh)})
            if not runs:
                continue
            ts = sorted(t for t in set.intersection(*(set(x) for x in runs)) if t <= 3000)
            series[(c, n)] = (ts, [statistics.fmean(x[t] for x in runs) for t in ts], len(runs))
            top = max(top, max(series[(c, n)][1]))
    for ax, c in zip(axes.flat, configs):
        top_y = top * 1.15
        for ph in prof or ():
            ax.axvspan(ph['start_s'], ph['end_s'], color=KIND_SHADE[ph['type']], zorder=0, linewidth=0)
            ax.text((ph['start_s'] + ph['end_s']) / 2, top_y * 0.99, ph['name'].replace('Overload peak', 'Peak'),
                    ha='center', va='top', fontsize=7, color=INK2)
        ax.axvline(1800, color=INK2, linewidth=1)
        ax.text(1815, top_y * 0.03, 'window end: drain', fontsize=7, color=INK2)
        for n in FLEETS:
            if (c, n) in series:
                ts, m, k = series[(c, n)]
                ax.plot(ts, m, color=RAMP[n], linewidth=2, label=f'{n} AGVs' + (f' (n={k})' if k < 5 else ''))
        style(ax, f'Order backlog: {SERIES[c][3]}', 'orders arrived, not terminal' if ax in axes[:, 0] else '',
              'simulated time (s)' if ax in axes[1] else None)
        ax.set_ylim(0, top_y)
        ax.set_xlim(0, 3000)
        ax.legend(frameon=False, fontsize=7.5, loc='upper right', bbox_to_anchor=(1.0, 0.92))
    fig.tight_layout()
    fig.savefig(out / 'fig6_dynamic_backlog.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)


def compute_figure(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.patch.set_facecolor(SURFACE)
    configs = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')
    for c in configs:     # all runs (failed runs end early: wall time per simulated hour, not per run)
        xs, m = [], []
        for n in FLEETS:
            v = [r['wall_s'] / r['sim_s'] * 3600 for r in rows if r['mode'] == 'SAT' and r['config'] == c
                 and r['agvs'] == n and r['sim_s']]
            if v:
                xs.append(n)
                m.append(statistics.fmean(v))
        col, ls, mk, lab = SERIES[c]
        axes[0].plot(xs, m, color=col, linestyle=ls, marker=mk, linewidth=2, label=lab, markeredgecolor=SURFACE)
    style(axes[0], 'Engine wall time (saturated runs)', 'wall seconds per simulated hour', 'number of AGVs')
    axes[0].set_xticks(FLEETS)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    parts = (('lcr_s', 'LCR', '#52514e', '-'), ('cm_s', 'Collision Monitor emulation', '#8a8984', '--'),
             ('routing_s', 'routing (ACO 2B runs)', '#2a78d6', '-'), ('rh_s', 'Rolling Horizon negotiation', '#eb6834', '-'))
    for key, lab, col, ls in parts:
        sel = (lambda r: 'aco2b' in r['config']) if key == 'routing_s' else \
              (lambda r: r['config'].startswith('rh')) if key == 'rh_s' else (lambda r: True)
        xs, m = [], []
        for n in FLEETS:
            v = [r[key] / r['sim_s'] * 3600 for r in rows if r['mode'] == 'SAT' and r['agvs'] == n and sel(r)
                 and r.get(key) is not None and r['sim_s']]
            if v:
                xs.append(n)
                m.append(statistics.fmean(v))
        axes[1].plot(xs, m, color=col, linestyle=ls, marker='o', linewidth=2, label=lab, markeredgecolor=SURFACE)
    style(axes[1], 'Component compute (saturated runs)', 'wall seconds per simulated hour', 'number of AGVs')
    axes[1].set_xticks(FLEETS)
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fig7_compute.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=stats.RESULTS / 'fleet_scalability')
    args = ap.parse_args(argv)
    out = args.out
    rows = load(out)
    main4 = ('fifo_dca', 'rh_dca', 'fifo_aco2b', 'rh_aco2b')
    with_ref = main4 + ('fifo_dijkstra',)
    grid_figure(rows, out, 'window_thr_h', 'Throughput', 'terminal products / h (30-min window)',
                'fig1_throughput.png', with_ref)
    grid_figure(rows, out, 'thr_per_agv_h', 'Throughput per AGV', 'terminal products / h / AGV',
                'fig2_throughput_per_agv.png', with_ref)
    grid_figure(rows, out, 'lcr_held_mean_agvs', 'LCR waiting', 'mean AGVs held by the LCR (window)',
                'fig3_lcr_waiting.png', with_ref)
    grid_figure(rows, out, 'agv_active_frac', 'AGV utilisation', 'share of the fleet with a task (window)',
                'fig4_utilisation.png', with_ref)
    cycle_figure(rows, out, main4)
    backlog_figure(rows, out)
    compute_figure(rows, out)
    print(f'figures in {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
