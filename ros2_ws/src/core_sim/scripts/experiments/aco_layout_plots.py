#!/usr/bin/env python3
"""Figures of the ACO / layout optimisation report (measured data only).

  fig1_hold_heatmap.png       LCR held robot-seconds per graph node on the WP03+ XL map (Stage-1 diagnostics)
  fig2_hold_breakdown.png     where / why robots are held (node zone vs corridor, relation to the peer, route position)
  fig3_failures.png           share of runs with an AGV UNRESOLVED in the window, per planner and fleet (all suites)
  fig4_all_attempt_thr.png    all-attempt throughput (products until the first failure) per planner and fleet
  fig5_eta_error.png          planner ETA error (mean |actual - predicted|) per planner and fleet
  fig6_compute.png            routing compute per simulated hour

  python experiments/aco_layout_plots.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import harness_stats as stats  # noqa: E402
from cp_plots import GRID, INK, INK2, SURFACE, style  # noqa: E402

OUT = stats.RESULTS / 'aco_layout'
FLEETS = (5, 10, 15, 20, 25, 30)
# hue = search family (Dijkstra blue, ACO orange); dark + solid = with hold memory, light + dashed = baseline
SERIES = {'dca': ('#5c98de', '--', 'o', 'Dijkstra CA'), 'dcahm': ('#1d559a', '-', 'o', 'Dijkstra CA + hold memory'),
          'aco2b': ('#f09a6c', '--', 's', 'ACO 2B'), 'aco2c': ('#b8461a', '-', 's', 'ACO 2C (+ hold memory)')}
SUITES = ('paired', 'holdout', 'scale')


def rows_all(out):
    rows = []
    for s in SUITES:
        p = out / f'{s}_runs.json'
        if p.is_file():
            rows += [dict(r, suite=s) for r in json.loads(p.read_text())]
    return rows


def heatmap(out):
    from csa2d.layout import load_layout
    summ = json.loads((out / 'diagnostics' / 'diagnostics_summary.json').read_text())
    lay = load_layout('wp03_plus_xl')
    g, geo = lay.graph, lay.geo
    fig, ax = plt.subplots(figsize=(11, 9.6))
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(~geo.blocked, origin='lower', extent=geo.extent, cmap=LinearSegmentedColormap.from_list(
        'm', ['#d9d7d0', SURFACE]), interpolation='nearest', zorder=0)
    for e in g.edges:
        (x0, y0), (x1, y1) = g.node(e.start).xy, g.node(e.end).xy
        ax.plot((x0, x1), (y0, y1), color='#b9b7b0', linewidth=0.8, zorder=1)
    held = summ['node_hold_s']
    total = sum(held.values())
    top = max(held.values())
    cmap = LinearSegmentedColormap.from_list('seq', ['#dfeaf8', '#2a78d6', '#0d2b50'])
    pts = sorted(((held.get(nd.name, 0), nd) for nd in g.nodes), key=lambda t: t[0])
    xs = [nd.xy[0] for h, nd in pts if h > 0]
    ys = [nd.xy[1] for h, nd in pts if h > 0]
    hs = [h for h, _ in pts if h > 0]
    sc = ax.scatter(xs, ys, s=[12 + 260 * h / top for h in hs], c=hs, cmap=cmap, vmin=0, vmax=top,
                    edgecolors=SURFACE, linewidths=1.0, zorder=3)
    ranked = pts[::-1][:10]
    for k, (h, nd) in enumerate(ranked, 1):
        ax.annotate(str(k), nd.xy, textcoords='offset points', xytext=(-9, 6), fontsize=7, color=INK,
                    fontweight='bold', zorder=4)
    legend = '\n'.join(f'{k:>2}  {nd.name:<15} {100 * h / total:4.1f}%' for k, (h, nd) in enumerate(ranked, 1))
    ax.text(0.015, 0.985, 'top 10 nodes (share of all\nheld robot-seconds)\n' + legend, transform=ax.transAxes,
            va='top', ha='left', fontsize=7.2, family='monospace', color=INK, zorder=5,
            bbox=dict(boxstyle='round,pad=0.4', facecolor=SURFACE, edgecolor=GRID))
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label('held robot-seconds at the node (24 runs)', color=INK2, fontsize=8)
    ax.set_aspect('equal')
    ax.set_xlim(geo.extent[0], geo.extent[1])
    ax.set_ylim(geo.extent[2], geo.extent[3])
    ax.set_title(f'Where the LCR holds robots: WP03+ XL, 10/15/20 AGVs, SAT + DYN, Dijkstra CA + ACO 2B '
                 f'({summ["held_robot_s"]} held robot-s)', fontsize=10, color=INK, loc='left')
    ax.tick_params(colors=INK2, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)
    fig.tight_layout()
    fig.savefig(out / 'fig1_hold_heatmap.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)


def breakdown(out):
    summ = json.loads((out / 'diagnostics' / 'diagnostics_summary.json').read_text())
    panels = (('where', 'Position of the held robot', {'node_zone': 'at a node zone (≤ 0.6 m)',
                                                       'corridor_segment': 'inside a corridor segment'}),
              ('node_kind', 'Nearest node kind', {}),
              ('relation', 'Relation to the LCR peer', {}),
              ('route_position', 'Position on its own route', {'departure': 'departure (first 2 nodes)',
                                                               'transit': 'transit', 'off_route': 'off route (detour)',
                                                               'goal_approach': 'goal approach (last 3 nodes)'}))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4))
    fig.patch.set_facecolor(SURFACE)
    for ax, (key, title, names) in zip(axes.flat, panels):
        c = Counter(summ[key])
        tot = sum(c.values())
        items = [(names.get(k, k.replace('_', ' ')), 100 * v / tot) for k, v in c.most_common(6)
                 if 100 * v / tot >= 0.1][::-1]
        ys = range(len(items))
        ax.barh(ys, [v for _, v in items], color='#2a78d6', height=0.62, edgecolor=SURFACE, linewidth=2)
        for y, (_, v) in zip(ys, items):
            ax.text(v + 1, y, f'{v:.1f}%', va='center', fontsize=8, color=INK)
        ax.set_yticks(list(ys), [k for k, _ in items], fontsize=8, color=INK)
        ax.set_xlim(0, 105)
        style(ax, title, '', 'share of held robot-seconds (%)')
    fig.tight_layout()
    fig.savefig(out / 'fig2_hold_breakdown.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)


def per_fleet(rows, mode, planner, fn):
    xs, ys = [], []
    for n in FLEETS:
        rs = [r for r in rows if r['mode'] == mode and r['planner'] == planner and r['agvs'] == n]
        if rs:
            v = fn(rs)
            if v is not None:
                xs.append(n)
                ys.append(v)
    return xs, ys


def fleet_figure(rows, out, fn, title, ylabel, path, note):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, mode in zip(axes, ('SAT', 'DYN')):
        for p, (col, ls, mk, lab) in SERIES.items():
            xs, ys = per_fleet(rows, mode, p, fn)
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2, label=lab,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        style(ax, f'{title}: {"Saturated" if mode == "SAT" else "Dynamic Demand"}', ylabel if ax is axes[0] else '',
              'number of AGVs')
        ax.set_xticks(FLEETS)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args(argv)
    out = args.out
    heatmap(out)
    breakdown(out)
    rows = rows_all(out)
    note = ('FIFO and Rolling Horizon pooled; 5/10/15/25/30 AGVs: seeds 1-5 (10 runs per point), '
            '20 AGVs: holdout seeds 31-40 (20 runs per point).')
    fleet_figure(rows, out, lambda rs: 100 * sum(not r['clean_window'] for r in rs) / len(rs),
                 'Failed runs', 'runs with an AGV UNRESOLVED in the window (%)', 'fig3_failures.png', note)
    fleet_figure(rows, out, lambda rs: statistics.fmean(r['thr_until_fail_h'] for r in rs),
                 'All-attempt throughput', 'products / h until the first failure', 'fig4_all_attempt_thr.png', note)
    fleet_figure(rows, out, lambda rs: stats.mean([r['eta_mae_s'] for r in rs]),
                 'Planner ETA error', 'mean |actual − predicted| arrival (s)', 'fig5_eta_error.png', note)
    fleet_figure(rows, out, lambda rs: stats.mean([r['routing_s'] / r['sim_s'] * 3600 for r in rs if r['sim_s']]),
                 'Routing compute', 'wall seconds per simulated hour', 'fig6_compute.png',
                 note + ' Baseline runs come from the fleet-scalability benchmark (different machine load).')
    print(f'figures in {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
