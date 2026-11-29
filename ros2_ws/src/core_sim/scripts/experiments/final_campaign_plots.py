#!/usr/bin/env python3
"""Presentation-ready figures of the final campaign (reads tables/*.json; writes graphs/*.png + *.svg).
Colour = routing method, fixed everywhere; panels = production mode x allocator; bars = 95 % bootstrap CI of the mean."""
from __future__ import annotations
import argparse, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import final_campaign as C

BASE = C.OUT.parents[1]
INK, INK2, GRID, SURF = '#1f1f1d', '#5b5a55', '#e3e2dc', '#fcfcfb'
COL = {'dca': '#2a78d6', 'aco2b': '#eb6834', 'aco2c': '#1baf7a', 'dcahm': '#eda100'}
MRK = {'dca': 'o', 'aco2b': 's', 'aco2c': 'D', 'dcahm': '^'}
NAME = {'dca': 'Dijkstra CA', 'aco2b': 'ACO 2B', 'aco2c': 'ACO 2C', 'dcahm': 'Dijkstra CA + Hold Memory'}
MODE = {'SAT': 'Saturated', 'DYN': 'Dynamic Demand'}
AL = {'fifo': 'FIFO', 'rh': 'Rolling Horizon'}
FL = (*C.FLEETS, 35)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.facecolor': SURF,
                     'figure.facecolor': SURF, 'savefig.facecolor': SURF, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
                     'grid.linewidth': .8, 'axes.axisbelow': True, 'svg.fonttype': 'none'})
rng = np.random.default_rng(1)


def ci(v):
    b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def save(fig, name):
    for e in ('png', 'svg'):
        fig.savefig(BASE / 'graphs' / f'{name}.{e}', dpi=170, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=25)
    a = ap.parse_args()
    seeds = C.DEV if a.seeds == 5 else C.DEV + C.REST
    tag = '_seeds5' if a.seeds == 5 else ''
    (BASE / 'graphs').mkdir(exist_ok=True)
    R = [r for r in json.loads((BASE / 'tables/rows.json').read_text()) if r['seed'] in seeds]
    D = {}
    for r in R:
        D.setdefault((r['mode'], r['n'], r['config']), []).append(r)

    def series(ax, m, al, pls, k, fleets, label=True, off=0.35, only=None):
        ends = []
        for i, p in enumerate(pls):
            xs, ys, lo, hi = [], [], [], []
            for n in fleets:
                z = D.get((m, n, f'{al}_{p}'), [])
                z = [r for r in z if only is None or r['seed'] in only]
                v = np.array([r[k] for r in z if r[k] is not None], float)
                if len(v) < 3:
                    continue
                l, h = ci(v)
                xs.append(n); ys.append(v.mean()); lo.append(l); hi.append(h)
            if not xs:
                continue
            x = np.array(xs) + (i - (len(pls) - 1) / 2) * off
            ax.errorbar(x, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], color=COL[p], marker=MRK[p], ms=7.5,
                        lw=2, elinewidth=1.3, capsize=0, mec=SURF, mew=1.2, label=NAME[p], zorder=3)
            ends.append((ys[-1], p, x[-1]))
        ax.set_xticks(fleets)
        ax.margins(x=.05, y=.08)
        return ends

    def grid(k, ylab, title, name, pls=('dca', 'aco2b', 'aco2c'), fleets=C.FLEETS, ymin0=True):
        fig, axs = plt.subplots(2, 2, figsize=(12.8, 7.6), sharex=True, sharey='row')
        for i, m in enumerate(MODE):
            for j, al in enumerate(AL):
                ax = axs[i, j]
                series(ax, m, al, pls, k, fleets)
                ax.set_title(f'{MODE[m]} · {AL[al]}', loc='left', fontsize=12.5, color=INK)
                if j == 0:
                    ax.set_ylabel(ylab)
                if i:
                    ax.set_xlabel('AGVs')
        for ax in axs.flat:
            ax.relim(); ax.autoscale(axis='y')
        for row in axs:
            row[0].set_ylim(0, max(x.dataLim.y1 for x in row) * 1.16)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(.055, .945), ncol=len(l), frameon=False)
        fig.suptitle(title, x=.06, ha='left', fontsize=16, fontweight='bold')
        fig.text(.06, .005, f'WP03+ XL · LCR v6 + D1 · 1800 s window · {len(seeds)} matched seeds · mean and 95 % CI, '
                            'all attempts', color=INK2, fontsize=10)
        fig.tight_layout(rect=(.02, .025, 1, .945))
        save(fig, name + tag)

    grid('thr', 'products / h', 'Window throughput by routing method', 'fig1_throughput')
    grid('cycle_w', 's', 'Mean cycle time of products completed in the window', 'fig2_cycle_time')
    grid('lcr_w_task', 's per delivered task', 'LCR waiting per delivered task (production window)', 'fig3_lcr_waiting')
    if any((m, 30, 'fifo_dcahm') in D for m in MODE):
        # hold memory vs ant search: 2x2 on the seeds for which all four methods exist
        F = json.loads((BASE / f'tables/factorial{tag}.json').read_text())
        fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.2), sharey=True)
        labs = [(m, al) for m in MODE for al in AL]
        for ax, (k, t) in zip(axs, (('thr', 'Throughput (%)'), ('cycle_w', 'Cycle time (%)'), ('lcr_w_task', 'LCR waiting / task (%)'))):
            for j, (m, al) in enumerate(labs):
                for i, (eff, col, mk) in enumerate((('hold_memory', COL['dcahm'], '^'), ('ant_search', COL['aco2b'], 's'))):
                    r = next((r for r in F if (r['mode'], r['allocator'], r['fleets'], r['metric'], r['effect'])
                              == (m, al, '15-30', k, eff)), None)
                    if not r:
                        continue
                    b = r['base_dca'] / 100
                    y = -j + (.14 if i == 0 else -.14)
                    ax.plot([r['ci_lo'] / b, r['ci_hi'] / b], [y, y], color=col, lw=2.4, zorder=2)
                    ax.plot(r['mean'] / b, y, mk, color=col, ms=10, mec=SURF, mew=1.2, zorder=3,
                            label={'hold_memory': 'Hold Memory information', 'ant_search': 'ACO search'}[eff] if j == 0 else None)
            ax.axvline(0, color=INK2, lw=1)
            ax.grid(axis='x'); ax.grid(axis='y', visible=False)
            ax.set_title(t, loc='left', fontsize=12.5)
        axs[0].set_yticks([-j for j in range(4)], [f'{MODE[m]}\n{AL[al]}' for m, al in labs])
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(.05, .91), ncol=2, frameon=False)
        fig.suptitle('What changes the result: Hold Memory or the ant search?', x=.055, ha='left', fontsize=16, fontweight='bold')
        ns = max((r['seeds'] for r in F), default=0)
        fig.text(.055, .005, f'2×2 factorial main effects relative to Dijkstra CA, 15–30 AGVs, {ns} matched seeds, 95 % CI. '
                 'Left of zero = lower.', color=INK2, fontsize=10)
        fig.tight_layout(rect=(.02, .03, 1, .93))
        save(fig, 'fig4_hold_memory_vs_ant_search' + tag)

    # scalability 5-35: four measures x allocator (the seeds available at 35 AGVs)
    for m in MODE:
        fig, axs = plt.subplots(2, 4, figsize=(16.5, 7.4), sharex=True, sharey='col')
        meas = (('thr', 'Throughput (products/h)'), ('active_mean', 'Mean active AGVs'),
                ('util', 'AGV utilisation (%)'), ('lcr_w_task', 'LCR waiting per task (s)'))
        for i, al in enumerate(AL):
            for j, (k, t) in enumerate(meas):
                ax = axs[i, j]
                series(ax, m, al, ('dca', 'aco2b', 'aco2c'), k, FL, only=C.DEV35, off=.5)
                ax.axvspan(32.5, 37.5, color='#efeee8', zorder=0, lw=0)
                ax.set_xlim(3, 37.5)
                ax.set_title(t, loc='left', fontsize=12)
                if j == 0:
                    ax.set_ylabel(AL[al], fontsize=13, color=INK)
                if i:
                    ax.set_xlabel('AGVs')
        for j in range(4):
            axs[0, j].set_ylim(0, max(axs[i, j].dataLim.y1 for i in (0, 1)) * 1.12)
        axs[0, 0].text(35, 2, 'explor.', ha='center', va='bottom', color=INK2, fontsize=9)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(.04, .945), ncol=3, frameon=False)
        fig.suptitle(f'Fleet scalability 5–35 AGVs ({MODE[m]})', x=.045, ha='left', fontsize=16, fontweight='bold')
        fig.text(.045, .005, f'WP03+ XL · LCR v6 + D1 · {len([s for s in C.DEV35 if s in seeds])} matched seeds at every fleet size, mean and 95 % CI. 35 AGVs (shaded) use '
                 'five temporary virtual Homes: exploratory, not part of the factory layout.', color=INK2, fontsize=10)
        fig.tight_layout(rect=(.02, .03, 1, .935))
        save(fig, f'fig5_scalability_{m.lower()}' + tag)

    # reliability
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)
    for ax, m in zip(axs, MODE):
        for i, p in enumerate(('dca', 'aco2b', 'aco2c')):
            xs, ys = [], []
            for n in FL:
                z = [r for al in AL for r in D.get((m, n, f'{al}_{p}'), [])]
                if z:
                    xs.append(n + (i - 1) * .6); ys.append(100 * np.mean([r['success'] for r in z]))
            ax.plot(xs, ys, color=COL[p], marker=MRK[p], ms=8, lw=2, mec=SURF, mew=1.1, label=NAME[p])
        ax.axvspan(32.5, 37, color='#efeee8', zorder=0, lw=0)
        ax.set_xlim(3.5, 36.8); ax.set_ylim(70, 101.5); ax.set_xticks(FL); ax.set_xlabel('AGVs')
        ax.set_title(MODE[m], loc='left', fontsize=12.5)
    axs[0].set_ylabel('successful runs (%)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(.05, .91), ncol=3, frameon=False)
    fig.suptitle('Run success by fleet size (FIFO and RH pooled)', x=.055, ha='left', fontsize=16, fontweight='bold')
    fig.text(.055, .005, 'Axis starts at 70 %. Every point: 25 seeds × 2 allocators = 50 runs; 35 AGVs: exploratory virtual Homes. '
             'Robot and wall contacts: 0 in every run.', color=INK2, fontsize=10)
    fig.tight_layout(rect=(.02, .04, 1, .93))
    save(fig, 'fig6_reliability' + tag)

    # routing compute (dedicated equal-load benchmark)
    bench = BASE / 'tables/compute_benchmark.json'
    if bench.is_file():
        B = json.loads(bench.read_text())
        fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.9))
        for ax, (k, t) in zip(axs, (('routing_ms_per_sim_s', 'Routing + coordination compute (ms per simulated s)'),
                                    ('rtf', 'Real-time factor (simulated s per wall s)'))):
            fleets = sorted({b['n'] for b in B})
            for i, p in enumerate(('dca', 'aco2b', 'aco2c')):
                ys = [np.mean([b[k] for b in B if b['n'] == n and b['config'].endswith('_' + p)]) for n in fleets]
                x = np.arange(len(fleets)) + (i - 1) * .27
                ax.bar(x, ys, .25, color=COL[p], label=NAME[p])
                for xx, y in zip(x, ys):
                    ax.text(xx, y, f'{y:.1f}', ha='center', va='bottom', fontsize=10, color=INK2)
            ax.set_xticks(range(len(fleets)), [f'{n} AGVs' for n in fleets])
            ax.set_title(t, loc='left', fontsize=12)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper left', bbox_to_anchor=(.03, .91), ncol=3, frameon=False)
        fig.suptitle('Computation cost under equal load', x=.035, ha='left', fontsize=16, fontweight='bold')
        fig.text(.035, .005, 'Saturated, FIFO and RH pooled, 4 runs in parallel on a 16-core machine.', color=INK2, fontsize=10)
        fig.tight_layout(rect=(.02, .04, 1, .93))
        save(fig, 'fig7_compute' + tag)
    print('graphs written')


if __name__ == '__main__':
    main()
