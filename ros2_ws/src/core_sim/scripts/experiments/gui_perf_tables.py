#!/usr/bin/env python3
"""Before / after tables for the GUI performance report from results/gui_perf/*.json (written by gui_profile.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[5] / 'results' / 'gui_perf'


def load(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else []


def key(r):
    return (r['agvs'], r['speed'], r['view'])


def pair_table(before, after, title):
    b = {key(r): r for r in before}
    rows = [f'#### {title}', '',
            '| AGVs | req. speed | view | FPS before → after | frame p95 ms | frame p99 ms | frame max ms | '
            'achieved speed (sim s / wall s) | draw ms/frame | CPU |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for r in after:
        o = b.get(key(r))
        if o is None:
            continue
        rows.append(
            f"| {r['agvs']} | {r['speed']}× | {r['view']} | {o['fps']} → **{r['fps']}** | "
            f"{o['frame_ms_p95']} → {r['frame_ms_p95']} | {o['frame_ms_p99']} → {r['frame_ms_p99']} | "
            f"{o['frame_ms_max']} → {r['frame_ms_max']} | {o['sim_s_per_wall_s']} → **{r['sim_s_per_wall_s']}** | "
            f"{o['ms_per_frame']['draw']:.2f} → {r['ms_per_frame']['draw']:.2f} | "
            f"{o['cpu_util']:.0%} → {r['cpu_util']:.0%} |")
    return '\n'.join(rows)


def step_table(rows_, title):
    out = [f'#### {title}', '', '| AGVs | req. speed | engine step p50 / p99 / max ms | steps > 16 ms (s of wall time) | '
           'largest engine parts (ms per frame) |', '|---|---|---|---|---|']
    for r in rows_:
        if r['view'] != 'normal':
            continue
        top = sorted(r['engine_ms_per_frame'].items(), key=lambda kv: -kv[1])[:3]
        out.append(f"| {r['agvs']} | {r['speed']}× | {r['step_ms_p50']} / {r['step_ms_p99']} / {r['step_ms_max']} | "
                   f"{r['steps_over_16ms']} ({r['step_s_over_16ms']}) | "
                   + ', '.join(f'{k} {v:.1f}' for k, v in top) + ' |')
    return '\n'.join(out)


def views_table(rows_, title):
    out = [f'#### {title}', '', '| AGVs | req. speed | view | FPS | frame p95 / max ms | achieved speed | draw ms | '
           'sidebar build ms (total) | overlay build ms (total) | RSS MB |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows_:
        m = r['ms_per_frame']
        out.append(f"| {r['agvs']} | {r['speed']}× | {r['view']} | {r['fps']} | {r['frame_ms_p95']} / {r['frame_ms_max']}"
                   f" | {r['sim_s_per_wall_s']} | {m['draw']:.2f} | "
                   f"{m.get('app.sidebar_build', 0) * r['frames']:.0f} | {m.get('app.overlay_build', 0) * r['frames']:.0f}"
                   f" | {r['rss_mb_end']} |")
    return '\n'.join(out)


def main():
    parts = [
        pair_table(load('before_dummy_aco_2b_rolling_horizon.json'), load('after_dummy_aco_2b_rolling_horizon.json'),
                   'ACO 2B + Rolling Horizon, LCR v6 + D1 (SDL dummy display)'),
        pair_table(load('before_dummy_dijkstra_ca_core_fifo.json'), load('after_dummy_dijkstra_ca_core_fifo.json'),
                   'Dijkstra CA + FIFO, LCR v6 + D1 (SDL dummy display)'),
        pair_table(load('before_real_real_dijkstra_ca_core_fifo.json'), load('after_real_real_dijkstra_ca_core_fifo.json'),
                   'Dijkstra CA + FIFO on the real WSLg display'),
        pair_table(load('before_real_real_aco_2b_rolling_horizon.json'), load('after_real_real_aco_2b_rolling_horizon.json'),
                   'ACO 2B + Rolling Horizon on the real WSLg display'),
        step_table(load('before_dummy_aco_2b_rolling_horizon.json'), 'Engine step latency, ACO 2B + RH (before run)'),
        step_table(load('before_dummy_dijkstra_ca_core_fifo.json'), 'Engine step latency, Dijkstra CA + FIFO (before run)'),
        views_table(load('after_views_dummy_dijkstra_ca_core_fifo.json') + load('after_views_dummy_aco_2b_rolling_horizon.json'),
                    'New dashboard views (after)'),
    ]
    text = '\n\n'.join(parts)
    (OUT / 'tables.md').write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
