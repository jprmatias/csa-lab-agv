#!/usr/bin/env python3
"""ACO Phase 2A offline benchmark: ACS vs Dijkstra on the WP03 graph. Single-threaded, light.

Writes validation/benchmark results to --out (default ~/projects/csa_lab2/results/diagnostics/aco_phase2a).
Dynamic-cost scenarios here are SYNTHETIC interface checks, not traffic models.
"""
import argparse
import json
import math
from pathlib import Path
import random
import statistics as st
import time

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # flat modules in scripts/

from aco_graph import NavGraph  # noqa: E402
from aco_routing import (AcoConfig, AdjustedCost, DistanceCost, TransitPolicy, TravelTimeCost,
                         checked_costs, dijkstra_reference, plan_route, validate_route)
from validate_aco_graph import FLOWS, REPRESENTATIVE

ROOT = Path(__file__).resolve().parents[4]


def station_node(g, station):
    for n in g.nodes:
        if n.service_point and (n.meta.get('station') == station or n.name == station.upper()):
            return n.name
    raise KeyError(station)


def flow_pairs(g):
    area = {}
    for n in g.nodes:
        if n.service_point:
            area.setdefault('Home' if n.kind == 'home' else n.meta['area'], []).append(n.name)
    pairs = []
    for label, sa, ta, _ in FLOWS:
        srcs = [x for k, v in area.items() if k != 'Home' for x in v] if sa == '*' else area[sa]
        pairs += [(label, a, b) for a in srcs for b in area[ta] if a != b]
    return pairs


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(xs):
    return {'n': len(xs), 'mean': st.fmean(xs), 'median': st.median(xs), 'p95': pct(xs, 0.95), 'max': max(xs)}


def timed_dijkstra(g, a, b, prov, reps=5):
    t0 = time.perf_counter()
    for _ in range(reps):
        out = dijkstra_reference(g, a, b, prov)
    return out, (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph', default=str(ROOT / 'layouts/wp03/aco_navigation_graph.geojson'))
    ap.add_argument('--out', default=str(Path.home() / 'projects/csa_lab2/results/diagnostics/aco_phase2a'))
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = NavGraph.from_geojson(args.graph)
    dist = DistanceCost()
    report = {'graph': args.graph, 'graph_generated_utc': g.header.get('generated_utc'),
              'default_config': AcoConfig().__dict__, 'transit_policy': 'forbid'}
    log = []

    def say(s=''):
        print(s, flush=True)
        log.append(s)

    # 1. Static distance, every factory-flow pair, one seed.
    pairs = flow_pairs(g)
    gaps, runs, its, invalid, notok, t_dij = [], [], [], 0, 0, []
    by_flow = {}
    for label, a, b in pairs:
        (d, _, _), td = timed_dijkstra(g, a, b, dist, reps=1)
        r = plan_route(g, a, b, dist, AcoConfig(seed=0, keep_history=False))
        if not r.ok:
            notok += 1
            continue
        if validate_route(g, r.node_ids, r.edge_ids, a, b, checked_costs(g, dist)):
            invalid += 1
        gap = r.total_cost / d - 1
        gaps.append(gap); runs.append(r.stats['runtime_s']); its.append(r.stats['iterations']); t_dij.append(td)
        by_flow.setdefault(label, []).append(gap)
    report['static_all_flows'] = {
        'pairs': len(pairs), 'not_ok': notok, 'invalid': invalid,
        'optimal_fraction': sum(x < 1e-9 for x in gaps) / len(gaps), 'gap': summary(gaps),
        'aco_runtime_s': summary(runs), 'dijkstra_runtime_s': summary(t_dij), 'iterations': summary(its),
        'by_flow': {k: {'pairs': len(v), 'optimal': sum(x < 1e-9 for x in v), 'max_gap': max(v)}
                    for k, v in by_flow.items()}}
    s = report['static_all_flows']
    say(f"[1] static distance, all {len(pairs)} flow pairs, seed 0: not_ok={notok} invalid={invalid} "
        f"optimal={s['optimal_fraction']:.1%} gap mean={s['gap']['mean']:.4%} max={s['gap']['max']:.3%}")
    say(f"    ACO runtime median {s['aco_runtime_s']['median']*1e3:.1f} ms p95 {s['aco_runtime_s']['p95']*1e3:.1f} ms;"
        f" Dijkstra median {s['dijkstra_runtime_s']['median']*1e3:.3f} ms; iterations median {s['iterations']['median']}")

    # 2. Representative pairs x seeds: repeatability and convergence.
    rep = []
    say(f"[2] representative pairs x {args.seeds} seeds")
    say(f"    {'pair':34s} {'dijkstra_m':>10s} {'aco_best':>9s} {'aco_worst':>9s} {'optimal':>8s} {'routes':>6s} "
        f"{'best_it':>7s} {'iters':>5s} {'ms':>5s}")
    for a_st, b_st in REPRESENTATIVE:
        a, b = station_node(g, a_st), station_node(g, b_st)
        d, dn, _ = dijkstra_reference(g, a, b, dist)
        rs = [plan_route(g, a, b, dist, AcoConfig(seed=k)) for k in range(args.seeds)]
        costs = [r.total_cost for r in rs]
        row = {'pair': f'{a_st}->{b_st}', 'start': a, 'goal': b, 'dijkstra_m': d, 'dijkstra_nodes': len(dn),
               'aco_best': min(costs), 'aco_worst': max(costs), 'optimal_runs': sum(c <= d + 1e-9 for c in costs),
               'distinct_routes': len({tuple(r.edge_ids) for r in rs}),
               'best_iteration_mean': st.fmean(r.stats['best_iteration'] for r in rs),
               'iterations_mean': st.fmean(r.stats['iterations'] for r in rs),
               'runtime_ms_mean': 1e3 * st.fmean(r.stats['runtime_s'] for r in rs),
               'failed_ant_fraction': sum(r.stats['ants_failed'] for r in rs) / sum(r.stats['ants_total'] for r in rs),
               'key_waypoints': len(rs[0].executor['key_waypoint_ids']),
               'history_seed0': rs[0].stats['history']}
        rep.append(row)
        say(f"    {row['pair']:34s} {d:10.2f} {row['aco_best']:9.2f} {row['aco_worst']:9.2f} "
            f"{row['optimal_runs']:>4d}/{args.seeds:<3d} {row['distinct_routes']:6d} {row['best_iteration_mean']:7.1f} "
            f"{row['iterations_mean']:5.1f} {row['runtime_ms_mean']:5.1f}")
    report['representative'] = rep

    # 3. One-factor-at-a-time sensitivity on a fixed sample (60 pairs x 2 seeds).
    sample = random.Random(7).sample(pairs, 60)
    ref = {(a, b): dijkstra_reference(g, a, b, dist)[0] for _, a, b in sample}
    variants = [{}, {'q0': 0.9}, {'q0': 0.0}, {'beta': 1.0}, {'beta': 4.0}, {'rho': 0.3}, {'xi': 0.0},
                {'n_ants': 5}, {'n_ants': 20}, {'heuristic': 'edge'}, {'patience': 15, 'max_iterations': 60}, {'tau0_mode': 'acs'},
                {'tau0_mode': 'acs', 'n_ants': 20}]
    sens = []
    say(f'[3] sensitivity (60 sampled flow pairs x 2 seeds; default {AcoConfig().__dict__})')
    for v in variants:
        gp, rt, it = [], [], []
        for _, a, b in sample:
            for seed in (0, 1):
                r = plan_route(g, a, b, dist, AcoConfig(seed=seed, keep_history=False, **v))
                gp.append(r.total_cost / ref[(a, b)] - 1 if r.ok else math.inf)
                rt.append(r.stats['runtime_s']); it.append(r.stats['iterations'])
        row = {'variant': v or 'default', 'optimal_fraction': sum(x < 1e-9 for x in gp) / len(gp),
               'gap_mean': st.fmean(gp), 'gap_max': max(gp), 'runtime_ms_mean': 1e3 * st.fmean(rt),
               'iterations_mean': st.fmean(it)}
        sens.append(row)
        say(f"    {str(v or 'default'):42s} optimal {row['optimal_fraction']:6.1%} gap mean {row['gap_mean']:.4%} "
            f"max {row['gap_max']:7.3%} iters {row['iterations_mean']:5.1f} {row['runtime_ms_mean']:5.1f} ms")
    report['sensitivity'] = sens

    # 4. SYNTHETIC dynamic costs (interface check, not a traffic model). Base: nominal time (s).
    base = TravelTimeCost()
    n = len(g.edges)
    south = np.array([str(e.meta.get('from', '')).startswith('S_') and str(e.meta.get('to', '')).startswith('S_')
                      for e in g.edges])
    scen = {}
    say('[4] SYNTHETIC dynamic-cost scenarios (base: nominal_time_s; values are invented for the interface test)')
    say(f"    {'scenario':24s} {'pair':30s} {'static_route_s':>14s} {'dijkstra_dyn_s':>14s} {'aco_dyn_s':>9s} "
        f"{'aco=dij':>7s} {'rerouted':>8s}")
    for a_st, b_st in REPRESENTATIVE[:10]:
        a, b = station_node(g, a_st), station_node(g, b_st)
        _, _, se = dijkstra_reference(g, a, b, base)
        static_closed = np.zeros(n, dtype=bool)
        mid = se[len(se) // 2]
        for i in g.corridor_edges([mid]):
            static_closed[i] = True
        goal_closed = np.zeros(n, dtype=bool)
        for i in g.corridor_edges([se[-1]]):
            goal_closed[i] = True
        providers = {
            'S1 south-aisle +4 s/edge': AdjustedCost(base, penalty=np.where(south, 4.0, 0.0),
                                                     label='synthetic_south_aisle_penalty', synthetic=True),
            'S2 corridor closed': AdjustedCost(base, closed=static_closed, label='synthetic_closure', synthetic=True),
            'S3 goal access closed': AdjustedCost(base, closed=goal_closed, label='synthetic_goal_closed',
                                                  synthetic=True),
        }
        for name, prov in providers.items():
            c = checked_costs(g, prov)
            static_on_dyn = sum(c[g.edge_index[e]] for e in se)
            d, _, de = dijkstra_reference(g, a, b, prov)
            r = plan_route(g, a, b, prov, AcoConfig(seed=0, keep_history=False))
            row = {'pair': f'{a_st}->{b_st}', 'static_route_cost_s': static_on_dyn if math.isfinite(static_on_dyn) else None,
                   'dijkstra_dynamic_s': d if math.isfinite(d) else None, 'aco_status': r.status,
                   'aco_dynamic_s': r.total_cost if r.ok else None,
                   'aco_equals_dijkstra': (r.ok and abs(r.total_cost - d) < 1e-9) or (not r.ok and not math.isfinite(d)),
                   'rerouted': r.ok and r.edge_ids != se,
                   'uses_closed_edge': r.ok and any(not math.isfinite(c[g.edge_index[e]]) for e in r.edge_ids)}
            scen.setdefault(name, []).append(row)
            fmt = lambda x: f'{x:.1f}' if x is not None else ('blocked' if x is None else '')
            say(f"    {name:24s} {row['pair']:30s} {fmt(row['static_route_cost_s']):>14s} "
                f"{fmt(row['dijkstra_dynamic_s']) if row['dijkstra_dynamic_s'] is not None else 'unreach':>14s} "
                f"{fmt(row['aco_dynamic_s']) if r.ok else r.status:>9s} {str(row['aco_equals_dijkstra']):>7s} "
                f"{str(row['rerouted']):>8s}")
    report['synthetic_dynamic'] = scen
    agg = [x for v in scen.values() for x in v]
    say(f"    -> {len(agg)} runs: ACO == Dijkstra-with-same-costs in {sum(x['aco_equals_dijkstra'] for x in agg)}, "
        f"closed edge used in {sum(x['uses_closed_edge'] for x in agg)}")

    # 4b. All flow pairs under the SYNTHETIC south-aisle penalty, 2 seeds, vs Dijkstra with the same costs.
    s1 = AdjustedCost(base, penalty=np.where(south, 4.0, 0.0), label='synthetic_south_aisle_penalty', synthetic=True)
    gp, conc = [], []
    for _, a, b in pairs:
        d = dijkstra_reference(g, a, b, s1)[0]
        for seed in (0, 1):
            r = plan_route(g, a, b, s1, AcoConfig(seed=seed))
            gp.append(r.total_cost / d - 1)
            tail = [x['iteration_mean'] / x['best_so_far'] for x in r.stats['history'][-5:] if x['iteration_mean']]
            conc.append(st.fmean(tail))
    report['synthetic_all_flows'] = {'runs': len(gp), 'optimal_fraction': sum(x < 1e-9 for x in gp) / len(gp),
                                     'gap': summary(gp), 'over_1pct': sum(x > 0.01 for x in gp),
                                     'final_iteration_mean_over_best_median': st.median(conc)}
    z = report['synthetic_all_flows']
    say(f"[4b] SYNTHETIC south-aisle penalty, all {len(pairs)} flow pairs x 2 seeds: optimal "
        f"{z['optimal_fraction']:.2%}, gap mean {z['gap']['mean']:.4%} p95 {z['gap']['p95']:.3%} max "
        f"{z['gap']['max']:.2%}, runs >1% gap {z['over_1pct']}; colony mean/best at stop (median) "
        f"{z['final_iteration_mean_over_best_median']:.2f}")

    # 5. Transit policy comparison over all flow pairs (Dijkstra, exact).
    diff = {'allow_shorter_than_forbid': 0, 'max_ratio': 1.0, 'transits_when_allowed': 0}
    for _, a, b in pairs:
        f, _, _ = dijkstra_reference(g, a, b, dist, TransitPolicy('forbid'))
        al, an, _ = dijkstra_reference(g, a, b, dist, TransitPolicy('allow'))
        if al < f - 1e-9:
            diff['allow_shorter_than_forbid'] += 1
            diff['max_ratio'] = max(diff['max_ratio'], f / al)
        if any(g.node(x).service_point for x in an[1:-1]):
            diff['transits_when_allowed'] += 1
    report['transit_policy_effect'] = diff
    say(f"[5] transit policy over {len(pairs)} flow pairs: allow-shorter {diff['allow_shorter_than_forbid']}, "
        f"max forbid/allow ratio {diff['max_ratio']:.3f}, allow-routes transiting a station "
        f"{diff['transits_when_allowed']}")

    (out / 'aco_benchmark.json').write_text(json.dumps(report, indent=1, default=float))
    (out / 'aco_benchmark_console.txt').write_text('\n'.join(log) + '\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for row in rep[::3]:
            h = row['history_seed0']
            ax.plot([x['iteration'] for x in h], [x['best_so_far'] / row['dijkstra_m'] for x in h], label=row['pair'])
            ax.plot([x['iteration'] for x in h], [x['iteration_mean'] / row['dijkstra_m'] for x in h], ':',
                    color=ax.lines[-1].get_color())
        ax.axhline(1.0, color='k', lw=0.8)
        ax.set_xlabel('iteration'); ax.set_ylabel('cost / Dijkstra optimum')
        ax.set_title('ACS convergence, seed 0 (solid best-so-far, dotted iteration mean)', fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / 'aco_convergence.png', dpi=110)
    except Exception as exc:  # plotting is optional
        say(f'plot skipped: {exc}')
    say(f'wrote {out}')


if __name__ == '__main__':
    main()
