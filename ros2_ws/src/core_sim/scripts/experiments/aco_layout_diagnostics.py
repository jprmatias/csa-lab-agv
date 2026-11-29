#!/usr/bin/env python3
"""Stage-1 diagnostics for the ACO / layout investigation (CSA_ACO_LAYOUT_OPTIMIZATION_REPORT.md).

Runs instrumented headless simulations (the SAME flags as experiments/fleet_scalability.py) and samples the fleet once
per simulated second:

  * every AGV held by the LCR (mode in STOPPED_MODES): position, nearest graph node (kind / area / name), whether the
    hold is AT a node zone (<= 0.6 m from a node) or INSIDE a corridor segment, the free width of the corridor there,
    the peer named by the LCR record and the relation to it (peer docking / crossing-merging / head-on in the same
    corridor / opposing headings / following);
  * per graph node: held robot-seconds (heatmap) and per undirected corridor: held robot-seconds.

Output per run: diag.json; aggregate: diagnostics_summary.json + .md in --out.

  python experiments/aco_layout_diagnostics.py --fleets 15 20 --modes SAT DYN --configs fifo_dca fifo_aco2b \
      --seeds 1 2 --jobs 14 --out ~/projects/csa_lab2/results/aco_layout/diagnostics
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fleet_scalability as fs  # noqa: E402

NODE_ZONE_M = 0.6
DOCK = ('ENTER', 'EXIT', 'SETTLE', 'RETREAT_BAY', 'ESCAPE')


def relation(a, b, sm, a_edge, b_edge):
    """Classify the relation of held robot a to peer b (both engine AGV objects)."""
    if b.phase in DOCK:
        return 'peer_docking'
    if b.inside or (b.phase != 'ROUTE' and not b.goal_active):
        return 'peer_stationary'
    ha, hb = a.body.yaw, b.body.yaw
    d = abs(math.degrees(math.remainder(ha - hb, math.tau)))
    same_corr = a_edge is not None and b_edge is not None and sm.corr[a_edge] == sm.corr[b_edge]
    if d >= 150:
        return 'head_on_same_corridor' if same_corr else 'opposing'
    if d <= 30:
        return 'following'
    return 'crossing_merging'


def current_edge(sim, a):
    """Index of the graph edge the robot is currently traversing (from its route index), or None."""
    if a.edge_id is None:
        return None
    return sim.layout.graph.edge_index.get(a.edge_id)


def run_one(job, out_root):
    mode, n, seed, config = job
    d = Path(out_root) / mode / f'n{n:02d}' / f'seed_{seed}' / config
    if (d / 'diag.json').is_file():
        return d
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), '--one', mode, str(n), str(seed), config, '--out', str(d)]
    env = dict(os.environ, PYTHONHASHSEED='0')
    with open(d / 'stdout.log', 'w') as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    (d / 'exit_code.txt').write_text(str(rc))
    return d


def one(mode, n, seed, config, out):
    from csa2d.cli import parse_config
    from csa2d.engine import Simulation
    from csa2d.metrics import summarise
    from csa2d.temporal import static_model
    import conflict_resolution as cr
    argv = fs.command(mode, n, seed, config, fs.WIP_DEFAULT, str(out))[2:]
    argv = [a for i, a in enumerate(argv) if not (a == '--out-dir' or (i and argv[i - 1] == '--out-dir'))]
    _, cfg, _ = parse_config(argv)
    sim = Simulation(cfg)
    g = sim.layout.graph
    geo = sim.layout.geo
    sm = static_model(g, 1.0)
    xy = [nd.xy for nd in g.nodes]
    node_hold = Counter()
    corr_hold = Counter()
    rel = Counter()
    where = Counter()
    kind = Counter()
    area = Counter()
    width = Counter()
    rpos = Counter()
    rpos_rel = Counter()
    samples = held_total = 0
    next_t = 1.0
    window = cfg.production_duration or 1800.0
    while not sim.finished:
        sim.step()
        if sim.t + 1e-9 < next_t:
            continue
        next_t += 1.0
        if sim.t > window:
            continue                                   # production window only
        samples += 1
        for name, a in sim.agvs.items():
            rec = sim.lcr.arb.rec.get(name) if sim.lcr else None
            if rec is None or rec.mode not in cr.STOPPED_MODES:
                continue
            held_total += 1
            x, y = a.body.x, a.body.y
            i = min(range(len(xy)), key=lambda k: (xy[k][0] - x) ** 2 + (xy[k][1] - y) ** 2)
            dist = math.dist(xy[i], (x, y))
            nd = g.nodes[i]
            at_node = dist <= NODE_ZONE_M
            where['node_zone' if at_node else 'corridor_segment'] += 1
            kind[nd.kind] += 1
            area[nd.meta.get('area') or nd.kind] += 1
            node_hold[nd.name] += 1
            ea = current_edge(sim, a)
            if ea is not None:
                corr_hold[sm.corridor_name[sm.corr[ea]]] += 1
            if not at_node:
                yaw = a.body.yaw
                w = geo.free_width(x, y, yaw, cap=6.0)      # perpendicular to the heading
                width['<1.8' if w < 1.8 else '1.8-2.7' if w < 2.7 else '2.7-3.6' if w < 3.6 else '>=3.6'] += 1
            # where on its OWN route: departure (first 2 nodes), goal approach (last 3 nodes) or transit
            names = list(a.route_nodes or ())
            if nd.name in names[-3:]:
                pos = 'goal_approach'
            elif nd.name in names[:2]:
                pos = 'departure'
            elif nd.name in names:
                pos = 'transit'
            else:
                pos = 'off_route'
            rpos[pos] += 1
            peer = sim.agvs.get(rec.peer) if rec.peer else None
            r = 'no_peer_named' if peer is None else relation(a, peer, sm, ea, current_edge(sim, peer))
            rel[r] += 1
            rpos_rel[f'{pos}:{r}'] += 1
    m = summarise(sim)
    res = {'mode': mode, 'agvs': n, 'seed': seed, 'config': config, 'outcome': m['run']['outcome'],
           'samples': samples, 'held_robot_s': held_total, 'where': dict(where), 'node_kind': dict(kind),
           'area': dict(area), 'relation': dict(rel), 'route_position': dict(rpos),
           'route_position_relation': dict(rpos_rel), 'corridor_width_at_hold': dict(width),
           'node_hold_s': dict(node_hold.most_common()), 'corridor_hold_s': dict(corr_hold.most_common()),
           'collisions': m['traffic']['collision_count']}
    (Path(out) / 'diag.json').write_text(json.dumps(res, indent=1))
    return 0


def summary(root):
    root = Path(root)
    runs = [json.loads(p.read_text()) for p in sorted(root.glob('*/n*/seed_*/*/diag.json'))]
    tot = defaultdict(Counter)
    for r in runs:
        for k in ('where', 'node_kind', 'area', 'relation', 'route_position', 'route_position_relation',
                  'corridor_width_at_hold', 'node_hold_s', 'corridor_hold_s'):
            r.setdefault(k, {})
            tot[k].update(r[k])
    held = sum(r['held_robot_s'] for r in runs)
    out = {'runs': len(runs), 'held_robot_s': held, **{k: dict(v.most_common()) for k, v in tot.items()}}
    (root / 'diagnostics_summary.json').write_text(json.dumps(out, indent=1))
    lines = [f'# Stage-1 LCR hold diagnostics ({len(runs)} runs, {held} held robot-seconds in the window)', '']
    for k in ('where', 'route_position', 'relation', 'route_position_relation', 'node_kind', 'area',
              'corridor_width_at_hold'):
        c = tot[k]
        s = sum(c.values()) or 1
        lines += [f'## {k}', '', '| class | held robot-s | share |', '|---|---|---|']
        lines += [f'| {a} | {b} | {100 * b / s:.1f}% |' for a, b in c.most_common()]
        lines.append('')
    for k, top in (('node_hold_s', 20), ('corridor_hold_s', 15)):
        c = tot[k]
        s = sum(c.values()) or 1
        lines += [f'## {k} (top {top})', '', '| location | held robot-s | share |', '|---|---|---|']
        lines += [f'| {a} | {b} | {100 * b / s:.1f}% |' for a, b in c.most_common(top)]
        lines.append('')
    (root / 'diagnostics_summary.md').write_text('\n'.join(lines))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--one', nargs=4, metavar=('MODE', 'N', 'SEED', 'CONFIG'))
    ap.add_argument('--fleets', nargs='+', type=int, default=[15, 20])
    ap.add_argument('--modes', nargs='+', default=['SAT', 'DYN'])
    ap.add_argument('--configs', nargs='+', default=['fifo_dca', 'fifo_aco2b'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2])
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--out', type=Path, default=fs.stats.RESULTS / 'aco_layout' / 'diagnostics')
    args = ap.parse_args(argv)
    if args.one:
        mode, n, seed, config = args.one
        return one(mode, int(n), int(seed), config, args.out)
    jobs = [(m, n, s, c) for m in args.modes for n in args.fleets for s in args.seeds for c in args.configs]
    with ThreadPoolExecutor(args.jobs) as ex:
        for d in ex.map(lambda j: run_one(j, args.out), jobs):
            print(d, (d / 'exit_code.txt').read_text() if (d / 'exit_code.txt').is_file() else 'cached', flush=True)
    summary(args.out)
    print((args.out / 'diagnostics_summary.md').read_text())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
