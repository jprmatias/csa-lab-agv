#!/usr/bin/env python3
"""Offline validation of the WP03 ACO navigation graph (ACO Phase 1). No ROS, no Gazebo.

Checks (numbering follows ACO_PHASE1_NAVIGATION_GRAPH.md section 7):
  V01 edge endpoints / geometry          V08 costs nonnegative and geometric
  V02 node coordinates / frame / free    V09 route alternatives
  V03 edges vs occupied / unknown cells  V10 duplicates, uint16 ids, disconnected parts
  V04 clearance vs robot + CM boxes      V11 Route Server format (types, ids, geometry)
  V05 station access mapping + heading   V12 no edge enters a docking bay
  V06 required factory movements         V13 configuration / map drift vs graph header
  V07 directed connectivity              V14 spawns and test goals attach to the graph
Reports: Dijkstra reference routes, corridor-disjoint alternatives, corridor usage, bridges and
cut vertices, detour ratio against a free-space geodesic on the map.

Usage (from ros2_ws/):
  python3 -B src/core_sim/scripts/validate_aco_graph.py [--out-dir ../results/diagnostics/aco_phase1] [--no-plots]
Exit code 0 when no check FAILs (WARN does not fail).
"""

import argparse
import heapq
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_graph import (INF, MapGeometry, NavGraph, clearance_class, md5, robot_model,  # noqa: E402
                       strongly_connected_components, undirected_bridges_and_cuts)

AREAS = ('Warehouse', 'Assembly', 'Quality', 'Rework', 'Rejected', 'Dispatch', 'Home')
FLOWS = [  # (label, source area, target area, category)
    ('Warehouse->Assembly', 'Warehouse', 'Assembly', 'production'),
    ('Assembly->Quality', 'Assembly', 'Quality', 'production'),
    ('Quality->Dispatch', 'Quality', 'Dispatch', 'production'),
    ('Quality->Rework', 'Quality', 'Rework', 'production'),
    ('Rework->Quality', 'Rework', 'Quality', 'production'),
    ('Quality->Rejected', 'Quality', 'Rejected', 'production'),
    ('Dispatch->Warehouse', 'Dispatch', 'Warehouse', 'empty_return'),
    ('Rejected->Warehouse', 'Rejected', 'Warehouse', 'empty_return'),
    ('Assembly->Warehouse', 'Assembly', 'Warehouse', 'empty_return'),
    ('Any station->Home', '*', 'Home', 'park'),
    ('Home->Warehouse', 'Home', 'Warehouse', 'park'),
]
REPRESENTATIVE = [
    ('Warehouse_04', 'Assembly_03'), ('Warehouse_02', 'Assembly_08'), ('Assembly_03', 'Quality_04'),
    ('Assembly_08', 'Quality_08'), ('Quality_03', 'Dispatch_03'), ('Quality_05', 'Rework_03'),
    ('Rework_03', 'Quality_02'), ('Quality_06', 'Rejected_03'), ('Dispatch_03', 'Warehouse_04'),
    ('Rejected_03', 'Warehouse_06'), ('Assembly_05', 'Home_06'), ('Home_02', 'Warehouse_01'),
]


class Results:
    def __init__(self):
        self.checks = []

    def add(self, cid, title, status, details=None, **data):
        self.checks.append({'id': cid, 'title': title, 'status': status,
                            'details': details or [], **data})

    @property
    def failed(self):
        return [c for c in self.checks if c['status'] == 'FAIL']


def _seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _scalar_only(value, path, bad):
    if isinstance(value, dict):
        for k, v in value.items():
            _scalar_only(v, f'{path}.{k}', bad)
    elif value is None or isinstance(value, list):
        bad.append(path)


# ------------------------------------------------------------------------------------------------
# Structural / format checks on the raw GeoJSON (before NavGraph, which would hide duplicates)
# ------------------------------------------------------------------------------------------------
def check_structure(data, res):
    feats = data.get('features', [])
    nodes = [f for f in feats if f.get('geometry', {}).get('type') == 'Point']
    edges = [f for f in feats if f.get('geometry', {}).get('type') == 'MultiLineString']
    other = [f for f in feats if f not in nodes and f not in edges]
    nid = Counter(f['properties'].get('id') for f in nodes)
    eid = Counter(f['properties'].get('id') for f in edges)
    names = Counter(f['properties'].get('metadata', {}).get('name') for f in nodes)
    det = []
    det += [f'duplicate node id {k}' for k, v in nid.items() if v > 1]
    det += [f'duplicate edge id {k}' for k, v in eid.items() if v > 1]
    det += [f'duplicate node name {k}' for k, v in names.items() if v > 1 or k is None]
    det += [f'id {k} used by a node and an edge' for k in set(nid) & set(eid)]
    det += [f'id {k} outside uint16' for k in list(nid) + list(eid)
            if not isinstance(k, int) or not 0 <= k <= 65535]
    pairs = Counter((f['properties']['startid'], f['properties']['endid']) for f in edges)
    det += [f'parallel duplicate edge {k}' for k, v in pairs.items() if v > 1]
    det += [f'self-loop edge {f["properties"]["id"]}' for f in edges
            if f['properties']['startid'] == f['properties']['endid']]
    det += [f'unsupported feature geometry {f.get("geometry", {}).get("type")}' for f in other]
    res.add('V10', 'Duplicate ids/names, uint16 range, parallel edges, self-loops',
            'FAIL' if det else 'PASS', det, nodes=len(nodes), directed_edges=len(edges))

    det = []
    for f in nodes:
        p = f['properties']
        if p.get('frame', 'map') != 'map':
            det.append(f'node {p["id"]} frame {p.get("frame")}')
        bad = []
        _scalar_only(p.get('metadata', {}), f'node {p["id"]}', bad)
        det += [f'{b}: list/null metadata value' for b in bad]
    for f in edges:
        p = f['properties']
        for key in ('id', 'startid', 'endid'):
            if not isinstance(p.get(key), int):
                det.append(f'edge {p.get("id")} {key} not an integer')
        if not isinstance(p.get('cost', 0.0), (int, float)) or not isinstance(p.get('overridable', True), bool):
            det.append(f'edge {p.get("id")} cost/overridable types')
        bad = []
        _scalar_only(p.get('metadata', {}), f'edge {p["id"]}', bad)
        det += [f'{b}: list/null metadata value' for b in bad]
    res.add('V11', 'Nav2 Route Server GeoJSON format (Point nodes, MultiLineString directed edges, scalar metadata)',
            'FAIL' if det else 'PASS', det)
    return not res.failed


# ------------------------------------------------------------------------------------------------
def check_geometry(graph, geo, model, stations, res):
    # V01 edge endpoints and geometry coordinates
    det = []
    for e in graph.edges:
        if e.start not in graph.node_index or e.end not in graph.node_index:
            det.append(f'edge {e.id}: unknown endpoint {e.start}->{e.end}')
            continue
        coords = graph.raw_edge_coords.get(e.id)
        if coords is not None:
            a, b = graph.node(e.start).xy, graph.node(e.end).xy
            if (len(coords) != 2 or math.dist(coords[0], a) > 1e-6 or math.dist(coords[-1], b) > 1e-6):
                det.append(f'edge {e.id}: geometry does not match its start/end nodes')
    res.add('V01', 'Every edge references valid nodes and its geometry matches them',
            'FAIL' if det else 'PASS', det)

    # V02 node coordinates
    det, warn = [], []
    for n in graph.nodes:
        if not (math.isfinite(n.x) and math.isfinite(n.y)):
            det.append(f'{n.name}: non-finite coordinates')
        elif not geo.inside(n.x, n.y) or not geo.is_free(n.x, n.y):
            det.append(f'{n.name}: ({n.x}, {n.y}) not in a free map cell')
        elif clearance_class(geo.clearance(n.x, n.y), model) in ('infeasible', 'tight'):
            det.append(f'{n.name}: clearance {geo.clearance(n.x, n.y):.3f} m too small to rotate in place')
    near = []
    for i, a in enumerate(graph.nodes):
        for b in graph.nodes[i + 1:]:
            d = math.dist(a.xy, b.xy)
            if d < 0.30:
                near.append(f'{a.name}/{b.name} {d:.3f} m')
    warn += [f'nodes closer than 0.30 m: {x}' for x in near]
    res.add('V02', 'Node coordinates finite, inside the map, in free cells, room to rotate (map frame)',
            'FAIL' if det else ('WARN' if warn else 'PASS'), det + warn,
            min_node_clearance_m=round(min(geo.clearance(n.x, n.y) for n in graph.nodes), 3))

    # V03/V04 per-corridor static profile (recomputed from the map, never trusted from the file)
    profiles = {}
    det3, det4, warn4 = [], [], []
    for e in graph.edges:
        c = e.meta.get('corridor', e.id)
        if c in profiles or e.start not in graph.node_index or e.end not in graph.node_index:
            continue
        p = geo.segment_profile(graph.node(e.start).xy, graph.node(e.end).xy, model)
        p['class'] = clearance_class(p['min_clearance_m'], model)
        p['edge'] = e
        profiles[c] = p
        tag = f'{c} {e.meta.get("from", e.start)}<->{e.meta.get("to", e.end)}'
        if p['blocked_samples']:
            det3.append(f'{tag}: crosses {p["blocked_samples"]} occupied/unknown samples')
        if p['class'] == 'infeasible':
            det4.append(f'{tag}: min clearance {p["min_clearance_m"]:.3f} m <= inscribed radius + 1 cell')
        if p['min_physical_clearance_m'] < model['hull_circumradius_m'] and not p['blocked_samples']:
            det4.append(f'{tag}: physical clearance {p["min_physical_clearance_m"]:.3f} m < hull circumradius')
        if p['cm_stop_static_hits']:
            det4.append(f'{tag}: static obstacle inside the CM stop box on {p["cm_stop_static_hits"]} samples')
        if p['class'] == 'tight':
            warn4.append(f'{tag}: tight clearance {p["min_clearance_m"]:.3f} m (CM-sensitive)')
        stored = e.meta.get('min_clearance_m')
        if stored is not None and abs(stored - p['min_clearance_m']) > 0.006:
            det4.append(f'{tag}: stored clearance {stored} differs from map ({p["min_clearance_m"]:.3f})')
    res.add('V03', 'No edge crosses occupied or unknown (off-floor) cells', 'FAIL' if det3 else 'PASS', det3)
    classes = Counter(p['class'] for p in profiles.values())
    res.add('V04', 'Clearance vs costmap inscribed radius, hull, Collision Monitor stop box',
            'FAIL' if det4 else ('WARN' if warn4 else 'PASS'), det4 + warn4,
            clearance_classes=dict(classes),
            min_corridor_clearance_m=round(min(p['min_clearance_m'] for p in profiles.values()), 3),
            corridors_with_cm_slow_static=sum(1 for p in profiles.values() if p['cm_slow_static_hits']))

    # V05 station access
    det, warn = [], []
    by_station = defaultdict(list)
    for n in graph.nodes:
        if n.meta.get('station'):
            by_station[n.meta['station']].append(n)
    for name, st in stations.items():
        found = by_station.get(name, [])
        if len(found) != 1:
            det.append(f'{name}: {len(found)} access nodes')
            continue
        n = found[0]
        ref = st.get('approach', st)
        if math.dist(n.xy, (ref['x'], ref['y'])) > 1e-6 or abs(math.remainder(n.meta['goal_yaw'] - ref['yaw'], math.tau)) > 1e-6:
            det.append(f'{name}: access node is not the authoritative approach/home pose')
        idx = graph.node_index[n.id]
        incoming = [e for e in graph.edges if e.end == n.id and e.start in graph.node_index]
        outgoing = list(graph.out_edges(idx))
        if not incoming or not outgoing:
            det.append(f'{name}: access node lacks incoming or outgoing edges')
        best = min((abs(math.remainder(math.atan2(n.y - graph.node(e.start).y, n.x - graph.node(e.start).x)
                                       - n.meta['goal_yaw'], math.tau)) for e in incoming), default=INF)
        if 'approach' in st and best > 0.05:
            det.append(f'{name}: no incoming edge aligned with the dock axis (best {best:.3f} rad)')
        if 'approach' not in st and best > 0.05:
            warn.append(f'{name}: home pose reached only with a rotation of {best:.2f} rad')
    extra = [k for k in by_station if k not in stations]
    det += [f'{k}: access node for a station not in docks.yaml' for k in extra]
    res.add('V05', 'Every station/home has exactly one access node at its authoritative pose, connected, '
            'with an arrival edge aligned with the dock axis', 'FAIL' if det else ('WARN' if warn else 'PASS'),
            det + warn, stations=len(stations))

    # V12 no edge enters a docking bay (mouth..rear rectangle grown by the costmap radius)
    det = []
    r = model['costmap_robot_radius_m']
    for name, st in stations.items():
        if 'approach' not in st:
            continue
        yaw = st['yaw']
        c, s = math.cos(yaw), math.sin(yaw)
        mouth, rear = st['mouth'], st['rear']
        d0 = (mouth['x'] - st['x']) * c + (mouth['y'] - st['y']) * s
        d1 = (rear['x'] - st['x']) * c + (rear['y'] - st['y']) * s
        lo, hi = min(d0, d1) - r, max(d0, d1) + r
        half = st['width'] / 2 + r
        for cid, p in profiles.items():
            e = p['edge']
            a, b = graph.node(e.start).xy, graph.node(e.end).xy
            n = max(1, math.ceil(math.dist(a, b) / 0.025))
            for i in range(n + 1):
                x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
                along = (x - st['x']) * c + (y - st['y']) * s
                lat = -(x - st['x']) * s + (y - st['y']) * c
                if lo <= along <= hi and abs(lat) <= half:
                    det.append(f'{cid} enters the bay envelope of {name}')
                    break
    res.add('V12', 'No graph edge enters a docking bay (bays are reached only by the docking maneuver)',
            'FAIL' if det else 'PASS', det)
    return profiles


def check_costs(graph, model, header, res):
    det = []
    v = header.get('design', {}).get('v_nominal_mps', 0.5)
    for e in graph.edges:
        a, b = graph.node(e.start).xy, graph.node(e.end).xy
        length = math.dist(a, b)
        if not (math.isfinite(e.cost) and e.cost >= 0):
            det.append(f'edge {e.id}: cost {e.cost}')
        if length < 0.2:
            det.append(f'edge {e.id}: length {length:.3f} m (degenerate)')
        if abs(e.cost - length) > 1e-3 or abs(e.length - length) > 1e-3:
            det.append(f'edge {e.id}: cost/length {e.cost}/{e.length} vs geometry {length:.4f}')
        t = e.meta.get('nominal_time_s')
        if t is None or abs(t - length / v) > 1e-2:
            det.append(f'edge {e.id}: nominal_time_s {t} vs {length / v:.3f}')
    res.add('V08', 'Edge costs nonnegative, equal to geometric length; nominal time = length / v_nominal',
            'FAIL' if det else 'PASS', det, v_nominal_mps=v,
            total_corridor_length_m=round(sum(e.length for e in graph.edges) / 2, 2))


def check_connectivity(graph, res):
    det = []
    for e in graph.edges:
        rev = e.meta.get('reverse_edge_id')
        if rev is None or rev not in graph.edge_index:
            det.append(f'edge {e.id} {e.meta.get("from")}->{e.meta.get("to")}: no reverse edge (one-way)')
            continue
        r = graph.edges[graph.edge_index[rev]]
        if (r.start, r.end) != (e.end, e.start) or abs(r.cost - e.cost) > 1e-9:
            det.append(f'edge {e.id}: reverse edge {rev} does not mirror it')
    comps = strongly_connected_components(graph)
    if len(comps) != 1:
        sizes = sorted((len(c) for c in comps), reverse=True)
        small = [graph.nodes[i].name for c in comps if len(c) != sizes[0] for i in c][:20]
        det.append(f'{len(comps)} strongly connected components, sizes {sizes[:8]}; outside the largest: {small}')
    isolated = [n.name for i, n in enumerate(graph.nodes) if graph.offsets[i] == graph.offsets[i + 1]]
    det += [f'node without outgoing edges: {x}' for x in isolated]
    res.add('V07', 'Directed connectivity: every edge has its mirrored reverse, graph strongly connected',
            'FAIL' if det else 'PASS', det, strongly_connected_components=len(comps))


# ------------------------------------------------------------------------------------------------
def service_nodes(graph, area=None):
    out = [n for n in graph.nodes if n.service_point]
    if area and area != '*':
        out = [n for n in out if n.meta.get('area') == area]
    if area == '*':
        out = [n for n in out if n.meta.get('area') != 'Home']
    return sorted(out, key=lambda n: n.id)


def all_pairs(graph):
    dist, sources = {}, service_nodes(graph)
    for s in sources:
        d = graph.shortest_path(s.id)
        for t in sources:
            dist[(s.id, t.id)] = d[graph.node_index[t.id]]
    return dist


def corridor_disjoint_alternatives(graph, s, t, k=4):
    """Greedy corridor-disjoint routes (the mandatory access corridors at both ends are shared)."""
    routes, banned = [], set()
    for _ in range(k):
        cost, nodes, edges = graph.shortest_path(s, t, banned_edges=banned)
        if not nodes:
            break
        routes.append((cost, nodes, edges))
        interior = [e for e in edges if graph.edges[graph.edge_index[e]].meta.get('kind') not in
                    ('access', 'home_access', 'frontage_end')]
        if not interior:
            break
        banned |= graph.corridor_edges(interior)
    return routes


def check_flows(graph, res, dist):
    det, rows = [], []
    for label, src, dst, cat in FLOWS:
        S, T = service_nodes(graph, src), service_nodes(graph, dst)
        vals = []
        for s in S:
            for t in T:
                if s.id == t.id:
                    continue
                d = dist.get((s.id, t.id), INF)
                if not math.isfinite(d):
                    det.append(f'{label}: no route {s.name} -> {t.name}')
                vals.append(d)
        fin = [v for v in vals if math.isfinite(v)]
        rows.append({'flow': label, 'category': cat, 'pairs': len(vals), 'feasible': len(fin),
                     'min_m': round(min(fin), 2) if fin else None,
                     'mean_m': round(sum(fin) / len(fin), 2) if fin else None,
                     'max_m': round(max(fin), 2) if fin else None})
    res.add('V06', 'Required factory movements have feasible routes (all station pairs per flow)',
            'FAIL' if det else 'PASS', det[:30], flows=rows)
    return rows


def route_record(graph, s, t):
    alts = corridor_disjoint_alternatives(graph, s, t)
    if not alts:
        return {'from': s, 'to': t, 'feasible': False}
    best = alts[0]
    rec = {'from': s, 'to': t, 'feasible': True, 'cost_m': round(best[0], 3),
           'nodes': [graph.node(n).name for n in best[1]], 'node_ids': best[1], 'edge_ids': best[2],
           **{k: round(v, 3) if isinstance(v, float) else v for k, v in graph.route_geometry(best[1]).items()},
           'nominal_time_s': round(sum(graph.edges[graph.edge_index[e]].meta['nominal_time_s'] for e in best[2]), 2),
           'min_free_width_m': min(graph.edges[graph.edge_index[e]].meta.get('min_free_width_m', 0) for e in best[2]),
           'single_lane_corridors': sorted({graph.edges[graph.edge_index[e]].meta['corridor'] for e in best[2]
                                            if not graph.edges[graph.edge_index[e]].meta.get('two_way_passing', True)
                                            and graph.edges[graph.edge_index[e]].meta['kind'] not in
                                            ('access', 'home_access', 'frontage_end')}),
           'alternatives': []}
    for cost, nodes, edges in alts[1:]:
        rec['alternatives'].append({'cost_m': round(cost, 3), 'ratio': round(cost / best[0], 3),
                                    'nodes': [graph.node(n).name for n in nodes], 'node_ids': nodes})
    return rec


def check_alternatives(graph, res):
    recs, det, warn = [], [], []
    for s, t in REPRESENTATIVE:
        rec = route_record(graph, f'ACC_{s}' if not s.startswith('Home') else f'HOME_{s[-2:]}',
                           f'ACC_{t}' if not t.startswith('Home') else f'HOME_{t[-2:]}')
        recs.append(rec)
        if not rec['feasible']:
            det.append(f'{s}->{t}: infeasible')
        elif not rec['alternatives']:
            warn.append(f'{s}->{t}: no corridor-disjoint alternative')
        elif rec['alternatives'][0]['ratio'] > 1.6 and rec['single_lane_corridors']:
            warn.append(f'{s}->{t}: first alternative {rec["alternatives"][0]["ratio"]:.2f}x longer and the '
                        f'shortest route uses single-lane corridors {rec["single_lane_corridors"]}')
    # Fleet-wide: share of production pairs with a corridor-disjoint alternative within 1.3x / 1.6x.
    stats = Counter()
    for r in recs:
        stats['representative_alt_ratio_gt_1.6'] += bool(r['alternatives'] and r['alternatives'][0]['ratio'] > 1.6)
    for label, src, dst, cat in FLOWS:
        if cat != 'production':
            continue
        for s in service_nodes(graph, src):
            for t in service_nodes(graph, dst):
                alts = corridor_disjoint_alternatives(graph, s.id, t.id, k=2)
                stats['pairs'] += 1
                if len(alts) > 1:
                    r = alts[1][0] / alts[0][0]
                    stats['with_alternative'] += 1
                    stats["within_1.3x"] += int(r <= 1.3)
                    stats["within_1.6x"] += int(r <= 1.6)
    res.add('V09', 'Meaningful route alternatives (corridor-disjoint, apart from the mandatory access edges)',
            'FAIL' if det else ('WARN' if warn else 'PASS'), det + warn,
            production_pairs=dict(stats))
    return recs


# ------------------------------------------------------------------------------------------------
def usage_and_chokepoints(graph, res):
    usage, total = Counter(), 0
    for label, src, dst, cat in FLOWS:
        for s in service_nodes(graph, src):
            for t in service_nodes(graph, dst):
                if s.id == t.id:
                    continue
                _, _, edges = graph.shortest_path(s.id, t.id)
                total += 1
                for c in {graph.edges[graph.edge_index[e]].meta['corridor'] for e in edges}:
                    usage[c] += 1
    corr = {}
    for e in graph.edges:
        corr.setdefault(e.meta['corridor'], e)
    top = [{'corridor': c, 'from': corr[c].meta['from'], 'to': corr[c].meta['to'], 'kind': corr[c].meta['kind'],
            'share': round(n / total, 3), 'free_width_m': corr[c].meta.get('min_free_width_m'),
            'two_way_passing': corr[c].meta.get('two_way_passing'),
            'service_points_within_lcr_w': corr[c].meta.get('service_points_within_lcr_w')}
           for c, n in usage.most_common(12)]
    single_lane = sorted(f'{c} {e.meta["from"]}<->{e.meta["to"]} ({e.meta["min_free_width_m"]} m)'
                         for c, e in corr.items() if not e.meta.get('two_way_passing', True)
                         and e.meta['kind'] not in ('access', 'home_access', 'frontage_end'))
    bridges, cuts = undirected_bridges_and_cuts(graph)
    nontrivial_bridges = [c for c in bridges if corr[c].meta['kind'] not in ('access', 'home_access')]
    # A cut vertex is non-trivial when removing it isolates more than single service points.
    nontrivial_cuts = []
    for ci in cuts:
        n = graph.nodes[ci]
        label = [-1] * len(graph.nodes)
        comps = []
        for root in range(len(graph.nodes)):
            if root == ci or label[root] >= 0:
                continue
            label[root] = len(comps)
            comp, stack = [root], [root]
            while stack:
                u = stack.pop()
                for _, v in graph.out_edges(u):
                    if v != ci and label[v] < 0:
                        label[v] = len(comps)
                        comp.append(v)
                        stack.append(v)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        lost = [graph.nodes[i] for c in comps[1:] for i in c]
        if any(not x.service_point for x in lost):
            nontrivial_cuts.append(f'{n.name} (isolates {", ".join(x.name for x in lost[:6])})')
    unused = [c for c in corr if c not in usage]
    status = 'WARN' if nontrivial_bridges or nontrivial_cuts else 'PASS'
    res.add('R01', 'Chokepoints: non-trivial bridges / cut vertices; corridor usage over all flow pairs',
            status, [f'bridge {c}' for c in nontrivial_bridges] + [f'cut vertex {c}' for c in nontrivial_cuts],
            flow_pairs=total, top_corridors=top, corridors_unused_by_shortest_paths=len(unused),
            single_lane_through_corridors=single_lane,
            corridors_total=len(corr))
    return usage, total


def geodesic_detours(graph, geo, model, dist, res, threshold=None):
    """Graph distance vs shortest free-space path on a 0.10 m grid with the same clearance limit."""
    thr = threshold or (math.hypot(model['cm_stop_half_x_m'], model['cm_stop_half_y_m']) + 0.02)
    f = 2
    h, w = geo.height // f, geo.width // f
    clear = geo.dist_m[:h * f, :w * f].reshape(h, f, w, f).min(axis=(1, 3))
    ok = clear >= thr
    res_c = geo.resolution * f
    srcs = service_nodes(graph)
    cells = {n.id: (int((n.y - geo.oy) / res_c), int((n.x - geo.ox) / res_c)) for n in srcs}
    nbr = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
           (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    okl = ok.tolist()
    worst, rows = [], []
    t0 = time.time()
    flow_pairs = {(s.id, t.id) for _, a, b, cat in FLOWS if cat == 'production'
                  for s in service_nodes(graph, a) for t in service_nodes(graph, b)}
    for s in srcs:
        targets = {t.id: cells[t.id] for t in srcs if (s.id, t.id) in flow_pairs}
        if not targets:
            continue
        D = [[INF] * w for _ in range(h)]
        r0, c0 = cells[s.id]
        D[r0][c0] = 0.0
        heap = [(0.0, r0, c0)]
        want = set(targets.values())
        while heap and want:
            d, r, c = heapq.heappop(heap)
            if d > D[r][c]:
                continue
            want.discard((r, c))
            for dr, dc, k in nbr:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and okl[rr][cc]:
                    nd = d + k
                    if nd < D[rr][cc]:
                        D[rr][cc] = nd
                        heapq.heappush(heap, (nd, rr, cc))
        for tid, (r, c) in targets.items():
            geo_m = D[r][c] * res_c
            g = dist[(s.id, tid)]
            if math.isfinite(geo_m) and geo_m > 0:
                rows.append((g / geo_m, g - geo_m, graph.node(s.id).name, graph.node(tid).name, g, geo_m))
    rows.sort(reverse=True)
    ratios = [r[0] for r in rows]
    flagged = [r for r in rows if r[0] > 1.35 and r[1] > 2.0]
    worst = [{'from': r[2], 'to': r[3], 'graph_m': round(r[4], 2), 'geodesic_m': round(r[5], 2),
              'ratio': round(r[0], 3), 'excess_m': round(r[1], 2)} for r in rows[:10]]
    res.add('R02', 'Artificial detours: graph distance vs free-space geodesic (production flow pairs)',
            'WARN' if flagged else 'PASS',
            [f'{r[2]}->{r[3]}: {r[0]:.2f}x (+{r[1]:.1f} m)' for r in flagged[:15]],
            pairs=len(rows), clearance_threshold_m=round(thr, 3),
            ratio_median=round(float(np.median(ratios)), 3) if ratios else None,
            ratio_p95=round(float(np.percentile(ratios, 95)), 3) if ratios else None,
            ratio_max=round(max(ratios), 3) if ratios else None, worst=worst,
            seconds=round(time.time() - t0, 1))


def check_attach(graph, geo, model, layout, res):
    thr = math.hypot(model['cm_stop_half_x_m'], model['cm_stop_half_y_m']) + 0.02
    pts = []
    spawns = yaml.safe_load((layout / 'spawns.yaml').read_text())['robots']
    pts += [(f'spawn agv_{i + 1:02d}', p['x'], p['y']) for i, p in enumerate(spawns)]
    goals_file = layout / 'navigation_goals.yaml'
    if goals_file.is_file():
        goals = yaml.safe_load(goals_file.read_text())['robots']
        pts += [(f'goal {r}.{k}', g['x'], g['y']) for r, gg in goals.items() for k, g in gg.items()]
    det, worst = [], []
    candidates = [n for n in graph.nodes if not n.service_point]
    for label, x, y in pts:
        best = None
        for n in sorted(candidates, key=lambda n: math.dist(n.xy, (x, y)))[:12]:
            p = geo.segment_profile((x, y), n.xy, model, step=0.05)
            if p['min_clearance_m'] >= thr and not p['cm_stop_static_hits']:
                best = (math.dist(n.xy, (x, y)), n.name)
                break
        if best is None:
            det.append(f'{label} ({x}, {y}): no straight free link to any of the 12 nearest graph nodes')
        else:
            worst.append((best[0], label, best[1]))
    worst.sort(reverse=True)
    res.add('V14', 'Spawn poses and navigation test goals attach to the graph by a straight free link',
            'WARN' if det else 'PASS', det, points=len(pts),
            max_link_m=round(worst[0][0], 2) if worst else None,
            longest=[f'{w[1]} -> {w[2]} {w[0]:.2f} m' for w in worst[:5]])


def check_drift(graph, header, layout, core, model_now, res):
    det = []
    src = header.get('sources', {})
    m = yaml.safe_load((layout / 'map.yaml').read_text())
    for key, path in (('map_yaml_md5', layout / 'map.yaml'), ('map_pgm_md5', layout / m['image']),
                      ('docks_yaml_md5', layout / 'docks.yaml')):
        if src.get(key) != md5(path):
            det.append(f'{path.name} changed since the graph was generated: regenerate and re-validate')
    stored = header.get('robot_model', {})
    for k, v in model_now.items():
        if stored.get(k) != v:
            det.append(f'robot model {k}: graph {stored.get(k)} vs config {v}')
    res.add('V13', 'Graph header matches the current map, docks.yaml and merged Nav2 geometry',
            'FAIL' if det else 'PASS', det)


# ------------------------------------------------------------------------------------------------
def plots(graph, geo, model, stations, recs, usage, total, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    base = np.full(geo.blocked.shape + (3,), 1.0)
    base[geo.unknown] = (0.80, 0.80, 0.80)
    base[geo.occupied] = (0.12, 0.12, 0.12)
    infl = (~geo.blocked) & (geo.dist_m <= model['global_inflation_radius_m'])
    insc = (~geo.blocked) & (geo.dist_m <= model['costmap_robot_radius_m'])
    base[infl] = (0.93, 0.91, 0.84)
    base[insc] = (0.86, 0.72, 0.62)
    area_color = {'Warehouse': '#1f77b4', 'Assembly': '#2ca02c', 'Quality': '#9467bd', 'Rework': '#ff7f0e',
                  'Rejected': '#d62728', 'Dispatch': '#17becf', 'Home': '#8c564b'}
    kind_style = {'access': ('#888888', 1.0, '-'), 'home_access': ('#8c564b', 1.0, '-'),
                  'frontage_end': ('#555555', 1.3, '-.'),
                  'aisle': ('#3366cc', 2.2, '-'), 'spine': ('#cc3366', 2.2, '-'), 'rung': ('#cc3366', 1.2, '--'),
                  'cross_aisle': ('#e6a100', 2.0, '-'), 'side_lane': ('#339966', 2.0, '-'),
                  'outer': ('#66aacc', 1.4, '-'), 'connector': ('#66aacc', 1.4, '-')}

    def background(ax, xlim=(-12.5, 12.5), ylim=(-12.2, 11.2)):
        ax.imshow(base, origin='lower', extent=geo.extent, interpolation='nearest')
        for name, st in stations.items():
            if 'approach' in st:
                ax.annotate('', xy=(st['x'], st['y']), xytext=(st['approach']['x'], st['approach']['y']),
                            arrowprops=dict(arrowstyle='->', color=area_color[name.rsplit('_', 1)[0]], lw=0.8,
                                            alpha=0.7, linestyle=':'))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect('equal')
        ax.set_xlabel('x [m] (map frame)')
        ax.set_ylabel('y [m]')

    def draw_edges(ax, alpha=1.0, color=None, lw_scale=1.0):
        done = set()
        for e in graph.edges:
            c = e.meta['corridor']
            if c in done:
                continue
            done.add(c)
            a, b = graph.node(e.start).xy, graph.node(e.end).xy
            col, lw, ls = kind_style.get(e.meta['kind'], ('k', 1, '-'))
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color or col, lw=lw * lw_scale, ls=ls, alpha=alpha,
                    solid_capstyle='round', zorder=2)

    def draw_nodes(ax, small=False):
        for n in graph.nodes:
            if n.kind == 'station_access':
                ax.plot(n.x, n.y, 'o', ms=5 if small else 7, mfc=area_color[n.meta['area']], mec='k', mew=0.6, zorder=4)
            elif n.kind == 'home':
                ax.plot(n.x, n.y, 's', ms=5 if small else 7, mfc=area_color['Home'], mec='k', mew=0.6, zorder=4)
            elif n.kind == 'junction' or n.kind == 'corner':
                ax.plot(n.x, n.y, 'D', ms=3.5 if small else 5, mfc='k', mec='k', zorder=4)
            else:
                ax.plot(n.x, n.y, 'o', ms=2 if small else 3, mfc='white', mec='k', mew=0.5, zorder=4)

    # 1) Overview
    fig, ax = plt.subplots(figsize=(17, 15))
    background(ax)
    draw_edges(ax)
    draw_nodes(ax)
    for n in graph.nodes:
        if n.kind in ('station_access', 'home'):
            st = n.meta['station']
            st_xy = (stations[st]['x'], stations[st]['y'])
            dx, dy = n.x - st_xy[0], n.y - st_xy[1]
            if n.kind == 'home':
                dx, dy = 0.0, 0.0
            off = (0.0, -0.32) if dy < -0.1 else (0.0, 0.32) if dy > 0.1 else (0.42, 0) if dx > 0.1 else (-0.42, 0)
            if n.kind == 'home':
                off = (0, 0.25)
            ax.text(n.x + off[0], n.y + off[1], st.replace('_', ' ').replace('Warehouse', 'W').replace(
                'Assembly', 'A').replace('Quality', 'Q').replace('Rework', 'RW').replace('Rejected', 'RJ').replace(
                'Dispatch', 'D').replace('Home', 'H'), fontsize=6.5, ha='center', va='center', zorder=6,
                color=area_color[n.meta['area']], fontweight='bold')
        elif n.kind in ('junction', 'corner'):
            ax.text(n.x + 0.12, n.y + 0.16, n.name, fontsize=5.2, color='k', zorder=6)
    leg = [Line2D([0], [0], color=c, lw=w, ls=s, label=k) for k, (c, w, s) in kind_style.items()]
    leg += [Line2D([0], [0], marker='o', ls='', mfc=c, mec='k', label=f'{a} access') for a, c in area_color.items() if a != 'Home']
    leg += [Line2D([0], [0], marker='s', ls='', mfc=area_color['Home'], mec='k', label='Home pose'),
            Line2D([0], [0], marker='D', ls='', mfc='k', mec='k', label='junction / corner'),
            Line2D([0], [0], marker='o', ls='', mfc='white', mec='k', label='staging / waypoint'),
            plt.Rectangle((0, 0), 1, 1, fc=(0.86, 0.72, 0.62), label=f'inscribed zone (<= {model["costmap_robot_radius_m"]} m)'),
            plt.Rectangle((0, 0), 1, 1, fc=(0.93, 0.91, 0.84), label=f'inflation (<= {model["global_inflation_radius_m"]} m)')]
    ax.legend(handles=leg, loc='upper left', bbox_to_anchor=(0.635, 0.935), fontsize=6.6, ncol=2, framealpha=0.95)
    nc = len({e.meta['corridor'] for e in graph.edges})
    ax.set_title(f'WP03 ACO navigation graph: {len(graph.nodes)} nodes, {nc} bidirectional corridors '
                 f'({len(graph.edges)} directed edges). Background: layouts/wp03/map.pgm (0.05 m). '
                 'Dotted arrows: docking leg approach -> bay (not graph edges).', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / 'aco_graph_wp03.png', dpi=150)
    plt.close(fig)

    # 2) Reference routes with alternatives
    sel = [r for r in recs if r['feasible']]
    cols = 4
    rows_n = math.ceil(len(sel) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(6 * cols, 5.3 * rows_n))
    for ax, r in zip(axes.flat, sel):
        background(ax)
        draw_edges(ax, alpha=0.25, color='#777777', lw_scale=0.7)
        draw_nodes(ax, small=True)
        for k, alt in enumerate(r['alternatives'][:2]):
            pts = [graph.node(i).xy for i in alt['node_ids']]
            ax.plot(*zip(*pts), color=['#ff9900', '#33aa33'][k], lw=3.0, ls='--', zorder=6,
                    label=f'alt {k + 1}: {alt["cost_m"]:.1f} m ({alt["ratio"]:.2f}x)')
        pts = [graph.node(i).xy for i in r['node_ids']]
        ax.plot(*zip(*pts), color='#d62728', lw=3.2, zorder=7, label=f'shortest: {r["cost_m"]:.1f} m')
        ax.plot(*pts[0], 'o', ms=10, mfc='lime', mec='k', zorder=8)
        ax.plot(*pts[-1], '*', ms=15, mfc='red', mec='k', zorder=8)
        ax.set_title(f'{graph.node(r["node_ids"][0]).meta["station"]} -> '
                     f'{graph.node(r["node_ids"][-1]).meta["station"]}', fontsize=11)
        ax.legend(loc='upper right', fontsize=7)
    for ax in list(axes.flat)[len(sel):]:
        ax.axis('off')
    fig.suptitle('Dijkstra reference routes (static length cost, no transit through service points) and '
                 'corridor-disjoint alternatives', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / 'aco_graph_routes.png', dpi=110)
    plt.close(fig)

    # 3) Usage (static shortest paths over all flow pairs) and clearance
    fig, axs = plt.subplots(1, 2, figsize=(26, 11.5))
    cmap = plt.get_cmap('viridis')
    done = set()
    background(axs[0])
    for e in graph.edges:
        c = e.meta['corridor']
        if c in done:
            continue
        done.add(c)
        a, b = graph.node(e.start).xy, graph.node(e.end).xy
        share = usage.get(c, 0) / max(total, 1)
        axs[0].plot([a[0], b[0]], [a[1], b[1]], color=plt.get_cmap('inferno_r')(0.1 + 0.9 * min(1, share / 0.35)),
                    lw=0.8 + 9 * share, solid_capstyle='round')
    draw_nodes(axs[0], small=True)
    axs[0].set_title(f'Corridor usage share by static shortest paths over {total} flow pairs '
                     '(width/colour; ACO will redistribute)', fontsize=11)
    background(axs[1])
    done = set()
    for e in graph.edges:
        c = e.meta['corridor']
        if c in done:
            continue
        done.add(c)
        a, b = graph.node(e.start).xy, graph.node(e.end).xy
        v = min(1.0, (e.meta['min_clearance_m'] - 0.45) / (1.5 - 0.45))
        axs[1].plot([a[0], b[0]], [a[1], b[1]], color=cmap(max(0, v)), lw=2.5)
    draw_nodes(axs[1], small=True)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.45, 1.5))
    fig.colorbar(sm, ax=axs[1], fraction=0.035, label='min static clearance along corridor [m] (cell-centre metric)')
    axs[1].set_title('Static clearance per corridor (all >= 0.45 m: CM stop box never sees a static obstacle)',
                     fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / 'aco_graph_usage_clearance.png', dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
def load_graph(path):
    data = json.loads(Path(path).read_text())
    graph = NavGraph.from_dict(data)
    graph.raw_edge_coords = {f['properties']['id']: [tuple(p) for p in f['geometry']['coordinates'][0]]
                             for f in data['features'] if f['geometry']['type'] == 'MultiLineString'}
    return data, graph


def validate(data, graph, geo, model, stations, layout, core, header, full=True):
    res = Results()
    if not check_structure(data, res):
        return res, {}
    check_drift(graph, header, layout, core, model, res) if full else None
    profiles = check_geometry(graph, geo, model, stations, res)
    if any(c['id'] == 'V01' and c['status'] == 'FAIL' for c in res.checks):
        return res, {'profiles': profiles}  # dangling edges: cost/connectivity checks would be meaningless
    check_costs(graph, model, header, res)
    check_connectivity(graph, res)
    extra = {'profiles': profiles}
    if res.failed and not full:
        return res, extra
    dist = all_pairs(graph)
    extra['flows'] = check_flows(graph, res, dist)
    if full:
        extra['routes'] = check_alternatives(graph, res)
        extra['usage'], extra['usage_total'] = usage_and_chokepoints(graph, res)
        geodesic_detours(graph, geo, model, dist, res)
        check_attach(graph, geo, model, layout, res)
    return res, extra


def main():
    ws = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--layout-dir', type=Path, default=ws / 'layouts/wp03')
    ap.add_argument('--core-dir', type=Path, default=ws / 'src/core_sim')
    ap.add_argument('--graph', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, default=ws.parent / 'results/diagnostics/aco_phase1')
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()
    graph_path = args.graph or args.layout_dir / 'aco_navigation_graph.geojson'
    t0 = time.time()
    data, graph = load_graph(graph_path)
    header = data.get('csa', {})
    stations = yaml.safe_load((args.layout_dir / 'docks.yaml').read_text())['stations']
    model = robot_model(args.core_dir)
    geo = MapGeometry(args.layout_dir / 'map.yaml')
    res, extra = validate(data, graph, geo, model, stations, args.layout_dir, args.core_dir, header)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Dijkstra timing (static weights), for the performance section.
    srcs = service_nodes(graph)
    t1 = time.perf_counter()
    for s in srcs:
        for t in srcs[:10]:
            graph.shortest_path(s.id, t.id)
    dijkstra_ms = (time.perf_counter() - t1) * 1000 / (len(srcs) * 10)

    for c in res.checks:
        print(f'[{c["status"]:4}] {c["id"]} {c["title"]}')
        for d in c['details'][:12]:
            print(f'         - {d}')
    print(f'[INFO] graph {graph_path}: {len(graph.nodes)} nodes '
          f'({sum(n.kind == "station_access" for n in graph.nodes)} station access, '
          f'{sum(n.kind == "home" for n in graph.nodes)} home), {len(graph.edges)} directed edges, '
          f'{len({e.meta["corridor"] for e in graph.edges})} corridors')
    print(f'[INFO] mean point-to-point Dijkstra {dijkstra_ms:.3f} ms (pure Python, static weights)')
    for row in extra.get('flows', []):
        print(f'[FLOW] {row["flow"]:22} {row["feasible"]}/{row["pairs"]} feasible, '
              f'length min/mean/max {row["min_m"]}/{row["mean_m"]}/{row["max_m"]} m')
    for r in extra.get('routes', []):
        alt = '; '.join(f'{a["cost_m"]:.1f} m ({a["ratio"]:.2f}x)' for a in r['alternatives']) or 'none'
        print(f'[ROUTE] {r["nodes"][0]} -> {r["nodes"][-1]}: {r["cost_m"]:.2f} m, {len(r["nodes"])} nodes, '
              f'{r["turns_over_30deg"]} turns>30deg, nominal {r["nominal_time_s"]} s | alternatives: {alt}')
        print(f'        {" > ".join(r["nodes"])}')

    report = {'graph': str(graph_path), 'nodes': len(graph.nodes), 'directed_edges': len(graph.edges),
              'corridors': len({e.meta['corridor'] for e in graph.edges}),
              'checks': res.checks, 'flows': extra.get('flows'),
              'routes': [{k: v for k, v in r.items() if k not in ('node_ids', 'edge_ids')} | {
                  'alternatives': [{k: v for k, v in a.items() if k != 'node_ids'} for a in r['alternatives']]}
                  for r in extra.get('routes', [])],
              'dijkstra_mean_ms': round(dijkstra_ms, 3), 'robot_model': model,
              'validation_seconds': round(time.time() - t0, 1)}
    (args.out_dir / 'validation_report.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    if not args.no_plots and 'routes' in extra:
        plots(graph, geo, model, stations, extra['routes'], extra['usage'], extra['usage_total'], args.out_dir)
        print(f'[INFO] plots written to {args.out_dir}')
    status = 'FAIL' if res.failed else 'PASS'
    warns = sum(c['status'] == 'WARN' for c in res.checks)
    print(f'[RESULT] {status}: {len(res.checks)} checks, {len(res.failed)} FAIL, {warns} WARN '
          f'({time.time() - t0:.1f} s); report {args.out_dir / "validation_report.json"}')
    return 1 if res.failed else 0


if __name__ == '__main__':
    sys.exit(main())
