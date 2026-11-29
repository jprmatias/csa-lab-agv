#!/usr/bin/env python3
"""Generate the WP03 ACO navigation graph (ACO Phase 1) as a Nav2 Route Server GeoJSON file.

Deterministic and offline. Inputs (authoritative, unchanged):
  layouts/wp03/docks.yaml   station bays, approach/mouth/rear poses, Home poses
  layouts/wp03/map.yaml     map used by AMCL / global costmap at runtime
  src/core_sim/config/...   Nav2 parameters, merged the same way as multi_agv_nav_jetty.launch.py

Design (see ACO_PHASE1_NAVIGATION_GRAPH.md, section 3):
  * One ACCESS node per station, exactly at its `approach` pose (the NavigateToPose goal used by
    the Factory Core in both physical and simplified docking). Home poses are used as-is.
  * Each access node is joined to a STAGING node on the nearest aisle by a straight edge along the
    dock axis, so the robot arrives already facing the bay (no rotation in the frontage).
  * Aisles/lanes are straight segments; every edge is a straight line (the Route Server converts an
    edge to a straight dense path), curves are expressed with intermediate nodes.
  * Lane positions are chosen from the measured geometry (clearance tables in the report) and are
    re-validated against the map by validate_aco_graph.py; nothing here changes stations or Nav2.

Usage (from ros2_ws/):
  python3 -B src/core_sim/scripts/generate_aco_graph.py [--layout-dir layouts/wp03] [--out FILE]
"""

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_graph import MapGeometry, clearance_class, inflation_cost, md5, robot_model  # noqa: E402

SCHEMA = 'csa_aco_graph/1'
SPEC_VERSION = 1

# ---- lane geometry (map frame, metres) ---------------------------------------------------------
Y_SOUTH = -5.54   # south aisle: 0.90 m from the 14 Dispatch/Warehouse approaches (LCR W), 0.74 m from Q/A 07-09
Y_NORTH = 4.40    # north aisle: 1.04 m from Rework/Rejected approaches, 1.16 m above Quality/Assembly blocks
X_SPINE = 0.51    # central spines at x = -0.51 / +0.51: 1.22 m from the Quality/Assembly approaches
Y_CROSS = -3.75   # south cross aisle between the Q01/A01 bays and the Q09/A07 bays
X_INNER = 8.50    # side lanes between the process blocks (|x| <= 6.71) and Home (|x| = 10)
X_OUTER = 11.20   # outer ring lanes, 1.20 m outside Home
Y_OUT_S = -11.00  # outer ring south, 1.00 m below the Dispatch/Warehouse blocks
Y_OUT_N = 10.00   # outer ring north, 1.00 m above the Rework/Rejected blocks
X_CONNECT = 3.20  # north connector east of the Rejected block (block ends at x = 1.73)
V_NOMINAL = 0.50  # m/s nominal cruise for nominal_time_s (DWB max 0.6); calibrate from logs in Phase 2

AREAS = ('Warehouse', 'Assembly', 'Quality', 'Rework', 'Rejected', 'Dispatch', 'Home')
LCR_W = 0.90      # LCR release distance (NAV20 closure report): parked robot within W blocks a yielder
# Two robots side by side: 0.45 m wall margin each (CM stop box half-diagonal 0.43) + 0.90 m centre gap (LCR W).
TWO_WAY_WIDTH = 2 * 0.45 + LCR_W


def approach(st):
    a = st.get('approach')
    return (float(a['x']), float(a['y']), float(a['yaw'])) if a else (float(st['x']), float(st['y']), float(st['yaw']))


def build_spec(stations):
    """Return (nodes, corridors). nodes: list of dicts; corridors: list of (a, b, kind, area)."""
    nodes = []

    def add(nid, name, x, y, kind, **meta):
        nodes.append({'id': nid, 'name': name, 'x': round(float(x), 4), 'y': round(float(y), 4),
                      'kind': kind, **meta})

    # Access nodes 1..50, fixed order by area then station number.
    nid = 1
    for area in AREAS:
        for name in sorted(k for k in stations if k.rsplit('_', 1)[0] == area):
            st = stations[name]
            ax, ay, ayaw = approach(st)
            meta = {'station': name, 'area': area, 'service_point': True, 'goal_yaw': round(ayaw, 6)}
            if 'approach' in st:
                c, s = math.cos(st['yaw']), math.sin(st['yaw'])
                meta.update({
                    'kind_detail': 'dock_approach', 'docking': 'physical_or_simplified',
                    'bay_x': st['x'], 'bay_y': st['y'], 'bay_yaw': round(float(st['yaw']), 6),
                    'mouth_x': st['mouth']['x'], 'mouth_y': st['mouth']['y'],
                    'rear_x': st['rear']['x'], 'rear_y': st['rear']['y'], 'bay_width_m': st['width'],
                    # physical_docking.alignment_pose(): approach moved 0.40 m away from the bay.
                    'align_x': round(ax - 0.40 * c, 4), 'align_y': round(ay - 0.40 * s, 4),
                })
                add(nid, f'ACC_{name}', ax, ay, 'station_access', **meta)
            else:
                meta.update({'kind_detail': 'home_pose', 'docking': 'none'})
                add(nid, f'HOME_{name.split("_")[1]}', ax, ay, 'home', **meta)
            nid += 1
    if nid != 51:
        raise ValueError(f'expected 50 station/home poses, found {nid - 1}')

    ax_of = {n['station']: n['x'] for n in nodes}
    ay_of = {n['station']: n['y'] for n in nodes}

    # South aisle 101..124 (x ascending).
    south = [(101, 'S_WOUT', -X_OUTER, 'junction'), (102, 'S_WIN', -X_INNER, 'junction')]
    seq = [('S_D01', 'Dispatch_01'), ('S_D02', 'Dispatch_02'), ('S_Q07', 'Quality_07'),
           ('S_D03', 'Dispatch_03'), ('S_Q08', 'Quality_08'), ('S_D04', 'Dispatch_04'),
           ('S_Q09', 'Quality_09'), ('S_D05', 'Dispatch_05'), ('S_D06', 'Dispatch_06'),
           ('S_W01', 'Warehouse_01'), ('S_W02', 'Warehouse_02'), ('S_W03', 'Warehouse_03'),
           ('S_W04', 'Warehouse_04'), ('S_W05', 'Warehouse_05'), ('S_A07', 'Assembly_07'),
           ('S_W06', 'Warehouse_06'), ('S_A08', 'Assembly_08'), ('S_W07', 'Warehouse_07'),
           ('S_A09', 'Assembly_09'), ('S_W08', 'Warehouse_08')]
    for k, (name, st) in enumerate(seq):
        south.append((103 + k, name, ax_of[st], 'staging', st))
    south += [(123, 'S_EIN', X_INNER, 'junction'), (124, 'S_EOUT', X_OUTER, 'junction')]
    for item in south:
        extra = {'serves': item[4]} if len(item) > 4 else {}
        add(item[0], item[1], item[2], Y_SOUTH, item[3], area='south_aisle', **extra)

    # North aisle 131..147.
    north = [(131, 'N_WOUT', -X_OUTER, 'junction', None), (132, 'N_RW01', ax_of['Rework_01'], 'staging', 'Rework_01'),
             (133, 'N_WIN', -X_INNER, 'junction', None)]
    north += [(134 + k, f'N_RW0{k + 2}', ax_of[f'Rework_0{k + 2}'], 'staging', f'Rework_0{k + 2}') for k in range(4)]
    north += [(138 + k, f'N_RJ0{k + 1}', ax_of[f'Rejected_0{k + 1}'], 'staging', f'Rejected_0{k + 1}') for k in range(3)]
    north += [(141, 'N_SPW', -X_SPINE, 'junction', None),
              (142, 'N_RJ04', ax_of['Rejected_04'], 'staging', 'Rejected_04'),
              (143, 'N_SPE', X_SPINE, 'junction', None),
              (144, 'N_RJ05', ax_of['Rejected_05'], 'staging', 'Rejected_05'),
              (148, 'N_FE', ax_of['Assembly_06'], 'junction', None),
              (145, 'N_CON', X_CONNECT, 'junction', None),
              (146, 'N_EIN', X_INNER, 'junction', None), (147, 'N_EOUT', X_OUTER, 'junction', None)]
    for nid_, name, x, kind, st in north:
        add(nid_, name, x, Y_NORTH, kind, area='north_aisle', **({'serves': st} if st else {}))

    # Central ladder: spines (x = -/+0.51) with the cross-aisle level and the six station levels.
    add(151, 'SPW_X', -X_SPINE, Y_CROSS, 'junction', area='central_ladder')
    add(161, 'SPE_X', X_SPINE, Y_CROSS, 'junction', area='central_ladder')
    for k in range(1, 7):
        add(151 + k, f'SPW_L{k}', -X_SPINE, ay_of[f'Quality_0{k}'], 'staging', area='central_ladder',
            serves=f'Quality_0{k}')
        add(161 + k, f'SPE_L{k}', X_SPINE, ay_of[f'Assembly_0{k}'], 'staging', area='central_ladder',
            serves=f'Assembly_0{k}')
    # Cross-aisle ends, in line with the Dispatch_06 / Warehouse_04 staging nodes.
    add(170, 'XS_W', ax_of['Dispatch_06'], Y_CROSS, 'junction', area='central_ladder')
    add(171, 'XS_E', ax_of['Warehouse_04'], Y_CROSS, 'junction', area='central_ladder')
    # Frontage-row ends: Quality_01 / Assembly_01 leave downward, Assembly_06 upward, without
    # passing any other service point (Quality_06 joins N_RJ02, 0.29 m from x = -1.73).
    add(172, 'XS_FW', ax_of['Quality_01'], Y_CROSS, 'junction', area='central_ladder')
    add(173, 'XS_FE', ax_of['Assembly_01'], Y_CROSS, 'junction', area='central_ladder')

    # Side lanes with Home staging levels.
    for k in range(4):
        h = f'Home_0{k + 1}'
        add(181 + k, f'WIN_H0{k + 1}', -X_INNER, ay_of[h], 'staging', area='west_side', serves=h)
        add(186 + k, f'WOUT_H0{k + 1}', -X_OUTER, ay_of[h], 'staging', area='outer_ring', serves=h)
        h = f'Home_0{k + 5}'
        add(192 + k, f'EIN_H0{k + 5}', X_INNER, ay_of[h], 'staging', area='east_side', serves=h)
        add(198 + k, f'EOUT_H0{k + 5}', X_OUTER, ay_of[h], 'staging', area='outer_ring', serves=h)
    add(185, 'WOUT_S', -X_OUTER, Y_OUT_S, 'corner', area='outer_ring')
    add(190, 'WOUT_N', -X_OUTER, Y_OUT_N, 'corner', area='outer_ring')
    add(191, 'EIN_S', X_INNER, Y_OUT_S, 'junction', area='outer_ring')
    add(196, 'EIN_N', X_INNER, Y_OUT_N, 'junction', area='outer_ring')
    add(197, 'EOUT_S', X_OUTER, Y_OUT_S, 'corner', area='outer_ring')
    add(202, 'EOUT_N', X_OUTER, Y_OUT_N, 'corner', area='outer_ring')
    # Outer ring intermediate waypoints (keep edges <= ~5.6 m for occupancy/time granularity).
    add(211, 'OS_1', -6.30, Y_OUT_S, 'waypoint', area='outer_ring')
    add(212, 'OS_2', -1.40, Y_OUT_S, 'waypoint', area='outer_ring')
    add(213, 'OS_3', 3.60, Y_OUT_S, 'waypoint', area='outer_ring')
    add(221, 'ON_1', -6.40, Y_OUT_N, 'waypoint', area='outer_ring')
    add(222, 'ON_2', -1.60, Y_OUT_N, 'waypoint', area='outer_ring')
    add(223, 'ON_CON', X_CONNECT, Y_OUT_N, 'junction', area='outer_ring')

    # ---- corridors (undirected; each becomes two directed edges) ------------------------------
    corridors = []

    def chain(names, kind, area):
        for a, b in zip(names, names[1:]):
            corridors.append((a, b, kind, area))

    by_name = {n['name']: n for n in nodes}
    station_node = {n['station']: n['name'] for n in nodes if 'station' in n}
    # Access edges: staging node -> access node along the dock axis.
    for n in nodes:
        if n.get('serves'):
            st = n['serves']
            kind = 'home_access' if st.startswith('Home') else 'access'
            corridors.append((n['name'], station_node[st], kind, st.rsplit('_', 1)[0]))
    chain(sorted((n['name'] for n in nodes if n.get('area') == 'south_aisle'),
                 key=lambda k: by_name[k]['x']), 'aisle', 'south_aisle')
    chain(sorted((n['name'] for n in nodes if n.get('area') == 'north_aisle'),
                 key=lambda k: by_name[k]['x']), 'aisle', 'north_aisle')
    chain(['S_W01', 'SPW_X'] + [f'SPW_L{k}' for k in range(1, 7)] + ['N_SPW'], 'spine', 'central_ladder')
    chain(['S_W02', 'SPE_X'] + [f'SPE_L{k}' for k in range(1, 7)] + ['N_SPE'], 'spine', 'central_ladder')
    for k in range(1, 7):
        corridors.append((f'SPW_L{k}', f'SPE_L{k}', 'rung', 'central_ladder'))
    chain(['S_D06', 'XS_W', 'XS_FW', 'SPW_X', 'SPE_X', 'XS_FE', 'XS_E', 'S_W04'], 'cross_aisle', 'central_ladder')
    corridors.append(('XS_FW', 'ACC_Quality_01', 'frontage_end', 'Quality'))
    corridors.append(('XS_FE', 'ACC_Assembly_01', 'frontage_end', 'Assembly'))
    corridors.append(('N_RJ02', 'ACC_Quality_06', 'frontage_end', 'Quality'))
    corridors.append(('N_FE', 'ACC_Assembly_06', 'frontage_end', 'Assembly'))
    chain(['S_WIN'] + [f'WIN_H0{k}' for k in range(1, 5)] + ['N_WIN'], 'side_lane', 'west_side')
    chain(['S_EIN'] + [f'EIN_H0{k}' for k in range(5, 9)] + ['N_EIN'], 'side_lane', 'east_side')
    chain(['EIN_S', 'S_EIN'], 'side_lane', 'east_side')
    chain(['N_EIN', 'EIN_N'], 'side_lane', 'east_side')
    chain(['WOUT_S', 'S_WOUT'] + [f'WOUT_H0{k}' for k in range(1, 5)] + ['N_WOUT', 'WOUT_N'], 'outer', 'outer_ring')
    chain(['EOUT_S', 'S_EOUT'] + [f'EOUT_H0{k}' for k in range(5, 9)] + ['N_EOUT', 'EOUT_N'], 'outer', 'outer_ring')
    chain(['WOUT_S', 'OS_1', 'OS_2', 'OS_3', 'EIN_S', 'EOUT_S'], 'outer', 'outer_ring')
    chain(['WOUT_N', 'ON_1', 'ON_2', 'ON_CON', 'EIN_N', 'EOUT_N'], 'outer', 'outer_ring')
    chain(['N_CON', 'ON_CON'], 'connector', 'outer_ring')
    return nodes, corridors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ws = Path(__file__).resolve().parents[3]
    ap.add_argument('--layout-dir', type=Path, default=ws / 'layouts/wp03')
    ap.add_argument('--core-dir', type=Path, default=ws / 'src/core_sim')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.layout_dir / 'aco_navigation_graph.geojson'

    docks_path = args.layout_dir / 'docks.yaml'
    map_yaml = args.layout_dir / 'map.yaml'
    stations = yaml.safe_load(docks_path.read_text())['stations']
    model = robot_model(args.core_dir)
    geo = MapGeometry(map_yaml)
    nodes, corridors = build_spec(stations)
    doc = build_document(nodes, corridors, geo, model, map_yaml=map_yaml, docks_path=docks_path)
    out.write_text(json.dumps(doc, indent=1) + '\n')
    n_edges = sum(1 for f in doc['features'] if f['geometry']['type'] == 'MultiLineString')
    print(f'[ACO-GRAPH] wrote {out}: {len(nodes)} nodes, {len(corridors)} corridors, {n_edges} directed edges')


def build_document(nodes, corridors, geo, model, *, map_yaml, docks_path, name='csa_wp03_aco_navigation_graph',
                   layout='layouts/wp03', generator='src/core_sim/scripts/generate_aco_graph.py',
                   design_extra=None, id_policy=None):
    """GeoJSON document (Nav2 Route Server format + 'csa' header) for a node/corridor spec. Reused by WP03+."""
    by_name = {n['name']: n for n in nodes}
    service = [n for n in nodes if n.get('service_point')]

    features = []
    for n in nodes:
        meta = {k: v for k, v in n.items() if k not in ('id', 'x', 'y')}
        meta['clearance_m'] = round(geo.clearance(n['x'], n['y']), 3)
        meta['clearance_class'] = clearance_class(geo.clearance(n['x'], n['y']), model)
        meta['rotate_in_place_cm_hits'] = max(
            geo.box_hits(n['x'], n['y'], math.radians(a), model['cm_stop_half_x_m'], model['cm_stop_half_y_m'])
            for a in range(0, 180, 15))
        features.append({'type': 'Feature',
                         'properties': {'id': n['id'], 'frame': 'map', 'metadata': meta},
                         'geometry': {'type': 'Point', 'coordinates': [n['x'], n['y']]}})

    for k, (a, b, kind, area) in enumerate(corridors):
        na, nb = by_name[a], by_name[b]
        pa, pb = (na['x'], na['y']), (nb['x'], nb['y'])
        prof = geo.segment_profile(pa, pb, model)
        own = {na.get('station'), nb.get('station')}
        near = []
        for s in service:
            if s['station'] in own:
                continue
            d = _point_segment_distance((s['x'], s['y']), pa, pb)
            if d < LCR_W:
                near.append((round(d, 3), s['station']))
        near.sort()
        corridor = f'C{k + 1:03d}'
        for direction, (s_node, e_node) in enumerate(((na, nb), (nb, na))):
            eid = 1000 + 2 * (k + 1) + direction
            length = math.dist(pa, pb)
            heading = math.atan2(e_node['y'] - s_node['y'], e_node['x'] - s_node['x'])
            meta = {
                'corridor': corridor, 'reverse_edge_id': eid + (1 if direction == 0 else -1),
                'kind': kind, 'area': area, 'bidirectional': True,
                'from': s_node['name'], 'to': e_node['name'],
                'length_m': round(length, 4), 'heading_rad': round(heading, 4),
                'nominal_time_s': round(length / V_NOMINAL, 3),
                'min_clearance_m': round(prof['min_clearance_m'], 3),
                'min_physical_clearance_m': round(prof['min_physical_clearance_m'], 3),
                'clearance_class': clearance_class(prof['min_clearance_m'], model),
                'max_inflation_cost': inflation_cost(prof['min_clearance_m'], model),
                'cm_stop_static_hits': prof['cm_stop_static_hits'],
                'cm_slow_static': prof['cm_slow_static_hits'] > 0,
                'min_free_width_m': round(min(prof['min_free_width_m'], 4.0), 2),
                'two_way_passing': prof['min_free_width_m'] >= TWO_WAY_WIDTH,
                'service_points_within_lcr_w': ','.join(s for _, s in near),
                'min_service_point_distance_m': near[0][0] if near else -1.0,
                'verification': 'offline_geometric',
                'nav2_runtime_test': 'priority' if (kind in ('access', 'home_access', 'frontage_end') or near
                                                     or prof['min_clearance_m'] < 0.75) else 'normal',
            }
            if kind in ('access', 'home_access', 'frontage_end'):
                st_node = na if na.get('service_point') else nb
                meta['enters_service_point'] = e_node is st_node
                if e_node is st_node:
                    meta['arrival_heading_error_rad'] = round(
                        abs(math.remainder(heading - st_node['goal_yaw'], math.tau)), 4)
            features.append({'type': 'Feature',
                             'properties': {'id': eid, 'startid': s_node['id'], 'endid': e_node['id'],
                                            'overridable': True, 'cost': round(length, 4),
                                            'metadata': meta},
                             'geometry': {'type': 'MultiLineString',
                                          'coordinates': [[[s_node['x'], s_node['y']],
                                                           [e_node['x'], e_node['y']]]]}})

    design = {'y_south': Y_SOUTH, 'y_north': Y_NORTH, 'x_spine': X_SPINE, 'y_cross': Y_CROSS,
              'x_inner': X_INNER, 'x_outer': X_OUTER, 'y_outer_south': Y_OUT_S,
              'y_outer_north': Y_OUT_N, 'x_connector': X_CONNECT,
              'v_nominal_mps': V_NOMINAL, 'lcr_w_m': LCR_W, 'two_way_width_m': TWO_WAY_WIDTH}
    design.update(design_extra or {})
    doc = {
        'type': 'FeatureCollection',
        'name': name,
        'crs': {'type': 'name', 'properties': {'name': 'urn:ogc:def:crs:EPSG::3857'}},
        'csa': {
            'schema': SCHEMA, 'spec_version': SPEC_VERSION,
            'generated_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'generator': generator,
            'layout': layout, 'frame': 'map',
            'sources': {'map_yaml_md5': md5(map_yaml), 'map_pgm_md5': md5(geo.image_path),
                        'docks_yaml_md5': md5(docks_path)},
            'robot_model': model,
            'design': design,
            'id_policy': id_policy or ('nodes: 1-50 station/home access (area order), 101-124 south aisle, 131-148 '
                                       'north aisle, 151-173 central ladder, 181-202 side/outer lanes, 211-223 outer '
                                       'waypoints; edges: 1000 + 2*k (+1 reverse) for corridor C{k}. Fixed by this spec.'),
            'units': {'length': 'm', 'time': 's', 'angle': 'rad', 'cost': 'm (static; dynamic costs '
                      'are applied outside the file)'},
        },
        'features': features,
    }
    return doc


def _point_segment_distance(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / l2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


if __name__ == '__main__':
    main()
