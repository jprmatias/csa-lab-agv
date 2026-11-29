#!/usr/bin/env python3
"""Generate layouts/wp03_plus (CSA 2D, 15 AGVs) from the UNCHANGED layouts/wp03 sources. Deterministic, offline.

WP03+ = WP03 (all 42 physical bays, poses, map, world, graph) + 8 extra Home positions + outer walls.
  * Homes: the 8 WP03 Homes keep their IDs and poses (Home_01-04 west, Home_05-08 east, x = -/+10,
    y = -1.26 .. 1.26, pitch 0.84 m). 8 new Homes continue the same columns with the same pitch:
    Home_09-12 west and Home_13-16 east at y = -2.94, -2.10, +2.10, +2.94  ->  8 west + 8 east = 16.
  * Outer walls: 0.20 m thick, inner faces 1.60 m from the WP03 outer-ring lane centrelines
    (x = -/+12.8, y = -12.6 / +11.6). Everything outside the walls becomes unknown (128), like the WP03 border.
  * Graph: generate_aco_graph.build_spec() on the WP03 stations (same nodes and lanes), then the two Home columns
    are rebuilt with a staging node per Home on BOTH the inner side lane (x = -/+8.5) and the outer ring
    (x = -/+11.2), joined by straight 'home_access' edges along the Home row. Features are produced by
    generate_aco_graph.build_document() (same metadata/clearance profile as WP03) and checked by
    validate_aco_graph.validate().
  * Home accessibility is reported in two separate claims (layout.yaml, 'home_access'):
      corridor_both_sides   : a lane staging node exists on each side with directed edges in and out (graph fact);
      enter_exit_both_sides : the straight in/out segment on each side, swept by the robot body, keeps the
                              physical clearance from every OTHER Home occupied by a parked robot and from the map,
                              and rotating in place at the Home triggers no Collision-Monitor stop box hit by a
                              parked neighbour (offline 2D geometry). NOT verified with Nav2/DWB/Gazebo.

Usage (from ros2_ws/):  python3 -B src/core_sim/scripts/generate_wp03_plus.py [--check]
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_graph import MapGeometry, md5, robot_model  # noqa: E402
import generate_aco_graph as gen  # noqa: E402

HOME_PITCH = 0.84
NEW_HOMES = {  # id: (x, y)
    'Home_09': (-10.0, -2.94), 'Home_10': (-10.0, -2.10), 'Home_11': (-10.0, 2.10), 'Home_12': (-10.0, 2.94),
    'Home_13': (10.0, -2.94), 'Home_14': (10.0, -2.10), 'Home_15': (10.0, 2.10), 'Home_16': (10.0, 2.94),
}
WEST_HOMES = ('Home_09', 'Home_10', 'Home_01', 'Home_02', 'Home_03', 'Home_04', 'Home_11', 'Home_12')
EAST_HOMES = ('Home_13', 'Home_14', 'Home_05', 'Home_06', 'Home_07', 'Home_08', 'Home_15', 'Home_16')
WALL_CLEARANCE = 1.60          # lane centreline -> wall inner face
WALL_T = 0.20
WALL_X = gen.X_OUTER + WALL_CLEARANCE      # 12.8
WALL_S = gen.Y_OUT_S - WALL_CLEARANCE      # -12.6
WALL_N = gen.Y_OUT_N + WALL_CLEARANCE      # 11.6
EXPECTED = {'Warehouse': 8, 'Assembly': 9, 'Quality': 9, 'Rework': 5, 'Rejected': 5, 'Dispatch': 6, 'Home': 16}
R_BODY, PHYS_MARGIN = 0.22, 0.16           # conflict_resolution.Params (physical clearance 0.60 m)


def walls():
    """Wall rectangles (x0, y0, x1, y1), map frame, metres."""
    x, s, n, t = WALL_X, WALL_S, WALL_N, WALL_T
    return {'wall_west': (-x - t, s - t, -x, n + t), 'wall_east': (x, s - t, x + t, n + t),
            'wall_south': (-x - t, s - t, x + t, s), 'wall_north': (-x - t, n, x + t, n + t)}


def read_pgm(path):
    raw = Path(path).read_bytes()
    parts = raw.split(maxsplit=4)
    assert parts[0] == b'P5' and int(parts[3]) == 255
    w, h = int(parts[1]), int(parts[2])
    return np.frombuffer(parts[4], dtype=np.uint8).reshape(h, w).copy()


def write_map(src_layout, dst_layout):
    spec = yaml.safe_load((src_layout / 'map.yaml').read_text())
    img = read_pgm(src_layout / spec['image'])
    h, w = img.shape
    res, (ox, oy) = spec['resolution'], spec['origin'][:2]
    xs = ox + (np.arange(w) + 0.5) * res
    ys = oy + (h - 1 - np.arange(h) + 0.5) * res           # row 0 = top of the image
    X, Y = np.meshgrid(xs, ys)
    outside = (X < -WALL_X - WALL_T) | (X > WALL_X + WALL_T) | (Y < WALL_S - WALL_T) | (Y > WALL_N + WALL_T)
    img[outside] = 128
    for x0, y0, x1, y1 in walls().values():
        img[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = 0
    header = f'P5\n{w} {h}\n255\n'.encode()
    (dst_layout / spec['image']).write_bytes(header + img.tobytes())
    (dst_layout / 'map.yaml').write_text((src_layout / 'map.yaml').read_text())


def stations_plus(wp03):
    st = {k: v for k, v in wp03.items()}
    for name, (x, y) in NEW_HOMES.items():
        st[name] = {'x': x, 'y': y, 'yaw': 0.0}
    order = [k for k in wp03 if not k.startswith('Home')] + [f'Home_{i:02d}' for i in range(1, 17)]
    return {k: st[k] for k in order}


def build_spec_plus(stations):
    wp03_view = {k: v for k, v in stations.items() if k not in NEW_HOMES}
    nodes, corridors = gen.build_spec(wp03_view)
    by_name = {n['name']: n for n in nodes}
    # new Home nodes, ids 51..58 (WP03 ids 1..50 unchanged)
    for k, name in enumerate(NEW_HOMES):
        x, y = NEW_HOMES[name]
        nodes.append({'id': 51 + k, 'name': f'HOME_{name.split("_")[1]}', 'x': x, 'y': y, 'kind': 'home',
                      'station': name, 'area': 'Home', 'service_point': True, 'goal_yaw': 0.0,
                      'kind_detail': 'home_pose', 'docking': 'none'})
    # staging nodes for the new Homes: inner lane 231.., outer ring 241.. (west), 251.. / 261.. (east)
    new_stage = []
    for side, homes, x_in, x_out, base in (('W', WEST_HOMES, -gen.X_INNER, -gen.X_OUTER, 231),
                                           ('E', EAST_HOMES, gen.X_INNER, gen.X_OUTER, 251)):
        k = 0
        for h in homes:
            if h not in NEW_HOMES:
                continue
            y = NEW_HOMES[h][1]
            num = h.split('_')[1]
            nodes.append({'id': base + k, 'name': f'{side}IN_H{num}', 'x': x_in, 'y': y, 'kind': 'staging',
                          'area': 'west_side' if side == 'W' else 'east_side', 'serves': h})
            nodes.append({'id': base + 10 + k, 'name': f'{side}OUT_H{num}', 'x': x_out, 'y': y, 'kind': 'staging',
                          'area': 'outer_ring', 'serves': h})
            new_stage += [f'{side}IN_H{num}', f'{side}OUT_H{num}']
            k += 1
    by_name = {n['name']: n for n in nodes}
    station_node = {n['station']: n['name'] for n in nodes if 'station' in n}
    # Rebuild the four Home-column lane chains (side lanes and outer ring), y ascending.
    lane_sets = {
        ('side_lane', 'west_side'): ['S_WIN'] + [f'WIN_H{h[-2:]}' for h in WEST_HOMES] + ['N_WIN'],
        ('side_lane', 'east_side'): ['S_EIN'] + [f'EIN_H{h[-2:]}' for h in EAST_HOMES] + ['N_EIN'],
        ('outer', 'outer_ring_w'): ['WOUT_S', 'S_WOUT'] + [f'WOUT_H{h[-2:]}' for h in WEST_HOMES] + ['N_WOUT', 'WOUT_N'],
        ('outer', 'outer_ring_e'): ['EOUT_S', 'S_EOUT'] + [f'EOUT_H{h[-2:]}' for h in EAST_HOMES] + ['N_EOUT', 'EOUT_N'],
    }
    members = set().union(*(set(v) for v in lane_sets.values()))
    old = set()
    for (kind, _), chain in lane_sets.items():
        old |= {(a, b) for a, b in zip(chain, chain[1:])}

    def is_column_link(a, b):
        return a in members and b in members and by_name[a]['x'] == by_name[b]['x'] and abs(by_name[a]['x']) > 8

    kept = [c for c in corridors if not is_column_link(c[0], c[1])]
    for (kind, area), chain in lane_sets.items():
        area = 'outer_ring' if area.startswith('outer_ring') else area
        kept += [(a, b, kind, area) for a, b in zip(chain, chain[1:])]
    for n in nodes:
        if n['name'] in new_stage:
            kept.append((n['name'], station_node[n['serves']], 'home_access', 'Home'))
    return nodes, kept


def home_access_report(nodes, corridors, geo, model):
    """Separate the graph fact (corridor on both sides) from the geometric claim (enter/exit on both sides)."""
    by_name = {n['name']: n for n in nodes}
    homes = [n for n in nodes if n['kind'] == 'home']
    links = {}
    for a, b, kind, _ in corridors:
        if kind == 'home_access':
            h, s = (b, a) if by_name[b]['kind'] == 'home' else (a, b)
            links.setdefault(h, []).append(s)
    phys = 2 * R_BODY + PHYS_MARGIN
    stop_diag = math.hypot(model['cm_stop_half_x_m'], model['cm_stop_half_y_m'])
    out, all_ok = {}, True
    for h in homes:
        stages = sorted(links.get(h['name'], []), key=lambda s: by_name[s]['x'])
        sides = {('inner' if abs(by_name[s]['x']) < abs(h['x']) else 'outer'): s for s in stages}
        others = [(o['x'], o['y']) for o in homes if o is not h]
        rec = {'station': h['station'], 'xy': [h['x'], h['y']],
               'corridor_both_sides': set(sides) == {'inner', 'outer'}, 'sides': {}}
        # rotation in place at the Home: CM stop box (rotating) and hull vs parked neighbours
        nearest = min(math.dist((h['x'], h['y']), o) for o in others)
        rec['rotate_in_place'] = {'nearest_parked_home_m': round(nearest, 3),
                                  'cm_stop_box_clear': nearest - R_BODY > stop_diag,
                                  'hull_clear': nearest >= phys}
        enter_exit = True
        for side, s in sides.items():
            a, b = (h['x'], h['y']), (by_name[s]['x'], by_name[s]['y'])
            prof = geo.segment_profile(a, b, model, step=0.05)
            # parked robots at every other Home: centre distance from the swept centre-line
            d_parked = min(gen._point_segment_distance(o, a, b) for o in others)
            # CM stop box sweeping the segment (translation along the row): lateral half-width vs parked bodies
            ok = (prof['min_clearance_m'] >= model['costmap_robot_radius_m'] and not prof['cm_stop_static_hits']
                  and d_parked >= phys and d_parked - R_BODY > model['cm_stop_half_y_m'])
            rec['sides'][side] = {'staging': s, 'length_m': round(math.dist(a, b), 3),
                                  'min_map_clearance_m': round(prof['min_clearance_m'], 3),
                                  'cm_stop_static_hits': prof['cm_stop_static_hits'],
                                  'min_parked_home_distance_m': round(d_parked, 3), 'ok': bool(ok)}
            enter_exit &= ok
        enter_exit &= rec['corridor_both_sides'] and rec['rotate_in_place']['cm_stop_box_clear'] \
            and rec['rotate_in_place']['hull_clear']
        rec['enter_exit_both_sides'] = bool(enter_exit)
        rec['verification'] = 'offline_2d_geometry (not Nav2/DWB/Gazebo)'
        all_ok &= enter_exit
        out[h['station']] = rec
    return out, all_ok


def world_plus(src, dst):
    """WP03 world + outer wall models + floor plates for the new Homes (generated; NOT validated in Gazebo)."""
    text = (src / 'world.sdf').read_text()
    models = []
    for name, (x0, y0, x1, y1) in walls().items():
        cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        box = f'<box><size>{sx:.3f} {sy:.3f} 1.0</size></box>'
        models.append(f'''    <model name="csa_plus_{name}"><static>true</static><pose>{cx:.3f} {cy:.3f} 0.5 0 0 0</pose>
      <link name="link"><collision name="collision"><geometry>{box}</geometry></collision>
        <visual name="visual"><geometry>{box}</geometry><material><ambient>0.35 0.35 0.38 1</ambient>
        <diffuse>0.35 0.35 0.38 1</diffuse></material></visual></link></model>''')
    for name, (x, y) in NEW_HOMES.items():
        models.append(f'''    <model name="csa_plus_{name}_floor"><static>true</static><pose>{x} {y} 0.01 0 0 0</pose>
      <link name="link"><visual name="frame"><pose>0 0 0.022 0 0 0</pose><geometry><box><size>0.35 0.5 0.01</size>
        </box></geometry><material><diffuse>0.09 0.13 0.19 1</diffuse></material></visual>
        <visual name="plate"><pose>0 0 0.029 0 0 0</pose><geometry><box><size>0.3 0.45 0.011</size></box></geometry>
        <material><diffuse>1.0 0.96 0.55 1</diffuse></material></visual></link></model>''')
    i = text.rindex('</world>')
    (dst / 'world.sdf').write_text(text[:i] + '\n'.join(models) + '\n  ' + text[i:])


def generate(ws, check_only=False):
    src, dst = ws / 'layouts/wp03', ws / 'layouts/wp03_plus'
    core = ws / 'src/core_sim'
    dst.mkdir(exist_ok=True)
    wp03 = yaml.safe_load((src / 'docks.yaml').read_text())['stations']
    stations = stations_plus(wp03)
    (dst / 'docks.yaml').write_text(yaml.safe_dump({'stations': stations}, sort_keys=False))
    write_map(src, dst)
    homes = [f'Home_{i:02d}' for i in range(1, 17)]
    spawns = [{'x': stations[h]['x'], 'y': stations[h]['y'], 'yaw': 0.0} for h in homes]
    (dst / 'spawns.yaml').write_text(
        '# WP03+: one spawn per Home (agv_NN starts at Home_NN), 16 Homes for up to 15 AGVs + 1 spare.\n'
        + yaml.safe_dump({'robots': spawns}, sort_keys=False))
    shutil.copyfile(src / 'traffic_corridors.yaml', dst / 'traffic_corridors.yaml')
    world_plus(src, dst)

    model = robot_model(core)
    geo = MapGeometry(dst / 'map.yaml')
    nodes, corridors = build_spec_plus(stations)
    doc = gen.build_document(
        nodes, corridors, geo, model, map_yaml=dst / 'map.yaml', docks_path=dst / 'docks.yaml',
        name='csa_wp03_plus_aco_navigation_graph', layout='layouts/wp03_plus',
        generator='src/core_sim/scripts/generate_wp03_plus.py',
        design_extra={'home_pitch_m': HOME_PITCH, 'wall_clearance_m': WALL_CLEARANCE, 'wall_thickness_m': WALL_T,
                      'wall_inner_x_m': WALL_X, 'wall_inner_y_south_m': WALL_S, 'wall_inner_y_north_m': WALL_N},
        id_policy='WP03 ids unchanged (nodes 1-50, 101-223); new Homes 51-58 (Home_09..16); new Home staging '
                  '231-234 west inner, 241-244 west outer, 251-254 east inner, 261-264 east outer; edges '
                  '1000 + 2*k (+1 reverse) for corridor C{k} of THIS file (corridor numbering differs from WP03).')
    graph_path = dst / 'aco_navigation_graph.geojson'
    graph_path.write_text(json.dumps(doc, indent=1) + '\n')

    access, access_ok = home_access_report(nodes, corridors, geo, model)
    # Validate with the unchanged WP03 validator.
    import validate_aco_graph as val
    data, graph = val.load_graph(graph_path)
    res, extra = val.validate(data, graph, geo, model, stations, dst, core, data['csa'])
    checks = [{'id': c['id'], 'status': c['status'], 'title': c['title'], 'details': c['details'][:6]}
              for c in res.checks]
    wall_lanes = {}
    for n in nodes:
        if n.get('area') == 'outer_ring':
            wall_lanes[n['name']] = round(min(WALL_X - abs(n['x']), n['y'] - WALL_S, WALL_N - n['y']), 3)
    manifest = {
        'layout': 'wp03_plus', 'base_layout': 'wp03', 'generator': 'src/core_sim/scripts/generate_wp03_plus.py',
        'base_sources_md5': {f: md5(src / f) for f in ('docks.yaml', 'map.yaml', 'map.pgm', 'world.sdf',
                                                        'aco_navigation_graph.geojson', 'spawns.yaml')},
        'unchanged_from_wp03': '42 physical bays (ids, poses, approach/mouth/rear, width), Home_01..08 poses, '
                               'map cells inside the walls, all WP03 graph nodes and lanes, world models',
        'added': {'homes': {k: list(v) for k, v in NEW_HOMES.items()}, 'walls': {k: list(v) for k, v in walls().items()},
                  'home_staging_nodes': sorted(n['name'] for n in nodes if n['id'] >= 231)},
        'station_counts': EXPECTED,
        'wall_clearance': {'lane_centre_to_wall_inner_face_m': WALL_CLEARANCE,
                           'min_outer_ring_node_to_wall_m': min(wall_lanes.values()),
                           'robot_radius_m': R_BODY, 'global_inflation_radius_m': model['global_inflation_radius_m']},
        'home_access_all_enter_exit_both_sides': access_ok,
        'home_access': access,
        'graph': {'nodes': len(graph.nodes), 'directed_edges': len(graph.edges),
                  'validation': 'FAIL' if res.failed else 'PASS', 'checks': checks},
        'gazebo_validated': False,
        'notes': 'world.sdf is generated (walls + Home floor plates) and has NOT been loaded in Gazebo. '
                 'Home poses keep yaw 0 like WP03.',
    }
    (dst / 'layout.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False, width=110))
    return manifest, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[3])
    args = ap.parse_args()
    manifest, res = generate(args.workspace)
    for c in manifest['graph']['checks']:
        print(f"[{c['status']:4}] {c['id']} {c['title']}")
        for d in c['details'][:4]:
            print(f'         - {d}')
    print(f"[WP03+] graph {manifest['graph']['nodes']} nodes, {manifest['graph']['directed_edges']} edges, "
          f"validation {manifest['graph']['validation']}; Homes enter/exit both sides (2D geometry): "
          f"{manifest['home_access_all_enter_exit_both_sides']}")
    return 1 if res.failed or not manifest['home_access_all_enter_exit_both_sides'] else 0


if __name__ == '__main__':
    sys.exit(main())
