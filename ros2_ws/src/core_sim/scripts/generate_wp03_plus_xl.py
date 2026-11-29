#!/usr/bin/env python3
"""Generate layouts/wp03_plus_xl (CSA 2D, up to 30 AGVs) from the UNCHANGED WP03 sources + the WP03+ construction.

WP03+ XL = WP03+ (all 42 physical bays, 16 Homes, outer walls, map, graph) + 14 extra Homes (30 in total).
Nothing in the production area moves: the new Homes extend the two existing Home columns (x = -/+10, pitch 0.84 m,
yaw 0), each with a staging node on BOTH flanking lanes (inner side lane x = -/+8.5, outer ring x = -/+11.2) exactly
like Home_01..16. A staging node is inserted INTO an existing straight lane segment (collinear subdivision), so no lane
length, edge cost or route cost between stations changes, and Home nodes are never transited (routing transit policy
'forbid'), so the new 'home_access' edges create no shortcuts.

  * Home_17..20  extend the central columns south: (-10, -3.78), (10, -3.78), (-10, -4.62), (10, -4.62).
                 North of Home_12/16 the next row (y = 3.78) would sit 0.62 m from the north aisle and is NOT used;
                 south of y = -4.62 the south aisle (y = -5.54) follows. The west column cannot grow further:
                 Rework (north) and Dispatch (south) occupy x < -8.5 beyond the aisles.
  * Home_21..30  continue the east column into the free north-east (y = 5.60 .. 8.96) and south-east
                 (y = -6.74 .. -10.10) quadrants between the east side lane and the east outer ring, alternating
                 NE / SE so every fleet size 20 / 25 / 30 is spread over both quadrants.
  * Fleet mapping: spawns.yaml lists Home_01..Home_30 in order -> agv_NN starts at Home_NN for EVERY fleet size;
                 agv_01..15 start exactly where they start on WP03+.
  * Minimum separation rule for a new Home: >= 0.90 m from every lane it does not use for access (the nearest
                 WP03+ Home is 1.20 m from its outer ring, Home_12 1.46 m from the north aisle).
  * world.sdf: WP03+ world + one floor plate per new Home (visual only; NOT loaded in Gazebo).

Usage (from ros2_ws/):  python3 -B src/core_sim/scripts/generate_wp03_plus_xl.py
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aco_graph import MapGeometry, md5, robot_model  # noqa: E402
import generate_aco_graph as gen  # noqa: E402
import generate_wp03_plus as plus  # noqa: E402

NAME = 'wp03_plus_xl'
XL_HOMES = {  # id: (x, y) -- order = fleet growth order (agv_NN at Home_NN)
    'Home_17': (-10.0, -3.78), 'Home_18': (10.0, -3.78), 'Home_19': (-10.0, -4.62), 'Home_20': (10.0, -4.62),
    'Home_21': (10.0, 5.60), 'Home_22': (10.0, -6.74), 'Home_23': (10.0, 6.44), 'Home_24': (10.0, -7.58),
    'Home_25': (10.0, 7.28), 'Home_26': (10.0, -8.42), 'Home_27': (10.0, 8.12), 'Home_28': (10.0, -9.26),
    'Home_29': (10.0, 8.96), 'Home_30': (10.0, -10.10),
}
N_HOMES = 30
MIN_LANE_DISTANCE = 0.90
EXPECTED = dict(plus.EXPECTED, Home=N_HOMES)


def stations_xl(wp03):
    st = plus.stations_plus(wp03)
    for name, (x, y) in XL_HOMES.items():
        st[name] = {'x': x, 'y': y, 'yaw': 0.0}
    order = [k for k in st if not k.startswith('Home')] + [f'Home_{i:02d}' for i in range(1, N_HOMES + 1)]
    return {k: st[k] for k in order}


def build_spec_xl(stations):
    """WP03+ spec unchanged, then every XL Home: a Home node and one staging node inserted into the inner and the
    outer lane segment that passes its row (the segment keeps its kind / area)."""
    nodes, corridors = plus.build_spec_plus({k: v for k, v in stations.items() if k not in XL_HOMES})
    corridors = list(corridors)
    by_name = {n['name']: n for n in nodes}
    for k, (name, (x, y)) in enumerate(XL_HOMES.items()):
        num = name.split('_')[1]
        side = 'W' if x < 0 else 'E'
        home = f'HOME_{num}'
        nodes.append({'id': 59 + k, 'name': home, 'x': x, 'y': y, 'kind': 'home', 'station': name, 'area': 'Home',
                      'service_point': True, 'goal_yaw': 0.0, 'kind_detail': 'home_pose', 'docking': 'none'})
        for tag, lane_x, base, area in (('IN', math.copysign(gen.X_INNER, x), 271,
                                         'west_side' if side == 'W' else 'east_side'),
                                        ('OUT', math.copysign(gen.X_OUTER, x), 301, 'outer_ring')):
            stage = f'{side}{tag}_H{num}'
            seg = [c for c in corridors
                   if by_name[c[0]]['x'] == lane_x and by_name[c[1]]['x'] == lane_x
                   and min(by_name[c[0]]['y'], by_name[c[1]]['y']) < y < max(by_name[c[0]]['y'], by_name[c[1]]['y'])]
            if len(seg) != 1:
                raise RuntimeError(f'{name}: expected one lane segment on x={lane_x} through y={y}, found {seg}')
            a, b, kind, carea = seg[0]
            node = {'id': base + k, 'name': stage, 'x': lane_x, 'y': y, 'kind': 'staging', 'area': area,
                    'serves': name}
            nodes.append(node)
            by_name[stage] = node
            i = corridors.index(seg[0])
            corridors[i:i + 1] = [(a, stage, kind, carea), (stage, b, kind, carea)]
            corridors.append((stage, home, 'home_access', 'Home'))
        by_name[home] = nodes[-3]
    return nodes, corridors


def lane_distances(nodes, corridors):
    """Per Home: distance from the Home pose to the nearest graph segment that is not one of its own access edges
    (a parked robot vs passing traffic)."""
    by_name = {n['name']: n for n in nodes}
    out = {}
    for h in (n for n in nodes if n['kind'] == 'home'):
        best = math.inf
        for a, b, kind, _ in corridors:
            if h['name'] in (a, b):
                continue
            if kind == 'home_access' and (by_name[a]['kind'] == 'home' or by_name[b]['kind'] == 'home'):
                continue                                    # other Homes' access rows are covered by home_access_report
            pa, pb = (by_name[a]['x'], by_name[a]['y']), (by_name[b]['x'], by_name[b]['y'])
            best = min(best, gen._point_segment_distance((h['x'], h['y']), pa, pb))
        out[h['station']] = round(best, 3)
    return out


def world_xl(src, dst):
    text = (src / 'world.sdf').read_text()
    models = []
    for name, (x, y) in XL_HOMES.items():
        models.append(f'''    <model name="csa_xl_{name}_floor"><static>true</static><pose>{x} {y} 0.01 0 0 0</pose>
      <link name="link"><visual name="frame"><pose>0 0 0.022 0 0 0</pose><geometry><box><size>0.35 0.5 0.01</size>
        </box></geometry><material><diffuse>0.09 0.13 0.19 1</diffuse></material></visual>
        <visual name="plate"><pose>0 0 0.029 0 0 0</pose><geometry><box><size>0.3 0.45 0.011</size></box></geometry>
        <material><diffuse>1.0 0.96 0.55 1</diffuse></material></visual></link></model>''')
    i = text.rindex('</world>')
    (dst / 'world.sdf').write_text(text[:i] + '\n'.join(models) + '\n  ' + text[i:])


def generate(ws):
    base, src, dst = ws / 'layouts/wp03', ws / 'layouts/wp03_plus', ws / f'layouts/{NAME}'
    core = ws / 'src/core_sim'
    dst.mkdir(exist_ok=True)
    wp03 = yaml.safe_load((base / 'docks.yaml').read_text())['stations']
    stations = stations_xl(wp03)
    (dst / 'docks.yaml').write_text(yaml.safe_dump({'stations': stations}, sort_keys=False))
    for f in ('map.yaml', 'map.pgm', 'traffic_corridors.yaml'):          # WP03+ map (walls) unchanged
        shutil.copyfile(src / f, dst / f)
    homes = [f'Home_{i:02d}' for i in range(1, N_HOMES + 1)]
    spawns = [{'x': stations[h]['x'], 'y': stations[h]['y'], 'yaw': 0.0} for h in homes]
    (dst / 'spawns.yaml').write_text(
        '# WP03+ XL: one spawn per Home, agv_NN starts at Home_NN for every fleet size (5 / 15 / 20 / 25 / 30).\n'
        + yaml.safe_dump({'robots': spawns}, sort_keys=False))
    world_xl(src, dst)

    model = robot_model(core)
    geo = MapGeometry(dst / 'map.yaml')
    nodes, corridors = build_spec_xl(stations)
    doc = gen.build_document(
        nodes, corridors, geo, model, map_yaml=dst / 'map.yaml', docks_path=dst / 'docks.yaml',
        name='csa_wp03_plus_xl_aco_navigation_graph', layout=f'layouts/{NAME}',
        generator='src/core_sim/scripts/generate_wp03_plus_xl.py',
        design_extra={'home_pitch_m': plus.HOME_PITCH, 'wall_clearance_m': plus.WALL_CLEARANCE,
                      'wall_thickness_m': plus.WALL_T, 'wall_inner_x_m': plus.WALL_X,
                      'wall_inner_y_south_m': plus.WALL_S, 'wall_inner_y_north_m': plus.WALL_N,
                      'min_home_lane_distance_m': MIN_LANE_DISTANCE},
        id_policy='WP03+ node ids unchanged (1-58, 101-264); XL Homes 59-72 (Home_17..30); their inner-lane staging '
                  '271-284, outer-lane staging 301-314; edges 1000 + 2*k (+1 reverse) for corridor C{k} of THIS file.')
    graph_path = dst / 'aco_navigation_graph.geojson'
    graph_path.write_text(json.dumps(doc, indent=1) + '\n')

    access, access_ok = plus.home_access_report(nodes, corridors, geo, model)
    lanes = lane_distances(nodes, corridors)
    for h, d in lanes.items():
        access[h]['min_distance_to_other_lanes_m'] = d
    lanes_ok = all(lanes[h] >= MIN_LANE_DISTANCE for h in XL_HOMES)
    import validate_aco_graph as val
    data, graph = val.load_graph(graph_path)
    res, _ = val.validate(data, graph, geo, model, stations, dst, core, data['csa'])
    checks = [{'id': c['id'], 'status': c['status'], 'title': c['title'], 'details': c['details'][:6]}
              for c in res.checks]
    manifest = {
        'layout': NAME, 'base_layout': 'wp03_plus', 'generator': 'src/core_sim/scripts/generate_wp03_plus_xl.py',
        'base_sources_md5': {f: md5(src / f) for f in ('docks.yaml', 'map.yaml', 'map.pgm', 'world.sdf',
                                                        'aco_navigation_graph.geojson', 'spawns.yaml')},
        'unchanged_from_wp03_plus': '42 physical bays, Home_01..16 poses, map (walls included), all WP03+ graph '
                                    'nodes; lane segments crossing a new Home row are split collinearly (same '
                                    'total length), world models',
        'added': {'homes': {k: list(v) for k, v in XL_HOMES.items()},
                  'home_staging_nodes': sorted(n['name'] for n in nodes if n['id'] >= 271)},
        'fleet_mapping': 'agv_NN starts at and returns to Home_NN (spawns.yaml order Home_01..Home_30)',
        'station_counts': EXPECTED,
        'min_home_lane_distance_rule_m': MIN_LANE_DISTANCE,
        'final_parking_arrival_check': 'pose',
        'detour_check': 'segments',
        'home_lane_distances_ok': lanes_ok,
        'home_access_all_enter_exit_both_sides': access_ok,
        'home_access': access,
        'graph': {'nodes': len(graph.nodes), 'directed_edges': len(graph.edges),
                  'validation': 'FAIL' if res.failed else 'PASS', 'checks': checks},
        'gazebo_validated': False,
        'notes': 'world.sdf is generated (WP03+ world + XL Home floor plates) and has NOT been loaded in Gazebo. '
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
    print(f"[{NAME}] graph {manifest['graph']['nodes']} nodes, {manifest['graph']['directed_edges']} edges, "
          f"validation {manifest['graph']['validation']}; Homes enter/exit both sides (2D geometry): "
          f"{manifest['home_access_all_enter_exit_both_sides']}; new Homes >= {MIN_LANE_DISTANCE} m from other "
          f"lanes: {manifest['home_lane_distances_ok']}")
    ok = not res.failed and manifest['home_access_all_enter_exit_both_sides'] and manifest['home_lane_distances_ok']
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
