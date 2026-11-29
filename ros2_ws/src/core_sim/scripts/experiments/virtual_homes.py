#!/usr/bin/env python3
"""EXPLORATORY 35-AGV extension: WP03+ XL + five TEMPORARY VIRTUAL Homes. Nothing in layouts/ or csa2d/ is modified.

A derived layout directory (results/final_campaign/virtual_homes/wp03_plus_xl_v35) is generated from the unchanged
WP03+ XL files: map, walls, stations, Home_01..30, every node and every edge keep their values and order; only five
Home service points, with one straight access edge (both directions) each from an EXISTING staging node of the east inner lane
(EIN_H21/23/25/27/29), are appended. No lane, staging node, station or capacity is added or changed. The Homes stand in
the empty north-east room (between the Rejected block and the east inner lane), yaw 0 as all Homes; they are service
points, which routing never transits, so no shortcut appears. Homes and 'spawns.yaml' entries 31..35 are the same for
every seed and configuration.

  python experiments/virtual_homes.py --generate     write + validate the derived layout (idempotent)
  python experiments/virtual_homes.py <run_csa2d arguments, --layout wp03_plus_xl, --agvs N>   headless run; N up to 35

The runner passes the CLI arguments through csa2d.cli unchanged except the two limits of the CLI parser (layout choice,
agvs <= 30), which are applied to the resulting SimConfig.
"""
from __future__ import annotations
import copy, dataclasses, json, math, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
import yaml                                                                       # noqa: E402

WORKSPACE = SCRIPTS.parents[3]
BASE = WORKSPACE / 'ros2_ws/layouts/wp03_plus_xl'
DERIVED = WORKSPACE / 'results/final_campaign/virtual_homes/wp03_plus_xl_v35'
MAX_AGVS = 35
VIRTUAL = {  # id: (x, y, existing staging node)
    'Home_31': (7.0, 5.60, 'EIN_H21'), 'Home_32': (7.0, 7.28, 'EIN_H25'), 'Home_33': (7.0, 8.96, 'EIN_H29'),
    'Home_34': (5.4, 6.44, 'EIN_H23'), 'Home_35': (5.4, 8.12, 'EIN_H27'),
}


def generate():
    from aco_graph import MapGeometry, md5, robot_model
    import generate_aco_graph as gen
    import validate_aco_graph as val
    from csa2d import CORE_DIR
    from csa2d.layout import load_layout, validate_layout
    DERIVED.mkdir(parents=True, exist_ok=True)
    for f in ('map.yaml', 'map.pgm', 'traffic_corridors.yaml', 'world.sdf'):
        shutil.copyfile(BASE / f, DERIVED / f)
    stations = yaml.safe_load((BASE / 'docks.yaml').read_text())['stations']
    for h, (x, y, _) in VIRTUAL.items():
        stations[h] = {'x': x, 'y': y, 'yaw': 0.0}
    (DERIVED / 'docks.yaml').write_text(yaml.safe_dump({'stations': stations}, sort_keys=False))
    spawns = yaml.safe_load((BASE / 'spawns.yaml').read_text())['robots']
    spawns += [{'x': x, 'y': y, 'yaw': 0.0} for x, y, _ in VIRTUAL.values()]
    (DERIVED / 'spawns.yaml').write_text('# WP03+ XL spawns 1..30 unchanged + 5 TEMPORARY virtual Homes (exploratory)\n'
                                         + yaml.safe_dump({'robots': spawns}, sort_keys=False))
    doc = json.loads((BASE / 'aco_navigation_graph.geojson').read_text())
    base_features = copy.deepcopy(doc['features'])
    nodes = {f['properties']['metadata']['name']: f for f in base_features if f['geometry']['type'] == 'Point'}
    used = {f['properties']['id'] for f in nodes.values()}
    max_edge = max(f['properties']['id'] for f in base_features if f['geometry']['type'] != 'Point')
    max_corr = max(int(f['properties']['metadata']['corridor'][1:]) for f in base_features
                   if f['geometry']['type'] != 'Point')
    model, geo = robot_model(CORE_DIR), MapGeometry(DERIVED / 'map.yaml')
    # gen.build_document on the new nodes + their (existing) staging nodes gives exactly the attributes of other Homes
    spec, corridors = [], []
    for k, (h, (x, y, stage)) in enumerate(VIRTUAL.items()):
        num = h.split('_')[1]
        nid = 73 + k
        assert nid not in used
        s = nodes[stage]
        spec.append({'id': s['properties']['id'], 'name': stage, 'x': s['geometry']['coordinates'][0],
                     'y': s['geometry']['coordinates'][1], 'kind': 'staging'})
        spec.append({'id': nid, 'name': f'HOME_{num}', 'x': x, 'y': y, 'kind': 'home', 'station': h, 'area': 'Home',
                     'service_point': True, 'goal_yaw': 0.0, 'kind_detail': 'home_pose', 'docking': 'none'})
        corridors.append((stage, f'HOME_{num}', 'home_access', 'Home'))
    part = gen.build_document(spec, corridors, geo, model, map_yaml=DERIVED / 'map.yaml',
                              docks_path=DERIVED / 'docks.yaml')
    k = 0
    for f in part['features']:
        p = f['properties']
        if f['geometry']['type'] == 'Point':
            if p['metadata']['kind'] == 'home':
                doc['features'].append(f)
        else:
            e, d = divmod(k, 2)
            p['id'] = max_edge + 1 + k
            p['metadata']['corridor'] = f'C{max_corr + 1 + e:03d}'
            p['metadata']['reverse_edge_id'] = p['id'] + (1 if d == 0 else -1)
            doc['features'].append(f)
            k += 1
    doc['name'] = 'csa_wp03_plus_xl_v35_virtual_homes'
    doc['csa'] = dict(doc['csa'], sources=part['csa']['sources'], generator='experiments/virtual_homes.py')
    assert doc['features'][:len(base_features)] == base_features            # base graph untouched, appended only
    (DERIVED / 'aco_navigation_graph.geojson').write_text(json.dumps(doc, indent=1) + '\n')

    # geometry report
    man = yaml.safe_load((BASE / 'layout.yaml').read_text())
    lay0 = load_layout(BASE)
    segs = [(lay0.graph.node(e.start), lay0.graph.node(e.end)) for e in lay0.graph.edges]
    homes = {h: (stations[h]['x'], stations[h]['y']) for h in stations if h.startswith('Home')}
    stop_diag = math.hypot(model['cm_stop_half_x_m'], model['cm_stop_half_y_m'])
    report, ok = {}, True
    for h, (x, y, stage) in VIRTUAL.items():
        s = nodes[stage]['geometry']['coordinates']
        others = [v for k2, v in homes.items() if k2 != h]
        prof = geo.segment_profile((x, y), tuple(s), model, step=0.05)
        lane = min(gen._point_segment_distance((x, y), a.xy, b.xy) for a, b in segs)
        bays = min(min(math.dist((x, y), (b['x'], b['y'])), math.dist((x, y), (b['approach']['x'], b['approach']['y'])))
                   for b in lay0.bays.values())
        r = {'xy': [x, y], 'access_from': stage, 'access_length_m': round(math.dist((x, y), s), 3),
             'map_clearance_m': round(geo.clearance(x, y), 3),
             'min_access_map_clearance_m': round(prof['min_clearance_m'], 3),
             'cm_stop_static_hits': int(prof['cm_stop_static_hits']),
             'nearest_other_home_m': round(min(math.dist((x, y), o) for o in others), 3),
             'parked_home_to_access_segment_m': round(min(gen._point_segment_distance(o, (x, y), tuple(s))
                                                          for o in others), 3),
             'min_distance_to_any_base_lane_m': round(lane, 3), 'nearest_bay_or_approach_m': round(bays, 3)}
        r['ok'] = (r['map_clearance_m'] > stop_diag and r['min_access_map_clearance_m'] > stop_diag
                   and not r['cm_stop_static_hits'] and r['nearest_other_home_m'] - 0.30 > stop_diag
                   and r['parked_home_to_access_segment_m'] >= 0.84 - 1e-9 and lane >= 0.90 and bays > 1.2)
        report[h] = r
        ok &= r['ok']
        man['home_access'][h] = {'station': h, 'xy': [x, y], 'corridor_both_sides': False, 'virtual_temporary': True,
                                 'enter_exit_both_sides': False, 'single_sided_access_ok': bool(r['ok'])}
    man.update(layout='wp03_plus_xl_v35', base_layout='wp03_plus_xl', generator='experiments/virtual_homes.py',
               exploratory='5 TEMPORARY virtual Homes (Home_31..35); not a factory layout, never loaded in Gazebo')
    man['station_counts'] = dict(man['station_counts'], Home=MAX_AGVS)
    (DERIVED / 'layout.yaml').write_text(yaml.safe_dump(man, sort_keys=False, width=110))
    lay = load_layout(DERIVED)
    v = validate_layout(lay)
    data, graph = val.load_graph(DERIVED / 'aco_navigation_graph.geojson')
    res, _ = val.validate(data, graph, geo, model, stations, DERIVED, CORE_DIR, data['csa'])
    # station-to-station routes unchanged
    same = True
    for a in lay0.station_node.values():
        for b in lay0.station_node.values():
            if a < b and abs(lay0.graph.shortest_path(a, b)[0] - lay.graph.shortest_path(a, b)[0]) > 1e-9:
                same = False
    from docking_manager import DockingManager
    dm = DockingManager(DERIVED / 'docks.yaml', robot_radius=lay.nav2['costmap_robot_radius'],
                        goal_tolerance=lay.nav2['xy_goal_tolerance'],
                        localization_margin=lay.nav2['map_resolution'], expected=lay.counts)
    conflicts = {h: sorted(set(dm.conflicts[h]) - {h}) for h in VIRTUAL}
    out = {'virtual_homes': report, 'geometry_ok': bool(ok), 'layout_validation': v,
           'graph_checks': [{'id': c['id'], 'status': c['status'], 'details': c['details'][:3]} for c in res.checks],
           'base_station_route_lengths_unchanged': same, 'docking_conflicts_of_virtual_homes': conflicts,
           'base_md5': {f.name: md5(f) for f in sorted(BASE.iterdir()) if f.is_file()}}
    (DERIVED.parent / 'validation.json').write_text(json.dumps(out, indent=1))
    return out


def main(argv):
    if argv[:1] == ['--generate']:
        out = generate()
        for h, r in out['virtual_homes'].items():
            print(h, r)
        print('geometry_ok', out['geometry_ok'], '| layout ok', out['layout_validation']['ok'],
              '| base routes unchanged', out['base_station_route_lengths_unchanged'],
              '| conflicts', out['docking_conflicts_of_virtual_homes'])
        for c in out['layout_validation']['checks'] + out['graph_checks']:
            print(c['id'], c.get('status', c.get('ok')), c.get('detail', c.get('details')))
        return 0
    from csa2d import cli
    from csa2d.engine import Simulation
    argv = list(argv)
    i = argv.index('--agvs') + 1
    n = int(argv[i])
    if not 1 <= n <= MAX_AGVS:
        raise SystemExit(f'1..{MAX_AGVS} AGVs')
    argv[i] = str(min(n, 30))
    _, cfg, out_dir = cli.parse_config(argv)
    if cfg.layout != 'wp03_plus_xl':
        raise SystemExit('virtual Homes extend wp03_plus_xl only')
    cfg = dataclasses.replace(cfg, agvs=n, layout=str(DERIVED))
    sim = Simulation(cfg)
    try:
        sim.run()
    except Exception as exc:
        sim.abort(f'{type(exc).__name__}: {exc}')
    return cli.finish(sim, out_dir)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
