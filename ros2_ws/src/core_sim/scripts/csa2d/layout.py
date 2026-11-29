"""Layout loading: ONE source of truth per layout directory (docks.yaml, map.yaml/map.pgm, graph GeoJSON, spawns.yaml,
world.sdf). Nothing is re-entered by hand: stations, bays, Homes and lanes come from the same files Gazebo/Nav2 use.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import CORE_DIR, LAYOUTS
from aco_graph import MapGeometry, NavGraph, robot_model
from traffic_coordination import FreeMap

AREAS = ('Warehouse', 'Assembly', 'Quality', 'Rework', 'Rejected', 'Dispatch', 'Home')
AREA_COLOURS = {  # world.sdf zone diffuse colours (RGB 0-255), Home = home_zone colour
    'Warehouse': (51, 128, 204), 'Assembly': (204, 102, 26), 'Quality': (51, 204, 51), 'Dispatch': (153, 51, 204),
    'Rework': (204, 51, 51), 'Rejected': (128, 128, 128), 'Home': (204, 204, 51),
}


@dataclass
class Shape:
    """Static 2D shape from world.sdf: an oriented rectangle (centre, yaw, size) in the map frame."""
    name: str
    kind: str              # zone | divider | platform | end_divider | wall | home_zone | home_plate
    x: float
    y: float
    yaw: float
    sx: float
    sy: float
    colour: tuple
    collision: bool

    def corners(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        hx, hy = self.sx / 2, self.sy / 2
        return [(self.x + c * dx - s * dy, self.y + s * dx + c * dy)
                for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def _pose(text):
    v = [float(t) for t in (text or '').split()] if text and text.strip() else []
    v += [0.0] * (6 - len(v))
    return v[0], v[1], v[5]


def _compose(a, b):
    x, y, t = a
    c, s = math.cos(t), math.sin(t)
    return x + c * b[0] - s * b[1], y + s * b[0] + c * b[1], t + b[2]


def _colour(el):
    d = el.find('material/diffuse') if el is not None else None
    if d is None or not d.text:
        return (160, 160, 160)
    r, g, b = (float(t) for t in d.text.split()[:3])
    return (int(r * 255), int(g * 255), int(b * 255))


def parse_world(path):
    """Collision boxes and the main floor/zone visuals of world.sdf (label pixel boxes are skipped)."""
    world = ET.parse(path).getroot().find('world')
    shapes = []
    for m in world.findall('model'):
        mname = m.get('name')
        mp = _pose(m.findtext('pose'))
        for link in m.findall('link'):
            lp = _compose(mp, _pose(link.findtext('pose')))
            for col in link.findall('collision'):
                box = col.find('geometry/box/size')
                if box is None:
                    continue
                sx, sy, _ = (float(t) for t in box.text.split())
                x, y, yaw = _compose(lp, _pose(col.findtext('pose')))
                cname = col.get('name')
                vis = next((v for v in link.findall('visual') if v.get('name', '').startswith(cname.split('_')[0])), None)
                kind = ('wall' if 'wall' in mname else 'zone' if mname.endswith('_zone') else
                        'end_divider' if cname == 'end_divider' else 'platform' if 'platform' in cname else 'divider')
                if kind == 'zone':
                    vis = link.find('visual')
                shapes.append(Shape(f'{mname}/{link.get("name")}/{cname}', kind, x, y, yaw, sx, sy,
                                    _colour(vis), True))
            if mname.startswith('home_zone') or mname.endswith('_floor'):
                for v in link.findall('visual'):
                    vn = v.get('name', '')
                    if not (vn == 'visual' or 'floor_plate' in vn or vn == 'plate'):
                        continue
                    box = v.find('geometry/box/size')
                    if box is None:
                        continue
                    sx, sy, _ = (float(t) for t in box.text.split())
                    x, y, yaw = _compose(lp, _pose(v.findtext('pose')))
                    shapes.append(Shape(f'{mname}/{vn}', 'home_zone' if vn == 'visual' else 'home_plate',
                                        x, y, yaw, sx, sy, _colour(v), False))
    return shapes


def area_of(station_id):
    return station_id.rsplit('_', 1)[0]


@dataclass
class Layout:
    name: str
    path: Path
    stations: dict
    graph: NavGraph
    geo: MapGeometry
    freemap: FreeMap
    spawns: list
    shapes: list
    model: dict
    nav2: dict
    station_node: dict = field(default_factory=dict)   # station id -> graph node name (ACC_x / HOME_xx)
    manifest: dict = field(default_factory=dict)

    @property
    def counts(self):
        return dict(Counter(area_of(s) for s in self.stations))

    @property
    def bays(self):
        return {k: v for k, v in self.stations.items() if 'approach' in v}

    @property
    def homes(self):
        return [k for k in self.stations if area_of(k) == 'Home']

    def bounds(self):
        xs = [p[0] for s in self.shapes for p in s.corners()] + [n.x for n in self.graph.nodes]
        ys = [p[1] for s in self.shapes for p in s.corners()] + [n.y for n in self.graph.nodes]
        return min(xs) - 1.0, max(xs) + 1.0, min(ys) - 1.0, max(ys) + 1.0


def load_layout(name_or_path, core_dir=CORE_DIR) -> Layout:
    path = Path(name_or_path)
    if not path.is_dir():
        path = LAYOUTS / str(name_or_path)
    if not path.is_dir():
        raise FileNotFoundError(f'layout directory not found: {name_or_path}')
    stations = yaml.safe_load((path / 'docks.yaml').read_text())['stations']
    graph = NavGraph.from_geojson(path / 'aco_navigation_graph.geojson')
    geo = MapGeometry(path / 'map.yaml')
    freemap = FreeMap(path / 'map.yaml')
    spawns = yaml.safe_load((path / 'spawns.yaml').read_text())['robots']
    shapes = parse_world(path / 'world.sdf') if (path / 'world.sdf').is_file() else []
    model = robot_model(core_dir)
    safety = yaml.safe_load((Path(core_dir) / 'config/nav2_safety_params.yaml').read_text())
    goal_tol = safety['controller_server']['ros__parameters']['general_goal_checker']['xy_goal_tolerance']
    radius = max(safety[k][k]['ros__parameters']['robot_radius'] for k in ('local_costmap', 'global_costmap'))
    nav2 = {'xy_goal_tolerance': float(goal_tol), 'costmap_robot_radius': float(radius),
            'map_resolution': float(yaml.safe_load((path / 'map.yaml').read_text())['resolution'])}
    station_node = {n.meta['station']: n.name for n in graph.nodes if 'station' in n.meta}
    manifest = yaml.safe_load((path / 'layout.yaml').read_text()) if (path / 'layout.yaml').is_file() else {}
    return Layout(path.name, path, stations, graph, geo, freemap, spawns, shapes, model, nav2, station_node, manifest)


def validate_layout(lay: Layout) -> dict:
    """Fidelity / consistency checks of a loaded layout (test I). Returns {'ok': bool, 'checks': [...]}."""
    checks = []

    def add(cid, ok, detail=''):
        checks.append({'id': cid, 'ok': bool(ok), 'detail': detail})

    g = lay.graph
    add('stations_have_one_graph_node', set(lay.station_node) == set(lay.stations),
        f'{len(lay.station_node)} nodes for {len(lay.stations)} stations')
    bad = []
    for sid, st in lay.stations.items():
        n = g.node(lay.station_node[sid]) if sid in lay.station_node else None
        target = st.get('approach', st)
        if n is None or math.dist(n.xy, (target['x'], target['y'])) > 1e-6:
            bad.append(sid)
        if 'approach' in st:
            yaw = st['yaw']
            ax, ay = st['approach']['x'], st['approach']['y']
            along = (st['x'] - ax) * math.cos(yaw) + (st['y'] - ay) * math.sin(yaw)
            lat = -(st['x'] - ax) * math.sin(yaw) + (st['y'] - ay) * math.cos(yaw)
            if not (0.9 < along < 1.2 and abs(lat) < 1e-6 and abs(math.remainder(st['approach']['yaw'] - yaw, math.tau)) < 1e-6):
                bad.append(f'{sid}:axis')
    add('graph_nodes_at_authoritative_poses', not bad, ','.join(bad))
    # no edge through occupied/unknown cells (sampled at map resolution)
    through = []
    for e in g.edges:
        a, b = g.node(e.start).xy, g.node(e.end).xy
        n = max(1, int(math.dist(a, b) / (lay.geo.resolution / 2)))
        if any(lay.geo.clearance(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) <= 0 for i in range(n + 1)):
            through.append(e.id)
    add('no_edge_through_obstacles', not through, f'{len(through)} edges')
    # every Home / station reachable from every other station access (static graph, forbid transit)
    from aco_graph import strongly_connected_components
    comps = strongly_connected_components(g)
    add('graph_strongly_connected', len(comps) == 1, f'{len(comps)} components')
    unreachable = []
    homes = [lay.station_node[h] for h in lay.homes]
    src = lay.station_node[next(k for k in lay.stations if area_of(k) == 'Warehouse')]
    for h in homes:
        c1, _, _ = g.shortest_path(src, h)
        c2, _, _ = g.shortest_path(h, src)
        if not (math.isfinite(c1) and math.isfinite(c2)):
            unreachable.append(h)
    add('all_homes_connected_both_ways', not unreachable, ','.join(unreachable))
    # spawns: inside free space, separated, attachable
    sp_bad = [i for i, s in enumerate(lay.spawns) if lay.geo.clearance(s['x'], s['y']) < lay.model['costmap_robot_radius_m']]
    add('spawns_in_free_space', not sp_bad, str(sp_bad))
    sep = min((math.dist((a['x'], a['y']), (b['x'], b['y'])) for i, a in enumerate(lay.spawns)
               for b in lay.spawns[i + 1:]), default=math.inf)
    add('spawns_separated_by_body_clearance', sep >= 0.60, f'min {sep:.2f} m')
    # world geometry consistent with bays: two dividers flank each bay at +/- width/2
    if lay.shapes:
        div = [s for s in lay.shapes if s.kind in ('divider', 'end_divider')]
        miss = []
        for sid, st in lay.bays.items():
            yaw = st['yaw']
            nx, ny = -math.sin(yaw), math.cos(yaw)
            for side in (-1, 1):
                px, py = st['x'] + side * nx * st['width'] / 2, st['y'] + side * ny * st['width'] / 2
                if not any(math.dist((d.x, d.y), (px, py)) < 0.2 for d in div):
                    miss.append(f'{sid}{"+" if side > 0 else "-"}')
        add('world_dividers_flank_every_bay', not miss, ','.join(miss[:8]))
        bay_clear = min(lay.geo.clearance(st['x'], st['y']) for st in lay.bays.values())
        add('robot_fits_in_bays_on_map', bay_clear >= 0.22 - lay.geo.resolution, f'min clearance {bay_clear:.3f} m')
    return {'layout': lay.name, 'ok': all(c['ok'] for c in checks), 'checks': checks,
            'counts': lay.counts, 'nodes': len(g.nodes), 'edges': len(g.edges)}
