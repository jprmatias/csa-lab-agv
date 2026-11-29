"""Static navigation graph for ACO route planning (ACO Phase 1, layout WP03).

Pure Python + numpy, no ROS imports: usable offline, in unit tests and later inside a ROS node.

Separation of concerns
  * NavGraph       : static topology + static geometry (loaded once from the GeoJSON file).
  * DynamicLayer   : per-edge dynamic state (closures, congestion penalties, future pheromone);
                     never written into the graph file.
  * MapGeometry    : occupancy map + exact Euclidean distance transform, used for validation only.

The GeoJSON file follows the Nav2 Route Server format (nav2_route::GeoJsonGraphFileLoader):
Point features are nodes, MultiLineString features are DIRECTED edges (startid -> endid),
ids are uint16, node/edge metadata is a flat or nested JSON object of scalars.
"""

import hashlib
import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

INF = float('inf')


# ----------------------------------------------------------------------------------------------
# Effective Nav2 geometry, merged exactly like multi_agv_nav_jetty.launch.py does it
# (nav2_safety_params.yaml <- physical_dock_safety.yaml <- nav2_dwb_baseline.yaml).
# ----------------------------------------------------------------------------------------------
def _apply_profile(params, profile):
    for key, value in profile.items():
        if isinstance(value, dict):
            _apply_profile(params.setdefault(key, {}), value)
        else:
            params[key] = value


def effective_nav2_params(core_dir):
    core = Path(core_dir)
    params = yaml.safe_load((core / 'config/nav2_safety_params.yaml').read_text())
    _apply_profile(params, yaml.safe_load((core / 'config/physical_dock_safety.yaml').read_text()))
    dwb = yaml.safe_load((core / 'config/nav2_dwb_baseline.yaml').read_text())
    params['controller_server']['ros__parameters']['FollowPath'] = (
        dwb['controller_server']['ros__parameters'].pop('FollowPath'))
    _apply_profile(params, dwb)
    return params


def _polygon(text):
    return [tuple(map(float, p)) for p in yaml.safe_load(text)]


def robot_model(core_dir):
    """Geometry the graph is validated against, read from the live configuration files."""
    p = effective_nav2_params(core_dir)
    g = p['global_costmap']['global_costmap']['ros__parameters']
    loc = p['local_costmap']['local_costmap']['ros__parameters']
    cm = p['collision_monitor']['ros__parameters']
    fp = p['controller_server']['ros__parameters']['FollowPath']
    stop = _polygon(cm['SafetyStop']['default_stop']['points'])
    slow = _polygon(cm['SafetySlow']['points'])
    hull = _polygon(cm['HullApproach']['points'])
    vs = p['velocity_smoother']['ros__parameters']
    return {
        'costmap_robot_radius_m': float(g['robot_radius']),
        'global_inflation_radius_m': float(g['inflation_layer']['inflation_radius']),
        'global_cost_scaling_factor': float(g['inflation_layer']['cost_scaling_factor']),
        'local_inflation_radius_m': float(loc['inflation_layer']['inflation_radius']),
        'cm_stop_half_x_m': max(abs(x) for x, _ in stop),
        'cm_stop_half_y_m': max(abs(y) for _, y in stop),
        'cm_slow_half_x_m': max(abs(x) for x, _ in slow),
        'cm_slow_half_y_m': max(abs(y) for _, y in slow),
        'hull_circumradius_m': round(max(math.hypot(x, y) for x, y in hull), 4),
        'dwb_max_vel_x_mps': float(fp['max_vel_x']),
        'dwb_max_vel_theta_rps': float(fp['max_vel_theta']),
        'smoother_max_vel_x_mps': float(vs['max_velocity'][0]),
        'planner_plugin': p['planner_server']['ros__parameters']['GridBased']['plugin'],
    }


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Occupancy map and distance transform
# ----------------------------------------------------------------------------------------------
def read_pgm(path):
    data = Path(path).read_bytes()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':
            pos = data.index(b'\n', pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    pos += 1  # single whitespace after maxval
    if tokens[0] != b'P5' or int(tokens[3]) != 255:
        raise ValueError(f'{path}: expected 8-bit binary P5 PGM')
    width, height = int(tokens[1]), int(tokens[2])
    pixels = np.frombuffer(data[pos:pos + width * height], dtype=np.uint8)
    if pixels.size != width * height:
        raise ValueError(f'{path}: truncated PGM')
    return pixels.reshape(height, width)


def _edt_1d(f):
    """Felzenszwalb & Huttenlocher squared distance transform of one line (list of floats)."""
    n = len(f)
    v = [0] * n
    z = [0.0] * (n + 1)
    d = [0.0] * n
    k = 0
    z[0], z[1] = -INF, INF
    for q in range(1, n):
        fq = f[q] + q * q
        while True:
            vk = v[k]
            s = (fq - (f[vk] + vk * vk)) / (2 * q - 2 * vk)
            if s <= z[k]:
                k -= 1
                continue
            break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = INF
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def distance_transform(blocked):
    """Exact Euclidean distance (in cells) from every cell centre to the nearest blocked cell centre."""
    big = 1e12
    h, w = blocked.shape
    f = np.where(blocked, 0.0, big)
    tmp = np.empty_like(f)
    for r in range(h):
        tmp[r, :] = _edt_1d(f[r, :].tolist())
    out = np.empty_like(f)
    for c in range(w):
        out[:, c] = _edt_1d(tmp[:, c].tolist())
    return np.sqrt(out)


class MapGeometry:
    """Map in Nav2 conventions. Grid row 0 is the BOTTOM row (y grows with row index)."""

    def __init__(self, map_yaml, unknown_is_obstacle=True):
        self.yaml_path = Path(map_yaml)
        spec = yaml.safe_load(self.yaml_path.read_text())
        if float(spec['origin'][2]) != 0.0:
            raise ValueError('rotated map origins are not supported')
        self.resolution = float(spec['resolution'])
        self.ox, self.oy = float(spec['origin'][0]), float(spec['origin'][1])
        self.image_path = self.yaml_path.parent / spec['image']
        img = read_pgm(self.image_path)[::-1].astype(np.float64)
        occ = img / 255.0 if int(spec.get('negate', 0)) else (255.0 - img) / 255.0
        self.occupied = occ > float(spec['occupied_thresh'])
        self.free = occ < float(spec['free_thresh'])
        self.unknown = ~self.occupied & ~self.free
        self.blocked = self.occupied | self.unknown if unknown_is_obstacle else self.occupied.copy()
        self.height, self.width = self.blocked.shape
        self.dist_m = distance_transform(self.blocked) * self.resolution
        self.extent = (self.ox, self.ox + self.width * self.resolution,
                       self.oy, self.oy + self.height * self.resolution)

    def cell(self, x, y):
        return (math.floor((y - self.oy) / self.resolution), math.floor((x - self.ox) / self.resolution))

    def inside(self, x, y):
        r, c = self.cell(x, y)
        return 0 <= r < self.height and 0 <= c < self.width

    def clearance(self, x, y):
        """Cell-centre distance to the nearest blocked cell centre (the Nav2 costmap metric)."""
        if not self.inside(x, y):
            return 0.0
        r, c = self.cell(x, y)
        return float(self.dist_m[r, c])

    def physical_clearance(self, x, y):
        """Conservative lower bound of the true distance from (x, y) to a blocked cell's surface."""
        return max(0.0, self.clearance(x, y) - self.resolution * math.sqrt(2.0))

    def is_free(self, x, y):
        if not self.inside(x, y):
            return False
        r, c = self.cell(x, y)
        return bool(self.free[r, c])

    def box_hits(self, x, y, yaw, half_x, half_y):
        """Number of blocked cells whose square intersects a robot-aligned box centred on (x, y)."""
        reach = math.hypot(half_x, half_y) + self.resolution
        if self.clearance(x, y) > reach + self.resolution:
            return 0
        r0, c0 = self.cell(x - reach, y - reach)
        r1, c1 = self.cell(x + reach, y + reach)
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, self.height - 1), min(c1, self.width - 1)
        sub = self.blocked[r0:r1 + 1, c0:c1 + 1]
        rows, cols = np.nonzero(sub)
        if rows.size == 0:
            return 0
        cx = self.ox + (cols + c0 + 0.5) * self.resolution - x
        cy = self.oy + (rows + r0 + 0.5) * self.resolution - y
        cs, sn = math.cos(yaw), math.sin(yaw)
        lx = cx * cs + cy * sn
        ly = -cx * sn + cy * cs
        half = self.resolution / 2.0
        return int(np.count_nonzero((np.abs(lx) <= half_x + half) & (np.abs(ly) <= half_y + half)))

    def free_width(self, x, y, yaw, cap=4.0):
        """Static free width perpendicular to heading yaw through (x, y): left + right ray lengths (capped)."""
        total = 0.0
        step = self.resolution / 2.0
        for side in (1.0, -1.0):
            nx, ny = -math.sin(yaw) * side, math.cos(yaw) * side
            d = 0.0
            while d < cap / 2.0:
                px, py = x + nx * (d + step), y + ny * (d + step)
                if not self.inside(px, py):
                    break
                r, c = self.cell(px, py)
                if self.blocked[r, c]:
                    break
                d += step
            total += d
        return total

    def segment_profile(self, a, b, model, step=None):
        """Static feasibility profile of a straight segment a -> b for the configured robot."""
        step = step or self.resolution / 2.0
        length = math.dist(a, b)
        n = max(1, math.ceil(length / step))
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        min_clear, argmin = INF, a
        stop_hits = slow_hits = 0
        blocked_samples = 0
        min_width = INF
        for i in range(n + 1):
            t = i / n
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            c = self.clearance(x, y)
            if c < min_clear:
                min_clear, argmin = c, (x, y)
            if c <= 0.0:
                blocked_samples += 1
            stop_hits += self.box_hits(x, y, yaw, model['cm_stop_half_x_m'], model['cm_stop_half_y_m'])
            slow_hits += self.box_hits(x, y, yaw, model['cm_slow_half_x_m'], model['cm_slow_half_y_m'])
            if i % 4 == 0 or i == n:
                min_width = min(min_width, self.free_width(x, y, yaw))
        return {
            'min_free_width_m': min_width,
            'length_m': length,
            'min_clearance_m': min_clear,
            'min_physical_clearance_m': max(0.0, min_clear - self.resolution * math.sqrt(2.0)),
            'min_clearance_at': argmin,
            'blocked_samples': blocked_samples,
            'cm_stop_static_hits': stop_hits,
            'cm_slow_static_hits': slow_hits,
            'samples': n + 1,
        }


def inflation_cost(distance, model):
    """Nav2 InflationLayer cost (0..254) for a cell-centre distance, with the global costmap parameters."""
    r_in = model['costmap_robot_radius_m']
    if distance <= 0.0:
        return 254
    if distance <= r_in:
        return 253
    if distance > model['global_inflation_radius_m']:
        return 0
    return int(round(252 * math.exp(-model['global_cost_scaling_factor'] * (distance - r_in))))


def clearance_class(distance, model):
    """open: outside inflation; normal: inflated but a CM stop box fits; tight: CM-sensitive; infeasible."""
    if distance <= model['costmap_robot_radius_m'] + 0.05:
        return 'infeasible'
    if distance < math.hypot(model['cm_stop_half_x_m'], model['cm_stop_half_y_m']) + 0.02:
        return 'tight'
    if distance <= model['global_inflation_radius_m']:
        return 'normal'
    return 'open'


# ----------------------------------------------------------------------------------------------
# Static graph
# ----------------------------------------------------------------------------------------------
@dataclass
class Node:
    id: int
    name: str
    x: float
    y: float
    kind: str
    meta: dict = field(default_factory=dict)

    @property
    def xy(self):
        return (self.x, self.y)

    @property
    def service_point(self):
        return bool(self.meta.get('service_point', False))


@dataclass
class Edge:
    id: int
    start: int
    end: int
    cost: float
    meta: dict = field(default_factory=dict)

    @property
    def length(self):
        return float(self.meta.get('length_m', self.cost))


class NavGraph:
    """Immutable static graph with a compact CSR adjacency (index-based)."""

    def __init__(self, nodes, edges, header=None):
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.header = header or {}
        self.node_index = {n.id: i for i, n in enumerate(self.nodes)}
        self.edge_index = {e.id: i for i, e in enumerate(self.edges)}
        self.by_name = {n.name: n for n in self.nodes}
        out = [[] for _ in self.nodes]
        for ei, e in enumerate(self.edges):
            if e.start in self.node_index and e.end in self.node_index:
                out[self.node_index[e.start]].append(ei)
        self.offsets = [0]
        self.adj_edge = []
        for lst in out:
            lst.sort(key=lambda ei: self.edges[ei].id)
            self.adj_edge.extend(lst)
            self.offsets.append(len(self.adj_edge))
        self.adj_target = [self.node_index.get(self.edges[ei].end, -1) for ei in self.adj_edge]
        self.static_cost = np.array([e.cost for e in self.edges], dtype=np.float64)
        self.static_time = np.array([float(e.meta.get('nominal_time_s', e.cost)) for e in self.edges])

    # -- IO ------------------------------------------------------------------------------------
    @classmethod
    def from_geojson(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data):
        nodes, edges = [], []
        for f in data['features']:
            p = f['properties']
            g = f['geometry']
            if g['type'] == 'Point':
                meta = dict(p.get('metadata', {}))
                nodes.append(Node(int(p['id']), str(meta.get('name', p['id'])),
                                  float(g['coordinates'][0]), float(g['coordinates'][1]),
                                  str(meta.get('kind', 'unknown')), meta))
            elif g['type'] == 'MultiLineString':
                edges.append(Edge(int(p['id']), int(p['startid']), int(p['endid']),
                                  float(p.get('cost', 0.0)), dict(p.get('metadata', {}))))
            else:
                raise ValueError(f"unsupported geometry {g['type']}")
        graph = cls(nodes, edges, data.get('csa', {}))
        graph.raw = data
        return graph

    # -- queries -------------------------------------------------------------------------------
    def node(self, ref):
        if isinstance(ref, str):
            return self.by_name[ref]
        return self.nodes[self.node_index[ref]]

    def out_edges(self, node_idx):
        for k in range(self.offsets[node_idx], self.offsets[node_idx + 1]):
            yield self.adj_edge[k], self.adj_target[k]

    def shortest_path(self, source, target=None, weights=None, banned_edges=(), transit_service_points=False):
        """Deterministic Dijkstra. source/target: node id or name. weights: per-edge-index array.

        transit_service_points=False forbids passing THROUGH a station access / home node (they are
        stopping points where robots dock or park); it never forbids them as source or target.
        Returns (cost, [node ids], [edge ids]) for a target, or the distance list for target=None.
        """
        w = self.static_cost if weights is None else weights
        s = self.node_index[self.node(source).id]
        t = None if target is None else self.node_index[self.node(target).id]
        banned = set(banned_edges)
        dist = [INF] * len(self.nodes)
        prev = [-1] * len(self.nodes)
        dist[s] = 0.0
        heap = [(0.0, self.nodes[s].id, s)]
        while heap:
            d, _, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if u == t:
                break
            if u != s and not transit_service_points and self.nodes[u].service_point:
                continue
            for ei, v in self.out_edges(u):
                if v < 0 or ei in banned or not math.isfinite(w[ei]):
                    continue
                nd = d + w[ei]
                if nd < dist[v] - 1e-12 or (abs(nd - dist[v]) <= 1e-12 and prev[v] >= 0
                                            and self.edges[ei].id < self.edges[prev[v]].id):
                    dist[v] = nd
                    prev[v] = ei
                    heapq.heappush(heap, (nd, self.nodes[v].id, v))
        if t is None:
            return dist
        if not math.isfinite(dist[t]):
            return INF, [], []
        path_e = []
        v = t
        while v != s:
            ei = prev[v]
            path_e.append(ei)
            v = self.node_index[self.edges[ei].start]
        path_e.reverse()
        node_ids = [self.nodes[s].id] + [self.edges[ei].end for ei in path_e]
        return dist[t], node_ids, [self.edges[ei].id for ei in path_e]

    def route_geometry(self, node_ids):
        pts = [self.node(i).xy for i in node_ids]
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        turns = []
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            h1 = math.atan2(b[1] - a[1], b[0] - a[0])
            h2 = math.atan2(c[1] - b[1], c[0] - b[0])
            turns.append(abs(math.remainder(h2 - h1, math.tau)))
        return {'length_m': length, 'turn_total_rad': sum(turns),
                'turns_over_30deg': sum(1 for x in turns if x > math.radians(30))}

    def corridor_edges(self, edge_ids):
        """All directed edges (both directions) of the corridors used by the given edges."""
        corridors = {self.edges[self.edge_index[e]].meta.get('corridor') for e in edge_ids}
        return {i for i, e in enumerate(self.edges) if e.meta.get('corridor') in corridors}


class DynamicLayer:
    """Dynamic per-edge state kept OUT of the static graph (closures, congestion, future pheromone).

    Phase 1 only provides the container and the effective-weight rule; nothing here is a traffic policy.
    """

    def __init__(self, graph):
        self.graph = graph
        n = len(graph.edges)
        self.closed = np.zeros(n, dtype=bool)
        self.penalty_s = np.zeros(n)
        self.pheromone = np.ones(n)  # placeholder for ACO Phase 2, unused by the weight rule

    def close_corridor(self, corridor):
        for i, e in enumerate(self.graph.edges):
            if e.meta.get('corridor') == corridor:
                self.closed[i] = True

    def weights(self):
        w = self.graph.static_time + self.penalty_s
        return np.where(self.closed, INF, w)


# ----------------------------------------------------------------------------------------------
# Graph algorithms used by the validator
# ----------------------------------------------------------------------------------------------
def strongly_connected_components(graph):
    """Iterative Tarjan. Returns a list of components (lists of node indices)."""
    n = len(graph.nodes)
    index = [-1] * n
    low = [0] * n
    on = [False] * n
    stack, comps, counter = [], [], 0
    for root in range(n):
        if index[root] >= 0:
            continue
        work = [(root, iter(list(graph.out_edges(root))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on[root] = True
        while work:
            u, it = work[-1]
            advanced = False
            for _, v in it:
                if v < 0:
                    continue
                if index[v] < 0:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on[v] = True
                    work.append((v, iter(list(graph.out_edges(v)))))
                    advanced = True
                    break
                if on[v]:
                    low[u] = min(low[u], index[v])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[u])
            if low[u] == index[u]:
                comp = []
                while True:
                    v = stack.pop()
                    on[v] = False
                    comp.append(v)
                    if v == u:
                        break
                comps.append(comp)
    return comps


def undirected_bridges_and_cuts(graph):
    """Bridges (corridor names) and articulation points (node indices) of the undirected corridor graph."""
    n = len(graph.nodes)
    adj = [[] for _ in range(n)]
    seen = set()
    for e in graph.edges:
        c = e.meta.get('corridor')
        if c in seen or e.start not in graph.node_index or e.end not in graph.node_index:
            continue
        seen.add(c)
        a, b = graph.node_index[e.start], graph.node_index[e.end]
        adj[a].append((b, c))
        adj[b].append((a, c))
    disc = [-1] * n
    low = [0] * n
    bridges, cuts = [], set()
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        disc[root] = low[root] = t
        t += 1
        children = 0
        work = [(root, None, iter(adj[root]))]
        while work:
            u, pc, it = work[-1]
            advanced = False
            for v, c in it:
                if c == pc:
                    continue
                if disc[v] < 0:
                    disc[v] = low[v] = t
                    t += 1
                    if u == root:
                        children += 1
                    work.append((v, c, iter(adj[v])))
                    advanced = True
                    break
                low[u] = min(low[u], disc[v])
            if advanced:
                continue
            work.pop()
            if work:
                p = work[-1][0]
                low[p] = min(low[p], low[u])
                if low[u] > disc[p]:
                    bridges.append(pc)
                if p != root and low[u] >= disc[p]:
                    cuts.add(p)
        if children > 1:
            cuts.add(root)
    return bridges, sorted(cuts)
