#!/usr/bin/env python3
"""Offline unit tests for the ACO Phase 1 navigation graph (no ROS, no Gazebo).

Run from ros2_ws/:  python3 -B src/core_sim/scripts/test_aco_graph.py
"""

import copy
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from aco_graph import (DynamicLayer, MapGeometry, NavGraph, distance_transform, robot_model,  # noqa: E402
                       strongly_connected_components)
import validate_aco_graph as V  # noqa: E402

WS = HERE.parents[2]
LAYOUT = WS / 'layouts/wp03'
CORE = WS / 'src/core_sim'
GRAPH = LAYOUT / 'aco_navigation_graph.geojson'


def statuses(res):
    return {c['id']: c['status'] for c in res.checks}


class GraphFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(GRAPH.read_text())
        cls.geo = MapGeometry(LAYOUT / 'map.yaml')
        cls.model = robot_model(CORE)
        cls.stations = yaml.safe_load((LAYOUT / 'docks.yaml').read_text())['stations']

    def run_validation(self, data):
        graph = NavGraph.from_dict(data)
        graph.raw_edge_coords = {f['properties']['id']: [tuple(p) for p in f['geometry']['coordinates'][0]]
                                 for f in data['features'] if f['geometry']['type'] == 'MultiLineString'}
        res, _ = V.validate(data, graph, self.geo, self.model, self.stations, LAYOUT, CORE,
                            data.get('csa', {}), full=False)
        return statuses(res)

    def mutated(self):
        return copy.deepcopy(self.data)

    def node_feature(self, data, name):
        return next(f for f in data['features'] if f['geometry']['type'] == 'Point'
                    and f['properties']['metadata']['name'] == name)

    def add_corridor(self, data, a, b, base_id=9000):
        fa, fb = self.node_feature(data, a), self.node_feature(data, b)
        for k, (s, e) in enumerate(((fa, fb), (fb, fa))):
            length = math.dist(s['geometry']['coordinates'], e['geometry']['coordinates'])
            data['features'].append({'type': 'Feature', 'properties': {
                'id': base_id + k, 'startid': s['properties']['id'], 'endid': e['properties']['id'],
                'overridable': True, 'cost': length,
                'metadata': {'corridor': f'T{base_id}', 'reverse_edge_id': base_id + 1 - k, 'kind': 'test',
                             'length_m': length, 'nominal_time_s': length / 0.5}},
                'geometry': {'type': 'MultiLineString',
                             'coordinates': [[s['geometry']['coordinates'], e['geometry']['coordinates']]]}})

    def add_node(self, data, nid, name, x, y):
        data['features'].append({'type': 'Feature', 'properties': {
            'id': nid, 'frame': 'map', 'metadata': {'name': name, 'kind': 'test'}},
            'geometry': {'type': 'Point', 'coordinates': [x, y]}})


class TestCommittedGraph(GraphFixture):
    def test_graph_passes_static_checks(self):
        st = self.run_validation(self.mutated())
        failed = {k: v for k, v in st.items() if v == 'FAIL'}
        self.assertEqual(failed, {})
        for cid in ('V01', 'V02', 'V03', 'V04', 'V05', 'V07', 'V08', 'V10', 'V11', 'V12', 'V06'):
            self.assertEqual(st[cid], 'PASS', cid)

    def test_stable_ids_and_route_server_ranges(self):
        g = NavGraph.from_dict(self.data)
        self.assertEqual(g.node(1).name, 'ACC_Warehouse_01')
        self.assertEqual(g.node(43).name, 'HOME_01')
        self.assertEqual(g.node(151).name, 'SPW_X')
        self.assertEqual(g.node('ACC_Quality_03').meta['station'], 'Quality_03')
        ids = [n.id for n in g.nodes] + [e.id for e in g.edges]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(0 <= i <= 65535 for i in ids))

    def test_access_nodes_are_the_authoritative_approach_poses(self):
        g = NavGraph.from_dict(self.data)
        for name, st in self.stations.items():
            ref = st.get('approach', st)
            node = next(n for n in g.nodes if n.meta.get('station') == name)
            self.assertAlmostEqual(node.x, ref['x'], places=6)
            self.assertAlmostEqual(node.y, ref['y'], places=6)

    def test_generator_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'g.geojson'
            subprocess.run([sys.executable, '-B', str(HERE / 'generate_aco_graph.py'), '--out', str(out)],
                           check=True, capture_output=True)
            fresh = json.loads(out.read_text())
        self.assertEqual(fresh['features'], self.data['features'])


class TestNegativeCases(GraphFixture):
    def test_edge_through_quality_block_rejected(self):
        d = self.mutated()
        self.add_corridor(d, 'SPW_L3', 'WIN_H02')
        st = self.run_validation(d)
        self.assertEqual(st['V03'], 'FAIL')

    def test_edge_through_dispatch_warehouse_gap_rejected(self):
        # The 0.60 m gap between the Dispatch and Warehouse blocks is free in the map but not traversable.
        d = self.mutated()
        self.add_node(d, 900, 'T_GAP_N', -1.56, -7.30)
        self.add_node(d, 901, 'T_GAP_S', -1.56, -10.60)
        self.add_corridor(d, 'S_W01', 'T_GAP_N', 9000)
        self.add_corridor(d, 'T_GAP_N', 'T_GAP_S', 9002)
        self.add_corridor(d, 'T_GAP_S', 'OS_2', 9004)
        st = self.run_validation(d)
        self.assertIn('FAIL', (st['V02'], st['V04']))

    def test_duplicate_ids_rejected(self):
        d = self.mutated()
        f = copy.deepcopy(self.node_feature(d, 'SPW_L3'))
        f['properties']['metadata']['name'] = 'DUP'
        d['features'].append(f)
        self.assertEqual(self.run_validation(d)['V10'], 'FAIL')

    def test_node_edge_id_collision_rejected(self):
        d = self.mutated()
        e = next(f for f in d['features'] if f['geometry']['type'] == 'MultiLineString')
        e['properties']['id'] = 1
        self.assertEqual(self.run_validation(d)['V10'], 'FAIL')

    def test_one_way_edge_rejected(self):
        d = self.mutated()
        victim = next(f for f in d['features'] if f['geometry']['type'] == 'MultiLineString'
                      and f['properties']['metadata']['kind'] == 'aisle')
        d['features'].remove(victim)
        self.assertEqual(self.run_validation(d)['V07'], 'FAIL')

    def test_disconnected_node_rejected(self):
        d = self.mutated()
        self.add_node(d, 902, 'T_ISLAND', 12.5, 0.0)
        self.assertEqual(self.run_validation(d)['V07'], 'FAIL')

    def test_dangling_edge_rejected(self):
        d = self.mutated()
        e = next(f for f in d['features'] if f['geometry']['type'] == 'MultiLineString')
        e['properties']['endid'] = 4000
        self.assertEqual(self.run_validation(d)['V01'], 'FAIL')

    def test_dangling_start_rejected(self):
        d = self.mutated()
        e = next(f for f in d['features'] if f['geometry']['type'] == 'MultiLineString'
                 and f['properties']['metadata']['kind'] == 'access')
        e['properties']['startid'] = 4001
        self.assertEqual(self.run_validation(d)['V01'], 'FAIL')

    def test_moved_access_node_rejected(self):
        d = self.mutated()
        f = self.node_feature(d, 'ACC_Assembly_04')
        f['geometry']['coordinates'][0] += 0.10
        self.assertEqual(self.run_validation(d)['V05'], 'FAIL')

    def test_wrong_cost_rejected(self):
        d = self.mutated()
        e = next(f for f in d['features'] if f['geometry']['type'] == 'MultiLineString')
        e['properties']['cost'] = -1.0
        self.assertEqual(self.run_validation(d)['V08'], 'FAIL')

    def test_list_metadata_rejected_for_route_server(self):
        d = self.mutated()
        self.node_feature(d, 'SPW_L1')['properties']['metadata']['bad'] = [1, 2]
        self.assertEqual(self.run_validation(d)['V11'], 'FAIL')


class TestShortestPaths(GraphFixture):
    def setUp(self):
        self.g = NavGraph.from_dict(self.data)

    def test_dijkstra_matches_bellman_ford(self):
        n = len(self.g.nodes)
        dist = [math.inf] * n
        src = self.g.node_index[self.g.node('ACC_Warehouse_03').id]
        dist[src] = 0.0
        for _ in range(n):
            changed = False
            for e in self.g.edges:
                a, b = self.g.node_index[e.start], self.g.node_index[e.end]
                if dist[a] + e.cost < dist[b] - 1e-12:
                    dist[b] = dist[a] + e.cost
                    changed = True
            if not changed:
                break
        dj = self.g.shortest_path('ACC_Warehouse_03', transit_service_points=True)
        for a, b in zip(dist, dj):
            self.assertAlmostEqual(a, b, places=9)

    def test_route_is_deterministic_and_consistent(self):
        r1 = self.g.shortest_path('ACC_Warehouse_04', 'ACC_Assembly_03')
        r2 = self.g.shortest_path('ACC_Warehouse_04', 'ACC_Assembly_03')
        self.assertEqual(r1, r2)
        cost, nodes, edges = r1
        self.assertAlmostEqual(cost, sum(self.g.edges[self.g.edge_index[e]].cost for e in edges))
        for e, a, b in zip(edges, nodes, nodes[1:]):
            edge = self.g.edges[self.g.edge_index[e]]
            self.assertEqual((edge.start, edge.end), (a, b))

    def test_no_transit_through_service_points(self):
        _, nodes, _ = self.g.shortest_path('ACC_Quality_02', 'ACC_Quality_04')
        interior = [self.g.node(n) for n in nodes[1:-1]]
        self.assertFalse(any(n.service_point for n in interior))
        c_free, _, _ = self.g.shortest_path('ACC_Quality_02', 'ACC_Quality_04', transit_service_points=True)
        c_rule, _, _ = self.g.shortest_path('ACC_Quality_02', 'ACC_Quality_04')
        self.assertLessEqual(c_free, c_rule + 1e-9)

    def test_dynamic_layer_closure_and_penalty_reroute(self):
        dyn = DynamicLayer(self.g)
        base_cost, base_nodes, base_edges = self.g.shortest_path('ACC_Warehouse_04', 'ACC_Assembly_03',
                                                                 weights=dyn.weights())
        corridor = self.g.edges[self.g.edge_index[base_edges[2]]].meta['corridor']
        dyn.close_corridor(corridor)
        cost, nodes, edges = self.g.shortest_path('ACC_Warehouse_04', 'ACC_Assembly_03', weights=dyn.weights())
        self.assertTrue(nodes)
        self.assertGreater(cost, base_cost)
        self.assertNotIn(corridor, {self.g.edges[self.g.edge_index[e]].meta['corridor'] for e in edges})
        # Static graph untouched by dynamic state.
        self.assertEqual(self.g.shortest_path('ACC_Warehouse_04', 'ACC_Assembly_03')[1], base_nodes)


class TestGeometry(unittest.TestCase):
    def test_distance_transform_matches_brute_force(self):
        rng = random.Random(7)
        grid = np.zeros((23, 31), dtype=bool)
        for _ in range(25):
            grid[rng.randrange(23), rng.randrange(31)] = True
        dt = distance_transform(grid)
        obs = np.argwhere(grid)
        for r in range(23):
            for c in range(31):
                ref = np.min(np.hypot(obs[:, 0] - r, obs[:, 1] - c))
                self.assertAlmostEqual(dt[r, c], ref, places=6)

    def test_map_frame_conventions(self):
        geo = MapGeometry(LAYOUT / 'map.yaml')
        self.assertEqual((geo.width, geo.height, geo.resolution), (640, 560, 0.05))
        self.assertFalse(geo.is_free(5.0, 0.0))     # Assembly block centre (world.sdf box at (5, 0))
        self.assertFalse(geo.is_free(-5.0, -9.0))   # Dispatch block
        self.assertTrue(geo.is_free(0.0, 0.0))      # central aisle
        self.assertFalse(geo.is_free(15.5, 0.0))    # unknown border outside the 30 x 26 m floor


if __name__ == '__main__':
    unittest.main(verbosity=1)
