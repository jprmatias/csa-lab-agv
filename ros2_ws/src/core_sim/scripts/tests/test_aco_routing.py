#!/usr/bin/env python3
"""Unit tests for the offline ACS route planner (ACO Phase 2A). No ROS, no Gazebo.

Run: python3 -B -m unittest test_aco_routing -v   (from src/core_sim/scripts)
"""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from aco_graph import Edge, NavGraph, Node, DynamicLayer, INF
from aco_routing import (AcoConfig, AcoRouter, AdjustedCost, CostProvider, DistanceCost, LayerCost,
                         PheromoneStore, TransitPolicy, TravelTimeCost, checked_costs, dijkstra_reference,
                         plan_route, validate_route)

GRAPH = Path(__file__).resolve().parents[4] / 'layouts/wp03/aco_navigation_graph.geojson'
PAIRS = [('ACC_Warehouse_04', 'ACC_Assembly_03'), ('ACC_Assembly_08', 'ACC_Quality_08'),
         ('ACC_Quality_03', 'ACC_Dispatch_03'), ('ACC_Quality_05', 'ACC_Rework_03'),
         ('ACC_Rework_03', 'ACC_Quality_02'), ('ACC_Quality_06', 'ACC_Rejected_03'),
         ('ACC_Rejected_03', 'ACC_Warehouse_06'), ('ACC_Assembly_05', 'HOME_06'),
         ('HOME_02', 'ACC_Warehouse_01')]


def toy_graph():
    """A--B--D (short) and A--C--D (long), plus a station spur S off B and a chain station T on A--D.

        A(0,0) -1- B(1,0) -1- D(2,0)        S(1,1) hangs off B (service point, spur)
        A -2- C(1,-1) -2- D                 A -0.7- T(1,0.5) -0.7- D   T is a service point on a chain
    """
    nodes = [Node(1, 'A', 0, 0, 'junction'), Node(2, 'B', 1, 0, 'junction'), Node(3, 'C', 1, -1, 'junction'),
             Node(4, 'D', 2, 0, 'junction'), Node(5, 'S', 1, 1, 'station_access', {'service_point': True}),
             Node(6, 'T', 1, 0.5, 'station_access', {'service_point': True})]
    spec = [(1, 2, 1.0), (2, 4, 1.0), (1, 3, 2.0), (3, 4, 2.0), (2, 5, 1.0), (1, 6, 0.7), (6, 4, 0.7)]
    edges, eid = [], 10
    for a, b, c in spec:
        edges.append(Edge(eid, a, b, c, {'length_m': c, 'nominal_time_s': 2 * c, 'corridor': f'K{eid}'}))
        edges.append(Edge(eid + 1, b, a, c, {'length_m': c, 'nominal_time_s': 2 * c, 'corridor': f'K{eid}'}))
        eid += 2
    return NavGraph(nodes, edges, {'frame': 'map'})


class ToyGraphTests(unittest.TestCase):
    def setUp(self):
        self.g = toy_graph()

    def test_forbid_policy_avoids_chain_station(self):
        r = plan_route(self.g, 'A', 'D', config=AcoConfig(seed=1))
        self.assertTrue(r.ok)
        self.assertEqual(r.node_ids, [1, 2, 4])          # A-B-D (2.0); A-T-D (1.4) passes station T
        self.assertAlmostEqual(r.total_cost, 2.0)

    def test_allow_policy_uses_chain_station(self):
        r = plan_route(self.g, 'A', 'D', config=AcoConfig(seed=1), policy=TransitPolicy('allow'))
        self.assertEqual(r.node_ids, [1, 6, 4])
        self.assertAlmostEqual(r.total_cost, 1.4)

    def test_penalize_policy_matches_dijkstra(self):
        for pen, expect in ((0.3, [1, 6, 4]), (1.0, [1, 2, 4])):
            pol = TransitPolicy('penalize', pen)
            r = plan_route(self.g, 'A', 'D', config=AcoConfig(seed=2), policy=pol)
            d, nodes, _ = dijkstra_reference(self.g, 'A', 'D', policy=pol)
            self.assertEqual(r.node_ids, expect)
            self.assertEqual(nodes, expect)
            self.assertAlmostEqual(r.total_cost, d)
        self.assertAlmostEqual(plan_route(self.g, 'A', 'D', config=AcoConfig(seed=2),
                                          policy=TransitPolicy('penalize', 0.3)).transit_penalty, 0.3)

    def test_station_as_start_and_goal_is_allowed(self):
        r = plan_route(self.g, 'S', 'T', config=AcoConfig(seed=0))
        self.assertTrue(r.ok)
        self.assertEqual(r.node_ids[0], 5)
        self.assertEqual(r.node_ids[-1], 6)
        self.assertEqual(validate_route(self.g, r.node_ids, r.edge_ids, 'S', 'T'), [])

    def test_blocked_edge_is_never_selected(self):
        closed = np.zeros(len(self.g.edges), dtype=bool)
        closed[self.g.edge_index[12]] = True              # B->D
        prov = AdjustedCost(DistanceCost(), closed=closed)
        for seed in range(5):
            r = plan_route(self.g, 'A', 'D', prov, AcoConfig(seed=seed))
            self.assertNotIn(12, r.edge_ids)
            self.assertEqual(r.node_ids, [1, 3, 4])

    def test_unreachable_is_reported_without_iterations(self):
        closed = np.ones(len(self.g.edges), dtype=bool)
        r = plan_route(self.g, 'A', 'D', AdjustedCost(DistanceCost(), closed=closed))
        self.assertEqual(r.status, 'unreachable')
        self.assertEqual(r.stats['iterations'], 0)
        self.assertEqual(r.node_ids, [])
        self.assertIsNone(r.to_dict()['total_cost'])
        self.assertTrue(math.isinf(dijkstra_reference(self.g, 'A', 'D', AdjustedCost(DistanceCost(),
                                                                                         closed=closed))[0]))

    def test_goal_reachable_only_through_forbidden_station(self):
        # Close the A-B and A-C corridors: only A-T-D remains, and T may not be transited under 'forbid'.
        closed = np.zeros(len(self.g.edges), dtype=bool)
        for eid in (10, 11, 14, 15):
            closed[self.g.edge_index[eid]] = True
        prov = AdjustedCost(DistanceCost(), closed=closed)
        self.assertEqual(plan_route(self.g, 'A', 'D', prov).status, 'unreachable')
        self.assertEqual(plan_route(self.g, 'A', 'D', prov, policy=TransitPolicy('allow')).node_ids, [1, 6, 4])

    def test_start_equals_goal(self):
        r = plan_route(self.g, 'B', 'B')
        self.assertTrue(r.ok)
        self.assertEqual((r.node_ids, r.edge_ids, r.total_cost), ([2], [], 0.0))

    def test_invalid_costs_are_rejected(self):
        n = len(self.g.edges)
        for bad in (np.full(n, -1.0), np.full(n, np.nan), np.ones(n - 1)):
            class Bad(CostProvider):
                def edge_costs(self, graph, bad=bad):
                    return bad
            with self.assertRaises(ValueError):
                plan_route(self.g, 'A', 'D', Bad())
        with self.assertRaises(ValueError):
            plan_route(self.g, 'A', 'D', config=AcoConfig(q0=1.5))
        with self.assertRaises(ValueError):
            plan_route(self.g, 'A', 'D', config=AcoConfig(tau0_mode='x'))
        with self.assertRaises(ValueError):
            TransitPolicy('sometimes')
        with self.assertRaises(KeyError):
            plan_route(self.g, 'A', 'nowhere')

    def test_route_dependent_cost_hook_is_used(self):
        class TurnPenalty(DistanceCost):
            route_dependent = True
            label = 'turn_penalty'

            def route_cost(self, graph, edge_indices, costs):
                return float(sum(costs[i] for i in edge_indices)) + 10.0 * (len(edge_indices) - 1)
        r = plan_route(self.g, 'A', 'D', TurnPenalty(), AcoConfig(seed=0))
        self.assertAlmostEqual(r.total_cost, 2.0 + 10.0)

    def test_validate_route_detects_problems(self):
        self.assertIn('repeated node (loop)', validate_route(self.g, [1, 2, 1, 2, 4], [10, 11, 10, 12], 'A', 'D'))
        self.assertIn('wrong endpoints', validate_route(self.g, [1, 2], [10], 'A', 'D'))
        self.assertTrue(any('does not join' in p for p in validate_route(self.g, [1, 2, 4], [10, 14], 'A', 'D')))
        self.assertTrue(any('transit' in p for p in validate_route(self.g, [1, 6, 4], [20, 22], 'A', 'D')))


class Wp03Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = NavGraph.from_geojson(GRAPH)

    def test_static_routes_valid_and_near_optimal(self):
        for a, b in PAIRS:
            d, _, _ = dijkstra_reference(self.g, a, b)
            r = plan_route(self.g, a, b, config=AcoConfig(seed=0))
            self.assertTrue(r.ok, (a, b))
            self.assertEqual(validate_route(self.g, r.node_ids, r.edge_ids, a, b, DistanceCost().edge_costs(self.g)),
                             [], (a, b))
            self.assertAlmostEqual(r.total_cost, sum(self.g.edges[self.g.edge_index[e]].length for e in r.edge_ids))
            self.assertLessEqual(r.total_cost, d * 1.01 + 1e-9, (a, b))
            self.assertGreaterEqual(r.total_cost, d - 1e-9, (a, b))     # never better than the exact optimum

    def test_acs_tau0_mode_runs_and_scales_tau0(self):
        a, b = PAIRS[0]
        r1 = plan_route(self.g, a, b, config=AcoConfig(seed=0))
        r2 = plan_route(self.g, a, b, config=AcoConfig(seed=0, tau0_mode='acs'))
        self.assertTrue(r2.ok)
        self.assertAlmostEqual(r2.stats['tau0'] * (len(r1.edge_ids)), r1.stats['tau0'], delta=r1.stats['tau0'] * 0.5)

    def test_deterministic_for_a_seed(self):
        a, b = PAIRS[7]
        r1 = plan_route(self.g, a, b, config=AcoConfig(seed=42))
        r2 = plan_route(self.g, a, b, config=AcoConfig(seed=42))
        self.assertEqual(r1.edge_ids, r2.edge_ids)
        h = lambda r: [(x['best_so_far'], x['iteration_mean']) for x in r.stats['history']]
        self.assertEqual(h(r1), h(r2))

    def test_dynamic_costs_match_dijkstra_with_same_costs(self):
        base = TravelTimeCost()
        a, b = PAIRS[0]
        _, _, static_edges = dijkstra_reference(self.g, a, b, base)
        closed = np.zeros(len(self.g.edges), dtype=bool)
        for i in self.g.corridor_edges(static_edges[len(static_edges) // 2:][:1]):
            closed[i] = True                              # close one corridor of the static optimum
        prov = AdjustedCost(base, closed=closed, label='synthetic_closure', synthetic=True)
        d, _, _ = dijkstra_reference(self.g, a, b, prov)
        r = plan_route(self.g, a, b, prov, AcoConfig(seed=0))
        self.assertTrue(r.ok)
        self.assertTrue(all(not closed[self.g.edge_index[e]] for e in r.edge_ids))
        self.assertLessEqual(r.total_cost, d * 1.01 + 1e-9)
        self.assertTrue(r.stats['cost_synthetic'])

    def test_dynamic_layer_adapter(self):
        layer = DynamicLayer(self.g)
        layer.penalty_s[:] = 1.0
        c = checked_costs(self.g, LayerCost(layer))
        self.assertTrue(np.allclose(c, self.g.static_time + 1.0))
        with self.assertRaises(ValueError):
            checked_costs(toy_graph(), LayerCost(layer))

    def test_no_transit_through_unrelated_stations_by_default(self):
        for a, b in PAIRS:
            r = plan_route(self.g, a, b, config=AcoConfig(seed=3))
            self.assertEqual(r.executor['transited_service_points'], [], (a, b))

    def test_pheromone_store_warm_start(self):
        router = AcoRouter(self.g, AcoConfig(seed=5), persistent_pheromone=True)
        a, b = PAIRS[2]
        r1 = router.plan_route(a, b)
        tau = list(router.pheromone.tau[self.g.node(b).id])
        r2 = router.plan_route(a, b)
        self.assertTrue(r2.stats['warm_start'])
        self.assertEqual(r1.edge_ids, r2.edge_ids)
        self.assertNotEqual(tau, router.pheromone.tau[self.g.node(b).id])   # memory keeps evolving
        router.pheromone.reset()
        self.assertEqual(router.pheromone.tau, {})

    def test_result_contract(self):
        a, b = PAIRS[3]
        r = plan_route(self.g, a, b, config=AcoConfig(seed=0))
        d = json.loads(json.dumps(r.to_dict()))
        self.assertEqual(d['node_ids'][0], self.g.node(a).id)
        self.assertEqual(len(d['coordinates']), len(d['node_ids']))
        self.assertTrue(all(e in self.g.edge_index for e in d['edge_ids']))
        ex = d['executor']
        self.assertEqual(ex['goal_station'], self.g.node(b).meta['station'])
        self.assertAlmostEqual(ex['goal_pose']['yaw'], self.g.node(b).meta['goal_yaw'])
        self.assertEqual(ex['key_waypoint_ids'][0], d['node_ids'][0])
        self.assertEqual(ex['key_waypoint_ids'][-1], d['node_ids'][-1])
        self.assertIn('history', d['stats'])


if __name__ == '__main__':
    unittest.main()
