#!/usr/bin/env python3
"""Full logical transport integration test for exterior service-zone mode.

Uses a *virtual* stepwise point-mass travel model, NOT ROS/Gazebo/Nav2. It
exercises the real FactoryCore, TaskManager, DockingManager and service-zone
reservation-release logic through 5 products / 17 pickups+deliveries.
"""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import yaml

from docking_manager import DockingManager
from factory_core import FactoryCore
from service_docking import clear_service_occupancy, service_pose, service_reached
from task_manager import TaskManager

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT.parents[1] / 'layouts' / 'wp03'


class TestWorkflowSimplified(unittest.TestCase):
    def test_five_products_two_agvs_seventeen_tasks_and_ownership(self):
        core = FactoryCore(ROOT / 'config/factory_core.yaml')
        manager = TaskManager(core, num_agvs=2)
        docks = DockingManager(LAYOUT / 'docks.yaml')
        spawns = yaml.safe_load((LAYOUT / 'spawns.yaml').read_text())['robots']
        robots = {
            f'agv_{i+1:02d}': {'xy': [spawns[i]['x'], spawns[i]['y']],
                               'task': None, 'phase': 'WAIT', 'goal': None, 'pair': ()}
            for i in range(2)
        }
        scenario = [('A','OK'), ('B','REWORK'), ('C','REJECTED'), ('D','OK'), ('A','OK')]
        completed = 0
        for sim_step in range(20000):  # 0.25 virtual seconds, bounded
            if sim_step % 40 == 0 and sim_step // 40 < len(scenario):
                variant, outcome = scenario[sim_step//40]
                core.create_product(variant, outcome)
            core.advance_time(.25)
            manager.discover_tasks()
            # Assigned tasks target the exact same WP03 approach locations used by Nav2.
            for agv_id, agv in robots.items():
                if agv['task'] is not None:
                    continue
                for task_id in list(manager.pending):
                    task = manager.tasks[task_id]
                    opts = core.destination_candidates(task.product_id)
                    pair = docks.reserve(task, tuple(agv['xy']), agv_id,
                                         destinations=opts)
                    if pair is None:
                        continue
                    dest = pair[1] if pair[1] in core.stations else None
                    manager.assign_task(agv_id, task_id, destination=dest)
                    agv.update(task=task_id, phase='PICKUP', goal=pair[0], pair=pair)
                    break
            for agv_id, agv in robots.items():
                if agv['task'] is None:
                    continue
                bay_name = agv['goal']
                bay = docks.get(bay_name)
                target = service_pose(bay)
                xy = agv['xy']
                distance = math.dist(xy, (target['x'], target['y']))
                if distance > 0:
                    fraction = min(1., .55*.25/distance)
                    xy[0] += (target['x'] - xy[0])*fraction
                    xy[1] += (target['y'] - xy[1])*fraction
                clear_service_occupancy(docks, agv_id, xy)
                if not service_reached(xy, bay, radius=.04):
                    continue
                self.assertTrue(docks.occupy(agv['task'], bay_name, agv_id))
                if agv['phase']=='PICKUP':
                    manager.confirm_pickup(agv_id)
                    agv.update(phase='DELIVERY', goal=agv['pair'][1])
                else:
                    task_id = agv['task']
                    manager.confirm_delivery(agv_id, task_id)
                    completed += 1
                    agv.update(task=None, phase='WAIT', goal=None, pair=())
            if (sim_step >= 160 and all(p.state in ('COMPLETED','REJECTED')
                                        for p in core.products.values())
                    and len(core.products)==5 and not manager.pending
                    and not manager.active_products):
                break
        self.assertEqual(len(core.products), 5)
        self.assertEqual(completed, 17)
        self.assertEqual(len(manager.tasks), 17)
        self.assertEqual([p.state for p in core.products.values()],
                         ['COMPLETED','COMPLETED','REJECTED','COMPLETED','COMPLETED'])
        self.assertFalse(docks.held)
        self.assertFalse(docks.by_task)
        self.assertFalse(docks.owners)
        self.assertFalse(manager.pending)
        self.assertTrue(all(v is None for v in manager.agvs.values()))


if __name__ == '__main__':
    unittest.main()
