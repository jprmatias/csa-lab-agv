#!/usr/bin/env python3
"""F3 runner-side recovery in CSA 2D: bounded recovery rounds, requeue-before-pickup + relocation, explicit
UNRESOLVED with the product kept, Collision-Monitor lock escape (bounded, physically checked). No ROS.

Run from scripts/:  python3 -B -m pytest -q test_csa2d_recovery.py
Fixtures place robots BEFORE the first step (initial state); nothing is moved during a run except by the plant.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csa2d.engine import Simulation, SimConfig  # noqa: E402


def until(sim, cond, t_max):
    while sim.t < t_max and not sim.finished:
        if cond():
            return True
        sim.step()
    return cond()


def exhaust(sim, a, reason='lcr_cancel_goal'):
    """Fail the current leg as the LCR would (goal cancelled) until the bounded recovery gives up."""
    total = sim.cfg.retries + 1 + sim.cfg.recovery_rounds * sim.cfg.retries
    for _ in range(total + 1):
        if a.stage in ('UNRESOLVED', 'WAITING', 'PARKING') or a.task_id is None:
            return
        a.goal_active = False
        sim.navigation_failed(a, reason, 'traffic')


class TestBoundedRecovery(unittest.TestCase):
    def test_recovery_rounds_are_bounded_then_requeue_before_pickup(self):
        sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1))
        a = sim.agvs['agv_01']
        self.assertTrue(until(sim, lambda: a.phase == 'ROUTE' and a.leg == 'PICKUP', 30))
        tid, product = a.task_id, sim.manager.tasks[a.task_id].product_id
        p_state = sim.factory.products[product].state
        rounds = []
        for _ in range(20):
            if a.task_id is None:
                break
            a.goal_active = False
            sim.navigation_failed(a, 'lcr_cancel_goal', 'traffic')
            rounds.append(a.recovery_rounds)
        self.assertLessEqual(max(rounds), sim.cfg.recovery_rounds)
        self.assertIsNone(a.task_id)                                  # task handed back
        task = sim.manager.tasks[tid]
        # back to PENDING, or already re-dispatched to the other (free) robot with a fresh dock pair
        self.assertNotEqual(task.agv_id, 'agv_01')
        self.assertTrue(task.state == 'PENDING' or (task.state == 'ASSIGNED' and task.agv_id == 'agv_02'), task.state)
        self.assertNotEqual(sim.docks.owners.get(tid), 'agv_01')    # agv_01's dock pair released
        self.assertEqual(sim.factory.products[product].state, p_state)  # product untouched (not picked up)
        self.assertIn(a.stage, ('PARKING', 'UNRESOLVED'))
        req = [e for e in sim.bus.log if e.kind == 'unresolved' and e.data.get('recovery') == 'task_requeued']
        self.assertEqual(len(req), 1)
        # production still completes: another robot (or agv_01 after relocating) serves the requeued task
        sim.run()
        self.assertEqual(sim.status, 'completed', sim.reason)
        self.assertEqual(sim.manager.tasks[tid].state, 'COMPLETED')

    def test_delivery_exhaustion_is_explicit_and_keeps_the_product(self):
        sim = Simulation(SimConfig(layout='wp03_plus', agvs=1, products=1, max_time=3000))
        a = sim.agvs['agv_01']
        self.assertTrue(until(sim, lambda: a.phase == 'ROUTE' and a.leg == 'DELIVERY', 400))
        tid = a.task_id
        product = sim.manager.tasks[tid].product_id
        exhaust(sim, a)
        self.assertEqual(a.stage, 'UNRESOLVED')
        self.assertEqual(a.task_id, tid)                              # never silently dropped
        self.assertEqual(sim.manager.tasks[tid].state, 'IN_TRANSIT')
        self.assertNotIn(sim.factory.products[product].state, ('COMPLETED', 'REJECTED'))
        sim.run()
        self.assertEqual(sim.status, 'failed')                        # explicit failure, not a fake completion
        self.assertIn('unresolved', sim.reason)


class TestLockEscape(unittest.TestCase):
    def _face_to_face(self, gap, back_wall=False):
        """Two robots face to face in the open area south of the Assembly block (WP03+), agv_02 idle.
        back_wall: agv_02 is placed with its back against the warehouse bay row (no room to reverse)."""
        sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=0, max_time=60))
        a, b = sim.agvs['agv_01'], sim.agvs['agv_02']
        y = -6.95 if back_wall else -4.8
        a.body.x, a.body.y, a.body.yaw = -1.0, y, 0.0
        b.body.x, b.body.y, b.body.yaw = -1.0 + gap, y, math.pi
        return sim, a, b

    def test_cm_lock_pair_escapes_away_and_unlocks(self):
        sim, a, b = self._face_to_face(0.38)
        self.assertEqual(sim.cm.evaluate((a.body.x, a.body.y, a.body.yaw), 0.3, 0.0,
                                         [(b.body.x, b.body.y, b.body.yaw)])[0], 1)   # a genuine CM stop
        # agv_01 wants to drive east through agv_02: it is CM-stopped by agv_02
        a.cm_action, a.cm_since = 1, 0.0
        a.body.v_cmd = 0.3
        sim.t = 5.0
        sim.lock_escape_tick()
        esc = [e for e in sim.bus.log if e.kind == 'lcr_event' and e.data.get('event') == 'lock_escape']
        self.assertEqual(len(esc), 1)
        self.assertEqual(esc[0].data['robot'], 'agv_02')             # the idle peer moves, not the stopped robot
        self.assertLess(esc[0].data['d'], 0)                          # straight reverse (BackUp)
        x0 = b.body.x
        d0 = math.dist(a.body.xy, b.body.xy)
        for _ in range(400):
            sim.step()
            if b.phase != 'ESCAPE':
                break
        self.assertNotEqual(b.phase, 'ESCAPE')                         # finished (it may get a task right after)
        self.assertGreater(math.dist(a.body.xy, b.body.xy), d0 + 0.2)
        self.assertGreater(b.body.x, x0)                              # moved away (east, reversing from yaw pi)
        self.assertEqual(sim.collisions.collisions, [])

    def test_escape_is_bounded(self):
        sim, a, b = self._face_to_face(0.38)
        n = 0
        for k in range(10):
            b.phase, b.body.straight = 'NONE', None
            b.body.x, b.body.y, b.body.yaw = -0.62, -4.8, math.pi
            a.cm_action, a.cm_since, a.body.v_cmd = 1, 0.0, 0.3
            sim.t = 5.0 + k
            before = sim.metrics.escapes['agv_02'] + sim.metrics.escapes['agv_01']
            sim.lock_escape_tick()
            n += sim.metrics.escapes['agv_02'] + sim.metrics.escapes['agv_01'] - before
        self.assertLessEqual(n, 2 * sim.cfg.lock_escape_max)

    def test_physically_impossible_escape_does_nothing(self):
        """agv_02's back is at the bay row and agv_01 is in front of it: no straight move is both away and free."""
        sim, a, b = self._face_to_face(0.43, back_wall=True)
        b.body.yaw = -math.pi / 2                                     # facing south, into the bay row
        b.body.x, b.body.y = -0.57, -7.1
        a.cm_action, a.cm_since, a.body.v_cmd = 1, 0.0, 0.3
        sim.t = 5.0
        ok = sim._try_escape(b, a, __import__('conflict_resolution').Params())
        self.assertFalse(ok)
        self.assertNotEqual(b.phase, 'ESCAPE')


if __name__ == '__main__':
    unittest.main()
