#!/usr/bin/env python3
"""F3 (multi-robot wait-for cycles, progress-aware T_ABS) of the shared ConflictArbiter. Pure arbitration, no ROS.

Run from scripts/:  python3 -B -m pytest -q test_lcr_f3.py

The states are hand-built RobotState snapshots driven tick by tick (0.2 s, the LCR period). As in test_lcr_fixes.py,
these are statements about the arbitration logic; physical behaviour is covered by the CSA 2D integration tests.
"""
import dataclasses
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import conflict_resolution as cr  # noqa: E402

DT = 0.2
F3 = dataclasses.replace(cr.Params(), CYCLE_RESOLVE=True)
OFF = cr.Params()                     # shipped default: F3 off (Gazebo baseline)


def st(name, xy, yaw, path, *, goal=True, v=0.0, cm=cr.CM_DO_NOTHING, cm_since=None):
    return cr.RobotState(name=name, pose=(xy[0], xy[1], yaw), v=v, goal_active=goal,
                         goal_id=f'{name}_g1' if goal else None, path=list(path), path_age=0.0, cm_action=cm,
                         cm_since=cm_since)


def held(arb, name, peer, t0=0.0):
    """Put `name` in YIELDING (verified stop) towards `peer`, as the arbiter would after a pause. The episode's
    T_STUCK retreat is marked as used so that these tests isolate F3 (the retreat is baseline behaviour)."""
    rec = arb._rec(name)
    rec.goal_id = f'{name}_g1'
    arb._set(rec, cr.YIELDING, peer=peer, hold_start=t0, s_ticks=0, retreat_used=True)
    arb.edges[name] = peer


def run(arb, states_fn, t0, t1):
    """Step the arbiter from t0 to t1; states_fn(t) -> {name: RobotState}. Returns all commands."""
    out, t = [], t0
    while t <= t1 + 1e-9:
        for c in arb.step(round(t, 3), states_fn(t)):
            out.append((round(t, 3), c))
        t += DT
    return out


def events(cmds, kind):
    return [(t, c['event']) for t, c in cmds if c['cmd'] == 'event' and c['event']['event'] == kind]


def sent(cmds, cmd, robot):
    return [t for t, c in cmds if c['cmd'] == cmd and c.get('robot') == robot]


def free(q, r):
    return True


# --------------------------------------------------------------------------------------------- scenarios
def crossing_cycle():
    """agv_01 held, its plan crosses agv_02's; agv_02 FREE with a goal but CM-stopped next to agv_01's position.
    Releasing agv_01 is physically safe: its plan leaves the crossing >= PHYS_CLEAR from agv_02."""
    a = st('agv_01', (0.0, 0.0), math.pi / 2, [(0.0, 0.0), (0.0, 6.0)])
    b = st('agv_02', (-1.0, 0.5), 0.0, [(-1.0, 0.5), (6.0, 0.5)], cm=cr.CM_STOP, cm_since=0.0)
    return {'agv_01': a, 'agv_02': b}


def head_on_cycle():
    """agv_01 held facing agv_02 head-on at 0.8 m in a corridor; each plan runs through the other: no safe release."""
    a = st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (6.0, 0.0)])
    b = st('agv_02', (0.8, 0.0), math.pi, [(0.8, 0.0), (-6.0, 0.0)], cm=cr.CM_STOP, cm_since=0.0)
    return {'agv_01': a, 'agv_02': b}


class TestWaitForGraph(unittest.TestCase):
    def test_two_robot_cycle_is_detected(self):
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        held(arb, 'agv_01', 'agv_02')
        cmds = run(arb, lambda t: s, 0.0, 4.0)
        self.assertEqual(arb.cycle_graph['agv_01'], ('agv_02',))
        self.assertIn('agv_01', arb.cycle_graph['agv_02'])
        self.assertEqual(len(events(cmds, 'cycle_detected')), 1)

    def test_free_robot_that_moves_is_not_a_cycle_member(self):
        arb = cr.ConflictArbiter(free, F3)
        held(arb, 'agv_01', 'agv_02')

        def states(t):
            s = crossing_cycle()
            x = -3.0 + 0.3 * t                    # agv_02 progresses along its plan
            s['agv_02'] = st('agv_02', (x, 0.5), 0.0, [(x, 0.5), (6.0, 0.5)], v=0.3)
            return s
        cmds = run(arb, states, 0.0, 6.0)
        self.assertEqual(events(cmds, 'cycle_detected'), [])

    def test_three_robot_cycle(self):
        """Genuine geometry: agv_03 (FREE, CM-stopped) follows agv_01 in a lane; agv_01 is held because the held
        agv_02 is within W of it; agv_02 is held because its plan crosses agv_03's. 01 -> 02 -> 03 -> 01."""
        arb = cr.ConflictArbiter(free, F3)
        s = {
            'agv_01': st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (6.0, 0.0)]),
            'agv_02': st('agv_02', (0.6, 0.6), -math.pi / 2, [(0.6, 0.6), (0.6, -6.0)]),
            'agv_03': st('agv_03', (-1.0, 0.0), 0.0, [(-1.0, 0.0), (6.0, 0.0)], cm=cr.CM_STOP, cm_since=0.0),
        }
        held(arb, 'agv_01', 'agv_02')
        held(arb, 'agv_02', 'agv_03')
        cmds = run(arb, lambda t: s, 0.0, 4.0)
        self.assertEqual(arb._rec('agv_01').s_reason, 'peer_within_W_agv_02')
        self.assertEqual(arb._rec('agv_02').s_reason, 'conflict_with_agv_03')
        det = events(cmds, 'cycle_detected')
        self.assertEqual([sorted(d['members']) for _, d in det], [['agv_01', 'agv_02', 'agv_03']])

    def test_chain_ending_in_a_moving_robot_is_not_a_cycle(self):
        arb = cr.ConflictArbiter(free, F3)
        held(arb, 'agv_01', 'agv_02')
        held(arb, 'agv_02', 'agv_03')
        rec1, rec2 = arb._rec('agv_01'), arb._rec('agv_02')

        def states(t):
            x = -4.0 + 0.4 * t
            return {
                'agv_01': st('agv_01', (0.0, 0.0), math.pi / 2, [(0.0, 0.0), (0.0, 6.0)]),
                'agv_02': st('agv_02', (3.0, 3.0), math.pi, [(3.0, 3.0), (-3.0, 3.0)]),
                'agv_03': st('agv_03', (x, 0.5), 0.0, [(x, 0.5), (6.0, 0.5)], v=0.4),
            }
        t = 0.0
        while t < 6.0:
            arb.step(t, states(t))
            rec1.s_reason, rec2.s_reason = 'conflict_with_agv_02', 'conflict_with_agv_03'
            self.assertEqual(arb.wait_for_cycles(), [])
            t += DT


class TestCycleResolution(unittest.TestCase):
    def test_safe_member_is_released_after_persistence(self):
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        held(arb, 'agv_01', 'agv_02')
        cmds = run(arb, lambda t: s, 0.0, 9.0)
        rel = events(cmds, 'cycle_release')
        self.assertEqual(len(rel), 1)
        self.assertGreaterEqual(rel[0][0], F3.T_CYCLE)
        self.assertEqual(rel[0][1]['robot'], 'agv_01')
        self.assertTrue(sent(cmds, 'resume', 'agv_01'))
        self.assertEqual(sent(cmds, 'cancel_goal', 'agv_01'), [])

    def test_physically_impossible_escape_is_never_released_and_escalates(self):
        arb = cr.ConflictArbiter(free, F3)
        s = head_on_cycle()
        held(arb, 'agv_01', 'agv_02')
        cmds = run(arb, lambda t: s, 0.0, F3.CYCLE_STILL_T + F3.T_CYCLE + F3.T_CYCLE_ESCALATE + 2.0)
        self.assertEqual(sent(cmds, 'resume', 'agv_01'), [])
        self.assertEqual(events(cmds, 'cycle_release'), [])
        esc = events(cmds, 'cycle_unresolved')
        self.assertEqual(len(esc), 1)
        self.assertIn('swept_path_near_agv_02', esc[0][1]['why']['agv_01'])
        self.assertTrue(sent(cmds, 'cancel_goal', 'agv_01'))
        self.assertLess(esc[0][0], F3.T_ABS)          # resolved earlier than the 45 s absolute timeout

    def test_blocked_free_robot_keeps_its_footprint(self):
        """A stationary third robot within PHYS_CLEAR of the released robot's swept path blocks the release."""
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        s['agv_03'] = st('agv_03', (0.4, 2.5), 0.0, [], goal=False)
        held(arb, 'agv_01', 'agv_02')
        cmds = run(arb, lambda t: s, 0.0, 9.0)
        self.assertEqual(events(cmds, 'cycle_release'), [])
        self.assertEqual(sent(cmds, 'resume', 'agv_01'), [])

    def test_member_that_is_moving_is_not_skipped(self):
        """The cycle check never skips a member that is not verified stopped."""
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        held(arb, 'agv_01', 'agv_02')
        run(arb, lambda t: s, 0.0, 4.0)
        moving = dict(s)
        moving['agv_02'] = dataclasses.replace(s['agv_02'], v=0.1)
        ok, why = arb._cycle_release_check('agv_01', frozenset({'agv_01', 'agv_02'}))
        self.assertTrue(ok, why)
        arb.states = moving
        ok, why = arb._cycle_release_check('agv_01', frozenset({'agv_01', 'agv_02'}))
        self.assertFalse(ok)
        self.assertEqual(why, 'member_moving_agv_02')

    def test_release_budget_bounds_repeats(self):
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        releases = 0
        for k in range(F3.CYCLE_RELEASES_PER_GOAL + 2):
            held(arb, 'agv_01', 'agv_02', t0=k * 20.0)
            cmds = run(arb, lambda t: s, k * 20.0, k * 20.0 + 9.0)
            releases += len(events(cmds, 'cycle_release'))
        self.assertEqual(releases, F3.CYCLE_RELEASES_PER_GOAL)

    def test_f3_off_is_the_previous_baseline(self):
        arb = cr.ConflictArbiter(free, OFF)
        s = head_on_cycle()
        held(arb, 'agv_01', 'agv_02')
        cmds = run(arb, lambda t: s, 0.0, 30.0)
        self.assertEqual(events(cmds, 'cycle_detected') + events(cmds, 'cycle_unresolved'), [])
        self.assertNotIn('cycles_detected', arb.counts)
        self.assertEqual(sent(cmds, 'cancel_goal', 'agv_01'), [])   # still waiting for T_ABS (45 s)


class TestProgressAwareTimeout(unittest.TestCase):
    """S(agv_01) is pinned to 'conflict_with_agv_02' so that only the T_ABS rule is under test."""

    def _starved(self, params, t1, stop_at=None):
        arb = cr.ConflictArbiter(free, params)
        held(arb, 'agv_01', 'agv_02')
        arb.safe_to_resume = lambda name, **kw: (False, 'conflict_with_agv_02')

        def states(t):
            tt = t if stop_at is None else min(t, stop_at)
            x = 5.0 + 0.1 * tt                                  # 0.1 m/s: 0.8 m per PROGRESS_T window
            moving = stop_at is None or t < stop_at
            return {'agv_01': st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (6.0, 0.0)]),
                    'agv_02': st('agv_02', (x, 5.0), 0.0, [(x, 5.0), (20.0, 5.0)], v=0.1 if moving else 0.0)}
        return arb, run(arb, states, 0.0, t1)

    def test_starvation_defers_t_abs(self):
        arb, cmds = self._starved(F3, 60.0)
        self.assertTrue(events(cmds, 'abs_deferred'))
        self.assertEqual(events(cmds, 'abs_timeout'), [])
        self.assertEqual(arb.mode('agv_01'), cr.YIELDING)

    def test_deferral_has_a_hard_bound(self):
        arb, cmds = self._starved(F3, F3.T_ABS_HARD + 3.0)
        to = events(cmds, 'abs_timeout')
        self.assertTrue(to)
        self.assertAlmostEqual(to[0][0], F3.T_ABS_HARD, delta=1.0)

    def test_blocker_that_stops_progressing_ends_the_deferral(self):
        arb, cmds = self._starved(F3, 80.0, stop_at=50.0)
        to = events(cmds, 'abs_timeout')
        self.assertTrue(to)
        self.assertGreater(to[0][0], 50.0)
        self.assertLess(to[0][0], 50.0 + F3.PROGRESS_T + 2.0)

    def test_baseline_times_out_at_t_abs(self):
        arb, cmds = self._starved(OFF, 50.0)
        to = events(cmds, 'abs_timeout')
        self.assertTrue(to)
        self.assertAlmostEqual(to[0][0], OFF.T_ABS, delta=1.0)


class TestRepeatability(unittest.TestCase):
    def test_identical_inputs_identical_commands(self):
        outs = []
        for _ in range(2):
            arb = cr.ConflictArbiter(free, F3)
            s = head_on_cycle()
            s['agv_03'] = st('agv_03', (-1.0, 2.0), 0.0, [(-1.0, 2.0), (4.0, 2.0)], v=0.0)
            held(arb, 'agv_01', 'agv_02')
            outs.append(run(arb, lambda t: s, 0.0, 30.0))
        self.assertEqual(outs[0], outs[1])

    def test_priority_order_is_deterministic(self):
        """Two held members: the longest-held one is tried first."""
        arb = cr.ConflictArbiter(free, F3)
        s = crossing_cycle()
        held(arb, 'agv_01', 'agv_02', t0=0.0)
        rec2 = arb._rec('agv_02')
        rec2.goal_id = 'agv_02_g1'
        arb._set(rec2, cr.YIELDING, peer='agv_01', hold_start=2.0, s_ticks=0)
        cmds = run(arb, lambda t: s, 2.0, 12.0)
        rel = events(cmds, 'cycle_release')
        if rel:
            self.assertEqual(rel[0][1]['robot'], 'agv_01')


if __name__ == '__main__':
    unittest.main()
