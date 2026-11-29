#!/usr/bin/env python3
"""Targeted LCR corrections F1 / F2 / repeat guard and the factory-runner deadline clock. No ROS nodes, no simulation.

Run from ros2_ws:  python3 -B src/core_sim/scripts/test_lcr_fixes.py

LEGACY = the frozen pre-change arbiter (tests/fixtures/conflict_resolution_legacy_pre_lcr_f1f2.py); its tests document the failures.
Recorded-window tests use test_data/lcr_deadlock_windows.json through lcr_replay.py, whose module docstring lists which
RobotState fields are recorded, approximated and reconstructed. The kinematic plant has no DWB, costmap, Collision
Monitor or localisation error: these tests are evidence about the arbitration logic, NOT about physical safety.
"""
import dataclasses
import importlib.machinery
import itertools
import math
from pathlib import Path
import random
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import conflict_resolution as cr  # noqa: E402
import lcr_replay as R  # noqa: E402
from factory_deadlines import expired  # noqa: E402

LEGACY_FILE = HERE / 'tests' / 'fixtures' / 'conflict_resolution_legacy_pre_lcr_f1f2.py'
legacy = importlib.machinery.SourceFileLoader('legacy_conflict_resolution', str(LEGACY_FILE)).load_module() \
    if LEGACY_FILE.exists() else None
BAYS = R.load_bays()
BAY = next(b for b in BAYS if b['name'] == 'Assembly_01')      # bay (2.79,-2.55) yaw 0, approach (1.73,-2.55)
P = cr.Params()
OFF = dataclasses.replace(P, MANEUVER_AWARE=False, JOINT_RELEASE=False, REPEAT_GUARD=False)
needs_legacy = unittest.skipIf(legacy is None, 'frozen legacy arbiter not present')


def backup_script(name, bay, t0, speed=0.20, cm_stop=None, t_end=None):
    """Goal-less docking EXIT: BackUp from the bay pose to the approach pose (optionally held by the CM for a while)."""
    x, y, yaw = bay['x'], bay['y'], bay['yaw']
    ax = bay['approach']['x'] - x
    ay = bay['approach']['y'] - y
    total = math.hypot(ax, ay)
    rows, t, s = [], t0, 0.0
    while s < total - 1e-9:
        held = cm_stop is not None and cm_stop[0] <= t < cm_stop[1]
        rows.append((round(t, 3), x + ax * s / total, y + ay * s / total, yaw, 0.0 if held else -speed, 'backup'))
        if not held:
            s = min(total, s + speed * R.DT)
        t += R.DT
    rows.append((round(t, 3), bay['approach']['x'], bay['approach']['y'], yaw, 0.0, None))
    if t_end is not None:
        rows.append((t_end, bay['approach']['x'], bay['approach']['y'], yaw, 0.0, None))
    return rows


def passer(name, start, goal, speed=0.3, t0=0.0, extra=()):
    a = R.Agent(name, 'goal', (start[0], start[1], math.atan2(goal[1] - start[1], goal[0] - start[0])),
                route=[start, *extra, goal], speed=speed)
    a.initial_moving = True
    return a


def stationary_goal(name, xy, route, yaw=None):
    a = R.Agent(name, 'goal', (xy[0], xy[1], yaw if yaw is not None else math.atan2(route[1][1] - xy[1],
                                                                                    route[1][0] - xy[0])),
                route=[xy, *route[1:]], speed=0.3)
    return a


def plant(module, agents, t0=0.0, params=None, **kw):
    return R.ClosedLoop(module, agents, t0, params=params, bays=BAYS, **kw)


def pause_count(pl, n):
    return len(pl.sent('pause', n))


# =====================================================================================================================
# Phase 1: the recorded failures, reproduced with the unmodified arbiter, and the same windows with the patch
# =====================================================================================================================
@needs_legacy
class TestRecordedBlindSpot(unittest.TestCase):
    """optimized N=15 run, LCR t 183-193: agv_01 backs out of Assembly_01 with no NavigateToPose goal."""

    def setUp(self):
        self.w = R.load_window('opt_agv01_agv04')

    def test_legacy_never_evaluates_the_exiting_robot(self):
        # the information was in the arbiter's input: agv_04's plan passes 0.41 m from agv_01's recorded exit path
        self.assertLess(R.min_gap_to_future(self.w, 'agv_01', 'agv_04', 184.2, 192.2), P.W)
        arb, ev, cmds = R.open_loop(self.w, legacy, 183.2, 192.8)
        self.assertEqual(cmds, [])                                     # nothing commanded while agv_01 has no goal
        self.assertEqual([e for e in ev if 'agv_01' in (e.get('pair') or [])], [])

    def test_patched_yields_before_the_pair_is_within_W(self):
        arb, ev, cmds = R.open_loop(self.w, cr, 183.2, 192.8, until_first_cmd=True)   # valid up to the first command
        y = [e for e in ev if e['event'] == 'yield' and e.get('room') == 'maneuver']
        self.assertEqual(len(y), 1, ev)
        self.assertEqual((y[0]['yielder'], y[0]['priority'], y[0]['maneuver']), ('agv_04', 'agv_01', 'backup'))
        self.assertLess(y[0]['t'], 185.0)                               # 0.2 s after the BackUp started (184.2)
        self.assertGreaterEqual(y[0]['sweep_clear'], P.PHYS_CLEAR)
        st = R.reconstruct(self.w, y[0]['t'], cr.RobotState, BAYS)
        self.assertGreater(math.dist(st['agv_01'].xy, st['agv_04'].xy), P.W)
        self.assertEqual(cmds[0][1], {'cmd': 'pause', 'robot': 'agv_04'})          # the docking robot is never commanded

    def _counterfactual(self, module):
        d = R.script_agent(self.w, 'agv_01', 183.2, 192.2, BAYS, then_t=193.2)
        g = R.goal_agent(self.w, 183.2, 'agv_04')
        pl = plant(module, [d, g], 183.2)
        pl.step(int(60 / R.DT))
        return pl

    def test_closed_loop_counterfactual_legacy_reproduces_the_recorded_chain(self):
        pl = self._counterfactual(legacy)
        self.assertEqual(pl.ev('no_safe_stop')[0]['why_pref'], 'sigma_near_other')
        self.assertGreaterEqual(len(pl.ev('joint_unresolved')), 4)
        self.assertEqual(pl.sent('resume'), [])
        self.assertFalse(any(a.done for a in pl.agents.values()))

    def test_closed_loop_counterfactual_patched_resolves_it(self):
        pl = self._counterfactual(cr)
        self.assertEqual(pl.ev('no_safe_stop'), [])
        self.assertEqual(pl.ev('joint_unresolved'), [])
        self.assertEqual(pl.arb.counts['maneuver_yields'], 1)
        self.assertTrue(all(a.done for a in pl.agents.values()))
        self.assertGreaterEqual(min(pl.min_gap.values()), P.W)        # never closer than W in this plant


@needs_legacy
class TestRecordedCloseRangeCycle(unittest.TestCase):
    """The recorded configurations at the moment both robots had goals and were already inside W."""

    CASES = [('opt_agv01_agv04', 193.2, ('agv_01', 'agv_04')), ('opt_agv01_agv04', 204.2, ('agv_01', 'agv_04')),
             ('base_agv02_agv03', 218.0, ('agv_02', 'agv_03'))]

    def run_case(self, module, key, t, names):
        w = R.load_window(key)
        agents = [R.goal_agent(w, t, n) for n in names]
        gap0 = math.dist(agents[0].pose[:2], agents[1].pose[:2])
        pl = plant(module, agents, t)
        both_moving_within_w = []

        for _ in range(int(60 / R.DT)):
            pl.step()
            a, b = (pl.agents[n] for n in names)
            if abs(a.v) > 0 and abs(b.v) > 0 and math.dist(a.pose[:2], b.pose[:2]) < P.W:
                both_moving_within_w.append(pl.t)
        return pl, gap0, both_moving_within_w

    def test_legacy_cycles_without_progress(self):
        for key, t, names in self.CASES:
            with self.subTest(key=key, t=t):
                pl, gap0, _ = self.run_case(legacy, key, t, names)
                self.assertLess(gap0, P.W)
                self.assertGreaterEqual(len(pl.ev('no_safe_stop')), 3)                     # retry recreates it
                self.assertGreaterEqual(len(pl.ev('joint_unresolved')), 6)
                self.assertTrue(all(e['reason'] == 'unresolved_no_safe_stop' for e in pl.ev('terminated')))
                self.assertEqual(sum(a.travelled for a in pl.agents.values()), 0.0)

    def test_patched_releases_one_robot_and_both_complete(self):
        for key, t, names in self.CASES:
            with self.subTest(key=key, t=t):
                pl, gap0, both = self.run_case(cr, key, t, names)
                self.assertEqual(len(pl.ev('no_safe_stop')), 1)
                rel = pl.ev('joint_release')
                self.assertEqual(len(rel), 1, pl.events)
                self.assertGreaterEqual(rel[0]['clear'], P.PHYS_CLEAR)
                self.assertEqual(pl.ev('joint_unresolved'), [])
                self.assertEqual(pl.ev('terminated'), [])
                self.assertEqual(both, [])                       # only one robot of the pair moves while within W
                self.assertTrue(all(a.done for a in pl.agents.values()))
                self.assertGreaterEqual(min(pl.min_gap.values()), P.PHYS_CLEAR)

    def test_recorded_joint_holds_had_a_physically_clear_release(self):
        """Release check evaluated directly on the (reconstructed) recorded JOINT_HOLD states of all four episodes."""
        expect = {('opt_agv06_agv07', 212.2): {'agv_06', 'agv_07'}, ('opt_agv01_agv04', 197.2): {'agv_01', 'agv_04'},
                  ('opt_agv01_agv04', 208.2): {'agv_01', 'agv_04'}, ('base_agv02_agv03', 221.0): {'agv_02'}}
        for (key, t), ok_set in expect.items():
            with self.subTest(key=key, t=t):
                w = R.load_window(key)
                arb = cr.ConflictArbiter(lambda xy, r: True, bays=BAYS)
                arb.now, arb.states = t, R.reconstruct(w, t, cr.RobotState, BAYS)
                a, b = w['robots']
                for n, o in ((a, b), (b, a)):
                    rr = arb._rec(n)
                    rr.mode, rr.peer, rr.hold_start = cr.JOINT_HOLD, o, t - 5
                got = {n for n, o in ((a, b), (b, a)) if arb._release_check(n, o)[0]}
                self.assertEqual(got, ok_set)
        # baseline agv_03's plan passes 0.54 m from agv_02: rejected on PHYSICAL clearance (it is also < W)
        w = R.load_window('base_agv02_agv03')
        arb = cr.ConflictArbiter(lambda xy, r: True, bays=BAYS)
        arb.now, arb.states = 221.0, R.reconstruct(w, 221.0, cr.RobotState, BAYS)
        for n, o in (('agv_02', 'agv_03'), ('agv_03', 'agv_02')):
            arb._rec(n).mode, arb._rec(n).peer, arb._rec(n).hold_start = cr.JOINT_HOLD, o, 216.0
        ok, why, info = arb._release_check('agv_03', 'agv_02')
        self.assertEqual((ok, why), (False, 'swept_path_too_close'))
        self.assertLess(info['clear'], P.PHYS_CLEAR)

    def test_agv06_agv07_is_not_reproducible_from_the_trace(self):
        """Documented limitation: from 1 Hz plans the agv_07 plan never comes within W of agv_06's exit; the recorded
        0.73 m approach came from path tracking (agv_07 ~0.3 m off its plan), which the plant does not model."""
        w = R.load_window('opt_agv06_agv07')
        for module in (legacy, cr):
            d = R.script_agent(w, 'agv_06', 198.2, 207.2, BAYS, then_t=208.2)
            g = R.script_agent(w, 'agv_07', 198.2, 203.2, BAYS, then_t=204.2, then_speed=0.46)
            pl = plant(module, [d, g], 198.2)
            pl.step(int(50 / R.DT))
            self.assertEqual(pl.ev('no_safe_stop'), [])
            self.assertTrue(all(a.done for a in pl.agents.values()))


# =====================================================================================================================
# F1: docking manoeuvre awareness (synthetic, WP03 bay Assembly_01)
# =====================================================================================================================
class TestManeuverGeometry(unittest.TestCase):
    def st(self, **kw):
        base = dict(name='agv_01', pose=(2.60, -2.55, 0.0), goal_active=False)
        base.update(kw)
        return cr.RobotState(**base)

    def test_backup_sweeps_out_to_the_approach_even_when_stopped(self):
        sw = cr.maneuver_path(self.st(behavior='backup', behavior_active=True, v=0.0), P, BAYS)
        self.assertAlmostEqual(sw[-1][0], BAY['approach']['x'] - P.MNV_EXTRA, places=2)   # direction from behaviour
        self.assertTrue(all(abs(e[1] + 2.55) < 1e-9 for e in sw))

    def test_enter_sweeps_inwards(self):
        sw = cr.maneuver_path(self.st(pose=(1.9, -2.55, 0.0), behavior='drive_on_heading', behavior_active=True),
                              P, BAYS)
        self.assertGreater(sw[-1][0], BAY['x'])

    def test_unknown_behaviour_stopped_sweeps_both_ways_and_spin_is_a_point(self):
        both = cr.maneuver_path(self.st(behavior=None, behavior_active=True, v=0.0), P, BAYS)
        xs = [e[0] for e in both]
        self.assertLess(min(xs), 2.0)
        self.assertGreater(max(xs), 2.9)
        self.assertEqual(len(cr.maneuver_path(self.st(behavior='spin', behavior_active=True), P, BAYS)), 1)

    def test_goal_less_mover_without_behaviour_uses_velocity_sign(self):
        sw = cr.maneuver_path(self.st(v=-0.15), P, BAYS)
        self.assertLess(sw[-1][0], 2.6)
        self.assertTrue(cr.is_maneuvering(self.st(v=-0.15), P))
        self.assertFalse(cr.is_maneuvering(self.st(v=0.0), P))           # parked: not a mover


class TestDockExitVersusPasser(unittest.TestCase):
    """agv_01 backs out of Assembly_01 (5.3 s at 0.2 m/s) while agv_04 passes the bay mouth."""

    def run_pass(self, module, x_pass, params=None, cm_stop=None, then_route=None, t_end=None, dur=40):
        d = R.Agent('agv_01', 'script', (BAY['x'], BAY['y'], 0.0),
                    script=backup_script('agv_01', BAY, 0.0, cm_stop=cm_stop, t_end=t_end),
                    then_route=then_route, then_t=None if then_route is None else 7.0)
        g = passer('agv_04', (x_pass, -4.6), (x_pass, -0.6), speed=0.3)
        pl = plant(module, [d, g], 0.0, params=params)
        trace = []
        for _ in range(int(dur / R.DT)):
            pl.step()
            trace.append((pl.t, pl.arb.mode('agv_04'), math.dist(pl.agents['agv_01'].pose[:2],
                                                                   pl.agents['agv_04'].pose[:2])))
        return pl, trace

    def test_approaching_passer_yields_before_W_and_dock_robot_is_never_commanded(self):
        pl, trace = self.run_pass(cr, 1.45, then_route=[(1.73, -2.55), (1.2, -1.2), (0.0, -0.4)])
        y = [e for e in pl.ev('yield') if e['room'] == 'maneuver']
        self.assertEqual(len(y), 1, pl.events)
        t_pause = next(t for t, m, _ in trace if m != cr.FREE)
        gap_at_pause = next(dd for t, m, dd in trace if t == t_pause)
        self.assertGreater(gap_at_pause, P.W)
        self.assertEqual([c for t, c in pl.cmds if c.get('robot') == 'agv_01' and t < 7.0], [])   # before its goal
        self.assertTrue(pl.agents['agv_04'].done)
        self.assertGreaterEqual(min(pl.min_gap.values()), P.PHYS_CLEAR)
        self.assertLessEqual(pause_count(pl, 'agv_04'), 1)                 # no oscillation

    @needs_legacy
    def test_legacy_ignores_the_exit(self):
        pl, _ = self.run_pass(legacy, 1.45)
        self.assertEqual(pl.sent('pause'), [])
        self.assertLess(min(pl.min_gap.values()), P.W)                   # passes through the bay mouth
        pl2, _ = self.run_pass(cr, 1.45, params=OFF)                     # switch-off restores the same behaviour
        self.assertEqual(pl2.sent('pause'), [])

    def test_distant_parallel_pass_does_not_yield(self):
        pl, _ = self.run_pass(cr, 0.40)                                  # 1.33 m from the approach pose
        self.assertEqual(pl.sent('pause'), [])
        self.assertEqual(pl.arb.counts['maneuver_yields'], 0)

    def test_robot_stopped_by_collision_monitor_still_counts(self):
        """CM holds the BackUp (v = 0) for 6 s; the passer still yields and stays held until the manoeuvre ends."""
        pl, trace = self.run_pass(cr, 1.45, cm_stop=(0.4, 6.4), dur=45)
        y = [e for e in pl.ev('yield') if e['room'] == 'maneuver']
        self.assertEqual(len(y), 1, pl.events)
        resumed = [e for e in pl.events if e['event'] == 'resolved' and e['robot'] == 'agv_04']
        self.assertTrue(resumed)
        end_backup = max(r[0] for r in backup_script('agv_01', BAY, 0.0, cm_stop=(0.4, 6.4)) if r[5] == 'backup')
        self.assertGreater(resumed[0]['t'], end_backup)

    def test_stopped_dock_robot_with_cm_stop_state_is_a_mover(self):
        d = cr.RobotState(name='agv_01', pose=(2.3, -2.55, 0.0), v=0.0, behavior='backup', behavior_active=True,
                          cm_action=cr.CM_STOP, cm_since=0.0)
        g = cr.RobotState(name='agv_04', pose=(1.45, -4.0, math.pi / 2), v=0.3, goal_active=True, goal_id='g',
                          path=[(1.45, -4.0), (1.45, -0.6)], follow_path_active=True, follow_path_executing=True)
        self.assertIsNotNone(cr.detect_maneuver_conflict(g, d, P, BAYS))

    def test_passer_already_in_the_sweep_is_not_paused(self):
        """Not blind priority: a robot whose stop point lies in the exit sweep keeps going (pausing it there would
        block the manoeuvre)."""
        d = R.Agent('agv_01', 'script', (BAY['x'], BAY['y'], 0.0), script=backup_script('agv_01', BAY, 0.0))
        g = passer('agv_04', (1.65, -3.0), (1.65, -0.6), speed=0.3)     # about to cross the approach pose
        pl = plant(cr, [d, g], 0.0)
        pl.step(int(20 / R.DT))
        self.assertEqual(pl.sent('pause', 'agv_04'), [])
        self.assertTrue(pl.ev('maneuver_pass'))
        self.assertEqual(pl.ev('maneuver_pass')[0]['why'], 'sigma_in_sweep')

    def test_post_exit_grace_is_bounded(self):
        """After the BackUp the robot gets no goal: the passer waits at most MNV_GRACE, then resumes."""
        pl, trace = self.run_pass(cr, 1.45, t_end=30.0, dur=40)
        end_backup = max(r[0] for r in backup_script('agv_01', BAY, 0.0) if r[5] == 'backup')
        res = [e for e in pl.events if e['event'] == 'resolved' and e['robot'] == 'agv_04']
        self.assertTrue(res)
        self.assertLessEqual(res[0]['t'], end_backup + P.MNV_GRACE + 1.0)
        self.assertTrue(pl.agents['agv_04'].done)


# =====================================================================================================================
# F2: controlled release from a close-range joint hold
# =====================================================================================================================
class TestJointRelease(unittest.TestCase):
    def pair(self, a_xy, a_route, b_xy, b_route, module=cr, params=None, extra=(), free_fn=None, dur=40):
        agents = [stationary_goal('agv_01', a_xy, a_route), stationary_goal('agv_02', b_xy, b_route), *extra]
        pl = plant(module, agents, 0.0, params=params, free_fn=free_fn)
        both = []
        for _ in range(int(dur / R.DT)):
            pl.step()
            a, b = pl.agents['agv_01'], pl.agents['agv_02']
            if abs(a.v) > 0 and abs(b.v) > 0 and math.dist(a.pose[:2], b.pose[:2]) < P.W:
                both.append(pl.t)
        return pl, both

    def diverging(self, **kw):
        """0.75 m apart (inside W), routes diverge at right angles: a safe escape exists for either."""
        return self.pair((0.0, 0.0), [(0.0, 0.0), (0.0, 1.0), (-3.0, 1.0)],
                         (0.75, 0.0), [(0.75, 0.0), (0.75, -1.0), (3.75, -1.0)], **kw)

    def test_stationary_pair_within_W_with_safe_escape(self):
        pl, both = self.diverging()
        self.assertEqual(len(pl.ev('no_safe_stop')), 1)
        rel = pl.ev('joint_release')
        self.assertEqual(len(rel), 1)
        self.assertEqual(rel[0]['robot'], 'agv_01')        # tie -> agv_02 is the preferred yielder; priority goes first
        self.assertEqual(both, [])
        self.assertTrue(all(a.done for a in pl.agents.values()))
        self.assertEqual(pl.ev('terminated'), [])
        self.assertGreaterEqual(min(pl.min_gap.values()), 0.75 - 1e-6)
        r = next(t for t, c in pl.cmds if c['cmd'] == 'resume' and c['robot'] == 'agv_01')
        paused = [e['t'] for e in pl.ev('paused')]
        self.assertGreaterEqual(r, max(paused))            # released only after BOTH stops were verified

    @needs_legacy
    def test_legacy_same_pair_terminates(self):
        pl, _ = self.diverging(module=legacy)
        self.assertTrue(pl.ev('joint_unresolved'))
        pl2, _ = self.diverging(params=OFF)
        self.assertEqual([e['event'] for e in pl.events], [e['event'] for e in pl2.events])

    def test_head_on_without_escape_stays_blocked(self):
        pl, _ = self.pair((0.0, 0.0), [(0.0, 0.0), (3.0, 0.0)], (0.7, 0.0), [(0.7, 0.0), (-3.0, 0.0)], dur=14)
        self.assertEqual(pl.ev('joint_release'), [])
        self.assertEqual(pl.sent('resume'), [])
        self.assertEqual({e['robot'] for e in pl.ev('joint_unresolved')}, {'agv_01', 'agv_02'})
        diag = {e['robot']: e['why'] for e in pl.ev('joint_release_diag')}
        self.assertEqual(diag, {'agv_01': 'swept_path_too_close', 'agv_02': 'swept_path_too_close'})

    def test_physical_clearance_is_distinct_from_W(self):
        """Passing the stopped partner at 0.70 m (< W = 0.90, >= PHYS_CLEAR = 0.60) is released; at 0.50 m it is not."""
        for offset, ok in ((0.70, True), (0.50, False)):
            with self.subTest(offset=offset):
                pl, both = self.pair((0.0, 0.0), [(0.0, 0.0), (0.0, offset), (3.0, offset)],
                                     (0.8, 0.0), [(0.8, 0.0), (0.8, -3.0)], dur=12)
                self.assertEqual(len(pl.ev('no_safe_stop')), 1)                  # start 0.80 m apart, inside W
                first = pl.ev('joint_release')[0]
                self.assertEqual(first['robot'], 'agv_01' if ok else 'agv_02')  # agv_01 = priority, tried first
                if ok:
                    self.assertAlmostEqual(first['clear'], offset, places=2)
                self.assertEqual(both, [])
                self.assertGreaterEqual(min(pl.min_gap.values()), min(offset, 0.8) - 1e-6)

    def test_first_metres_are_not_ignored(self):
        """Route first closes to 0.45 m from the partner, then turns away: blocked although it escapes later."""
        pl, _ = self.pair((0.0, 0.0), [(0.0, 0.0), (0.40, 0.25), (0.40, 3.0)], (0.75, 0.0),
                          [(0.75, 0.0), (0.75, 0.4), (0.0, 3.5)], dur=12)
        self.assertEqual([e for e in pl.ev('joint_release') if e['robot'] == 'agv_01'], [])

    def test_partner_not_verified_stopped_blocks(self):
        arb = cr.ConflictArbiter(lambda xy, r: True, bays=BAYS)
        a = cr.RobotState(name='agv_01', pose=(0, 0, math.pi / 2), goal_active=True, goal_id='a',
                          path=[(0, 0), (0, 1), (-3, 1)])
        b = cr.RobotState(name='agv_02', pose=(0.75, 0, -math.pi / 2), v=0.05, goal_active=True, goal_id='b',
                          path=[(0.75, 0), (0.75, -1)])
        arb.now, arb.states = 10.0, {'agv_01': a, 'agv_02': b}
        for n, o in (('agv_01', 'agv_02'), ('agv_02', 'agv_01')):
            arb._rec(n).mode, arb._rec(n).peer, arb._rec(n).hold_start = cr.JOINT_HOLD, o, 5.0
        self.assertEqual(arb._release_check('agv_01', 'agv_02')[:2], (False, 'not_stopped_agv_02'))
        arb.states['agv_02'] = dataclasses.replace(b, v=0.0, follow_path_active=True)
        self.assertEqual(arb._release_check('agv_01', 'agv_02')[:2], (False, 'not_stopped_agv_02'))
        arb.states['agv_02'] = dataclasses.replace(b, v=0.0)
        self.assertTrue(arb._release_check('agv_01', 'agv_02')[0])
        arb.states['agv_01'] = dataclasses.replace(a, cm_action=cr.CM_STOP)
        self.assertEqual(arb._release_check('agv_01', 'agv_02')[:2], (False, 'cm_stop'))

    def test_static_map_is_checked_at_body_radius(self):
        wall = lambda xy, r: not (xy[1] > 0.6 and xy[0] < 0.3)      # noqa: E731  obstacle on agv_01's escape
        pl, _ = self.diverging(free_fn=wall, dur=12)
        self.assertNotIn('agv_01', [e['robot'] for e in pl.ev('joint_release')])

    def test_new_plan_towards_partner_aborts_the_release(self):
        """Nav2 replans after the resume; a plan that now passes the partner at < PHYS_CLEAR is paused again."""
        pl, _ = self.diverging(dur=0.2)
        swapped = {'done': False}
        for _ in range(int(20 / R.DT)):
            pl.step()
            a = pl.agents['agv_01']
            if not swapped['done'] and pl.arb.mode('agv_01') == cr.FREE and pl.ev('joint_release'):
                a.route, a.s = [a.pose[:2], (0.75, 0.45), (3.0, 0.45)], 0.0     # replanned into the partner
                swapped['done'] = True
        self.assertEqual(len(pl.ev('release_abort')), 1, pl.events)
        self.assertEqual(pl.ev('release_abort')[0]['robot'], 'agv_01')
        self.assertEqual([e['robot'] for e in pl.ev('joint_release')].count('agv_01'), 1)   # never re-released
        t_abort = pl.ev('release_abort')[0]['t']
        later = [e for e in pl.ev('joint_release') if e['t'] > t_abort]
        self.assertTrue(all(e['robot'] == 'agv_02' and e['clear'] >= P.PHYS_CLEAR for e in later))

    def test_third_robot_beside_the_escape_blocks_that_robot_only(self):
        parked = R.Agent('agv_03', 'goal', (-1.0, 1.2, 0.0), route=[(-1.0, 1.2), (-1.0, 1.2)], speed=0.0)
        parked.goal_active, parked.done = False, True
        pl, both = self.diverging(extra=(parked,), dur=0.6)
        arb = pl.arb
        for n, o in (('agv_01', 'agv_02'), ('agv_02', 'agv_01')):
            arb._rec(n).mode, arb._rec(n).peer = cr.JOINT_HOLD, o
        st = pl.states
        arb.states = {n: dataclasses.replace(x, v=0.0, follow_path_active=False, follow_path_executing=False)
                      for n, x in st.items()}
        self.assertEqual(arb._release_check('agv_01', 'agv_02')[:2], (False, 'swept_path_near_agv_03'))
        self.assertTrue(arb._release_check('agv_02', 'agv_01')[0])
        pl, both = self.diverging(extra=(parked,))
        self.assertEqual([e['robot'] for e in pl.ev('joint_release')], ['agv_02'])
        self.assertEqual(both, [])
        # (no min-gap assertion against agv_03: after its partner left, agv_01 resumes through ordinary S(X) and the
        # plant, unlike Nav2, does not replan around a parked robot)


# =====================================================================================================================
# Chains, oscillation, repeated cancel/retry
# =====================================================================================================================
class TestChainsAndOscillation(unittest.TestCase):
    def test_three_robot_chain_two_passers_and_a_dock_exit(self):
        """agv_01 exits Assembly_01, agv_04 comes from the south and agv_05 from the north on the same aisle."""
        results = []
        for order in itertools.permutations(['agv_01', 'agv_04', 'agv_05']):
            # agv_01 exits and departs west on y=-2.55; agv_04 drives north on x=1.45 (crosses the bay mouth);
            # agv_05 drives west on y=-1.4 and crosses agv_04's lane: a three-robot wait chain
            d = R.Agent('agv_01', 'script', (BAY['x'], BAY['y'], 0.0), script=backup_script('agv_01', BAY, 0.0),
                        then_route=[(1.73, -2.55), (1.0, -2.55), (-1.5, -2.55)], then_t=7.0)
            g1 = passer('agv_04', (1.45, -4.6), (1.45, 0.4))
            g2 = passer('agv_05', (4.0, -1.4), (-1.5, -1.4))
            agents = {a.name: a for a in (d, g1, g2)}
            pl = plant(cr, [agents[n] for n in order], 0.0)
            for _ in range(int(80 / R.DT)):
                pl.step()
                for start in pl.arb.edges:                   # wait-for graph stays acyclic
                    seen, n = set(), start
                    while n in pl.arb.edges:
                        self.assertNotIn(n, seen)
                        seen.add(n)
                        n = pl.arb.edges[n]
            self.assertTrue(all(a.done for a in pl.agents.values()), [(a.name, a.done) for a in pl.agents.values()])
            self.assertEqual(pl.ev('terminated'), [])
            self.assertGreaterEqual(min(pl.min_gap.values()), P.PHYS_CLEAR)
            results.append(sorted((e['event'], e.get('robot') or e.get('yielder')) for e in pl.events
                                  if e['event'] in ('yield', 'joint_release', 'no_safe_stop')))
        self.assertTrue(all(r == results[0] for r in results), results)   # independent of iteration order

    def test_repeated_ticks_do_not_oscillate(self):
        """60 s of ticks on the F1 and F2 scenarios: every robot is paused and resumed at most once per episode."""
        d = R.Agent('agv_01', 'script', (BAY['x'], BAY['y'], 0.0), script=backup_script('agv_01', BAY, 0.0),
                    then_route=[(1.73, -2.55), (1.2, -1.2), (0.0, -0.4)], then_t=7.0)
        pl = plant(cr, [d, passer('agv_04', (1.45, -4.6), (1.45, -0.6))], 0.0)
        pl.step(int(60 / R.DT))
        for n in ('agv_01', 'agv_04'):
            self.assertLessEqual(len(pl.sent('pause', n)), 1)
            self.assertLessEqual(len(pl.sent('resume', n)), 1)
        pl2 = plant(cr, [stationary_goal('agv_01', (0, 0), [(0, 0), (0, 1), (-3, 1)]),
                         stationary_goal('agv_02', (0.75, 0), [(0.75, 0), (0.75, -1), (3.75, -1)])], 0.0)
        pl2.step(int(60 / R.DT))
        for n in ('agv_01', 'agv_02'):
            self.assertEqual(len(pl2.sent('pause', n)), 1)
            self.assertEqual(len(pl2.sent('resume', n)), 1)
        self.assertEqual(pl2.arb.counts['role_swaps'], 0)

    def head_on_with_retries(self, module, params=None, dur=120):
        a = stationary_goal('agv_01', (0.0, 0.0), [(0.0, 0.0), (3.0, 0.0)])
        b = stationary_goal('agv_02', (0.7, 0.0), [(0.7, 0.0), (-3.0, 0.0)])
        pl = plant(module, [a, b], 0.0, params=params, max_retries=10)
        pl.step(int(dur / R.DT))
        return pl

    @needs_legacy
    def test_repeat_guard_stops_the_fast_cancel_retry_cycle(self):
        old = self.head_on_with_retries(legacy)
        new = self.head_on_with_retries(cr)
        n_old = len(old.sent('cancel_goal')) and len({(t, c['robot']) for t, c in old.cmds if c['cmd'] == 'cancel_goal'})
        cancels_old = len(old.ev('joint_unresolved'))
        cancels_new = len(new.ev('joint_unresolved'))
        self.assertGreater(n_old, 0)
        self.assertGreaterEqual(cancels_old, 16)                  # ~11 s per cycle, 2 robots
        self.assertLessEqual(cancels_new, 8)                      # first at T_JOINT, then held to T_ABS per repeat
        ju = new.ev('joint_unresolved')
        self.assertEqual([e.get('reason') for e in ju[:2]], [None, None])      # first episode: T_JOINT, as before
        self.assertTrue(all(e.get('reason') == 'unresolved_repeat_no_progress' for e in ju[2:]))
        self.assertTrue(len(ju) > 2)
        self.assertTrue(new.ev('joint_repeat_no_progress'))
        t1, t2 = ju[0]['t'], ju[2]['t']
        self.assertGreaterEqual(t2 - t1, P.T_ABS - 1.0)                          # repeat held to T_ABS, not T_JOINT
        self.assertEqual(new.sent('resume'), [])                  # the unsafe head-on is never released

    def test_repeat_guard_does_not_fire_after_progress(self):
        arb = cr.ConflictArbiter(lambda xy, r: True)
        arb.unresolved[('agv_01', 'agv_02')] = (0.0, (0.0, 0.0), (0.7, 0.0))
        a = stationary_goal('agv_01', (1.0, 0.0), [(1.0, 0.0), (3.0, 0.0)])    # moved 1 m since
        b = stationary_goal('agv_02', (1.7, 0.0), [(1.7, 0.0), (-3.0, 0.0)])
        pl = R.ClosedLoop(cr, [a, b], 5.0, bays=BAYS)
        pl.arb = arb
        pl.step(int(3 / R.DT))
        self.assertTrue(pl.ev('no_safe_stop'))
        self.assertEqual(pl.ev('joint_repeat_no_progress'), [])


# =====================================================================================================================
# Baseline preservation: with the three switches off, the patched module IS the legacy arbiter
# =====================================================================================================================
@needs_legacy
class TestLegacyEquivalence(unittest.TestCase):
    def stream(self, module, params, states_fn, ticks, free_fn=lambda xy, r: True):
        st = states_fn(module)
        arb = module.ConflictArbiter(free_fn, params, scan_clear_fn=lambda *a: True)
        out = []
        for k in range(ticks):
            now = round(0.2 * (k + 1), 3)
            for c in arb.step(now, st):
                out.append((now, c))
                if c['cmd'] == 'pause':
                    arb.on_pause_result(c['robot'], True)
                    s = st[c['robot']]
                    s.v, s.follow_path_active, s.follow_path_executing = 0.0, False, False
                    s.last_nonzero_cmd_stamp = now - 1.0
                elif c['cmd'] == 'resume':
                    arb.on_resume_result(c['robot'], True)
                    st[c['robot']].follow_path_active = st[c['robot']].follow_path_executing = True
                elif c['cmd'] == 'cancel_goal':
                    st[c['robot']].goal_active = False
                    arb.on_cancel_result(c['robot'], True)
        return out, dict(arb.counts)

    def fuzz_states(self, seed):
        def make(module):
            rnd = random.Random(seed)
            out = {}
            for i in range(1, 21):
                s = (rnd.uniform(-6, 6), rnd.uniform(-6, 6))
                g = (rnd.uniform(-6, 6), rnd.uniform(-6, 6))
                goal = rnd.random() < 0.8
                v = rnd.choice((0.0, 0.12, 0.3, -0.12))
                out[f'agv_{i:02d}'] = module.RobotState(
                    name=f'agv_{i:02d}', pose=(s[0], s[1], math.atan2(g[1] - s[1], g[0] - s[0])), v=v,
                    goal_active=goal, goal_id=f'g{i}' if goal else None, path=[s, g] if goal else [],
                    follow_path_active=goal, follow_path_executing=goal,
                    behavior_active=(not goal) and rnd.random() < 0.5)
            return out
        return make

    def test_identical_streams_on_random_fleets(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                a = self.stream(legacy, legacy.Params(), self.fuzz_states(seed), 150)
                b = self.stream(cr, OFF, self.fuzz_states(seed), 150)
                self.assertEqual(a, b)

    def test_identical_on_recorded_windows(self):
        for key, t0, t1 in (('opt_agv01_agv04', 180.2, 216.2), ('opt_agv06_agv07', 196.2, 221.2),
                            ('base_agv02_agv03', 204.4, 229.6)):
            with self.subTest(key=key):
                w = R.load_window(key)
                _, e1, c1 = R.open_loop(w, legacy, t0, t1)
                _, e2, c2 = R.open_loop(w, cr, t0, t1, params=OFF)
                self.assertEqual((e1, c1), (e2, c2))


# =====================================================================================================================
# Phase 4: factory runner deadlines (pure rule + the real check_navigation with stubs)
# =====================================================================================================================
class TestDeadlineRule(unittest.TestCase):
    def test_low_rtf_uses_sim_time(self):
        # RTF 0.143: 420 wall s is only 60 sim s -> the old wall deadline fired; the sim deadline does not
        self.assertIsNone(expired(420, 100.0, 0.0, 160.0, 420.0))
        self.assertEqual(expired(420, 100.0, 0.0, 160.0, 420.5, clock='wall'), 'wall')
        self.assertEqual(expired(420, 100.0, 0.0, 521.0, 2940.0), 'sim')

    def test_wall_backstop_when_sim_crawls(self):
        # clock still ticking (watchdog silent) but RTF 0.01: the leg cannot hang beyond timeout / min_rtf wall s
        self.assertIsNone(expired(420, 0.0, 0.0, 80.0, 8000.0, min_rtf=0.05))
        self.assertEqual(expired(420, 0.0, 0.0, 84.0, 8401.0, min_rtf=0.05), 'wall_backstop')
        self.assertEqual(expired(30, None, 0.0, None, 601.0, min_rtf=0.05), 'wall_backstop')   # no sim stamp yet


class TestCheckNavigation(unittest.TestCase):
    """The real FactoryFleetV2.check_navigation with a stub node (no rclpy.init, no node, no simulation)."""

    @classmethod
    def setUpClass(cls):
        try:
            import run_factory_v2 as rf
        except Exception as exc:                     # rclpy / nav2_msgs not importable in this shell
            raise unittest.SkipTest(f'run_factory_v2 not importable: {exc}')
        cls.rf = rf

    def fleet(self, clock='sim', **args):
        rf = self.rf
        f = object.__new__(rf.FactoryFleetV2)
        f.sim_ns_now = 0
        f.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=f.sim_ns_now))
        defaults = dict(goal_timeout=420.0, recovery_timeout=240.0, feedback_timeout=30.0, ack_timeout=15.0,
                        clock_timeout=25.0, retry_backoff=4.0, deadline_clock=clock, min_rtf=0.05)
        defaults.update(args)
        f.args = SimpleNamespace(**defaults)
        f.failed = f.done = False
        f.physical = SimpleNamespace(require_scan=lambda n: None, position=lambda n: (0.0, 0.0, 0.0))
        f.check_clock_publishers = lambda wall: True
        f.observed_clock, f.last_clock_wall = 0, 0.0
        f.factory = SimpleNamespace(time=0.0)
        f.cancels, f.aborts, f.unresolved, f.recovered = [], [], [], []
        f.request_cancel = lambda r, reason, category='action': f.cancels.append((r.name, reason))
        f.abort = lambda msg: (f.aborts.append(msg), setattr(f, 'failed', True))
        f.stop_unresolved = lambda r: f.unresolved.append((r.name, r.recovery_reason))
        f.recover = lambda r: f.recovered.append(r.name)
        f.robots = {}
        return f

    def navigating(self, f, t_sim, t_wall):
        rf = self.rf
        r = rf.Robot('agv_01', stage=rf.Stage.PICKUP, leg=rf.Stage.PICKUP)
        r.handle, r.maneuver = object(), 'TRANSIT'
        r.started_wall = r.feedback_wall = t_wall
        r.started_sim = r.feedback_sim = t_sim
        f.robots['agv_01'] = r
        return r

    def tick(self, f, sim_s, wall_s):
        f.sim_ns_now = int(sim_s * 1e9)
        with mock.patch.object(self.rf.time, 'monotonic', return_value=wall_s):
            f.check_navigation()

    def test_goal_deadline_follows_sim_time_at_low_rtf(self):
        f = self.fleet()
        r = self.navigating(f, 100.0, 1000.0)
        for k in range(1, 61):                          # RTF 0.143: 60 sim s over 420 wall s, feedback every sim s
            r.feedback_sim, r.feedback_wall = 100.0 + k, 1000.0 + k * 7.0
            self.tick(f, 100.0 + k, 1000.0 + k * 7.0 + 0.5)
        self.assertEqual(f.cancels, [])
        r.feedback_sim, r.feedback_wall = 520.5, 3940.0
        self.tick(f, 520.5 + 0.6, 3940.5)
        self.assertEqual(f.cancels, [('agv_01', 'action result deadline')])

    def test_legacy_wall_clock_mode_reproduces_the_old_abort(self):
        f = self.fleet(clock='wall')
        r = self.navigating(f, 100.0, 1000.0)
        r.feedback_wall = 1420.0
        self.tick(f, 160.0, 1420.5)                      # 60 sim s, 420.5 wall s
        self.assertEqual(f.cancels, [('agv_01', 'action result deadline')])

    def test_feedback_deadline_in_sim_time(self):
        f = self.fleet()
        self.navigating(f, 100.0, 1000.0)
        self.tick(f, 129.0, 1203.0)                      # 29 sim s without feedback, 203 wall s
        self.assertEqual(f.cancels, [])
        self.tick(f, 131.0, 1217.0)
        self.assertEqual(f.cancels, [('agv_01', 'action feedback deadline')])

    def test_recovery_deadline_in_sim_time(self):
        f = self.fleet()
        r = self.navigating(f, 100.0, 1000.0)
        r.recovery_started, r.recovery_started_sim, r.recovery_reason = 1000.0, 100.0, 'x'
        r.feedback_sim, r.feedback_wall = 230.0, 1900.0
        self.tick(f, 230.0, 1910.0)                      # 130 sim s, 910 wall s: the old 240 wall s had expired
        self.assertEqual(f.unresolved, [])
        r.feedback_sim, r.feedback_wall = 340.5, 2680.0
        self.tick(f, 340.5, 2685.0)
        self.assertEqual(f.unresolved, [('agv_01', 'recovery deadline expired after x')])

    def test_retry_backoff_in_sim_time(self):
        rf = self.rf
        f = self.fleet()
        r = rf.Robot('agv_01', stage=rf.Stage.RETRY)
        r.retry_delay, r.retry_sim, r.retry_wall = 4.0, 100.0, 1000.0
        f.robots['agv_01'] = r
        self.tick(f, 103.0, 1021.0)                       # 21 wall s but only 3 sim s
        self.assertEqual(f.recovered, [])
        self.tick(f, 104.5, 1031.0)
        self.assertEqual(f.recovered, ['agv_01'])

    def test_frozen_simulation_is_caught_by_the_wall_watchdog(self):
        f = self.fleet()
        r = self.navigating(f, 100.0, 1000.0)
        self.tick(f, 100.0, 1000.0)                       # clock observed
        self.tick(f, 100.0, 1020.0)
        self.assertEqual(f.aborts, [])
        self.tick(f, 100.0, 1026.0)                       # no /clock change for 26 wall s
        self.assertEqual(f.aborts, ['Gazebo clock interrupted'])
        self.assertEqual(f.cancels, [])
        self.assertIsNotNone(r)

    def test_crawling_simulation_hits_the_wall_backstop(self):
        f = self.fleet()
        r = self.navigating(f, 100.0, 1000.0)
        for k in range(1, 9):                              # RTF 0.004: clock moves, feedback arrives, sim barely advances
            t_w = 1000.0 + k * 1000.0
            r.feedback_sim, r.feedback_wall = 100.0 + 4 * k, t_w
            self.tick(f, 100.0 + 4 * k, t_w + 1)
        self.assertEqual(f.cancels, [])
        r.feedback_wall = 9399.0
        self.tick(f, 134.0, 1000.0 + 420 / 0.05 + 1)
        self.assertEqual(f.cancels, [('agv_01', 'action result deadline')])

    def test_acknowledgement_timeout_stays_wall_clock(self):
        f = self.fleet()
        r = self.navigating(f, 100.0, 1000.0)
        r.handle = None
        self.tick(f, 101.0, 1031.0)                        # > 2 x ack_timeout wall s, 1 sim s
        self.assertEqual(f.aborts, ['agv_01: goal acceptance unknown, motion may be active'])


if __name__ == '__main__':
    unittest.main(verbosity=1)
