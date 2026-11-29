#!/usr/bin/env python3
"""Unit tests U1..U21 of the NAV20 Local Conflict Resolver (design section 6.1). No ROS, no simulation.

Run from ros2_ws:  python3 -B src/core_sim/scripts/test_conflict_resolution.py
"""
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conflict_resolution import (CM_STOP, ConflictArbiter, FREE, JOINT_HOLD, Params, PAUSING,  # noqa: E402
                                 RESUMING, RETREATING, RobotState, StopVerifier, TERMINATED, TERMINATING,
                                 YIELDING, detect_conflict, forward_path, predict, resample_path, stop_point)
from traffic_coordination import FreeMap  # noqa: E402

LAYOUT = Path(__file__).resolve().parents[4] / 'layouts' / 'wp03'
FREEMAP = FreeMap(LAYOUT / 'map.yaml')
OPEN = lambda xy, r: True            # noqa: E731
DT = 0.2


def heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def robot(name, start, goal, v=0.0, extra=None, goal_id=None, **kw):
    """Robot at `start` (x, y) with a straight plan to `goal`; `extra` = list of waypoints between."""
    path = [start] + list(extra or []) + [goal]
    return RobotState(name=name, pose=(start[0], start[1], heading(start, path[1])), v=v, goal_active=True,
                      goal_id=goal_id or f'goal_{name}', path=path, follow_path_active=True,
                      follow_path_executing=True, **kw)


def mirror_pair():
    """agv_10 (-8,-2)->(-10,1.5) and agv_14 (-8,1)->(-10,-2.5) (the logged N=15 deadlock)."""
    return {'agv_10': robot('agv_10', (-8, -2), (-10, 1.5)), 'agv_14': robot('agv_14', (-8, 1), (-10, -2.5))}


class Plant:
    """Minimal plant model: reacts to LCR commands with the latencies of the real stack."""

    def __init__(self, arb, states, pause_works=True, resume_works=True, retreat_ok=True, cancel_ok=True):
        self.arb, self.states = arb, states
        self.now = 0.0
        self.pause_works = {n: pause_works for n in states}
        self.resume_works, self.retreat_ok, self.cancel_ok = resume_works, retreat_ok, cancel_ok
        self.pending = []            # (due, kind, robot, arg)
        self.cmds, self.events = [], []

    def tick(self, n=1, hook=None):
        for _ in range(n):
            self.now = round(self.now + DT, 3)
            for item in [i for i in self.pending if i[0] <= self.now]:
                self.pending.remove(item)
                self._apply(*item[1:])
            if hook:
                hook(self)
            cmds = self.arb.step(self.now, self.states)
            for c in cmds:
                self.cmds.append((self.now, c))
                k = c['cmd']
                if k == 'event':
                    self.events.append(c['event'])
                elif k == 'pause':
                    self.pending.append((self.now + 0.5, 'stop', c['robot'], None))
                    self.arb.on_pause_result(c['robot'], True)
                elif k == 'resume':
                    self.arb.on_resume_result(c['robot'], True)
                    if self.resume_works:
                        self.pending.append((self.now + 0.5, 'go', c['robot'], None))
                elif k == 'cancel_goal':
                    self.pending.append((self.now + 0.3, 'cancel', c['robot'], None))
                elif k == 'retreat':
                    self.pending.append((self.now + 2.0, 'retreat_done', c['robot'], c['d']))

    def _apply(self, kind, name, arg):
        st = self.states[name]
        if kind == 'stop' and self.pause_works[name]:
            st.v = st.w = 0.0
            st.follow_path_active = st.follow_path_executing = False
            st.last_nonzero_cmd_stamp = self.now - 1.0
        elif kind == 'go':
            st.follow_path_active = st.follow_path_executing = True
            st.v = 0.3
        elif kind == 'cancel' and self.cancel_ok:
            st.goal_active = False
            st.follow_path_active = st.follow_path_executing = False
            st.v = st.w = 0.0
            self.arb.on_cancel_result(name, True)
        elif kind == 'retreat_done':
            x, y, yaw = st.pose
            st.pose = (x - arg * math.cos(yaw), y - arg * math.sin(yaw), yaw)
            self.arb.on_retreat_result(name, self.retreat_ok)

    def names(self, event):
        return [e for e in self.events if e['event'] == event]

    def sent(self, kind, robot=None):
        return [c for _, c in self.cmds if c['cmd'] == kind and (robot is None or c['robot'] == robot)]

    def mode(self, name):
        return self.arb.mode(name)


def make(states, free_fn=OPEN, **kw):
    scan = kw.pop('scan_clear_fn', lambda *a: True)
    arb = ConflictArbiter(free_fn, kw.pop('params', None), scan_clear_fn=scan,
                          protected_fn=kw.pop('protected_fn', None), inject_unsafe=kw.pop('inject_unsafe', ()))
    return Plant(arb, states, **kw)


class TestPrediction(unittest.TestCase):
    def test_resample_and_predict(self):
        res = resample_path([(0, 0), (3, 0), (3, 4)], 0.1)
        self.assertAlmostEqual(res[-1][2], 7.0, places=2)
        st = robot('agv_01', (0, 0), (3, 0), v=0.0)
        pts = predict(st, Params())
        p = Params()
        self.assertAlmostEqual(pts[1][2], 0.1 / p.V_EXP_MIN, places=3)  # expected arrival: v clamped up to V_EXP_MIN
        self.assertAlmostEqual(pts[1][5], 0.1 / p.V_HI, places=3)  # earliest arrival at the plant cap
        self.assertAlmostEqual(pts[1][6], 0.1 / p.V_LO, places=3)  # latest arrival at the reverse-speed floor
        self.assertLessEqual(pts[-1][5], 6.0)                      # horizon applies to the EARLIEST arrival

    def test_stop_point_uses_stopping_distance(self):
        st = robot('agv_01', (0, 0), (10, 0), v=0.46)
        x, y = stop_point(st, Params())
        self.assertAlmostEqual(x, 0.46 * 0.5 + 0.46 ** 2 / 1.6 + 0.10, delta=0.06)
        self.assertEqual(stop_point(robot('agv_01', (0, 0), (10, 0), v=0.0), Params()), (0, 0))

    def test_stale_plan_falls_back_to_heading(self):
        st = robot('agv_01', (0, 0), (0, 10), v=0.4)
        st.pose = (0, 0, 0.0)
        st.path_age = 5.0
        path = forward_path(st, 3.0, Params())
        self.assertAlmostEqual(path[-1][1], 0.0, places=6)         # straight along heading, not the plan
        self.assertGreater(path[-1][0], 1.0)


class TestConflict(unittest.TestCase):
    def test_u1_mirror_x_detected_agv14_yields(self):
        s = mirror_pair()
        c = detect_conflict(s['agv_10'], s['agv_14'], Params())
        self.assertIsNotNone(c)
        self.assertLessEqual(max(c.t_a, c.t_b), 6.0)
        self.assertLess(abs(c.point[1] + 0.5), 0.6)
        self.assertLess(abs(c.point[0] + 8.86), 0.5)
        pl = make(s, FREEMAP.free)
        pl.tick(4)
        y = pl.names('yield')
        self.assertEqual(len(y), 1, pl.events)
        self.assertEqual((y[0]['yielder'], y[0]['priority']), ('agv_14', 'agv_10'))
        self.assertFalse(y[0]['swapped'])
        self.assertEqual(y[0]['room'], 'a')
        self.assertEqual(pl.sent('pause'), [{'cmd': 'pause', 'robot': 'agv_14'}])
        # hold point is >= 1.0 m from agv_10's route
        sx, sy = y[0]['sigma']
        d = abs((-2) * (sy + 2) - 3.5 * (sx + 8)) / math.hypot(2, 3.5)
        self.assertGreaterEqual(d, 1.0)

    def test_u2_arrival_gap_larger_than_tau_no_conflict(self):
        a = robot('agv_10', (-8, -2), (-10, 1.5))
        ux, uy = (-2 / 4.03, -3.5 / 4.03)                         # agv_14's travel direction
        back = (-8 - 6.0 * ux, 1 - 6.0 * uy)                      # 6 m further behind: beyond the 3 m / 6 s look-ahead
        b = robot('agv_14', back, (-10, -2.5))
        self.assertIsNone(detect_conflict(a, b, Params()))

    def test_u3_head_on_open_aisle_bypass(self):
        # wp03: open aisle at y=9.5 (x 4.5..14.5, +-2.9 m wide). (y=-7 in the design text is a wall.)
        a = robot('agv_01', (6, 9.5), (13, 9.5), v=0.46)
        b = robot('agv_02', (11, 9.5), (4.5, 9.5), v=0.46)
        c = detect_conflict(a, b, Params())
        self.assertIsNotNone(c)
        pl = make({'agv_01': a, 'agv_02': b}, FREEMAP.free)
        pl.tick(4)
        y = pl.names('yield')
        self.assertEqual(len(y), 1, pl.events)
        self.assertEqual(y[0]['room'], 'b')                         # no lateral room by (a); a bypass exists
        self.assertEqual(y[0]['yielder'], 'agv_02')                 # equal arrival: higher ID yields

    def test_u4_following_same_direction_no_conflict(self):
        a = robot('agv_01', (0, 0), (8, 0), v=0.4)
        b = robot('agv_02', (-1.0, 0), (7, 0), v=0.4)
        self.assertIsNone(detect_conflict(a, b, Params()))
        pl = make({'agv_01': a, 'agv_02': b})
        pl.tick(10)
        self.assertEqual(pl.sent('pause'), [])


class TestArbitration(unittest.TestCase):
    def three(self):
        r = 2.5
        out = {}
        for i, ang in enumerate((90, 210, 330), start=1):
            a = math.radians(ang)
            s = (r * math.cos(a), r * math.sin(a))
            g = (-s[0], -s[1])
            out[f'agv_{i:02d}'] = robot(f'agv_{i:02d}', s, g)
        return out

    def test_u5_three_robots_acyclic_and_order_independent(self):
        results = []
        for perm in itertools.permutations(['agv_01', 'agv_02', 'agv_03']):
            base = self.three()
            states = {n: base[n] for n in perm}
            pl = make(states)
            pl.tick(4)
            free = [n for n in base if pl.mode(n) == FREE]
            self.assertGreaterEqual(len(free), 1)
            # wait-for graph: acyclic
            for start in pl.arb.edges:
                seen, n = set(), start
                while n in pl.arb.edges:
                    self.assertNotIn(n, seen)
                    seen.add(n)
                    n = pl.arb.edges[n]
            results.append(sorted((n, pl.mode(n)) for n in base))
        self.assertTrue(all(r == results[0] for r in results), results)

    def test_u6_flicker_filtered_and_no_early_resume(self):
        s = mirror_pair()
        flick = {'on': True}

        def hook(pl):                                               # conflict flickers every tick
            flick['on'] = not flick['on']
            s['agv_14'].path = [(-8, 1), (-10, -2.5)] if flick['on'] else [(-8, 1), (-8, 4)]
        pl = make(s)
        pl.tick(20, hook)
        self.assertEqual(pl.names('yield'), [])                    # 2-tick persistence rejects 1-tick flicker
        # persistent conflict -> exactly one episode and no resume before T_HOLD_MIN
        s2 = mirror_pair()
        pl = make(s2)
        pl.tick(30)
        self.assertEqual(len(pl.names('yield')), 1)
        t_hold = [t for t, c in pl.cmds if c['cmd'] == 'event' and c['event']['event'] == 'paused']
        self.assertTrue(t_hold)

    def test_u7_role_swap_when_stop_not_admissible(self):
        s = mirror_pair()
        blocked = lambda xy, r: math.dist(xy, (-8, 1)) > 0.5       # noqa: E731  stop point of agv_14 not free
        pl = make(s, blocked)
        pl.tick(4)
        sw = pl.names('role_swap_stop_clearance')
        self.assertEqual(len(sw), 1, pl.events)
        self.assertEqual(sw[0]['yielder'], 'agv_10')
        self.assertEqual(pl.sent('pause'), [{'cmd': 'pause', 'robot': 'agv_10'}])

    def test_u15_no_safe_stop_pauses_both_into_joint_hold(self):
        s = mirror_pair()
        nofree = lambda xy, r: False                                # noqa: E731
        pl = make(s, nofree)
        pl.tick(int(5 / DT))
        self.assertEqual(len(pl.names('no_safe_stop')), 1, pl.events)
        self.assertEqual({c['robot'] for c in pl.sent('pause')}, {'agv_10', 'agv_14'})
        self.assertEqual({pl.mode('agv_10'), pl.mode('agv_14')}, {JOINT_HOLD})
        self.assertEqual(pl.arb.edges, {})


class TestStateMachine(unittest.TestCase):
    def setUp(self):
        self.p = Params()

    def stuck_pair(self, **kw):
        """agv_14 yields; agv_10 (priority) stays put right on the crossing (never moves)."""
        s = mirror_pair()
        s['agv_10'] = robot('agv_10', (-8.5, -0.5), (-10, 1.5))
        return make(s, scan_clear_fn=kw.pop('scan', lambda *a: False), **kw)

    def test_u8_never_resumes_terminating_at_t_abs(self):
        pl = self.stuck_pair()
        pl.tick(int(46 / DT) + 40)
        self.assertEqual(pl.sent('resume'), [])
        t = pl.names('terminated')
        self.assertEqual([e['robot'] for e in t], ['agv_14'], pl.events)
        self.assertEqual(t[0]['reason'], 'unresolved_timeout')
        self.assertEqual(len(pl.sent('cancel_goal', 'agv_14')) >= 1, True)
        self.assertEqual(pl.mode('agv_14'), TERMINATED)

    def test_u9_retreat_when_peer_stuck_and_candidates_rejected(self):
        # (1) feasible: open space, peer stuck at 1.6 m
        s = mirror_pair()
        s['agv_10'] = robot('agv_10', (-8.5, -0.5), (-10, 1.5))
        pl = make(s, scan_clear_fn=lambda *a: True)
        pl.tick(int(12 / DT))
        self.assertEqual(len(pl.sent('retreat', 'agv_14')), 1, pl.events)
        self.assertEqual(pl.sent('retreat', 'agv_14')[0]['d'], 0.60)
        # (2) static obstacle behind: no 0.60 / 0.40 candidate
        s = mirror_pair()
        s['agv_10'] = robot('agv_10', (-8.5, -0.5), (-10, 1.5))
        yaw = s['agv_14'].pose[2]
        bx, by = -math.cos(yaw), -math.sin(yaw)
        wall = lambda xy, r: not (0.30 < (xy[0] - -8) * bx + (xy[1] - 1) * by < 0.9 and abs(  # noqa: E731
            -(xy[0] + 8) * by + (xy[1] - 1) * bx) < 0.5)
        pl = make(s, wall, scan_clear_fn=lambda *a: True)
        pl.tick(int(12 / DT))
        r = pl.sent('retreat', 'agv_14')
        self.assertTrue(not r or r[0]['d'] == 0.25, r)
        # (3) a third robot within 0.8 m of every end point: no retreat
        s = mirror_pair()
        s['agv_10'] = robot('agv_10', (-8.5, -0.5), (-10, 1.5))
        yaw = s['agv_14'].pose[2]
        s['agv_03'] = robot('agv_03', (-8 - 1.0 * math.cos(yaw), 1 - 1.0 * math.sin(yaw)), (-4, 6))
        s['agv_03'].goal_active = False
        pl = make(s, scan_clear_fn=lambda *a: True)
        pl.tick(int(12 / DT))
        self.assertEqual(pl.sent('retreat', 'agv_14'), [])
        self.assertTrue(pl.names('retreat_infeasible'))

    def test_u10_stale_data_keeps_holding_then_unresolved_stale(self):
        s = mirror_pair()
        s['agv_10'].v = 0.0
        pl = make(s, scan_clear_fn=lambda *a: False)
        pl.tick(10)
        s['agv_10'].fresh = False                                   # neighbour goes stale
        s['agv_10'].goal_active = False                             # and the conflict would otherwise be over
        pl.tick(int(50 / DT))
        self.assertEqual(pl.sent('resume'), [])
        t = pl.names('terminated')
        self.assertEqual(t[0]['reason'], 'unresolved_stale', pl.events)

    def test_u11_goal_id_change_any_state_frees_without_resume(self):
        for stop_at in (PAUSING, YIELDING):
            s = mirror_pair()
            s['agv_10'].v = 0.0
            pl = make(s, scan_clear_fn=lambda *a: False)
            for _ in range(40):
                pl.tick()
                if pl.mode('agv_14') == stop_at:
                    break
            self.assertEqual(pl.mode('agv_14'), stop_at)
            s['agv_14'].goal_id = 'new_goal'
            s['agv_14'].path = [(-8, 1), (-8, 6)]
            pl.tick(2)
            self.assertEqual(pl.mode('agv_14'), FREE)
            self.assertEqual(pl.sent('resume'), [])

    def test_u12_peer_inactive_resumes_only_if_safe(self):
        s = mirror_pair()
        pl = make(s)
        pl.tick(15)
        self.assertEqual(pl.mode('agv_14'), YIELDING)
        s['agv_10'].goal_active = False                             # priority robot finished
        pl.tick(10)
        self.assertEqual(len(pl.sent('resume', 'agv_14')), 1)
        # injected unsafe: keeps holding
        s = mirror_pair()
        pl = make(s, inject_unsafe=('agv_14',))
        pl.tick(15)
        s['agv_10'].goal_active = False
        pl.tick(40)
        self.assertEqual(pl.sent('resume'), [])
        self.assertEqual(pl.mode('agv_14'), YIELDING)

    def test_u13_episode_cap_never_resumes_held_robot(self):
        s = mirror_pair()
        s['agv_10'].v = 0.0
        pl = make(s, scan_clear_fn=lambda *a: False)
        pl.tick(10)
        pl.arb.episodes = {k: 99 for k in pl.arb.episodes}
        pl.tick(int(20 / DT))
        self.assertEqual(pl.mode('agv_14'), YIELDING)
        self.assertEqual(pl.sent('resume'), [])

    def test_u14_cm_lock_pattern(self):
        a = robot('agv_10', (-8.45, -0.6), (-12, -0.6))
        b = robot('agv_14', (-8.45, -0.35), (-12, -0.35))          # same direction: LCR predicts no conflict
        for s_, p_ in ((a, 0), (b, 0)):
            s_.cm_action, s_.cm_since = CM_STOP, 0.0
        pl = make({'agv_10': a, 'agv_14': b}, scan_clear_fn=lambda *a_: False)
        for _ in range(int(60 / DT)):
            pl.tick()
            for s_ in (a, b):                                       # the frozen state persists
                s_.cm_action = CM_STOP
        self.assertEqual(len(pl.names('cm_lock')), 1, pl.events)
        self.assertEqual(pl.sent('pause')[0]['robot'], 'agv_14')
        self.assertEqual(pl.sent('resume'), [])
        t = pl.names('terminated')
        self.assertTrue(t and t[0]['reason'] == 'unresolved_cm_lock', pl.events)

    def test_u16_joint_hold_feasible_retreat(self):
        s = mirror_pair()
        # not admissible for either at its own stop point: both stop points non-free, but the retreat end is free
        bad = [(-8, 1), (-8, -2)]
        free = lambda xy, r: all(math.dist(xy, b) > 0.05 for b in bad)    # noqa: E731
        pl = make(s, free, scan_clear_fn=lambda *a: True)
        pl.tick(int(8 / DT))
        self.assertEqual(len(pl.names('no_safe_stop')), 1, pl.events)
        self.assertTrue(pl.names('joint_retreat'), pl.events)
        r = pl.names('joint_retreat')[0]['robot']
        pl.tick(int(20 / DT))
        self.assertGreaterEqual(len(pl.sent('retreat', r)), 1)

    def test_u17_joint_hold_no_retreat_terminates_both(self):
        s = mirror_pair()
        pl = make(s, lambda xy, r: False, scan_clear_fn=lambda *a: False)
        pl.tick(int(14 / DT))
        self.assertEqual({e['robot'] for e in pl.names('terminated')}, {'agv_10', 'agv_14'}, pl.events)
        self.assertEqual(pl.sent('resume'), [])
        self.assertTrue(all(e['reason'] == 'unresolved_no_safe_stop' for e in pl.names('terminated')))

    def test_u18_single_tick_safe_does_not_resume(self):
        s = mirror_pair()
        s['agv_10'].v = 0.0
        pl = make(s, scan_clear_fn=lambda *a: False)
        pl.tick(10)
        flick = {'n': 0}

        def hook(p_):
            flick['n'] += 1
            s['agv_10'].goal_active = flick['n'] % 2 == 0           # S true only on every other tick
        pl.tick(20, hook)
        self.assertEqual(pl.sent('resume'), [])

    def test_u19_resume_ineffective_five_times(self):
        s = mirror_pair()
        pl = make(s, resume_works=False)
        pl.tick(10)
        s['agv_10'].goal_active = False
        pl.tick(int(60 / DT))
        self.assertEqual(len(pl.sent('resume', 'agv_14')), 5, pl.events)
        self.assertEqual(len(pl.names('resume_ineffective')), 1)
        self.assertIn(pl.mode('agv_14'), (TERMINATING, TERMINATED))

    def test_u20_pause_not_effective_terminates_not_yielding(self):
        s = mirror_pair()
        pl = make(s)
        pl.pause_works['agv_14'] = False
        pl.tick(int(8 / DT))
        self.assertEqual(len(pl.names('pause_ineffective')), 1, pl.events)
        self.assertNotIn('paused', [e['event'] for e in pl.events if e.get('robot') == 'agv_14'])
        self.assertIn(pl.mode('agv_14'), (TERMINATING, TERMINATED))
        self.assertTrue(pl.sent('cancel_goal', 'agv_14'))

    def test_u21_snapshot(self):
        s = mirror_pair()
        pl = make(s)
        pl.tick(10)
        snap = pl.arb.snapshot()
        self.assertEqual(list(snap['robots']), ['agv_14'])
        self.assertEqual(snap['robots']['agv_14']['goal_id'], 'goal_agv_14')
        self.assertNotIn('agv_10', snap['robots'])


class TestN5Regressions(unittest.TestCase):
    """Evidence from the first N=5 fleet run (stage B, agv_01/agv_02 no_safe_stop)."""

    def test_slow_reverser_window_still_conflicts(self):
        # b is ~2.4 m from the crossing and moving at 0.12 m/s (DWB reverse): it can still be there when a arrives
        # (point estimate with a 0.30 m/s floor said 8 s apart = no conflict).
        a = robot('agv_01', (0.0, 0.0), (3.0, 0.0), v=0.46)
        b = robot('agv_02', (1.5, -2.4), (1.5, 1.0), v=0.12)
        self.assertIsNotNone(detect_conflict(a, b, Params()))

    def test_window_far_apart_no_conflict(self):
        a = robot('agv_01', (0.0, 0.0), (3.0, 0.0), v=0.46)
        b = robot('agv_02', (1.5, -9.0), (1.5, -6.0), v=0.46)      # path nowhere near a's
        self.assertIsNone(detect_conflict(a, b, Params()))

    def test_cooldown_does_not_blind_close_pair(self):
        a = robot('agv_01', (0.0, 0.0), (3.0, 0.0))
        b = robot('agv_02', (0.5, 0.3), (-3.0, 0.3))               # inside W of each other, paths cross
        pl = make({'agv_01': a, 'agv_02': b})
        pl.arb.cooldown[__import__("conflict_resolution").pair_key('agv_01', 'agv_02')] = 1e9        # chatter cooldown "active"
        pl.tick(3)
        self.assertTrue(pl.names('yield') or pl.names('no_safe_stop'),
                        'a pair inside W must be handled although the chatter cooldown is active')


    def test_release_check_has_no_speed_floor(self):
        # y2 gate trace: agv_01 crept backwards then turned in place inside the crossing while agv_02 was held. With a
        # 0.10 m/s lower speed bound the windows stopped overlapping and agv_02 was released 1.0 s into the hold.
        from conflict_resolution import RobotState
        import dataclasses
        def mk(name, pose, v, path):
            return RobotState(name=name, pose=pose, v=v, goal_active=True, goal_id='g' + name,
                              path=[tuple(q) for q in path], follow_path_active=True, follow_path_executing=True)
        a = mk('agv_01', (0.65, -3.55, 2.1), -0.12, [[0.65, -3.55], [0.0, -2.5]])   # nearly through the crossing, creeping
        b = mk('agv_02', (-0.95, -5.35, 0.5), 0.0, [[-0.95, -5.35], [-0.52, -5.11], [-0.1, -4.85], [0.33, -4.58],
                                                     [0.75, -4.32], [1.18, -4.05], [1.6, -3.79], [2.0, -3.5]])
        p = Params()
        self.assertIsNone(detect_conflict(b, a, p, w=p.W_REL, keep_a=True))           # bounded window: "clear"
        self.assertIsNotNone(detect_conflict(b, a, dataclasses.replace(p, V_LO=0.0), w=p.W_REL, keep_a=True))

    def test_cooldown_does_not_hide_imminent_conflict(self):
        a = robot('agv_01', (1.0, 0.0), (6.0, 0.0), v=0.46)
        b = robot('agv_02', (3.0, -1.5), (3.0, 2.0), v=0.46)       # crossing 3-4 s away, 2.5 m apart (outside W)
        pl = make({'agv_01': a, 'agv_02': b})
        pl.arb.cooldown[__import__("conflict_resolution").pair_key('agv_01', 'agv_02')] = 1e9
        pl.tick(3)
        self.assertTrue(pl.names('yield') or pl.names('no_safe_stop'))


class TestParkedPeer(unittest.TestCase):
    """N=20 rep 1: agv_13 yielded to agv_12, agv_12 parked on its goal 0.78 m away and agv_13 was never released."""

    PARKED = (2.92, 6.43)

    def setUp(self):
        import dataclasses
        self.dc = dataclasses
        y = robot('agv_13', (3.21, 7.15), (2.0, 5.5))
        self.y = dataclasses.replace(y, pose=(3.21, 7.15, math.atan2(5.5 - 7.15, 2.0 - 3.21)))
        self.par = dataclasses.replace(robot('agv_12', self.PARKED, (3.0, 6.5)), goal_active=False,
                                       follow_path_active=False, follow_path_executing=False, path=[])

    def arb(self, y=None, par=None, free_fn=None, extra=()):
        y, par = y or self.y, par or self.par
        a = ConflictArbiter(free_fn or FREEMAP.free)
        a.now = 100.0
        a.states = {'agv_13': y, 'agv_12': par, **{s.name: s for s in extra}}
        return a

    def test_parked_within_W_with_safe_bypass_is_released(self):
        y = self.dc.replace(self.y, bypass=(0.5, True, 0.75, 'agv_12'))
        self.assertEqual(self.arb(y).safe_to_resume('agv_13'), (True, None))

    def test_original_failure_without_planner_result_waits_and_queries(self):
        a = self.arb()
        self.assertEqual(a.safe_to_resume('agv_13'), (False, 'bypass_pending_agv_12'))
        rec = a._rec('agv_13')
        rec.mode, rec.hold_start, rec.peer = YIELDING, 90.0, 'agv_12'
        cmds = []
        a._yielding('agv_13', cmds)
        q = [c for c in cmds if c['cmd'] == 'bypass_query']
        self.assertEqual(q, [dict(cmd='bypass_query', robot='agv_13', around='agv_12')])
        cmds = []
        a.now += 0.4
        a._yielding('agv_13', cmds)
        self.assertFalse([c for c in cmds if c['cmd'] == 'bypass_query'])       # rate limited
        a.now += 1.5
        a._yielding('agv_13', cmds)
        self.assertTrue([c for c in cmds if c['cmd'] == 'bypass_query'])

    def test_parked_within_W_without_geometric_bypass_is_held(self):
        walls = lambda q, r: not (6.0 < q[1] < 7.4)                         # no free passing space beside the parked robot
        y = self.dc.replace(self.y, bypass=(0.5, True, 0.9, 'agv_12'))       # even a (wrong) positive planner result
        self.assertEqual(self.arb(y, free_fn=walls).safe_to_resume('agv_13'), (False, 'parked_no_bypass_agv_12'))

    def test_planner_path_too_close_or_missing_is_held(self):
        for bp, why in (((0.5, True, 0.35, 'agv_12'), 'parked_planner_path_too_close_agv_12'),
                        ((0.5, False, 0.0, 'agv_12'), 'parked_planner_no_path_agv_12')):
            y = self.dc.replace(self.y, bypass=bp)
            self.assertEqual(self.arb(y).safe_to_resume('agv_13'), (False, why))

    def test_old_or_foreign_planner_result_is_not_used(self):
        for bp in ((4.0, True, 0.9, 'agv_12'), (0.5, True, 0.9, 'agv_07')):
            y = self.dc.replace(self.y, bypass=bp)
            self.assertEqual(self.arb(y).safe_to_resume('agv_13'), (False, 'bypass_pending_agv_12'))

    def test_moving_or_active_peer_within_W_still_blocks(self):
        y = self.dc.replace(self.y, bypass=(0.5, True, 0.9, 'agv_12'))
        approaching = self.dc.replace(self.par, goal_active=True, v=0.30, path=[(2.92, 6.43), (3.4, 7.4)])
        self.assertFalse(self.arb(y, approaching).safe_to_resume('agv_13')[0])
        moving_no_goal = self.dc.replace(self.par, v=0.20)                   # e.g. a behavior is moving it
        self.assertEqual(self.arb(y, moving_no_goal).safe_to_resume('agv_13'), (False, 'peer_within_W_agv_12'))
        behavior = self.dc.replace(self.par, behavior_active=True)
        self.assertEqual(self.arb(y, behavior).safe_to_resume('agv_13'), (False, 'peer_within_W_agv_12'))

    def test_stale_or_missing_localization_blocks(self):
        y = self.dc.replace(self.y, bypass=(0.5, True, 0.9, 'agv_12'))
        stale_par = self.dc.replace(self.par, fresh=False)
        self.assertFalse(self.arb(y, stale_par).safe_to_resume('agv_13')[0])
        stale_self = self.dc.replace(y, fresh=False)
        self.assertEqual(self.arb(stale_self).safe_to_resume('agv_13'), (False, 'stale_self'))

    def test_second_parked_robot_also_checked(self):
        y = self.dc.replace(self.y, bypass=(0.5, True, 0.9, 'agv_12'))
        other = self.dc.replace(robot('agv_14', (3.6, 7.3), (3.7, 7.4)), goal_active=False, path=[],
                                follow_path_active=False, follow_path_executing=False)
        why = self.arb(y, extra=(other,)).safe_to_resume('agv_13')
        self.assertFalse(why[0])                                              # agv_14 has no planner result of its own


class TestVerifier(unittest.TestCase):
    base = dict(follow_path_active=False, behavior_active=False, last_nonzero_cmd_stamp=None, v_odom=0.0, w_odom=0.0)

    def test_service_response_is_not_an_input_and_window_is_continuous(self):
        v = StopVerifier(10.0)
        self.assertEqual(v.update(10.5, **self.base), 'pending')
        self.assertEqual(v.update(11.5, **self.base), 'verified')
        v = StopVerifier(10.0)
        v.update(10.5, **self.base)
        v.update(11.0, **dict(self.base, follow_path_active=True))      # window resets
        self.assertEqual(v.update(11.6, **self.base), 'pending')

    def test_each_condition_blocks(self):
        for k, bad in (('follow_path_active', True), ('behavior_active', True), ('v_odom', 0.05), ('w_odom', 0.2),
                       ('last_nonzero_cmd_stamp', 10.6)):
            v = StopVerifier(10.0)
            obs = dict(self.base, **{k: bad})
            self.assertEqual(v.update(10.5, **obs), 'pending')
            self.assertEqual(v.update(12.0, **obs), 'pending', k)
            self.assertEqual(v.update(13.2, **obs), 'failed', k)

    def test_u20_stale_pose_cannot_verify(self):
        v = StopVerifier(0.0)
        self.assertEqual(v.update(5.0, **dict(self.base, v_odom=None, w_odom=None)), 'failed')


class TestFuzz(unittest.TestCase):
    def test_u11_fuzz_20_robots(self):
        import random
        import time
        rnd = random.Random(7)
        states = {}
        for i in range(1, 21):
            sx, sy = rnd.uniform(-6, 6), rnd.uniform(-6, 6)
            gx, gy = rnd.uniform(-6, 6), rnd.uniform(-6, 6)
            states[f'agv_{i:02d}'] = robot(f'agv_{i:02d}', (sx, sy), (gx, gy), v=rnd.choice((0.0, 0.3, 0.46)))
        pl = make(states)
        worst = 0.0
        for k in range(400):
            t0 = time.perf_counter()
            pl.tick()
            worst = max(worst, time.perf_counter() - t0)
            for st in states.values():                               # crude motion of FREE robots only
                if pl.mode(st.name) == FREE and st.v > 0:
                    x, y, yaw = st.pose
                    st.pose = (x + st.v * DT * math.cos(yaw), y + st.v * DT * math.sin(yaw), yaw)
            edges = pl.arb.edges
            for start in edges:                                      # acyclic
                seen, n = set(), start
                while n in edges:
                    self.assertNotIn(n, seen)
                    seen.add(n)
                    n = edges[n]
            for n, r in pl.arb.rec.items():
                if r.mode == YIELDING and r.hold_start is not None:
                    self.assertLessEqual(pl.now - r.hold_start, Params().T_ABS + 1.0)
        print(f'[fuzz] worst step {worst * 1000:.1f} ms for 20 robots, {len(pl.events)} events')
        self.assertLess(worst, 0.25)


class TestKnownPairs(unittest.TestCase):
    """U12: kinematic scan (robots driven along their straight routes at the 0.46 m/s plant cap, no LCR) of the N=20
    goal set, stage A and B. The predicate must flag every pair that really comes close >= 3 s before the
    closest approach, and the higher index must be the yielder."""

    def scan(self, stage):
        import yaml
        spawns = yaml.safe_load((LAYOUT / 'spawns.yaml').read_text())['robots']
        goals = yaml.safe_load((LAYOUT / 'navigation_goals.yaml').read_text())['robots']
        routes = {}
        for i in range(1, 21):
            n = f'agv_{i:02d}'
            sp = spawns[i - 1]
            a = (sp['x'], sp['y']) if stage == 'a' else (goals[n]['a']['x'], goals[n]['a']['y'])
            routes[n] = (a, (goals[n][stage]['x'], goals[n][stage]['y']))
        first, closest = {}, {}
        p = Params()
        for k in range(int(80 / DT)):
            t = k * DT
            st = {}
            for n, (a, b) in routes.items():
                ln = math.dist(a, b)
                sdist = min(ln, 0.46 * max(0.0, t - 1.0))
                f = sdist / ln
                moving = sdist < ln - 1e-6
                r = robot(n, (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), b, v=0.46 if moving else 0.0)
                r.goal_active = moving
                st[n] = r
            for i, j in itertools.combinations(sorted(st), 2):
                d = math.dist(st[i].xy, st[j].xy)
                if (i, j) not in closest or d < closest[(i, j)][0]:
                    closest[(i, j)] = (d, t)
                if (i, j) not in first and st[i].goal_active and st[j].goal_active and detect_conflict(st[i], st[j], p):
                    first[(i, j)] = t
        return first, closest

    def test_u12_known_pairs_flagged_with_lead_time(self):
        want = {'a': [('agv_10', 'agv_14'), ('agv_03', 'agv_20'), ('agv_01', 'agv_03'), ('agv_05', 'agv_12')],
                'b': [('agv_11', 'agv_15'), ('agv_12', 'agv_13'), ('agv_06', 'agv_14'), ('agv_15', 'agv_17')]}
        for stage in ('a', 'b'):
            first, closest = self.scan(stage)
            for pair in want[stage]:
                self.assertIn(pair, first, f'stage {stage}: {pair} never flagged')
                d, t_close = closest[pair]
                self.assertLess(d, 0.8)
                self.assertGreaterEqual(t_close - first[pair], 3.0, (stage, pair, first[pair], t_close))
            # every pair that gets closer than 0.6 m must have been flagged before
            for pair, (d, t_close) in closest.items():
                if d < 0.6:
                    self.assertIn(pair, first, f'stage {stage}: {pair} closes to {d:.2f} m unflagged')
                    self.assertLessEqual(first[pair], t_close - 2.0)

    def test_u12_higher_index_yields_on_first_decisions(self):
        import yaml
        spawns = yaml.safe_load((LAYOUT / 'spawns.yaml').read_text())['robots']
        goals = yaml.safe_load((LAYOUT / 'navigation_goals.yaml').read_text())['robots']
        states = {}
        for i in range(1, 21):
            n = f'agv_{i:02d}'
            sp = spawns[i - 1]
            states[n] = robot(n, (sp['x'], sp['y']), (goals[n]['a']['x'], goals[n]['a']['y']))
        pl = make(states, FREEMAP.free)
        pl.tick(3)
        ys = pl.names('yield')
        self.assertTrue(ys)
        for e in ys:
            if not e['swapped']:
                self.assertGreater(int(e['yielder'][-2:]), int(e['priority'][-2:]), e)
        print(f"[N=20 stage A, first ticks] {len(ys)} yields, {len(pl.names('role_swap_stop_clearance'))} swaps, "
              f"{len(pl.names('no_safe_stop'))} no_safe_stop")


if __name__ == '__main__':
    unittest.main(verbosity=1)
