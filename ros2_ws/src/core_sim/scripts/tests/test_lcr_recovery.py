"""LCR recovery & scaling (docs/csa2d/CSA_LCR_RECOVERY_AND_SCALING_FINAL_REPORT.md).

D1 (CSA 2D Collision Monitor emulation, explicit opt-in --cm-forward-polygon): a straight_forward stop polygon that
mirrors the configured straight_reverse one, so peer points that lie only BEHIND a robot no longer stop a near-straight
forward motion; leading-side protection and every turning / reversing command are unchanged.
K2 (runner, --exit-gate): a bay EXIT (BackUp) does not start while the emulated CM would stop it on its sweep.
Both are off by default and in every existing policy ('original', 'v2', 'v3', 'v4').
"""
from __future__ import annotations

import math

import pytest

from aco_graph import effective_nav2_params
from csa2d.engine import CORE_DIR, LCR_POLICIES, SimConfig, Simulation, resolve_policy
from csa2d.plant import PathLine
from csa2d.traffic import CollisionMonitorEmulation

STOP = 1


@pytest.fixture(scope='module')
def nav2():
    return effective_nav2_params(CORE_DIR)


def _rear_peer():
    """Back-to-back pair from the v3 failure DYN n10 s2 (agv_03 / agv_09): peer 0.62 m away, behind-left, facing away."""
    return [(-0.57, 0.25, math.radians(197))]


# ------------------------------------------------------------------------------------------------ D1
def test_d1_off_keeps_the_configured_polygons(nav2):
    cm = CollisionMonitorEmulation(nav2)
    assert len(cm.stop_polys) == 2 and not cm.forward_polygon
    assert cm.evaluate((0.0, 0.0, 0.0), 0.2, 0.0, _rear_peer())[0] == STOP     # the observed lock


def test_d1_releases_a_forward_motion_away_from_a_peer_behind(nav2):
    cm = CollisionMonitorEmulation(nav2, forward_polygon=True)
    fwd = cm.stop_polys[0]
    rev = next(p for p in cm.stop_polys if p[0] < 0)
    dflt = cm.stop_polys[-1]
    assert fwd[0] > 0 and fwd[2:4] == rev[2:4]                                 # same |w| band as straight_reverse
    assert math.isclose(dflt[4][1] - rev[4][1], fwd[4][0] - dflt[4][0])        # mirrored trim, rear edge only
    assert fwd[4][1:] == dflt[4][1:]                                           # front edge and sides unchanged
    assert cm.evaluate((0.0, 0.0, 0.0), 0.2, 0.0, _rear_peer())[0] != STOP


@pytest.mark.parametrize('v, w', [(0.2, 0.3), (-0.08, 0.0), (0.0, 0.5)])
def test_d1_turning_or_reversing_still_uses_the_full_protection(nav2, v, w):
    cm = CollisionMonitorEmulation(nav2, forward_polygon=True)
    assert cm.evaluate((0.0, 0.0, 0.0), v, w, _rear_peer())[0] == STOP


@pytest.mark.parametrize('peer', [(0.40, 0.0, math.pi), (0.40, 0.20, 0.0), (0.0, 0.42, math.pi / 2)])
def test_d1_leading_side_protection_unchanged(nav2, peer):
    cm0 = CollisionMonitorEmulation(nav2)
    cm1 = CollisionMonitorEmulation(nav2, forward_polygon=True)
    assert cm0.evaluate((0.0, 0.0, 0.0), 0.2, 0.0, [peer])[0] == STOP
    assert cm1.evaluate((0.0, 0.0, 0.0), 0.2, 0.0, [peer])[0] == STOP


def test_d1_is_opt_in_and_never_part_of_a_policy():
    assert SimConfig().cm_forward_polygon is False
    assert all('cm_forward_polygon' not in v for v in LCR_POLICIES.values())
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v3'))
    assert not sim.cm.forward_polygon


# ------------------------------------------------------------------------------------------------ K2
def _bay_sim(gate=True):
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v3', exit_gate=gate))
    a, o = sim.agvs['agv_01'], sim.agvs['agv_02']
    bay = sim.docks.get('Warehouse_01')                  # pose (-0.57, -7.5) facing -y; approach (-0.57, -6.44)
    a.inside, a.goal_active, a.phase = 'Warehouse_01', False, 'SETTLE'
    a.body.x, a.body.y, a.body.yaw = bay['x'], bay['y'], bay['yaw']
    o.goal_active, o.phase, o.paused = False, 'NONE', False
    o.body.x, o.body.y, o.body.yaw, o.body.v = 3.0, -2.0, 0.0, 0.0
    return sim, a, o


def test_k2_policy_plumbing():
    assert resolve_policy(SimConfig())['exit_gate'] is False
    assert all(not resolve_policy(SimConfig(lcr_policy=p))['exit_gate'] for p in LCR_POLICIES if p not in ('v5', 'v6'))
    v5, v3 = resolve_policy(SimConfig(lcr_policy='v5')), resolve_policy(SimConfig(lcr_policy='v3'))
    assert v5 == dict(v3, exit_gate=True)                     # v5 = v3 + K2 exactly; P1 rejected, D1 never a policy
    assert resolve_policy(SimConfig(lcr_policy='v3', exit_gate=True))['exit_gate'] is True


def test_k2_clear_sweep_and_robot_standing_in_it():
    sim, a, o = _bay_sim()
    assert sim._exit_blocker(a) is None
    o.body.x, o.body.y = -0.57, -6.0                       # standing just beyond the approach pose
    assert sim._exit_blocker(a) == 'agv_02'
    o.body.x, o.body.y = 0.75, -6.44                       # next bay mouth over (1.3 m lateral): not in the band
    assert sim._exit_blocker(a) is None


def test_k2_free_robot_about_to_cross_the_mouth_is_let_through_first():
    sim, a, o = _bay_sim()
    o.goal_active, o.phase = True, 'ROUTE'
    o.body.x, o.body.y, o.body.yaw = -1.8, -6.2, 0.0
    o.body.path, o.body.s = PathLine([(-1.8, -6.2), (3.0, -6.2)]), 0.0
    assert sim._exit_blocker(a) == 'agv_02'                # its next 1.5 m of plan crosses the exit sweep
    o.paused = True                                        # held by the LCR: only its current pose counts
    assert sim._exit_blocker(a) is None
    o.paused, o.body.x = False, -3.5                       # far enough to yield under F1
    o.body.path = PathLine([(-3.5, -6.2), (3.0, -6.2)])
    assert sim._exit_blocker(a) is None


# ------------------------------------------------------------------------------------------------ P1
def _arb(persist):
    import conflict_resolution as cr
    p = cr.Params(AGING_PERSIST=persist)
    return cr, cr.ConflictArbiter(lambda q, r: True, p)


def _state(cr, goal_id, xy=(0.0, 0.0), dest=(5.0, 0.0)):
    return cr.RobotState(name='agv_01', pose=(xy[0], xy[1], 0.0), goal_active=True, goal_id=goal_id,
                         path=[xy, dest])


@pytest.mark.parametrize('persist, xy, dest, kept', [
    (False, (0.0, 0.0), (5.0, 0.0), False),     # historical: every goal change resets the aging counter
    (True, (0.0, 0.0), (5.0, 0.0), True),       # retry of the same navigation from the same place: kept
    (True, (0.0, 0.0), (5.0, 2.0), False),      # different destination: reset
    (True, (1.5, 0.0), (5.0, 0.0), False),      # the robot got away (> W): reset
])
def test_p1_aging_survives_only_a_same_episode_retry(persist, xy, dest, kept):
    cr, arb = _arb(persist)
    s1 = {'agv_01': _state(cr, 'g1')}
    arb.step(0.0, s1)
    rec = arb._rec('agv_01')
    arb.states = s1
    rec.yields_goal = 3
    arb._age_mark('agv_01')
    s2 = {'agv_01': _state(cr, 'g2', xy, dest)}
    arb.step(0.2, s2)
    assert rec.goal_id == 'g2'
    assert rec.yields_goal == (3 if kept else 0)


def test_p1_default_off_and_plumbed():
    import conflict_resolution as cr
    assert cr.Params().AGING_PERSIST is False
    assert resolve_policy(SimConfig(lcr_policy='v3'))['lcr_aging_persist'] is False
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v3', lcr_aging_persist=True))
    assert sim.lcr.arb.p.AGING_PERSIST is True


# ------------------------------------------------------------------------------------------------ K3
def _half_out(fwd_polygon):
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v5', exit_reenter=True,
                               cm_forward_polygon=fwd_polygon))
    a, o = sim.agvs['agv_01'], sim.agvs['agv_02']
    bay = sim.docks.get('Warehouse_01')                  # pose (-0.57, -7.5) facing -y; approach (-0.57, -6.44)
    a.inside, a.goal_active, a.phase = 'Warehouse_01', False, 'SETTLE'
    a.body.x, a.body.y, a.body.yaw = bay['x'], bay['y'] + 0.45, bay['yaw']     # 0.45 m out, still facing the bay
    o.goal_active, o.phase = True, 'ROUTE'
    o.body.x, o.body.y, o.body.yaw, o.body.v = -0.57, -6.62, math.pi, 0.0      # 0.43 m behind a, in its exit sweep
    o.cm_action = 1
    return sim, a, o


def test_k3_reenters_only_when_the_blocker_is_cm_locked_and_forward_is_free():
    sim, a, o = _half_out(True)
    assert sim._exit_blocker(a) == 'agv_02'
    assert sim._try_reenter(a, 'agv_02')
    assert a.phase == 'ENTER' and a.reenter and a.body.straight[3] > 0          # forward, back to the bay pose
    sim, a, o = _half_out(True)
    o.cm_action = 0                                                          # blocker free to move: just wait
    assert not sim._try_reenter(a, 'agv_02')
    sim, a, o = _half_out(True)
    a.reentries = sim.REENTER_MAX                                            # bounded per bay stay
    assert not sim._try_reenter(a, 'agv_02')
    sim, a, o = _half_out(True)
    a.body.y = sim.docks.get('Warehouse_01')['y']                            # already at the bay pose
    assert not sim._try_reenter(a, 'agv_02')


def test_k3_needs_a_forward_motion_the_cm_allows():
    sim, a, o = _half_out(False)                                             # default_stop sees the robot behind
    assert not sim._try_reenter(a, 'agv_02')


def test_k3_default_off():
    assert all(not resolve_policy(SimConfig(lcr_policy=p))['exit_reenter'] for p in LCR_POLICIES if p != 'v6')
    v6, v5 = resolve_policy(SimConfig(lcr_policy='v6')), resolve_policy(SimConfig(lcr_policy='v5'))
    assert v6 == dict(v5, exit_reenter=True)
