"""LCR reliability policy (docs/csa2d/CSA_LCR_RELIABILITY_OPTIMIZATION_REPORT.md).

H1 (shared ConflictArbiter, Params.HELD_OBSTACLE): a FREE goal robot whose plan approaches a held robot closer than
PHYS_CLEAR is paused early and S(X) applies the same rule. E1 (runner): a lock escape never enters a goal robot's next
path. T1 (runner): no new task for a robot whose last leg failed in place while its blocker is still next to it.
Policy plumbing: 'original' is the historical behaviour, features can be overridden one by one.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import replace

import pytest

import conflict_resolution as cr
from csa2d.cli import parse_config
from csa2d.engine import LCR_POLICIES, SimConfig, Simulation, resolve_policy

DT = 0.2
H1 = dataclasses.replace(cr.Params(), HELD_OBSTACLE=True, CYCLE_RESOLVE=True)
S2 = dataclasses.replace(cr.Params(), HELD_OBSTACLE=True, STALLED_PEER=True, CYCLE_RESOLVE=True)
OFF = dataclasses.replace(cr.Params(), CYCLE_RESOLVE=True)


def st(name, xy, yaw, path, *, goal=True, v=0.0, cm=cr.CM_DO_NOTHING):
    return cr.RobotState(name=name, pose=(xy[0], xy[1], yaw), v=v, goal_active=goal,
                         goal_id=f'{name}_g1' if goal else None, path=list(path), path_age=0.0, cm_action=cm,
                         cm_since=0.0 if cm == cr.CM_STOP else None)


def free(q, r):
    return True


def hold(arb, name, peer, t0=0.0):
    rec = arb._rec(name)
    rec.goal_id = f'{name}_g1'
    arb._set(rec, cr.YIELDING, peer=peer, hold_start=t0, s_ticks=0, retreat_used=True)
    arb.edges[name] = peer


def lane(mover_x):
    """agv_02 held on a lane at x = 2.0 (its own plan goes elsewhere); agv_01 FREE driving along the lane towards it."""
    held_r = st('agv_02', (2.0, 0.05), math.pi / 2, [(2.0, 0.05), (2.0, 6.0)])
    third = st('agv_03', (2.0, 6.5), -math.pi / 2, [(2.0, 6.5), (2.0, 9.0)])   # agv_02's blocker, far away
    mover = st('agv_01', (mover_x, 0.0), 0.0, [(mover_x, 0.0), (8.0, 0.0)], v=0.5)
    return {'agv_01': mover, 'agv_02': held_r, 'agv_03': third}


def step_n(arb, states, n, t0=0.0):
    out = []
    for k in range(n):
        out += arb.step(round(t0 + k * DT, 3), states)
    return out


def evs(cmds, kind):
    return [c['event'] for c in cmds if c['cmd'] == 'event' and c['event']['event'] == kind]


# ------------------------------------------------------------------------------------------------ H1
def test_h1_free_robot_is_paused_before_a_held_robot_on_its_plan():
    arb = cr.ConflictArbiter(free, H1)
    s = lane(0.0)
    hold(arb, 'agv_02', 'agv_03')
    cmds = step_n(arb, s, 3)
    ev = evs(cmds, 'held_obstacle_yield')
    assert ev and ev[0]['robot'] == 'agv_01' and ev[0]['obstacle'] == 'agv_02'
    assert any(c['cmd'] == 'pause' and c['robot'] == 'agv_01' for c in cmds)
    assert arb.edges['agv_01'] == 'agv_02'                      # wait-for edge towards the held robot
    assert arb._rec('agv_01').yields_goal == 0                  # not a priority conflict: aging budget untouched


def test_h1_off_keeps_the_historical_behaviour():
    arb = cr.ConflictArbiter(free, OFF)
    s = lane(0.0)
    hold(arb, 'agv_02', 'agv_03')
    cmds = step_n(arb, s, 3)
    assert not evs(cmds, 'held_obstacle_yield')
    assert arb._rec('agv_01').mode == cr.FREE
    assert 'held_obstacle_yields' not in arb.counts


def test_h1_needs_two_consecutive_ticks_and_ignores_far_or_receding_robots():
    arb = cr.ConflictArbiter(free, H1)
    hold(arb, 'agv_02', 'agv_03')
    assert not evs(arb.step(0.0, lane(0.0)), 'held_obstacle_yield')          # first tick: persistence 1
    far = cr.ConflictArbiter(free, H1)
    hold(far, 'agv_02', 'agv_03')
    assert not evs(step_n(far, lane(-3.5), 3), 'held_obstacle_yield')       # beyond L ahead: not yet
    rec = cr.ConflictArbiter(free, H1)
    s = lane(0.0)
    s['agv_01'] = st('agv_01', (2.3, 0.0), 0.0, [(2.3, 0.0), (8.0, 0.0)], v=0.5)   # past it, moving away
    hold(rec, 'agv_02', 'agv_03')
    assert not evs(step_n(rec, s, 3), 'held_obstacle_yield')


def test_h1_lateral_clearance_is_physical_not_the_conflict_radius():
    arb = cr.ConflictArbiter(free, H1)
    s = lane(0.0)
    s['agv_02'] = st('agv_02', (2.0, 0.7), math.pi / 2, [(2.0, 0.7), (2.0, 6.0)])  # 0.7 m beside the lane
    hold(arb, 'agv_02', 'agv_03')
    assert not evs(step_n(arb, s, 3), 'held_obstacle_yield')


def test_h1_safe_to_resume_applies_the_same_rule():
    arb = cr.ConflictArbiter(free, H1)
    s = lane(0.0)
    s['agv_01'] = st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (8.0, 0.0)])
    hold(arb, 'agv_02', 'agv_03')
    hold(arb, 'agv_01', 'agv_02')
    arb.states, arb.now = s, 1.0
    ok, why = arb.safe_to_resume('agv_01')
    assert not ok and why == 'held_obstacle_agv_02'
    # a detour (new plan keeping PHYS_CLEAR) lifts it
    s['agv_01'] = st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (1.0, -0.7), (3.0, -0.7), (8.0, 0.0)])
    arb.states = s
    assert arb.safe_to_resume('agv_01')[1] != 'held_obstacle_agv_02'


def test_h1_wait_for_edge_feeds_the_cycle_graph():
    arb = cr.ConflictArbiter(free, H1)
    s = lane(0.0)
    hold(arb, 'agv_02', 'agv_03')
    step_n(arb, s, 8)
    s['agv_01'] = replace(s['agv_01'], v=0.0)
    step_n(arb, s, 10, t0=2.0)                                  # stopped for > T_VERIFY: pause verified
    assert arb._rec('agv_01').mode == cr.YIELDING
    assert 'agv_02' in arb._blocker_of('agv_01')


# ------------------------------------------------------------------------------------------------ S2
def crossing(cm_since):
    """agv_02 FREE with a goal crossing agv_01's lane ahead, but CM-stopped since cm_since and not moving."""
    stalled = st('agv_02', (3.0, -0.8), math.pi / 2, [(3.0, -0.8), (3.0, 4.0)], cm=cr.CM_STOP)
    stalled = replace(stalled, cm_since=cm_since)
    mover = st('agv_01', (0.0, 0.0), 0.0, [(0.0, 0.0), (8.0, 0.0)], v=0.5)
    return {'agv_01': mover, 'agv_02': stalled}


@pytest.mark.parametrize('params,stalled_since,expect_yield', [
    (H1, -60.0, True),          # S2 off: historical behaviour, agv_01 yields to the CM-stopped robot
    (S2, -60.0, False),         # S2 on, stopped 60 s: no yield, it is an obstacle 0.8 m off the lane (> PHYS_CLEAR)
    (S2, -5.0, True),           # S2 on, stopped only 5 s (< T_STALL): normal arbitration
])
def test_s2_no_yield_to_a_cm_stalled_robot(params, stalled_since, expect_yield):
    arb = cr.ConflictArbiter(free, params)
    cmds = step_n(arb, crossing(stalled_since), 4)
    yielded = any(e['yielder'] == 'agv_01' for e in evs(cmds, 'yield'))
    assert yielded is expect_yield
    if params.STALLED_PEER and not expect_yield:
        assert evs(cmds, 'stalled_peer') and evs(cmds, 'stalled_peer')[0]['robot'] == 'agv_02'


def test_s2_stalled_robot_on_the_lane_is_a_physical_obstacle():
    arb = cr.ConflictArbiter(free, S2)
    s = crossing(-60.0)
    s['agv_02'] = replace(s['agv_02'], pose=(3.0, 0.1, math.pi / 2), path=[(3.0, 0.1), (3.0, 4.0)])
    cmds = step_n(arb, s, 4)
    ev = evs(cmds, 'held_obstacle_yield')
    assert ev and ev[0]['obstacle'] == 'agv_02'           # paused before it, not driven into it


def test_s2_yielder_released_when_its_priority_robot_stalls():
    arb = cr.ConflictArbiter(free, S2)
    s = crossing(-60.0)
    s['agv_01'] = replace(s['agv_01'], v=0.0)
    hold(arb, 'agv_01', 'agv_02')
    arb.step(0.0, s)
    arb.states, arb.now = s, 0.2
    ok, why = arb.safe_to_resume('agv_01')
    assert why != 'conflict_with_agv_02'
    arb2 = cr.ConflictArbiter(free, H1)
    hold(arb2, 'agv_01', 'agv_02')
    arb2.step(0.0, s)
    arb2.states, arb2.now = s, 0.2
    assert arb2.safe_to_resume('agv_01') == (False, 'conflict_with_agv_02')


# ------------------------------------------------------------------------------------------------ policy plumbing
def test_policy_resolution_and_overrides():
    V3_ERA = ('lcr_held_obstacle', 'escape_path_check', 'skip_stuck_assign', 'lcr_stalled_peer', 'lcr_cm_clearance')
    base = resolve_policy(SimConfig())
    assert not any(base.values())                                   # every feature (later studies included) off
    assert all(k in base for k in V3_ERA)
    v2 = resolve_policy(SimConfig(lcr_policy='v2'))
    assert v2['lcr_held_obstacle'] and v2['escape_path_check'] and v2['skip_stuck_assign'] and not v2['lcr_stalled_peer']
    v3 = resolve_policy(SimConfig(lcr_policy='v3'))
    assert v3['lcr_stalled_peer'] and not v3['lcr_cm_clearance']
    assert all(resolve_policy(SimConfig(lcr_policy='v4'))[k] for k in V3_ERA)
    assert resolve_policy(SimConfig(lcr_policy='v2', lcr_held_obstacle=False))['lcr_held_obstacle'] is False
    assert resolve_policy(SimConfig(escape_path_check=True))['escape_path_check'] is True
    with pytest.raises(ValueError):
        resolve_policy(SimConfig(lcr_policy='nope'))
    _, cfg, _ = parse_config(['--lcr-policy', 'v2', '--no-skip-stuck-assign', '--out-dir', '/tmp/x'])
    assert cfg.lcr_policy == 'v2' and cfg.skip_stuck_assign is False
    assert set(LCR_POLICIES) == {'original', 'v2', 'v3', 'v4', 'v5', 'v6'}


def test_policy_reaches_the_shared_arbiter():
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v2'))
    assert sim.lcr.arb.p.HELD_OBSTACLE is True
    assert Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1)).lcr.arb.p.HELD_OBSTACLE is False
    assert cr.Params().HELD_OBSTACLE is False                    # shared default (ROS 2 / Gazebo) unchanged


# ------------------------------------------------------------------------------------------------ E1
def _two_robot_sim(policy):
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy=policy))
    return sim


def test_e1_rejects_a_sweep_onto_the_partners_next_path():
    sim = _two_robot_sim('v2')
    a, o = sim.agvs['agv_01'], sim.agvs['agv_02']
    from csa2d.plant import PathLine
    # o (goal robot) is about to drive along y = 0 from x = 0 to 3; a stands at (1.0, 0.4) facing +y
    o.goal_active, o.phase = True, 'ROUTE'
    o.body.x, o.body.y, o.body.yaw = 0.0, 0.0, 0.0
    o.body.path, o.body.s = PathLine([(0.0, 0.0), (3.0, 0.0)]), 0.0
    a.body.x, a.body.y, a.body.yaw = 1.0, 0.4, math.pi / 2
    back = [(1.0, 0.4 - 0.3 * k / 8) for k in range(1, 9)]           # BackUp towards the path
    fwd = [(1.0, 0.4 + 0.6 * k / 8) for k in range(1, 9)]            # DriveOnHeading away from it
    assert sim._escape_enters_path(a, back) == 'agv_02'
    assert sim._escape_enters_path(a, fwd) is None
    # standing ON the path: leaving it is allowed, moving along it is not
    a.body.x, a.body.y, a.body.yaw = 1.0, 0.0, 0.0
    along = [(1.0 + 0.6 * k / 8, 0.0) for k in range(1, 9)]
    off = [(1.0, 0.6 * k / 8) for k in range(1, 9)]
    assert sim._escape_enters_path(a, along) is None                  # d0 = 0: never closer than now
    assert sim._escape_enters_path(a, off) is None


def test_e1_off_never_rejects():
    sim = _two_robot_sim('original')
    assert sim.pol['escape_path_check'] is False


# ------------------------------------------------------------------------------------------------ T1
def test_t1_blocks_assignment_only_while_stuck_and_boxed_in():
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1, lcr_policy='v2'))
    a, o = sim.agvs['agv_01'], sim.agvs['agv_02']
    assert not sim._nav_blocked(a)
    a.nav_stuck_xy = (a.body.x, a.body.y)
    o.body.x, o.body.y = a.body.x + 0.5, a.body.y
    assert sim._nav_blocked(a)
    assert 'agv_01' not in sim.allocation_view().available
    o.body.x = a.body.x + 3.0                                          # blocker left: assignable again
    assert not sim._nav_blocked(a)
    o.body.x = a.body.x + 0.5
    a.body.x += 0.4                                                    # the robot moved: flag cleared
    assert not sim._nav_blocked(a) and a.nav_stuck_xy is None
    off = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1))
    off.agvs['agv_01'].nav_stuck_xy = (0.0, 0.0)
    assert not off._nav_blocked(off.agvs['agv_01'])


# ------------------------------------------------------------------------------------------------ integration
@pytest.mark.parametrize('policy', ['original', 'v2'])
def test_small_fleet_completes_safely_under_both_policies(policy):
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=4, products=4, stop_on_collision=True, lcr_f3=True,
                               lcr_policy=policy))
    sim.run()
    assert sim.status == 'completed', sim.reason
    assert not sim.collisions.collisions and not sim.collisions.static_hits


def test_v2_is_deterministic():
    logs = []
    for _ in range(2):
        sim = Simulation(SimConfig(layout='wp03_plus', agvs=6, products=4, lcr_policy='v2', lcr_f3=True))
        sim.run()
        logs.append([(e.t, e.kind, str(e.data)) for e in sim.bus.log])
    assert logs[0] == logs[1]


# ------------------------------------------------------------------------------------------------ H1b
def test_h1b_cm_stop_reach_exceeds_phys_clear():
    """The fact H1b rests on: the emulated CM stop polygon fires beyond PHYS_CLEAR but within CM_CLEAR."""
    from csa2d.engine import CM_CLEAR
    sim = Simulation(SimConfig(layout='wp03_plus', agvs=2, products=1))
    reach = 0.0
    for k in range(36):
        ang = math.radians(10 * k)
        for j in range(8):
            for d in [x / 100 for x in range(50, 80)]:
                a, _, _ = sim.cm.evaluate((0.0, 0.0, 0.0), 0.0, 1.2,
                                          [(d * math.cos(ang), d * math.sin(ang), math.radians(22.5 * j))])
                if a == cr.CM_STOP:
                    reach = max(reach, d)
    assert cr.Params().PHYS_CLEAR < reach < CM_CLEAR


def test_h1b_pass_at_0_62_m_is_held_only_with_cm_clearance():
    for clear, expect in ((None, False), (0.68, True)):
        arb = cr.ConflictArbiter(free, dataclasses.replace(H1, HELD_CLEAR=clear))
        s = lane(0.0)
        s['agv_02'] = st('agv_02', (2.0, 0.62), math.pi / 2, [(2.0, 0.62), (2.0, 6.0)])
        hold(arb, 'agv_02', 'agv_03')
        assert bool(evs(step_n(arb, s, 3), 'held_obstacle_yield')) is expect
    arb = cr.ConflictArbiter(free, dataclasses.replace(H1, HELD_CLEAR=0.68))
    s = lane(0.0)
    s['agv_02'] = st('agv_02', (2.0, 0.9), math.pi / 2, [(2.0, 0.9), (2.0, 6.0)])     # adjacent lane: passable
    hold(arb, 'agv_02', 'agv_03')
    assert not evs(step_n(arb, s, 3), 'held_obstacle_yield')


# ------------------------------------------------------------------------------------------------ shared-interface compatibility
def test_shared_lcr_defaults_and_interfaces_unchanged():
    """ROS 2 users (local_conflict_resolver.py, lcr_replay.py) construct Params(**kw) and
    ConflictArbiter(free_fn, params, scan_clear_fn=...). All study features default OFF; no new counters, events or
    state transitions appear with the defaults."""
    import inspect
    p = cr.Params()
    assert (p.HELD_OBSTACLE, p.STALLED_PEER, p.HELD_CLEAR) == (False, False, None)
    assert p.PHYS_CLEAR == pytest.approx(0.6)
    sig = inspect.signature(cr.ConflictArbiter.__init__)
    assert list(sig.parameters)[:3] == ['self', 'free_fn', 'p'] or list(sig.parameters)[:3] == ['self', 'free_fn', 'params']
    assert 'scan_clear_fn' in sig.parameters
    arb = cr.ConflictArbiter(free, cr.Params(), scan_clear_fn=lambda *a: False)
    assert 'held_obstacle_yields' not in arb.counts and 'stalled_peers' not in arb.counts
    s = crossing(-60.0)
    out = step_n(arb, s, 10)
    kinds = {c['event']['event'] for c in out if c['cmd'] == 'event'}
    assert not kinds & {'held_obstacle_yield', 'stalled_peer', 'stalled_peer_cleared'}
    assert arb.stalled_now == set()
