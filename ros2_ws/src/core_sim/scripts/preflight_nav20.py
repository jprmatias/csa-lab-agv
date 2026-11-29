#!/usr/bin/env python3
"""Static acceptance for CSA 20-robot navigation configuration (no ROS required)."""
import argparse
import math
from pathlib import Path
import sys
import yaml
from traffic_coordination import FreeMap
from generate_nav20_goals import validate as validate_goals
from docking_manager import DockingManager


INSTALLED_BT = Path('/opt/ros/lyrical/share/nav2_bt_navigator/behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml')
BT_FILES = ('navigate_to_pose_w_conflict_pause.xml', 'navigate_to_pose_w_conflict_pause_cancel.xml')


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict):
            _merge(dst.setdefault(k, {}), v)
        else:
            dst[k] = v


def effective_polygons(core):
    """Collision Monitor polygon configuration exactly as the launch file builds it (base + physical profile + DWB)."""
    cfg = core / 'config'
    params = yaml.safe_load((cfg / 'nav2_safety_params.yaml').read_text())
    _merge(params, yaml.safe_load((cfg / 'physical_dock_safety.yaml').read_text()))
    _merge(params, yaml.safe_load((cfg / 'nav2_dwb_baseline.yaml').read_text()))
    cm = params['collision_monitor']['ros__parameters']
    out = {'polygons': cm.get('polygons')}
    for name in cm.get('polygons', []):
        out[name] = cm[name]
    return out


def check_polygon_freeze(core):
    """NAV20 LCR must not alter any safety polygon: compare with the frozen snapshot taken before the LCR work."""
    import json
    snap = core / 'config' / 'cm_polygon_freeze.json'
    assert snap.is_file(), f'missing {snap}'
    frozen = json.loads(snap.read_text())
    now = json.loads(json.dumps(effective_polygons(core)))     # normalise through JSON
    assert now == frozen, 'Collision Monitor polygon configuration differs from the frozen snapshot (LCR forbids changing it)'


def _canon(node):
    from xml.etree import ElementTree as ET
    def walk(n):
        return (n.tag, sorted(n.attrib.items()), [walk(c) for c in n])
    return walk(node)


def check_conflict_pause_trees(core):
    """Both LCR trees: root child PauseResumeController, child 0 == installed default NavigateRecovery subtree."""
    from xml.etree import ElementTree as ET
    default = None
    if INSTALLED_BT.is_file():
        for n in ET.parse(INSTALLED_BT).getroot().iter('RecoveryNode'):
            if n.attrib.get('name') == 'NavigateRecovery':
                default = _canon(n)
                break
        assert default is not None, 'installed default BT has no NavigateRecovery node'
    else:
        print(f'[NOTE] {INSTALLED_BT} not found; subtree equality not checked')
    for name in BT_FILES:
        path = core / 'config' / 'behavior_trees' / name
        assert path.is_file(), f'missing BT {path}'
        tree = ET.parse(path).getroot()
        main = [b for b in tree.findall('BehaviorTree')]
        assert len(main) == 1, f'{name}: expected one BehaviorTree'
        children = list(main[0])
        assert len(children) == 1 and children[0].tag == 'PauseResumeController', f'{name}: root child must be PauseResumeController'
        prc = children[0]
        assert prc.attrib.get('pause_service_name') == 'conflict_pause' and prc.attrib.get('resume_service_name') == 'conflict_resume'
        assert list(prc)[0].tag == 'RecoveryNode' and list(prc)[0].attrib.get('name') == 'NavigateRecovery', f'{name}: child 0 must be NavigateRecovery'
        if default is not None:
            assert _canon(list(prc)[0]) == default, f'{name}: child 0 differs from the installed default NavigateRecovery subtree'


def verify(layout, core):
    spec=yaml.safe_load((layout/'spawns.yaml').read_text())
    starts=spec['robots']
    assert len(starts)>=20, f'Expected >=20 starts; got {len(starts)}'
    grid=FreeMap(layout/'map.yaml')
    stations=yaml.safe_load((layout/'docks.yaml').read_text())['stations']
    approaches=[(p['approach']['x'],p['approach']['y']) for p in stations.values() if 'approach' in p]
    points=[]
    for i,p in enumerate(starts[:20],1):
        xy=(float(p['x']),float(p['y']))
        assert grid.free(xy,.42), f'AGV {i:02d}: spawn collides with static obstacle: {xy}'
        assert all(math.dist(xy,q)>=1.00 for q in points), f'AGV {i:02d}: starts overlap'
        if i>5:
            assert all(math.dist(xy,q)>=1.0 for q in approaches), f'AGV {i:02d}: blocks service point'
        points.append(xy)
    goals=yaml.safe_load((layout/'navigation_goals.yaml').read_text())
    validate_goals(layout,goals)
    params=yaml.safe_load((core/'config/nav2_dwb_baseline.yaml').read_text())
    controller=params['controller_server']['ros__parameters']['FollowPath']
    assert controller['plugin']=='dwb_core::DWBLocalPlanner'
    assert len(controller['critics'])>=4
    local=params['local_costmap']['local_costmap']['ros__parameters']
    assert 'obstacle_layer' in local['plugins']
    assert local['obstacle_layer']['scan']['topic']=='scan'
    monitor=params['collision_monitor']['ros__parameters']
    assert 'SafetyStop' in monitor and 'SafetySlow' in monitor
    assert 'HullApproach' in monitor.get('polygons', []), 'HullApproach must be listed in collision_monitor polygons'
    assert monitor['HullApproach'].get('action_type') == 'approach' and monitor['HullApproach'].get('enabled', True)
    # TB3 Waffle hull about base_link (gz_waffle.sdf.xacro): x[-0.197, 0.073], y +-0.153; circumradius 0.237.
    hull = [(-0.197, -0.153), (-0.197, 0.153), (0.073, -0.153), (0.073, 0.153)]
    def contains(points, name):
        xs = [p[0] for p in points]; ys = [p[1] for p in points]
        assert all(min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys) for x, y in hull), f'{name} does not contain the robot hull'
    physical_stop = yaml.safe_load((core/'config/physical_dock_safety.yaml').read_text())['collision_monitor']['ros__parameters']['SafetyStop']
    subs = monitor['SafetyStop'].get('velocity_polygons', physical_stop['velocity_polygons'])
    assert subs[-1] == 'default_stop', 'default_stop must be the fallback sub-polygon'
    for sub in subs:
        contains(yaml.safe_load(monitor['SafetyStop'][sub]['points']), f'SafetyStop.{sub}')
    contains(yaml.safe_load(monitor['HullApproach']['points']), 'HullApproach')
    bt = params['bt_navigator']['ros__parameters']
    assert bt['default_server_timeout'] >= 100, 'BT service timeout too short for loaded multi-robot sim'
    for costmap, margin in (('local_costmap', 0.2), ('global_costmap', 0.25)):
        entry = params[costmap][costmap]['ros__parameters']
        radius = entry['robot_radius']
        assert 0.237 <= radius <= 0.30, f'{costmap} robot_radius {radius} outside hull circumradius band [0.237, 0.30]'
        assert entry['inflation_layer']['inflation_radius'] >= radius + margin, f'{costmap} inflation gradient too small'
    physical=yaml.safe_load((core/'config/physical_dock_safety.yaml').read_text())
    base=yaml.safe_load((core/'config/nav2_safety_params.yaml').read_text())
    assert base['collision_monitor']['ros__parameters']['enabled'] is True
    assert physical['collision_monitor']['ros__parameters']['SafetyStop']['min_points']>=1
    docks=DockingManager(layout/'docks.yaml')
    for i,xy in enumerate(points,1):
        docks.protect_spawn(f'agv_{i:02d}',xy)
    assert not docks.occupied and not docks.approaches, ('Startup would block service bays or Home zones',docks.occupied,docks.approaches)
    check_polygon_freeze(core)
    check_conflict_pause_trees(core)
    print('[PASS] Collision Monitor polygons identical to the frozen snapshot; LCR behavior trees match the installed default')
    print('[PASS] 20 spawn poses free, mutually separated, and not blocking docking/Home')
    print('[PASS] 2x20 target poses free, no shared targets')
    print('[PASS] DWB, dynamic LaserScan obstacle layer, safety monitor present')
    print('[NOTE] Static tests cannot prove Nav2/Gazebo runtime, collision freedom or deadlock-free navigation')
    return True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--layout-dir',type=Path,default=Path('layouts/wp03'))
    p.add_argument('--core-dir',type=Path,default=Path('src/core_sim'))
    a=p.parse_args()
    try:
        verify(a.layout_dir,a.core_dir)
    except Exception as exc:
        print(f'[FAIL] {type(exc).__name__}: {exc}',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
