#!/usr/bin/env python3
"""Deterministic, static-map-aware waypoint generation for a navigation-only fleet test.

Avoid all initial fleet positions and fixed station approaches. Geometry and reachability
are checked separately by Nav2 in live simulation; this is not a global traffic planner.
"""
import argparse
import math
from pathlib import Path
import sys
import yaml
from traffic_coordination import FreeMap


def distance(a, b):
    return math.hypot(float(a[0])-float(b[0]), float(a[1])-float(b[1]))


def generate(layout, count=20):
    spawns = yaml.safe_load((layout/'spawns.yaml').read_text())['robots'][:count]
    stations = yaml.safe_load((layout/'docks.yaml').read_text())['stations']
    approaches = [(float(v['approach']['x']), float(v['approach']['y']))
                  for v in stations.values() if 'approach' in v]
    initial = [(float(v['x']), float(v['y'])) for v in spawns]
    grid = FreeMap(layout/'map.yaml')
    # Cover the factory and its open perimeter; reject unknown/static obstacles.
    candidates = []
    for ix in range(-100, 101, 10):
        for iy in range(-85, 86, 10):
            point = (ix/10, iy/10)
            if (grid.free(point, .44) and
                all(distance(point, ap) >= .95 for ap in approaches)):
                candidates.append(point)

    def phase(previous, exclude):
        selected=[]
        for idx, src in enumerate(previous):
            # Avoid selecting goals within another robot's starting envelope.
            opts=[p for p in candidates if
                  1.9 <= distance(p,src) <= 13.0 and
                  all(distance(p,q)>=1.05 for q in exclude) and
                  all(distance(p,q)>=1.3 for q in selected)]
            if not opts:
                raise RuntimeError(f'No collision-free candidate for AGV {idx+1:02d}')
            # Stay within reachable same-side locations when possible, but use some
            # longitudinal/lateral diversity to exercise local collision avoidance.
            goal_distance=3.6+(idx%4)*.45
            p=min(opts,key=lambda p:(abs(distance(p,src)-goal_distance)
                                   + 0.10*abs(p[0]-src[0])
                                   + 0.06*abs(p[1]-src[1]),
                                   ((idx*13+int(p[0]*7))%101),p))
            selected.append(p)
        return selected

    a=phase(initial,initial)
    b=phase(a,a)
    result={'description':'Navigation-only static targets, generated without fleet traffic control',
            'clearance_radius_m':.44,'min_target_separation_m':1.3,'robots':{}}
    for idx in range(count):
        name=f'agv_{idx+1:02d}'
        def pose(previous, target):
            return dict(x=target[0],y=target[1],yaw=round(math.atan2(target[1]-previous[1],target[0]-previous[0]),6))
        result['robots'][name]={'a':pose(initial[idx],a[idx]),'b':pose(a[idx],b[idx])}
    return result


def validate(layout, spec, *, count=20):
    grid=FreeMap(layout/'map.yaml')
    starts=yaml.safe_load((layout/'spawns.yaml').read_text())['robots'][:count]
    startpoints=[(p['x'],p['y']) for p in starts]
    names=[f'agv_{i:02d}' for i in range(1,count+1)]
    for stage in ('a','b'):
        points=[]
        for name in names:
            p=spec['robots'][name][stage]
            xy=(float(p['x']),float(p['y']))
            assert grid.free(xy,.40),f'Obstacle near {name} {stage} at {xy}'
            assert math.isfinite(float(p['yaw']))
            assert all(distance(xy,q)>=1.25 for q in points),f'Overlapping {stage} goal {name}'
            points.append(xy)
        occupied=startpoints if stage=='a' else [tuple(spec['robots'][n]['a'][k] for k in ('x','y')) for n in names]
        assert all(distance(p,q)>=1.02 for p in points for q in occupied),'Goal overlaps previous phase'
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--layout-dir',type=Path,default=Path(__file__).resolve().parents[3]/'layouts/wp03')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    out=args.output or args.layout_dir/'navigation_goals.yaml'
    spec=generate(args.layout_dir)
    validate(args.layout_dir,spec)
    out.write_text('# Auto-generated, fixed random-free test goals. Re-generate after changing spawns.\n'+
                   yaml.safe_dump(spec,sort_keys=False))
    print(f'Wrote {len(spec["robots"])} robots / 2 stages to {out}')

if __name__=='__main__':
    main()
