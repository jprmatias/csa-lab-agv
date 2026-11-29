#!/usr/bin/env python3
"""Verify the generated SDF, grid and approach corridors against each other."""

import argparse
from itertools import combinations
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import yaml

from docking_manager import DockingManager
from generate_physical_docks import (
    DEPTH, HEIGHT, THICKNESS, WIDTH, PITCH, CORNER_MARGIN,
    ROWS, FACADES, row_anchor, building_geometry, pose as make_pose,
)
from validate_station_poses import read_pgm


def bounds(pose, size):
    """Project cardinal SDF boxes onto the map."""
    x, y, _, _, _, yaw = pose
    sx, sy, _ = size
    if abs(math.sin(yaw)) > 0.5:
        sx, sy = sy, sx
    return x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2


def overlap(a, b):
    """Detect intersections with positive area."""
    return (min(a[1], b[1]) - max(a[0], b[0]) > 1e-6
            and min(a[3], b[3]) - max(a[2], b[2]) > 1e-6)


def validate(layout, count):
    """Validate every protected approach, footprint and obstacle in the generated assets."""
    docks = DockingManager(layout / 'docks.yaml')
    world = ET.parse(layout / 'world.sdf').find('world')
    model = world.find("model[@name='physical_docks']")
    assert set(docks.access_regions) == {link.attrib['name'] for link in model.findall('link')}
    assert len(docks.access_regions) == count and len(docks.poses) == 50
    assert not any(b.startswith('Home_') for b in docks.access_regions)

    spec = yaml.safe_load((layout / 'map.yaml').read_text())
    w, h, pixels = read_pgm(layout / spec['image'])
    resolution = spec['resolution']
    ox, oy = spec['origin'][:2]

    def sample(x, y):
        col, row = math.floor((x - ox) / resolution), math.floor((y - oy) / resolution)
        assert 0 <= col < w and 0 <= row < h
        return pixels[(h - 1 - row) * w + col]

    obstacles = []
    for link in model.findall('link'):
        for collision in link.findall('collision'):
            name = collision.attrib['name']
            pose = list(map(float, collision.findtext('pose').split()))
            size = list(map(float, collision.findtext('geometry/box/size').split()))
            visual = link.find(f"visual[@name='{name}_visual']")
            assert collision.findtext('pose') == visual.findtext('pose')
            assert collision.findtext('geometry/box/size') == visual.findtext('geometry/box/size')
            assert sample(*pose[:2]) == 0, (link.attrib['name'], name)
            if name != 'package_platform':
                assert size == [DEPTH, THICKNESS, HEIGHT]
            obstacles.append((link.attrib['name'], name, bounds(pose, size)))

    for a, b in combinations(obstacles, 2):
        assert not overlap(a[2], b[2]), (a, b)

    buildings = {}
    building_boxes = {}
    for building in world.findall('model'):
        if not building.attrib['name'].endswith('_zone'):
            continue
        facility = building.attrib['name'].removesuffix('_zone')
        buildings[facility] = building
        building_pose = list(map(float, building.findtext('pose').split()))
        collision = building.findtext('link/collision/geometry/box/size')
        assert collision == building.findtext("link/visual[@name='visual']/geometry/box/size")
        building_box = bounds(building_pose, list(map(float, collision.split())))
        building_boxes[facility] = building_box
        for bay, name, box in obstacles:
            assert not overlap(building_box, box), (facility, bay, name)

    # Resized buildings themselves must not collide with other facilities.
    for (name_a, bounds_a), (name_b, bounds_b) in combinations(building_boxes.items(), 2):
        assert not overlap(bounds_a, bounds_b), (name_a, name_b, 'building overlap')

    # A row belongs on the ACTUAL face of its station, never beyond the
    # building corners.  Check all the bays, including the last end divider.
    checked = 0
    for zone, first, count_in_row, side, direction in ROWS:
        if count == 3 and (zone, first) != ('Assembly', 1):
            continue
        building = buildings[zone.lower()]
        bx, by, (sx, sy, sz) = building_geometry(building)
        facade_length = sy if side in ('west', 'east') else sx
        required_length = count_in_row * PITCH + 2 * CORNER_MARGIN
        assert facade_length + 1e-5 >= required_length, (
            zone, side, facade_length, required_length, 'bays protrude past facade'
        )
        rear = row_anchor(building, side)
        yaw = FACADES[side]
        end = 3 if count == 3 else count_in_row
        for index in range(end):
            name = f'{zone}_{first + index:02d}'
            dock = docks.get(name)
            expected_offset = direction * (index - (count_in_row - 1) / 2) * PITCH
            expected_rear = make_pose(rear, yaw, 0, expected_offset)
            assert math.dist((dock['rear']['x'], dock['rear']['y']),
                             (expected_rear['x'], expected_rear['y'])) < 1e-4, (
                name, 'rear not on resized facade')
            assert abs(dock['width'] - WIDTH) < 1e-7
            assert abs(dock['yaw'] - yaw) < 1e-7
            assert math.isclose(math.dist(
                (dock['mouth']['x'], dock['mouth']['y']),
                (dock['rear']['x'], dock['rear']['y'])), DEPTH, abs_tol=1e-5)
            checked += 1
    assert checked == count

    for bay in docks.access_regions:
        dock = docks.get(bay)
        approach = dock['approach']
        assert dock['width'] == WIDTH
        assert dock['yaw'] == approach['yaw'] == dock['mouth']['yaw']
        for step in range(25):
            t = step / 24
            x = (1 - t) * approach['x'] + t * dock['x']
            y = (1 - t) * approach['y'] + t * dock['y']
            for i in range(-5, 6):
                for j in range(-5, 6):
                    if math.hypot(i, j) * resolution <= docks.envelope:
                        assert sample(x + i * resolution, y + j * resolution) >= 230, (bay, x, y)

    for first, second in (('Assembly_01', 'Assembly_02'), ('Assembly_02', 'Assembly_03')):
        assert second not in docks.conflicts[first]

    starts = yaml.safe_load((layout / 'spawns.yaml').read_text())['robots']
    assert len(starts) == 20
    positions = [(p['x'], p['y']) for p in starts]
    assert all(math.dist(a, b) > 2 * docks.envelope for a, b in combinations(positions, 2))
    assert all(sample(*xy) >= 230 for xy in positions)
    # The 20 starts must not pre-occupy a docking approach.  Otherwise
    # protect_spawn() can silently reserve a bay before the first task.
    for idx, xy in enumerate(positions, 1):
        docks.protect_spawn(f'agv_{idx:02d}', xy)
    assert not docks.occupied and not docks.approaches, (
        'AGV spawn too close to a docking bay', docks.occupied, docks.approaches)
    docks.occupied['Assembly_01'] = 'agv_01'
    docks.occupied['Assembly_03'] = 'agv_03'
    assert not docks.blockers('Assembly_02', 'agv_02')
    task = SimpleNamespace(task_id='probe', pickup='Assembly_02', destination='Dispatch')
    assert docks.reserve(task, docks.centers['Assembly_02'], 'agv_02') is not None
    docks.release(task.task_id)
    docks.confirm_exit('Assembly_01', 'agv_01')
    assert docks.blockers('Assembly_01', 'agv_02')
    position = docks.get('Assembly_01')['approach']
    docks.clear_approaches('agv_01', (position['x'], position['y']))
    assert docks.blockers('Assembly_01', 'agv_02')
    docks.clear_approaches('agv_01', (0.0, 0.0))
    assert not docks.blockers('Assembly_01', 'agv_02')

    print(f'[PASS] {count} physical bays, 50 identifiers, {len(obstacles)} mapped obstacles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('layout', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    validate(args.layout, 3 if args.pilot else 42)
