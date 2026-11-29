#!/usr/bin/env python3
"""Generate matching Gazebo, occupancy map and docking assets from one layout."""

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from validate_station_poses import read_pgm

ROOT = Path(__file__).resolve().parents[1]

# Compact, still navigable WP03 bays.  Geometry is computed in metres.
# Footprint radius 0.22 m, localization margin 0.05 m, divider 0.06 m.
# The original 0.84 m bay failed a real Assembly_01 entry with 0.144 m
# localized lateral offset and -0.084 rad heading error: the swept reverse
# envelope was ~0.414 m while the allowed half-width was 0.400 m.
# Increase *physical* bay clearance instead of weakening robot footprint,
# localization margin, or the divider safety buffer. Keep the compact 0.90 m
# depth, and resize the facades from this same pitch automatically.
PITCH = 1.02
THICKNESS = 0.06
WIDTH = PITCH - THICKNESS  # 0.96 m of clear space
DEPTH = 0.90               # was 1.10 m
HEIGHT = 0.21              # keep the dividers visible to the 0.15 m lidar
DOCK_FROM_REAR = 0.50     # 0.40 m inside the bay from the mouth
APPROACH_FROM_MOUTH = 0.66
CORNER_MARGIN = 0.18       # unoccupied facade on BOTH ends of a bay row

# The southern facilities are translated down to preserve a genuine main
# aisle after enlarging the Assembly / Quality buildings.  The Dispatch
# facility is shifted left as well to preserve a clear side gap after widening
# the bays and the southern buildings.
# These displacements apply ONLY to the generated WP03 world, never WP02.
BUILDING_OFFSETS = {
    'Warehouse': (0.0, -2.0),
    'Dispatch': (-1.1, -2.0),
}

# Zone, first ID, number of bays, facade, numbering direction.
# Cardinal facade names are from the BUILDING's perspective.
ROWS = (
    ('Warehouse', 1, 8, 'north', 1),
    ('Assembly', 1, 6, 'west', 1),
    ('Assembly', 7, 3, 'south', -1),
    ('Quality', 1, 6, 'east', -1),
    ('Quality', 7, 3, 'south', -1),
    ('Rework', 1, 5, 'south', -1),
    ('Rejected', 1, 5, 'south', -1),
    ('Dispatch', 1, 6, 'north', 1),
)

# The bay heading points INWARD, towards the building face at the rear.
FACADES = {'west': 0.0, 'east': math.pi,
           'north': -math.pi / 2, 'south': math.pi / 2}


def building_geometry(building):
    """Return a zone's axis-aligned map centre and collision dimensions."""
    x, y, z, roll, pitch, yaw = map(float, building.findtext('pose').split())
    if any(abs(v) > 1e-7 for v in (roll, pitch, yaw)):
        raise ValueError(f'Rotated facility is not supported: {building.attrib["name"]}')
    sx, sy, sz = map(float, building.findtext('link/collision/geometry/box/size').split())
    return x, y, (sx, sy, sz)


def row_anchor(building, side):
    """Compute the rear face position using the RESIZED building, not constants."""
    x, y, (sx, sy, _) = building_geometry(building)
    anchors = {
        'west': (x - sx / 2, y),
        'east': (x + sx / 2, y),
        'north': (x, y + sy / 2),
        'south': (x, y - sy / 2),
    }
    return anchors[side]


def resize_facilities(world, pilot):
    """Make every processed bay row fit its building, then shift if necessary."""
    buildings = {
        m.attrib['name'].removesuffix('_zone'): m
        for m in world.findall('model') if m.attrib['name'].endswith('_zone')
    }
    active = {'Assembly'} if pilot else {row[0] for row in ROWS}
    for zone in active:
        building = buildings[zone.lower()]
        x, y, (sx, sy, sz) = building_geometry(building)
        for row_zone, first, count, side, direction in ROWS:
            if row_zone != zone:
                continue
            required = count * PITCH + 2 * CORNER_MARGIN
            if side in ('north', 'south'):
                sx = max(sx, required)
            else:
                sy = max(sy, required)
        dx, dy = BUILDING_OFFSETS.get(zone, (0.0, 0.0)) if not pilot else (0.0, 0.0)
        if dx or dy:
            building.find('pose').text = f'{x + dx} {y + dy} 0.5 0 0 0'
        building.find('link/collision/geometry/box/size').text = f'{sx:.5f} {sy:.5f} {sz:.5f}'
        # As visual and collision boxes MUST agree or the Gazebo GPU lidar
        # perceives an invisible extension of the wall.
        building.find("link/visual[@name='visual']/geometry/box/size").text = (
            f'{sx:.5f} {sy:.5f} {sz:.5f}'
        )
    return buildings


def pose(origin, yaw, longitudinal, lateral=0):
    """Convert local bay coordinates to the map frame."""
    x, y = origin
    c, s = math.cos(yaw), math.sin(yaw)
    return {'x': round(x + longitudinal * c - lateral * s, 5),
            'y': round(y + longitudinal * s + lateral * c, 5), 'yaw': yaw}


def sdf_box(link, name, location, size, color, contact=False):
    """Create matching collision and visual geometry, plus optional contact telemetry."""
    for kind in ('collision', 'visual'):
        element = ET.SubElement(link, kind, name=name if kind == 'collision' else f'{name}_visual')
        p = (location['x'], location['y'], size[2] / 2, 0, 0, location['yaw'])
        ET.SubElement(element, 'pose').text = ' '.join(map(str, p))
        geom = ET.SubElement(ET.SubElement(element, 'geometry'), 'box')
        ET.SubElement(geom, 'size').text = ' '.join(map(str, size))
        if kind == 'visual':
            material = ET.SubElement(element, 'material')
            ET.SubElement(material, 'ambient').text = color
            ET.SubElement(material, 'diffuse').text = color
    if contact:
        sensor = ET.SubElement(link, 'sensor', name=f'{name}_contact', type='contact')
        ET.SubElement(sensor, 'always_on').text = 'true'
        contact_data = ET.SubElement(sensor, 'contact')
        ET.SubElement(contact_data, 'topic').text = f'/csa/docks/{link.attrib["name"]}/{name}/contacts'
        ET.SubElement(contact_data, 'collision').text = name


def rasterize(pixels, width, height, spec, location, size):
    """Mark every cell whose area intersects an axis-aligned collision box."""
    ox, oy = spec['origin'][:2]
    resolution = spec['resolution']
    x, y = location['x'], location['y']
    sx, sy = size[:2]
    if abs(math.sin(location['yaw'])) > 0.5:
        sx, sy = sy, sx
    x0 = math.floor((x - sx / 2 - ox) / resolution + 1e-8)
    x1 = math.ceil((x + sx / 2 - ox) / resolution - 1e-8)
    y0 = math.floor((y - sy / 2 - oy) / resolution + 1e-8)
    y1 = math.ceil((y + sy / 2 - oy) / resolution - 1e-8)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f'Collision box outside map: {location}')
    for row in range(y0, y1):
        start = (height - 1 - row) * width
        pixels[start + x0:start + x1] = b'\0' * (x1 - x0)


def generate(output, pilot=False):
    """Generate a three-bay pilot or the full layout without mutating the baseline."""
    tree = ET.parse(ROOT / 'worlds/factory_jetty.sdf')
    world = tree.find('world')
    ET.SubElement(world, 'plugin', filename='gz-sim-contact-system', name='gz::sim::systems::Contact')
    model = ET.SubElement(world, 'model', name='physical_docks')
    ET.SubElement(model, 'static').text = 'true'

    config = ROOT / 'config'
    docks = yaml.safe_load((config / 'substation_nav_poses.yaml').read_text())
    maps = ROOT / 'maps'
    spec = yaml.safe_load((maps / 'factory_map.yaml').read_text())
    width, height, original = read_pgm(maps / spec['image'])
    # Preserve the unknown perimeter. Rebuild occupied space from the actual SDF.
    pixels = bytearray(128 if value == 128 else 254 for value in original)
    spec['image'] = 'map.pgm'
    buildings = resize_facilities(world, pilot)

    # Rebuild obstacles from the resized building collision boxes.  The base
    # PGM's occupied pixels are intentionally discarded (unknown cells stay).
    for building in world.findall('model'):
        if not building.attrib['name'].endswith('_zone'):
            continue
        x, y, size = building_geometry(building)
        # Even non-resized facilities have oversized legacy visual boxes.
        # Equalize main visual and collision geometry in both pilot and full.
        building.find("link/visual[@name='visual']/geometry/box/size").text = (
            building.findtext('link/collision/geometry/box/size')
        )
        rasterize(pixels, width, height, spec, {'x': x, 'y': y, 'yaw': 0.0}, size)

        # Remove obsolete WP02 ground pads and wall panels from converted
        # areas; otherwise those visuals float away from the enlarged facade.
        zone = building.attrib['name'].removesuffix('_zone')
        for old_link in building.findall('link'):
            for visual in list(old_link.findall('visual')):
                name = visual.attrib.get('name', '')
                if any(name.startswith(f'csa__{row_zone}_{idx:02d}_')
                       for row_zone, first, count, _, _ in ROWS if row_zone.lower() == zone
                       for idx in range(first, first + count)
                       if not pilot or row_zone == 'Assembly'):
                    old_link.remove(visual)

    # Compute every bay's rear from the matching facility *after* resizing.
    for zone, first, count, side, direction in ROWS:
        if pilot and (zone, first) != ('Assembly', 1):
            continue
        yaw = FACADES[side]
        rear = row_anchor(buildings[zone.lower()], side)
        indices = range(3 if pilot else count)
        for index in indices:
            name = f'{zone}_{first + index:02d}'
            center_offset = direction * (index - (count - 1) / 2) * PITCH
            origin = pose(rear, yaw, 0, center_offset)
            rear_xy = (origin['x'], origin['y'])
            dock = pose(rear_xy, yaw, -DOCK_FROM_REAR)
            dock['approach'] = pose(rear_xy, yaw, -DEPTH - APPROACH_FROM_MOUTH)
            dock['mouth'] = pose(rear_xy, yaw, -DEPTH)
            dock['rear'] = origin
            dock['width'] = WIDTH
            docks['stations'][name] = dock

            link = ET.SubElement(model, 'link', name=name)
            # A single divider is shared by consecutive bays.
            walls = [(-direction * PITCH / 2, 'divider')]
            if index == indices.stop - 1:
                walls.append((direction * PITCH / 2, 'end_divider'))
            boxes = [
                (label, pose(rear_xy, yaw, -DEPTH / 2, lateral),
                 (DEPTH, THICKNESS, HEIGHT), '0.90 0.65 0.12 1', True)
                for lateral, label in walls
            ]
            boxes.append(('package_platform', pose(rear_xy, yaw, -0.075),
                          (0.15, 0.44, 0.07), '0.10 0.49 0.58 1', True))
            for label, location, size, color, contact in boxes:
                sdf_box(link, label, location, size, color, contact)
                rasterize(pixels, width, height, spec, location, size)

    # Keep starts out of the deeper Warehouse/Dispatch and lateral bay footprints.
    grid = [
        {'x': x, 'y': y, 'z': 0.15, 'yaw': 0.0}
        for y in (-3.55, -2.50, -1.45, -0.40, 0.65)
        for x in (-0.90, -0.30, 0.30, 0.90)
    ]
    # Distribute small fleets first, so an idle start does not sit in the
    # neighboring AGV's direct approach corridor.
    preferred = (0, 8, 3, 11, 17)
    spawns = {'robots': [grid[i] for i in preferred] +
                        [pose for i, pose in enumerate(grid) if i not in preferred]}
    output.mkdir(parents=True, exist_ok=True)
    tree.write(output / 'world.sdf', encoding='utf-8', xml_declaration=True)
    (output / 'map.pgm').write_bytes(f'P5\n{width} {height}\n255\n'.encode() + pixels)
    for name, value in (('map', spec), ('docks', docks), ('spawns', spawns)):
        (output / f'{name}.yaml').write_text(yaml.safe_dump(value, sort_keys=False))


def main():
    """Write the requested layout to a separate directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    generate(args.output, args.pilot)


if __name__ == '__main__':
    main()
