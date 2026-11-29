
#!/usr/bin/env python3
"""Add 44 visual docking bays and top labels to the CSA factory."""

from dataclasses import dataclass
from pathlib import Path
import math
import shutil
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORLD_FILE = ROOT / "worlds/factory_jetty.sdf"
LAYOUT_FILE = ROOT / "config/substations.yaml"

PREFIX = "csa__"

BAY_LENGTH = 0.45
BAY_DEPTH = 0.30
PANEL_HEIGHT = 0.32


@dataclass(frozen=True)
class Zone:
    name: str
    model: str
    count: int
    side: str
    pitch: float
    light: tuple


# Faces escolhidas a partir das imagens do Gazebo.
ZONES = [
    Zone(
        "Warehouse", "warehouse_zone", 8, "north", 0.85,
        (0.50, 0.77, 1.00, 1)
    ),
    Zone(
        "Assembly", "assembly_zone", 6, "west", 0.68,
        (1.00, 0.70, 0.36, 1)
    ),
    Zone(
        "Quality", "quality_zone", 6, "east", 0.68,
        (0.58, 1.00, 0.61, 1)
    ),
    Zone(
        "Rework", "rework_zone", 5, "south", 0.75,
        (1.00, 0.58, 0.57, 1)
    ),
    Zone(
        "Rejected", "rejected_zone", 5, "south", 0.75,
        (0.77, 0.79, 0.83, 1)
    ),
    Zone(
        "Dispatch", "dispatch_zone", 6, "north", 0.55,
        (0.81, 0.60, 1.00, 1)
    ),
    Zone(
        "Home", "home_zone_1", 4, "floor", 0.84,
        (1.00, 0.96, 0.55, 1)
    ),
    Zone(
        "Home", "home_zone_2", 4, "floor", 0.84,
        (1.00, 0.96, 0.55, 1)
    ),
]

DARK = (0.09, 0.13, 0.19, 1)
WHITE = (0.96, 0.98, 0.98, 1)


# Alfabeto vetorial simples.
# Os nomes são construídos com pequenas geometrias SDF.
# Não são necessárias texturas, imagens ou meshes externos.
SEGMENTS = {
    "L": ((0, 0), (0, 1)),
    "R": ((1, 0), (1, 1)),
    "T": ((0, 1), (1, 1)),
    "M": ((0, 0.5), (1, 0.5)),
    "B": ((0, 0), (1, 0)),
    "U": ((0, 0.5), (0, 1)),
    "D": ((1, 0), (1, 0.5)),
    "I": ((0.5, 0), (0.5, 1)),
    "K": ((0, 0.5), (1, 1)),
    "k": ((0, 0.5), (1, 0)),
    "N": ((0, 0), (1, 1)),
    "n": ((0, 1), (1, 0)),
    "V": ((0, 1), (0.5, 0)),
    "v": ((1, 1), (0.5, 0)),
    "W": ((0, 0), (0.5, 0.45)),
    "w": ((0.5, 0.45), (1, 0)),
    "Q": ((0.55, 0.25), (1.16, -0.17)),
}

LETTERS = {
    "A": "LRTM",
    "B": "LTRMB",
    "C": "LTB",
    "D": "LTRB",
    "E": "LTMB",
    "F": "LTM",
    "G": "LTBDM",
    "H": "LRM",
    "I": "TIB",
    "J": "RBL",
    "K": "LKk",
    "L": "LB",
    "M": "LRKQ",
    "N": "LRN",
    "O": "LTRB",
    "P": "LTUM",
    "Q": "LTRBQ",
    "R": "LTUMk",
    "S": "TUMDB",
    "T": "TI",
    "U": "LRB",
    "V": "Vv",
    "W": "LRWw",
    "X": "Nn",
    "Y": "VvI",
    "Z": "TBn",
}


def fmt(values):
    return " ".join(
        f"{value:.5f}" for value in values
    )


def box_visual(link, name, pose, size, color):
    """Add a visual-only box, with no collision geometry."""

    visual = ET.SubElement(
        link, "visual",
        {"name": PREFIX + name}
    )

    ET.SubElement(
        visual, "pose"
    ).text = fmt(pose)

    geometry = ET.SubElement(
        visual, "geometry"
    )

    ET.SubElement(
        ET.SubElement(geometry, "box"),
        "size"
    ).text = fmt(size)

    material = ET.SubElement(
        visual, "material"
    )

    ET.SubElement(
        material, "ambient"
    ).text = fmt(color)

    ET.SubElement(
        material, "diffuse"
    ).text = fmt(color)

    ET.SubElement(
        material, "specular"
    ).text = "0.04 0.04 0.04 1"


def text_on_top(link, word, top_z, width_limit):
    """Draw a readable zone label on the horizontal top face."""

    is_home = word == "HOME"

    if is_home:
        glyph_width = 0.15
        glyph_height = 0.26
        gap = 0.045
        thickness = 0.026
    else:
        glyph_width = 0.24
        glyph_height = 0.37
        gap = 0.082
        thickness = 0.039

    text_width = (
        len(word) * glyph_width
        + (len(word) - 1) * gap
    )

    board_width = text_width + 0.13
    board_height = glyph_height + 0.18

    if board_width >= width_limit:
        raise ValueError(
            f"Label {word} does not fit on top"
        )

    # Dark background under the text.
    box_visual(
        link,
        "nameplate_" + word,
        (0, 0, top_z + 0.007, 0, 0, 0),
        (board_width, board_height, 0.009),
        DARK
    )

    x_start = -text_width / 2

    for char_number, char in enumerate(word):

        x0 = (
            x_start
            + char_number * (glyph_width + gap)
        )

        for seg_number, segment in enumerate(
            LETTERS[char]
        ):

            (xa, ya), (xb, yb) = SEGMENTS[segment]

            x1 = x0 + xa * glyph_width
            x2 = x0 + xb * glyph_width

            y1 = (ya - 0.5) * glyph_height
            y2 = (yb - 0.5) * glyph_height

            length = (
                math.hypot(x2 - x1, y2 - y1)
                + thickness
            )

            angle = math.atan2(
                y2 - y1, x2 - x1
            )

            box_visual(
                link,
                f"title_{word}_{char_number}_{seg_number}",
                (
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    top_z + 0.017,
                    0, 0, angle
                ),
                (length, thickness, 0.006),
                WHITE
            )


def dimensions(model):
    """Read the original visual geometry of a factory zone."""

    element = model.find(
        "./link/visual[@name='visual']/geometry/box/size"
    )

    if element is None:
        raise ValueError(
            f"Missing original visual box: "
            f"{model.get('name')}"
        )

    return tuple(
        float(value)
        for value in element.text.split()
    )


def model_origin(model):
    return tuple(
        float(value)
        for value in model.find("pose").text.split()
    )


def add_bay(link, zone, number, offset, dims, height):
    """Add a floor marker and, where possible, a wall panel."""

    size_x, size_y, _ = dims
    side = zone.side

    sign = {
        "north": 1,
        "south": -1,
        "east": 1,
        "west": -1
    }.get(side, 0)

    local_z = -height / 2 + 0.018
    yaw = 0.0

    if side in ("north", "south"):

        x = offset
        y = sign * (
            size_y / 2 + BAY_DEPTH / 2 + 0.015
        )

        frame_size = (
            BAY_LENGTH + 0.05,
            BAY_DEPTH + 0.05,
            0.010
        )

        bay_size = (
            BAY_LENGTH,
            BAY_DEPTH,
            0.011
        )

        panel_x = offset
        panel_y = sign * (size_y / 2 + 0.012)

        panel_size = (
            BAY_LENGTH,
            0.020,
            PANEL_HEIGHT
        )

        panel_frame_size = (
            BAY_LENGTH + 0.05,
            0.018,
            PANEL_HEIGHT + 0.06
        )

        panel_frame_pose = (
            panel_x, panel_y, 0.0,
            0, 0, 0
        )

        panel_pose = (
            panel_x,
            panel_y + sign * 0.011,
            0.0,
            0, 0, 0
        )

        dock_yaw = (
            -math.pi / 2
            if side == "north"
            else math.pi / 2
        )

    elif side in ("east", "west"):

        x = sign * (
            size_x / 2 + BAY_DEPTH / 2 + 0.015
        )
        y = offset

        frame_size = (
            BAY_DEPTH + 0.05,
            BAY_LENGTH + 0.05,
            0.010
        )

        bay_size = (
            BAY_DEPTH,
            BAY_LENGTH,
            0.011
        )

        panel_x = sign * (size_x / 2 + 0.012)
        panel_y = offset

        panel_size = (
            0.020,
            BAY_LENGTH,
            PANEL_HEIGHT
        )

        panel_frame_size = (
            0.018,
            BAY_LENGTH + 0.05,
            PANEL_HEIGHT + 0.06
        )

        panel_frame_pose = (
            panel_x, panel_y, 0.0,
            0, 0, 0
        )

        panel_pose = (
            panel_x + sign * 0.011,
            panel_y,
            0.0,
            0, 0, 0
        )

        dock_yaw = (
            0.0 if side == "west"
            else math.pi
        )

    else:
        # Home zones are thin yellow floor strips.
        x = 0.0
        y = offset

        frame_size = (
            BAY_DEPTH + 0.05,
            BAY_LENGTH + 0.05,
            0.010
        )

        bay_size = (
            BAY_DEPTH,
            BAY_LENGTH,
            0.011
        )

        local_z = height / 2 + 0.012
        dock_yaw = 0.0

    bay_id = f"{zone.name}_{number:02d}"

    # Dark floor outline.
    box_visual(
        link,
        f"{bay_id}_floor_frame",
        (x, y, local_z, 0, 0, yaw),
        frame_size,
        DARK
    )

    # Light floor marking.
    box_visual(
        link,
        f"{bay_id}_floor_plate",
        (x, y, local_z + 0.007, 0, 0, yaw),
        bay_size,
        zone.light
    )

    # Small center marker.
    box_visual(
        link,
        f"{bay_id}_floor_center",
        (x, y, local_z + 0.014, 0, 0, yaw),
        (0.06, 0.06, 0.007),
        WHITE
    )

    # Vertical panels on the marked walls.
    if side != "floor":

        box_visual(
            link,
            f"{bay_id}_panel_frame",
            panel_frame_pose,
            panel_frame_size,
            DARK
        )

        box_visual(
            link,
            f"{bay_id}_panel",
            panel_pose,
            panel_size,
            zone.light
        )

    return x, y, local_z, dock_yaw


def main():

    if not WORLD_FILE.exists():
        raise SystemExit(
            f"Missing Gazebo world: {WORLD_FILE}"
        )

    tree = ET.parse(WORLD_FILE)
    world = tree.getroot().find("world")

    if (
        world is None
        or world.get("name") != "csa_factory"
    ):
        raise ValueError(
            "Expected world named csa_factory"
        )

    models = {
        model.get("name"): model
        for model in world.findall("model")
    }

    for zone in ZONES:
        if zone.model not in models:
            raise KeyError(
                f"Missing SDF model: {zone.model}"
            )

    # Save the original SDF before changing it.
    backup = WORLD_FILE.with_suffix(
        ".sdf.before_substations"
    )

    if not backup.exists():
        shutil.copy2(WORLD_FILE, backup)
        print(f"[BACKUP] {backup}")

    records = {}
    home_number = 0

    for zone in ZONES:

        model = models[zone.model]
        link = model.find("link")

        if link is None:
            raise ValueError(
                f"Missing link in {zone.model}"
            )

        # Remove only visuals generated by this script.
        # Original zone geometry and collisions stay intact.
        for visual in list(link.findall("visual")):
            if visual.get(
                "name", ""
            ).startswith(PREFIX):
                link.remove(visual)

        dims = dimensions(model)
        origin = model_origin(model)
        height = dims[2]

        is_y_axis = zone.side in (
            "east", "west", "floor"
        )

        usable_length = (
            dims[1] if is_y_axis
            else dims[0]
        )

        span = (
            (zone.count - 1) * zone.pitch
            + BAY_LENGTH
        )

        if span > usable_length - 0.12:
            raise ValueError(
                f"Substations do not fit: {zone.model}"
            )

        for index in range(zone.count):

            if zone.name == "Home":
                home_number += 1
                number = home_number
            else:
                number = index + 1

            offset = (
                index - (zone.count - 1) / 2
            ) * zone.pitch

            x, y, local_z, yaw = add_bay(
                link,
                zone,
                number,
                offset,
                dims,
                height
            )

            bay_id = (
                f"{zone.name}_{number:02d}"
            )

            records[bay_id] = {
                "zone": zone.name,
                "model": zone.model,
                "wall": zone.side,
                "visual_center": {
                    "x": round(origin[0] + x, 4),
                    "y": round(origin[1] + y, 4),
                    "z": round(origin[2] + local_z, 4),
                },
                "approach_heading": round(yaw, 4),
                "nav_goal_validated": False,
            }

        # Add the zone name to the top of the block.
        text_on_top(
            link,
            zone.name.upper(),
            height / 2,
            dims[0]
        )

    # Save the modified Gazebo world.
    ET.indent(tree, space="  ")

    tree.write(
        WORLD_FILE,
        encoding="utf-8",
        xml_declaration=True
    )

    # Save the physical substation layout separately
    # from the existing Nav2 goal configuration.
    LAYOUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with LAYOUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            {
                "bay_size_m": {
                    "length": BAY_LENGTH,
                    "depth": BAY_DEPTH
                },
                "visual_only": True,
                "substations": records
            },
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print(
        f"[OK] {len(records)} visual substations created"
    )

    print(
        f"[OK] World updated: {WORLD_FILE}"
    )

    print(
        f"[OK] Layout metadata: {LAYOUT_FILE}"
    )

    print(
        "[SAFE] Original collisions, Nav2 map "
        "and station_poses.yaml unchanged"
    )


if __name__ == "__main__":
    main()
