
"""Check station poses against the factory occupancy map."""

import math
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT / "config/station_poses.yaml"
MAP_YAML = ROOT / "maps/factory_map.yaml"
CLEARANCE = 0.35  # metres


def read_pgm(path):
    with path.open("rb") as f:
        if f.readline().strip() != b"P5":
            raise ValueError("Expected binary P5 PGM")

        def next_line():
            line = f.readline()
            while line.startswith(b"#") or not line.strip():
                line = f.readline()
            return line

        width, height = map(int, next_line().split())
        maxval = int(next_line())

        if maxval != 255:
            raise ValueError("Only 8-bit PGM supported")

        pixels = f.read(width * height)

        if len(pixels) != width * height:
            raise ValueError("PGM size mismatch")

        return width, height, pixels


def main():
    spec = yaml.safe_load(MAP_YAML.read_text())
    image_path = MAP_YAML.parent / spec["image"]

    width, height, pixels = read_pgm(image_path)

    resolution = float(spec["resolution"])
    origin_x, origin_y = map(float, spec["origin"][:2])

    stations = yaml.safe_load(POSES.read_text())["stations"]
    radius = math.ceil(CLEARANCE / resolution)

    valid = True

    for station_id, pose in stations.items():
        x, y = float(pose["x"]), float(pose["y"])

        ix = math.floor((x - origin_x) / resolution)
        iy = height - 1 - math.floor(
            (y - origin_y) / resolution
        )

        problems = set()

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if math.hypot(dx, dy) * resolution > CLEARANCE:
                    continue

                col, row = ix + dx, iy + dy

                if not (0 <= col < width and 0 <= row < height):
                    problems.add("outside map")
                    continue

                pixel = pixels[row * width + col]

                if pixel < 230:
                    problems.add("occupied/unknown")

        status = (
            "OK" if not problems
            else ", ".join(sorted(problems))
        )

        print(f"{station_id:12s} -> {status}")
        valid = valid and not problems

    if not valid:
        raise SystemExit(
            "FAIL: fix station poses before running the AGV"
        )

    print("PASS: all candidate goal areas are free on the static map")


if __name__ == "__main__":
    main()
