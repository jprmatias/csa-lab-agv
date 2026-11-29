
"""Atomic docking-bay reservations for the CSA Factory Core.

A processing station and a navigation docking bay are separate resources.
This module manages only exclusive access to physical docking bays.
"""
from collections import Counter
from pathlib import Path
import math
import yaml

EXPECTED = {
    'Warehouse': 8, 'Assembly': 9, 'Quality': 9,
    'Rework': 5, 'Rejected': 5, 'Dispatch': 6, 'Home': 8,
}


class DockingManager:
    def __init__(self, poses_file, *, robot_radius=0.22, goal_tolerance=0.25,
                 localization_margin=0.05, expected=None):
        # expected: per-area station counts of the layout (default: WP03, 50 substations).
        expected = EXPECTED if expected is None else dict(expected)
        data = yaml.safe_load(Path(poses_file).read_text(encoding='utf-8'))
        self.poses = data['stations']
        counts = Counter(name.rsplit('_', 1)[0] for name in self.poses)
        total = sum(expected.values())
        if len(self.poses) != total or dict(counts) != expected:
            raise ValueError(f'Expected {total} substations: {expected}; got {dict(counts)}')
        self.centers = {
            bay: (float(pose['x']), float(pose['y'])) for bay, pose in self.poses.items()
        }
        if not all(math.isfinite(value) for pose in self.poses.values()
                   for value in (float(pose['x']), float(pose['y']), float(pose['yaw']))):
            raise ValueError('Dock poses must be finite')
        if not all(math.isfinite(value) and value > 0
                   for value in (robot_radius, goal_tolerance, localization_margin)):
            raise ValueError('Dock safety margins must be finite and positive')

        self.goal_tolerance = goal_tolerance
        self.localization_margin = localization_margin
        self.exit_distance = 2 * (robot_radius + localization_margin) + goal_tolerance
        self.envelope = robot_radius + localization_margin
        self.access_regions = {}
        for bay, pose in self.poses.items():
            if 'approach' not in pose:
                continue
            approach = pose['approach']
            c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
            points = [(approach['x'] - 0.32 * c, approach['y'] - 0.32 * s),
                      (pose['x'] + 0.32 * c, pose['y'] + 0.32 * s)]
            half_width = pose['width'] / 2
            self.access_regions[bay] = (
                min(x for x, y in points) - half_width * abs(s),
                max(x for x, y in points) + half_width * abs(s),
                min(y for x, y in points) - half_width * abs(c),
                max(y for x, y in points) + half_width * abs(c),
            )
        self.conflicts = {
            bay: tuple(other for other in self.centers if self._overlap(bay, other))
            for bay in self.centers
        }
        self.inaccessible = {}  # optional permanent blockers reported by the execution backend
        self.held = {}
        self.by_task = {}
        self.owners = {}
        self.occupied = {}
        self.approaches = {}

    @staticmethod
    def _distance_to_region(xy, region):
        x, y = xy
        x0, x1, y0, y1 = region
        return math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))

    def _overlap(self, bay, other):
        first, second = self.access_regions.get(bay), self.access_regions.get(other)
        if first and second:
            return (max(first[0], second[0]) <= min(first[1], second[1])
                    and max(first[2], second[2]) <= min(first[3], second[3]))
        if first:
            return self._distance_to_region(self.centers[other], first) <= self.envelope + self.goal_tolerance
        if second:
            return self._distance_to_region(self.centers[bay], second) <= self.envelope + self.goal_tolerance
        return math.dist(self.centers[bay], self.centers[other]) <= self.exit_distance + self.goal_tolerance

    def _options(self, location, near):
        if location in self.poses:
            return [location]
        options = [key for key in self.poses if key.startswith(location + '_')]
        if not options:
            raise ValueError(f'No docking poses for {location}')
        return sorted(options, key=lambda bay: (math.dist(near, self.centers[bay]), bay))

    def blockers(self, bay, agv_id, *, compatible=()):
        """Identify the task reservations and other AGVs that exclude this bay."""
        blockers = [f'{bay} inaccessible: {", ".join(self.inaccessible[bay])}'] if bay in self.inaccessible else []
        for other in self.conflicts[bay]:
            if other != bay and other in compatible:
                continue
            if other in self.held:
                blockers.append(f'{other} reserved by {self.held[other]}')
            if other in self.occupied and self.occupied[other] != agv_id:
                blockers.append(f'{other} occupied by {self.occupied[other]}')
            if other in self.approaches and self.approaches[other] != agv_id:
                blockers.append(f'{other} approach occupied by {self.approaches[other]}')
        return blockers

    def reserve(self, task, robot_xy, agv_id=None, *, destinations=None, reachable=None):
        """Atomically reserve pickup and delivery, or change nothing."""
        if task.task_id in self.by_task:
            raise RuntimeError(f'{task.task_id} already owns dock reservations')

        destinations = destinations if destinations is not None else (task.destination,)
        for pickup in self._options(task.pickup, robot_xy):
            if self.blockers(pickup, agv_id):
                continue
            for location in destinations:
                for delivery in self._options(location, self.centers[pickup]):
                    if delivery == pickup or self.blockers(delivery, agv_id):
                        continue
                    if reachable is not None and not reachable(pickup, delivery):
                        continue
                    pair = (pickup, delivery)
                    self.held.update(dict.fromkeys(pair, task.task_id))
                    self.by_task[task.task_id] = pair
                    self.owners[task.task_id] = agv_id
                    return pair
        return None

    def move_delivery(self, task_id, bay, agv_id):
        """Replace the sole remaining reservation of an onboard transport."""
        remaining = self.by_task.get(task_id, ())
        if (len(remaining) != 1 or self.owners.get(task_id) != agv_id
                or self.held.get(remaining[0]) != task_id):
            raise RuntimeError(f'Broken delivery ownership: {task_id}')
        if self.blockers(bay, agv_id):
            return False
        del self.held[remaining[0]]
        self.held[bay] = task_id
        self.by_task[task_id] = (bay,)
        return True

    def reserve_service(self, task_id, bay, agv_id, *, compatible=()):
        """Atomically reserve one service point with explicit, layout-validated neighbours."""
        if task_id in self.by_task or bay not in self.centers or bay in self.access_regions:
            return False
        if self.blockers(bay, agv_id, compatible=compatible):
            return False
        self.held[bay] = task_id
        self.by_task[task_id] = (bay,)
        self.owners[task_id] = agv_id
        return True

    def occupy(self, task_id, bay, agv_id):
        """Transfer an arrived leg's reservation to physical occupancy."""
        if self.held.get(bay) != task_id:
            return False
        remaining = self.by_task.get(task_id, ())
        if (bay not in remaining or self.owners[task_id] != agv_id
                or self.occupied.get(bay, agv_id) != agv_id):
            raise RuntimeError(f'Broken dock ownership: {bay}')

        self.occupied[bay] = agv_id
        if self.approaches.get(bay) == agv_id:
            del self.approaches[bay]
        del self.held[bay]
        remaining = tuple(key for key in remaining if key != bay)
        if remaining:
            self.by_task[task_id] = remaining
        else:
            del self.by_task[task_id]
            del self.owners[task_id]
        return True

    def protect_spawn(self, agv_id, xy):
        """Protect bays that may already be occupied at startup."""
        for bay, center in self.centers.items():
            if bay in self.access_regions:
                if self._distance_to_region(xy, self.access_regions[bay]) <= self.envelope:
                    if self.approaches.setdefault(bay, agv_id) != agv_id:
                        raise ValueError(f'Conflicting spawn at approach to {bay}')
                continue
            if math.dist(xy, center) <= self.exit_distance:
                previous = self.occupied.setdefault(bay, agv_id)
                if previous != agv_id:
                    raise ValueError(f'{previous} and {agv_id} overlap {bay} at spawn')

    def clear_departed(self, agv_id, xy, arrival_bay):
        """Clear old bays when both the observation and arrival envelope are clear."""
        if xy is None or not all(map(math.isfinite, xy)):
            return ()
        if math.dist(xy, self.centers[arrival_bay]) > self.goal_tolerance + self.localization_margin:
            return ()
        cleared = tuple(
            bay for bay, occupant in self.occupied.items()
            if occupant == agv_id and bay not in self.access_regions
            and bay not in self.conflicts[arrival_bay]
            and math.dist(xy, self.centers[bay]) > self.exit_distance
        )
        for bay in cleared:
            del self.occupied[bay]
        return cleared

    def confirm_exit(self, bay, agv_id):
        """Move a verified departed AGV's claim from the bay to its approach."""
        if bay not in self.access_regions or self.occupied.get(bay) != agv_id:
            raise RuntimeError(f'Invalid exit ownership: {bay}, {agv_id}')
        self.approaches[bay] = agv_id
        del self.occupied[bay]

    def clear_approaches(self, agv_id, xy):
        """Release mouths only after a fresh position places the footprint outside."""
        for bay, owner in tuple(self.approaches.items()):
            if owner == agv_id and self._distance_to_region(xy, self.access_regions[bay]) > self.envelope:
                del self.approaches[bay]

    def release(self, task_id):
        """Roll back remaining reservations, leaving physical occupancy intact."""
        pair = self.by_task.get(task_id)
        if pair is None:
            return
        if any(self.held.get(bay) != task_id for bay in pair):
            raise RuntimeError(f'Broken dock ownership: {task_id}')
        for bay in pair:
            del self.held[bay]
        del self.by_task[task_id]
        del self.owners[task_id]

    def get(self, bay_id):
        return self.poses[bay_id]
