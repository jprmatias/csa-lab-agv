"""Local right of way and conservative holding points for exterior services."""

from dataclasses import dataclass
from itertools import combinations
import math

import yaml

from validate_station_poses import read_pgm


class FreeMap:
    def __init__(self, path):
        spec = yaml.safe_load(path.read_text())
        if spec['origin'][2] != 0:
            raise ValueError('Traffic clearance checks require an axis-aligned map')
        self.x, self.y = spec['origin'][:2]
        self.resolution = spec['resolution']
        self.width, self.height, self.pixels = read_pgm(path.parent / spec['image'])
        self.negate = spec['negate']
        self.free_threshold = spec['free_thresh']

    def free(self, xy, radius):
        step = self.resolution
        cx = math.floor((xy[0] - self.x) / step)
        cy = math.floor((xy[1] - self.y) / step)
        cells = math.ceil(radius / step) + 1
        for y in range(cy - cells, cy + cells + 1):
            for x in range(cx - cells, cx + cells + 1):
                center = self.x + (x + 0.5) * step, self.y + (y + 0.5) * step
                if math.dist(center, xy) > radius + step / math.sqrt(2):
                    continue
                if not (0 <= x < self.width and 0 <= y < self.height):
                    return False
                shade = self.pixels[(self.height - 1 - y) * self.width + x] / 255
                occupancy = shade if self.negate else 1 - shade
                if occupancy >= self.free_threshold:
                    return False
        return True


@dataclass(frozen=True)
class TrafficSample:
    pose: tuple
    speed: float
    goal: tuple | None
    task: str
    safety: int
    available: bool
    progress: int

    @property
    def xy(self):
        return self.pose[:2]


class TrafficCoordinator:
    def __init__(self, grid, args):
        self.grid = grid
        self.window = args.traffic_window
        self.radius = args.traffic_peer_radius
        self.hold_timeout = args.traffic_hold_timeout
        self.last_sample = -math.inf
        self.events = []
        self.pairs = {}
        self.claims = {}
        self.used_legs = set()

    def observe(self, now, samples):
        """Return persistent local conflicts and preserve naturally clearing episodes."""
        current = {}
        for (a, first), (b, second) in combinations(samples.items(), 2):
            if math.dist(first.xy, second.xy) > self.radius:
                continue
            if first.speed > 0.055 or second.speed > 0.055:
                continue
            if first.goal is None and second.goal is None:
                continue
            if first.safety not in (1, 2, 3) and second.safety not in (1, 2, 3):
                continue
            if not self.on_route(first, second) and not self.on_route(second, first):
                continue
            key = (a, b)
            event = self.pairs.get(key)
            moved = event and any(math.dist(start, sample.xy) > 0.16
                                  for start, sample in zip(event['positions'], (first, second)))
            if event and (event['goal_epochs'] != [first.progress, second.progress] or moved):
                if event.get('decision') == 'yield':
                    if moved:
                        event.setdefault('movement_observed_s', now)
                else:
                    self.close(event, now, 'episode_changed')
                event = None
            if event is None:
                event = {'robots': list(key), 'start_s': now, 'positions': [first.xy, second.xy],
                         'tasks': [first.task, second.task], 'goals': [first.goal, second.goal],
                         'monitor_states': [first.safety, second.safety],
                         'goal_epochs': [first.progress, second.progress],
                         'kind': 'mutual' if first.goal and second.goal else 'stationary_peer'}
                self.events.append(event)
            current[key] = event
        for key, event in self.pairs.items():
            if key in current or event.get('decision') == 'yield':
                continue
            if any(name not in samples for name in key):
                outcome = 'observation_unavailable'
            elif any(math.dist(start, samples[name].xy) > 0.16
                     for start, name in zip(event['positions'], key)):
                outcome = 'cleared_without_intervention'
            else:
                outcome = 'detection_ended_without_motion'
            self.close(event, now, outcome)
        self.pairs = current
        return [(key, event) for key, event in current.items()
                if now - event['start_s'] >= self.window and 'decision' not in event]

    @staticmethod
    def on_route(robot, peer):
        if robot.goal is None:
            return False
        dx, dy = peer.xy[0] - robot.xy[0], peer.xy[1] - robot.xy[1]
        bearing = math.atan2(dy, dx)
        gx, gy = robot.goal[0] - robot.xy[0], robot.goal[1] - robot.xy[1]
        route = math.atan2(gy, gx)
        # Either the peer lies ahead of the base or towards its active goal.
        return any(math.cos(bearing - yaw) > 0.30 for yaw in (robot.pose[2], route))

    @staticmethod
    def close(event, now, outcome):
        if 'end_s' not in event:
            event.update(end_s=now, duration_s=now - event['start_s'], outcome=outcome)

    def point(self, name, samples, protected, clear_scan, route_allowed=lambda _start, _end: True):
        """Find a holding point outside docks, route claims and peer envelopes."""
        pose = samples[name].pose
        x, y, heading = pose
        peers = [sample.xy for key, sample in samples.items() if key != name]
        peers += [sample.goal for key, sample in samples.items() if key != name and sample.goal]
        peers += [point[:2] for key, point in self.claims.items() if key != name]
        for distance in (0.8, 1.15, 1.5):
            for offset in (180, 0, 45, -45, 75, -75, 90, -90):
                yaw = heading + math.radians(offset)
                direction = math.cos(yaw), math.sin(yaw)
                point = x + distance * direction[0], y + distance * direction[1]
                if (protected(point) or not route_allowed(pose[:2], point)
                        or any(math.dist(point, other) < 0.80 for other in peers)):
                    continue
                steps = math.ceil(distance / 0.12)
                path = [(x + distance * i / steps * direction[0],
                         y + distance * i / steps * direction[1]) for i in range(1, steps + 1)]
                if any(not self.grid.free(xy, 0.30) for xy in path):
                    continue
                # A close peer may already overlap the exclusion radius. Only
                # allow paths increasing the separation in that case.
                if any(min(math.dist(xy, peer) for xy in path) <
                       min(0.53, math.dist(pose[:2], peer)) - 0.001
                       for peer in (s.xy for key, s in samples.items() if key != name)):
                    continue
                if clear_scan(point):
                    return (*point, heading if offset == 180 else yaw)
        return None


class CorridorAccess:
    """Reserve shared circulation strips before issuing a service goal."""

    EGRESS_ADVANTAGE_S = 15.0
    EGRESS_CLEARANCE_M = 0.50

    def __init__(self, path):
        self.zones = yaml.safe_load(path.read_text())['corridors']
        self.claims = {}
        self.waiting = {}
        self.events = []
        self.active_grants = {}
        self.visited = {}

    @staticmethod
    def contains(bounds, xy):
        lo_x, lo_y, hi_x, hi_y = bounds
        return lo_x <= xy[0] <= hi_x and lo_y <= xy[1] <= hi_y

    @staticmethod
    def intersects(bounds, start, end):
        lower, upper = 0.0, 1.0
        for minimum, maximum, first, last in zip(bounds[:2], bounds[2:], start, end):
            if first == last:
                if not minimum <= first <= maximum:
                    return False
                continue
            a, b = sorted(((minimum - first) / (last - first), (maximum - first) / (last - first)))
            lower, upper = max(lower, a), min(upper, b)
            if lower > upper:
                return False
        return True

    def blocking_exit(self, departure, arrival, shared_zones):
        """Check whether a queued exit occupies the frontage an arrival needs."""
        for zone in shared_zones:
            rect = self.zones[zone]
            if (not self.contains(rect, departure['start'])
                    or self.contains(rect, departure['goal'])
                    or not self.contains(rect, arrival['goal'])
                    or self.contains(rect, arrival['start'])):
                continue
            axis = int(rect[3] - rect[1] > rect[2] - rect[0])
            lower, upper = sorted((arrival['start'][axis], arrival['goal'][axis]))
            if lower - self.EGRESS_CLEARANCE_M <= departure['start'][axis] <= upper + self.EGRESS_CLEARANCE_M:
                return True
        return False

    def request(self, name, start, end, task, now):
        zones = {zone for zone, rect in self.zones.items() if self.intersects(rect, start, end)}
        # Keep previously granted permissions while retrying the same leg.
        zones.update(self.claims.get(name, ()))
        earlier = self.waiting.get(name)
        request = {'agv': name, 'task': task, 'zones': sorted(zones),
                   'start': list(start), 'goal': list(end)}
        if earlier is None:
            request['queued_s'] = now
        else:
            request['queued_s'] = earlier['queued_s']
        self.waiting[name] = request
        queued = {agv: item for agv, item in self.waiting.items() if agv not in self.claims}
        blocking = {
            agv: {other for other, arrival in queued.items() if other != agv
                  and self.blocking_exit(item, arrival, set(item['zones']).intersection(arrival['zones']))}
            for agv, item in queued.items()
        }
        # Favor true exits for a bounded time. Absolute precedence for every
        # trip originating inside a strip starves arrivals under continuous load.
        def priority(item):
            exiting = any(self.contains(self.zones[z], item['start'])
                          and not self.contains(self.zones[z], item['goal'])
                          for z in item['zones'])
            # Rank an exit that physically blocks an arrival ahead of ordinary
            # requests. The shared ordering also handles reciprocal crossings.
            return (not blocking.get(item['agv']),
                    item['queued_s'] - self.EGRESS_ADVANTAGE_S * exiting, item['agv'])

        owners = sorted(other for other, held in self.claims.items() if other != name and held & zones)
        queued_ahead = sorted(other for other, waiting in queued.items() if other != name
                              and zones.intersection(waiting['zones']) and priority(waiting) < priority(request))
        if owners or (not self.claims.get(name) and queued_ahead):
            request['blocked_by'] = owners or queued_ahead
            blocking_exits = [other for other in queued_ahead if name in blocking[other]]
            if blocking_exits:
                request['blocking_exits'] = blocking_exits
            return False
        self.waiting.pop(name)
        if zones:
            self.claims[name] = zones
            if name not in self.active_grants:
                grant = dict(request, granted_s=now, wait_s=now - request['queued_s'])
                self.active_grants[name] = grant
                self.events.append(grant)
            else:
                grant = self.active_grants[name]
                grant['zones'] = sorted(zones.union(grant['zones']))
        return True

    def observe_departure(self, name, xy, target, now):
        zones = self.claims.get(name)
        if not zones:
            return
        visited = self.visited.setdefault(name, set())
        for zone in tuple(zones):
            rect = self.zones[zone]
            if self.contains(rect, xy):
                visited.add(zone)
            if zone not in visited:
                continue
            x0, y0, x1, y1 = rect
            envelope = (x0 - .30, y0 - .30, x1 + .30, y1 + .30)
            if not self.intersects(envelope, xy, target):
                zones.remove(zone)
                visited.remove(zone)
                grant = self.active_grants[name]
                grant.setdefault('observed_departures', []).append(
                    {'zone': zone, 'pose': list(xy), 'sim_s': now})
        if not zones:
            self.claims.pop(name)

    def holding_allowed(self, name, start, end):
        for other, zones in self.claims.items():
            if other == name:
                continue
            for zone in zones:
                rect = self.zones[zone]
                if self.intersects(rect, start, end) and (
                        not self.contains(rect, start) or self.contains(rect, end)):
                    return False
        return True

    def release(self, name, now=None, outcome='completed'):
        grant = self.active_grants.pop(name, None)
        if grant is not None:
            grant.update(released_s=now, outcome=outcome)
        self.claims.pop(name, None)
        self.waiting.pop(name, None)
        self.visited.pop(name, None)

    def report(self):
        return {'regions': self.zones, 'egress_advantage_s': self.EGRESS_ADVANTAGE_S, 'grants': self.events,
                'egress_clearance_m': self.EGRESS_CLEARANCE_M,
                'waiting': self.waiting, 'claims': {name: sorted(zones) for name, zones in self.claims.items()}}
