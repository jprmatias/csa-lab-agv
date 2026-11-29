"""Serial return to the geometrically validated Home positions (WP03+ / WP03+ XL layout manifests)."""
from __future__ import annotations

import math

from .plant import wrap


class FinalParking:
    def __init__(self, sim):
        self.sim = sim
        self.homes = tuple(sim.layout.homes)
        access = sim.layout.manifest.get('home_access', {})
        self.compatible = frozenset(h for h in self.homes if access.get(h, {}).get('enter_exit_both_sides'))
        self.started_at = sim.t
        self.finished_at = None
        self.failed_attempts = {}

    def at_pose(self, robot, home, at_rest=True):
        """Position and heading within tolerance; at_rest also requires zero velocity. The arrival check uses
        at_rest=False: the path integrator ends a route ON the goal pose with the approach speed of that step, and
        the kinematics stop the robot at the next step (as for every other arrival). `parked` requires rest."""
        pose = self.sim.layout.stations[home]
        return (math.dist(robot.body.xy, (pose['x'], pose['y'])) <= 0.01
                and abs(wrap(robot.body.yaw - pose['yaw'])) <= self.sim.limits.yaw_tol + 1e-9
                and (not at_rest or (abs(robot.body.v) < 0.01 and abs(robot.body.w) <= 0.02)))

    @property
    def parked(self):
        sim = self.sim
        parked = {}
        for home in self.homes:
            robot = sim.agvs.get(sim.docks.occupied.get(home))
            if (robot is not None and robot.stage != 'OFFLINE' and robot.phase == 'NONE' and not robot.goal_active and robot.park_id is None
                    and self.at_pose(robot, home)):
                parked[robot.name] = home
        return parked

    def attempt_failed(self, robot, reason):
        self.failed_attempts.setdefault(robot.name, {})[robot.target] = reason
        self.sim.emit('final_parking_attempt_failed', agv=robot.name, home=robot.target, reason=reason)

    def tick(self):
        sim = self.sim
        parked = self.parked
        if any(a.stage == 'UNRESOLVED' for a in sim.agvs.values()):
            sim.abort('Final parking cannot proceed with an unresolved AGV', outcome='parking_failed')
            return
        if any(a.park_id or a.goal_active or a.phase != 'NONE' or a.retreat is not None
               or abs(a.body.v) >= 0.01 or abs(a.body.w) > 0.02 for a in sim.agvs.values()):
            return  # Drain the in-flight parking moves, then dispatch only one new move at a time.

        docks = sim.docks
        # A Home claim can outlive an abandoned route. Clear only claims whose owner has physically departed.
        for home in self.homes:
            owner = sim.agvs.get(docks.occupied.get(home))
            if owner is not None and math.dist(owner.body.xy, docks.centers[home]) > docks.exit_distance:
                del docks.occupied[home]
        if len(parked) == sum(a.stage != 'OFFLINE' for a in sim.agvs.values()):
            self.finished_at = sim.t
            sim.emit('fleet_parked', homes=parked, parking_duration_s=round(sim.t - self.started_at, 6))
            sim._finish('fleet_parked')
            return

        pending = [a for name, a in sim.agvs.items() if name not in parked and a.stage != 'OFFLINE']
        original_homes = {a.home for a in pending}
        for a in pending:
            if a.home and self._start(a, a.home):
                return
        for a in pending:
            alternatives = sorted((h for h in self.homes if h != a.home),
                                  key=lambda h: (h in original_homes, sim.travel_estimate(a.name, h), h))
            for home in alternatives:
                if self._start(a, home):
                    return
        blocked = {home: docks.held.get(home) or docks.occupied.get(home) or docks.approaches.get(home)
                   for home in self.homes}
        sim.abort(f'No reachable free Home for {", ".join(a.name for a in pending)}. '
                  f'Home claims {blocked}. Failed routes {self.failed_attempts}.', outcome='parking_failed')

    def _start(self, robot, home):
        sim = self.sim
        if home in sim.docks.inaccessible or home in self.failed_attempts.get(robot.name, {}):
            return False
        pid = f'park:{robot.name}:final:{sim.k}'
        neighbours = self.compatible if home in self.compatible else ()
        if not sim.docks.reserve_service(pid, home, robot.name, compatible=neighbours):
            return False
        robot.park_id = pid
        sim.emit('park_started', agv=robot.name, bay=home, from_bay=robot.inside or None, reason='final_return_home')
        sim.send_goal(robot, 'PARK', home)
        if robot.park_id is not None:
            robot.stage = 'PARKING'
        # Even if the planner rejects this goal synchronously, resume at the next tick with a fresh pose.
        return True
