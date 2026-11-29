#!/usr/bin/env python3
"""Physics-step fidelity tests 2 and 3: two robots, Gazebo ground truth, hull separation and physical contacts.

--mode record   only record: ground-truth poses of the robots (sim-time stamps), minimum hull gap, speed profile.
                Used next to test_physical_safety_nav2.py (head-on / crossing with the real Nav2 + Collision Monitor).
--mode collide  contact injection: drive the two robots at each other through the gz-transport cmd_vel topic (this bypasses
                Nav2 and the Collision Monitor ON PURPOSE) and verify with the project's own contact monitor
                (gazebo_contacts.GazeboContacts, same coverage check) that the contact is detected; report the penetration
                proxy (minimum centre distance, hull gap reaching 0) and how both robots come to rest.
Output: JSON (--out).
"""
import argparse
import json
import math
import signal
import sys
import time

from gz.msgs.clock_pb2 import Clock
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.twist_pb2 import Twist
from gz.transport import Node as GzNode

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from test_fleet_navigation import hull_at, hull_gap  # noqa: E402  (same hull model as the fleet harness)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder:
    def __init__(self, names):
        self.names, self.rows, self.last_t, self.dts = names, [], None, []
        self.poses, self.sim_t = {}, 0.0
        self.node = GzNode()
        if not self.node.subscribe(Pose_V, '/world/csa_factory/dynamic_pose/info', self.on_pose):
            raise RuntimeError('Cannot subscribe to dynamic_pose')
        self.clock_dts, self.last_clock = [], None
        self.node.subscribe(Clock, '/world/csa_factory/clock', self.on_clock)

    def on_clock(self, message):
        t = message.sim.sec + message.sim.nsec / 1e9
        if self.last_clock is not None and t > self.last_clock:
            self.clock_dts = (self.clock_dts + [round(t - self.last_clock, 6)])[-200:]
        self.last_clock = t

    def on_pose(self, message):
        t = message.header.stamp.sec + message.header.stamp.nsec / 1e9
        if self.last_t is not None and t > self.last_t:
            self.dts.append(round(t - self.last_t, 6))
            self.dts = self.dts[-100:]
        self.last_t, self.sim_t = t, t
        found = {}
        for pose in message.pose:
            if pose.name in self.names and pose.name not in found:
                found[pose.name] = (pose.position.x, pose.position.y, yaw_of(pose.orientation), pose.position.z)
        if len(found) == len(self.names):
            self.poses = found
            self.rows.append((t, found))

    def summary(self, t_from=0.0):
        rows = [(t, p) for t, p in self.rows if t >= t_from]
        min_gap, min_centre, at = math.inf, math.inf, None
        speeds = {n: [] for n in self.names}
        previous = {}
        for t, poses in rows:
            if len(self.names) >= 2:
                a, b = self.names[:2]
                gap = hull_gap(hull_at(*poses[a][:3]), hull_at(*poses[b][:3]))
                centre = math.hypot(poses[a][0] - poses[b][0], poses[a][1] - poses[b][1])
                if gap < min_gap:
                    min_gap, at = gap, round(t, 3)
                min_centre = min(min_centre, centre)
            for n in self.names:
                if n in previous and t - previous[n][0] >= 0.1:
                    speeds[n].append((round(t, 2), round(math.hypot(poses[n][0] - previous[n][1][0], poses[n][1] - previous[n][1][1]) / (t - previous[n][0]), 3)))
                    previous[n] = (t, poses[n])
                elif n not in previous:
                    previous[n] = (t, poses[n])
        last = rows[-1][1] if rows else {}
        return {'observed_step_s': min(self.clock_dts) if self.clock_dts else None, 'samples': len(rows),
                'min_hull_gap_m': None if min_gap == math.inf else round(min_gap, 4), 'min_hull_gap_at_sim_s': at,
                'min_centre_distance_m': None if min_centre == math.inf else round(min_centre, 4),
                'final_poses': {n: [round(v, 4) for v in last[n]] for n in last},
                'z_range_m': [round(min(p[n][3] for _, p in rows), 4), round(max(p[n][3] for _, p in rows), 4)] if rows else None,
                'speed_series_10hz': {n: speeds[n][::3] for n in self.names}}


def collide(args, recorder):
    from gazebo_contacts import GazeboContacts, GazeboContactsProcess
    deadline = time.monotonic() + 180
    while True:
        try:
            monitor = (GazeboContactsProcess if args.contact_process else GazeboContacts)(args.names, args.world)
            break
        except RuntimeError as exc:
            if 'Incomplete Gazebo contact coverage' not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(3)
    publishers = {n: (recorder.node.advertise(f'/{n}/cmd_vel', Twist)) for n in args.names}
    while not recorder.poses and time.monotonic() < deadline:
        time.sleep(0.2)
    start = recorder.sim_t
    time.sleep(1.0)
    for pub in publishers.values():
        pub.publish(Twist())
    t_begin = recorder.sim_t
    contact_first = None
    while recorder.sim_t - t_begin < args.duration:
        for pub in publishers.values():
            msg = Twist()
            msg.linear.x = args.speed
            pub.publish(msg)
        time.sleep(0.02)
        polls = locals().get('polls', 0) + 1
        if contact_first is None and polls % 10 == 0 and monitor.report().get('obstacle_contact_count', 0) > 0:
            contact_first = recorder.sim_t - t_begin
    for pub in publishers.values():
        pub.publish(Twist())
    time.sleep(2.0)
    report = monitor.report()
    monitor.close()
    result = recorder.summary(t_from=t_begin)
    result.update({'drive_speed_each_mps': args.speed, 'drive_duration_sim_s': args.duration,
                   'first_contact_after_sim_s': None if contact_first is None else round(contact_first, 2),
                   'contacts': {k: report[k] for k in ('obstacle_contact_count', 'physical_contact_count', 'floor_marker_contact_count',
                                                       'physical_contact_coverage_verified')},
                   'contact_pairs': [[list(p['entities']), p['records']] for p in report['physical_contact_pairs']][:12],
                   'contact_topics': len(monitor.topics)})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('record', 'collide', 'contacts'), required=True)
    ap.add_argument('--names', nargs='+', default=['agv_01', 'agv_02'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--world', default='layouts/wp03/world.sdf')
    ap.add_argument('--speed', type=float, default=0.25)
    ap.add_argument('--duration', type=float, default=9.0)
    ap.add_argument('--contact-process', action='store_true')
    ap.add_argument('--record-seconds', type=float, default=0.0, help='record mode: stop after this much wall time (0 = until signalled)')
    args = ap.parse_args()
    recorder = Recorder(args.names)
    stop = {'now': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    if args.mode == 'collide':
        result = collide(args, recorder)
    elif args.mode == 'contacts':     # passive: record poses + the project's contact monitor until signalled (docking runs)
        from gazebo_contacts import GazeboContactsProcess
        deadline = time.monotonic() + 180
        while True:
            try:
                monitor = GazeboContactsProcess(args.names, args.world)
                break
            except RuntimeError as exc:
                if 'Incomplete Gazebo contact coverage' not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(3)
        while not stop['now']:
            time.sleep(0.2)
        report = monitor.report()
        monitor.close()
        result = recorder.summary()
        result['contacts'] = {k: report[k] for k in ('obstacle_contact_count', 'physical_contact_count',
                                                     'floor_marker_contact_count', 'physical_contact_coverage_verified')}
        result['contact_pairs'] = [[list(p['entities']), p['records']] for p in report['physical_contact_pairs']][:12]
        result['contact_topics'] = len(monitor.topics)
    else:
        t0 = time.monotonic()
        while not stop['now'] and (not args.record_seconds or time.monotonic() - t0 < args.record_seconds):
            time.sleep(0.2)
        result = recorder.summary()
    open(args.out, 'w').write(json.dumps(result, indent=1))
    print('[FIDELITY-PAIR]', json.dumps({k: v for k, v in result.items() if k != 'speed_series_10hz'}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
