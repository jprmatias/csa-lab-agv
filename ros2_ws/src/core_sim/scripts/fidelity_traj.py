#!/usr/bin/env python3
"""Physics-step fidelity test 1: ONE robot, a fixed open-loop square trajectory, ground truth vs odometry vs AMCL.

Commands go into the normal velocity chain (cmd_vel_nav -> velocity_smoother -> Collision Monitor -> cmd_vel_safe ->
Gazebo DiffDrive), timed on SIM time, so a 1 ms and a 2 ms run receive the identical command schedule.
Run through run_nav20_baseline.bash 1 headless with CSA_ACCEPTANCE_CMD (see compare_fidelity.py for the comparison):
  CSA_LAYOUT=layouts/nav20_x2 CSA_ACCEPTANCE_CMD='python3 -B src/core_sim/scripts/fidelity_traj.py --out $CSA_RUN_LOGS/fidelity_traj.json'
Output: JSON with the sampled series (10 Hz sim) and summary metrics.
"""
import argparse
import json
import math
import statistics
import sys
import time

import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped
from gz.msgs.clock_pb2 import Clock
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

# (linear m/s, angular rad/s, duration s sim). Four legs of a 1.5 m square at two speeds, 90 deg turns, then a stop.
SIDE, TURN = 1.5, math.pi / 2
SEQUENCE = [(0.0, 0.6, TURN / 0.6)]       # face +y first: the +x side of the agv_01 spawn is blocked
for index in range(4):
    speed = 0.30 if index % 2 == 0 else 0.45
    SEQUENCE.append((speed, 0.0, SIDE / speed))
    SEQUENCE.append((0.0, 0.6, TURN / 0.6))
SEQUENCE.append((0.0, 0.0, 3.0))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Fidelity(Node):
    def __init__(self, agv, layout):
        super().__init__('fidelity_traj', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.agv = agv
        spawn = yaml.safe_load(open(f'{layout}/spawns.yaml'))['robots'][int(agv.split('_')[1]) - 1]
        self.spawn = (float(spawn['x']), float(spawn['y']), float(spawn.get('yaw', 0.0)))
        self.pub = self.create_publisher(TwistStamped, f'/{agv}/cmd_vel_nav', 10)
        self.odom = self.amcl = None
        self.create_subscription(Odometry, f'/{agv}/odom', lambda m: setattr(self, 'odom', (
            m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))), 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseWithCovarianceStamped, f'/{agv}/amcl_pose', lambda m: setattr(self, 'amcl', (
            m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))), latched)
        self.gt, self.gt_stamp, self.gt_dts, self.tilt_max, self.z_range = None, 0.0, [], 0.0, [9.0, -9.0]
        self.gz = GzNode()
        if not self.gz.subscribe(Pose_V, '/world/csa_factory/dynamic_pose/info', self.on_pose):
            raise RuntimeError('Cannot subscribe to the Gazebo dynamic_pose topic')
        self.gz.subscribe(Clock, '/world/csa_factory/clock', self.on_clock)
        self.clock_dts, self.last_clock = [], None
        self.series, self.command = [], (0.0, 0.0)
        self.last_gz_t = None

    def on_pose(self, message):
        t = message.header.stamp.sec + message.header.stamp.nsec / 1e9
        if self.last_gz_t is not None and t > self.last_gz_t:
            self.gt_dts.append(round(t - self.last_gz_t, 6))
            if len(self.gt_dts) > 200:
                self.gt_dts = self.gt_dts[-200:]
        self.last_gz_t = t
        for pose in message.pose:
            if pose.name == self.agv:
                q = pose.orientation
                self.gt = (pose.position.x, pose.position.y, yaw_of(q), pose.position.z)
                sinr = 2 * (q.w * q.x + q.y * q.z)
                sinp = 2 * (q.w * q.y - q.z * q.x)
                self.tilt_max = max(self.tilt_max, abs(math.asin(max(-1, min(1, sinp)))),
                                    abs(math.asin(max(-1, min(1, sinr)))))
                self.z_range = [min(self.z_range[0], pose.position.z), max(self.z_range[1], pose.position.z)]
                break

    def on_clock(self, message):
        t = message.sim.sec + message.sim.nsec / 1e9
        if self.last_clock is not None and t > self.last_clock:
            self.clock_dts = (self.clock_dts + [round(t - self.last_clock, 6)])[-200:]
        self.last_clock = t

    def sim_now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def publish(self, linear, angular):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = float(linear), float(angular)
        self.pub.publish(msg)

    def spin_until(self, predicate, wall_timeout, what):
        deadline = time.monotonic() + wall_timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return
        raise RuntimeError(f'timeout waiting for {what}')

    def run(self):
        self.spin_until(lambda: self.odom and self.amcl and self.gt and self.sim_now() > 1.0, 120, 'odom, amcl and ground truth')
        settle_until = self.sim_now() + 4.0                      # let AMCL/odom settle before the schedule starts
        self.spin_until(lambda: self.sim_now() >= settle_until, 60, 'settling')
        origin_gt, origin_odom, t0 = self.gt, self.odom, self.sim_now()
        end = t0 + sum(d for *_c, d in SEQUENCE)
        next_pub = next_sample = t0
        while self.sim_now() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
            t = self.sim_now() - t0
            if self.sim_now() >= next_pub:
                elapsed, command = 0.0, (0.0, 0.0)
                for linear, angular, duration in SEQUENCE:
                    if t < elapsed + duration:
                        command = (linear, angular)
                        break
                    elapsed += duration
                self.command = command
                self.publish(*command)
                next_pub += 0.05
            if self.sim_now() >= next_sample and self.gt and self.odom and self.amcl:
                self.series.append({'t': round(t, 2), 'gt': [round(v, 5) for v in self.gt], 'odom': [round(v, 5) for v in self.odom],
                                    'amcl': [round(v, 5) for v in self.amcl], 'cmd': list(self.command)})
                next_sample += 0.1
        for _ in range(10):
            self.publish(0.0, 0.0)
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.summarize(origin_gt, origin_odom)

    def summarize(self, origin_gt, origin_odom):
        gx0, gy0, gyaw0, _ = origin_gt
        ox0, oy0, oyaw0 = origin_odom
        c, s = math.cos(-gyaw0), math.sin(-gyaw0)
        co, so = math.cos(-oyaw0), math.sin(-oyaw0)
        errors, amcl_errors, gt_len, odom_len, prev, prev_odom = [], [], 0.0, 0.0, None, None
        for row in self.series:
            gx, gy, gyaw, _z = row['gt']
            rel_g = (c * (gx - gx0) - s * (gy - gy0), s * (gx - gx0) + c * (gy - gy0))
            ox, oy, _ = row['odom']
            rel_o = (co * (ox - ox0) - so * (oy - oy0), so * (ox - ox0) + co * (oy - oy0))
            errors.append(math.hypot(rel_g[0] - rel_o[0], rel_g[1] - rel_o[1]))
            ax, ay, _ = row['amcl']
            amcl_errors.append(math.hypot(ax - gx, ay - gy))
            if prev:
                gt_len += math.hypot(rel_g[0] - prev[0], rel_g[1] - prev[1])
                odom_len += math.hypot(rel_o[0] - prev_odom[0], rel_o[1] - prev_odom[1])
            prev, prev_odom = rel_g, rel_o
        last = self.series[-1]
        yaw_err = abs(math.remainder((last['odom'][2] - oyaw0) - (last['gt'][2] - gyaw0), math.tau))
        straight = [r for r in self.series if r['cmd'][1] == 0.0 and r['cmd'][0] > 0.0]
        yaw_noise = statistics.pstdev([math.remainder(b['gt'][2] - a['gt'][2], math.tau) for a, b in zip(straight, straight[1:])]) \
            if len(straight) > 3 else None
        return {'observed_step_s': min(self.clock_dts) if self.clock_dts else None, 'samples': len(self.series),
                'gt_path_len_m': round(gt_len, 4), 'odom_path_len_m': round(odom_len, 4),
                'odom_vs_gt_final_m': round(errors[-1], 4), 'odom_vs_gt_max_m': round(max(errors), 4),
                'odom_vs_gt_final_yaw_rad': round(yaw_err, 4),
                'odom_drift_ratio': round(errors[-1] / gt_len, 5) if gt_len else None,
                'amcl_vs_gt_mean_m': round(statistics.mean(amcl_errors), 4), 'amcl_vs_gt_max_m': round(max(amcl_errors), 4),
                'amcl_vs_gt_final_m': round(amcl_errors[-1], 4),
                'final_gt_pose': [round(v, 4) for v in last['gt'][:3]], 'final_odom_pose': [round(v, 4) for v in last['odom']],
                'final_amcl_pose': [round(v, 4) for v in last['amcl']],
                'tilt_max_rad': round(self.tilt_max, 5), 'z_min_max_m': [round(v, 4) for v in self.z_range],
                'straight_leg_yaw_step_std_rad': round(yaw_noise, 6) if yaw_noise is not None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agv', default='agv_01')
    ap.add_argument('--layout', default='layouts/nav20_x2')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rclpy.init()
    node = Fidelity(args.agv, args.layout)
    try:
        summary = node.run()
        result = {'summary': summary, 'series': node.series, 'sequence': SEQUENCE}
        open(args.out, 'w').write(json.dumps(result))
        print('[FIDELITY]', json.dumps(summary))
        return 0
    except Exception as exc:
        print('[FIDELITY-FAIL]', exc)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
