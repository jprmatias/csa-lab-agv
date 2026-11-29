#!/usr/bin/env python3
"""Test the real Collision Monitor with synthetic scans and no velocity bridge."""

import math
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time

from geometry_msgs.msg import TwistStamped
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import yaml

from test_substation_nav2 import await_future

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = '/csa_monitor_fixture'


def fixture_params():
    """Reuse the physical profile's source timeout and safety polygons."""
    base = yaml.safe_load((ROOT / 'config/nav2_safety_params.yaml').read_text())
    physical = yaml.safe_load((ROOT / 'config/physical_dock_safety.yaml').read_text())
    params = base['collision_monitor']['ros__parameters']
    for key, value in physical['collision_monitor']['ros__parameters'].items():
        if isinstance(value, dict):
            params[key].update(value)
        else:
            params[key] = value
    # Stationary synthetic frame. These topics are connected only to the probe.
    params.update(base_shift_correction=False, odom_frame_id='base_footprint',
                  cmd_vel_in_topic='fixture_input', cmd_vel_out_topic='fixture_output')
    return {f'{NAMESPACE}/collision_monitor': {'ros__parameters': params}}


def main():
    """Validate startup, intervention, resumption and stale-source behavior."""
    with TemporaryDirectory(prefix='csa_watchdog_') as directory:
        params = Path(directory) / 'monitor.yaml'
        params.write_text(yaml.safe_dump(fixture_params()))
        with (Path(directory) / 'monitor.log').open('w+') as log:
            monitor = subprocess.Popen(
                ['ros2', 'run', 'nav2_collision_monitor', 'collision_monitor',
                 '--ros-args', '-r', f'__ns:={NAMESPACE}', '--params-file', str(params)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            rclpy.init()
            node = rclpy.create_node('csa_monitor_probe')
            try:
                exercise(node)
            except Exception:
                log.seek(0)
                print(log.read())
                raise
            finally:
                node.destroy_node()
                rclpy.shutdown()
                if monitor.poll() is None:
                    os.killpg(monitor.pid, signal.SIGINT)
                    try:
                        monitor.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(monitor.pid, signal.SIGKILL)
                        monitor.wait()


def exercise(node):
    """Publish controlled commands and compare the monitor's last filtered samples."""
    change = node.create_client(ChangeState, f'{NAMESPACE}/collision_monitor/change_state')
    if not change.wait_for_service(timeout_sec=15):
        raise RuntimeError('Collision Monitor lifecycle unavailable')
    scan = node.create_publisher(LaserScan, f'{NAMESPACE}/scan', qos_profile_sensor_data)
    commands = node.create_publisher(TwistStamped, f'{NAMESPACE}/fixture_input', 10)
    outputs = []
    subscription = node.create_subscription(
        TwistStamped, f'{NAMESPACE}/fixture_output', lambda msg: outputs.append(msg.twist.linear.x), 10,
    )
    for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
        request = ChangeState.Request()
        request.transition.id = transition
        future = change.call_async(request)
        if not await_future(node, future, 10) or not future.result().success:
            raise RuntimeError(f'Collision Monitor lifecycle transition failed: {transition}')

    for label, distance, angle, velocity, expected in (
        ('missing at startup', None, 0.0, 0.20, 0.0), ('clear', math.inf, 0.0, 0.20, 0.20),
        ('slowdown', 0.60, 0.0, 0.20, 0.08), ('stop', 0.28, 0.0, 0.20, 0.0),
        ('obstacle removed', math.inf, 0.0, 0.20, 0.20), ('stale scan', None, 0.0, 0.20, 0.0),
        ('fresh scans restored', math.inf, 0.0, 0.20, 0.20),
        ('front obstacle blocks advance', 0.39, 0.0, 0.18, 0.0),
        ('reverse away from front obstacle', 0.39, 0.0, -0.18, -0.072),
        ('reverse blocked by rear obstacle', 0.39, math.pi, -0.18, 0.0),
        ('reverse blocked by nearby front obstacle', 0.26, 0.0, -0.18, 0.0),
        ('clear reverse', math.inf, 0.0, -0.18, -0.18),
        ('reverse blocked without scans', None, 0.0, -0.18, 0.0),
    ):
        outputs.clear()
        deadline = time.monotonic() + 1.4
        while time.monotonic() < deadline:
            stamp = node.get_clock().now().to_msg()
            if distance is not None:
                msg = LaserScan()
                msg.header.frame_id = 'base_footprint'
                msg.header.stamp = stamp
                msg.angle_min, msg.angle_max, msg.angle_increment = angle - 0.10, angle + 0.10, 0.05
                msg.range_min, msg.range_max = 0.05, 20.0
                msg.ranges = [distance] * 5
                scan.publish(msg)
            cmd = TwistStamped()
            cmd.header.stamp = stamp
            cmd.twist.linear.x = velocity
            commands.publish(cmd)
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.025)
        last = outputs[-5:]
        if not last or any(abs(value - expected) > 0.01 for value in last):
            raise RuntimeError(f'{label}: expected {expected:.2f} m/s, observed {last}')
        print(f'[PASS] {label}: {last[-1]:.2f} m/s')
    node.destroy_subscription(subscription)


if __name__ == '__main__':
    main()
