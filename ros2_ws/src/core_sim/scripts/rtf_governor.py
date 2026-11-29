#!/usr/bin/env python3
"""RTF governor: paces Gazebo with the supported set_physics service and keeps Nav2/LCR/CM in step with sim time.

Gazebo is pinned to its own vCPUs, so left alone it would run at its physics ceiling whether or not the ROS side
(Nav2, LCR, Collision Monitor, ...) can keep up. This governor therefore caps the real-time factor and adapts the cap:

  * Leading indicator: busy fraction of the ROS cpuset. The ROS CPU demand is roughly proportional to the RTF, so the
    cap is scaled toward --target-busy (never more than +-20% per step).
  * Single-thread guard: the LCR, the fleet harness and the contact monitor are single Python threads (GIL). Their CPU
    fraction of one core is treated like the cpuset busy fraction (whichever is higher drives the cap), because a
    saturated Python process stops keeping up with sim time long before the host looks busy.
  * Lagging guard: any new "keep-up" warning in the Nav2 logs (controller missed rate, costmap timeout, Collision
    Monitor stale source) lowers the cap by 20% and lowers the ceiling, so the run never probes that level again.
  * Hard bounds: --min / --max. The cap only moves while Gazebo actually runs at its cap (otherwise Gazebo itself is
    the limit and raising the cap is pointless).

--mode fixed applies --cap once and exits (no adaptation). Each decision is appended to --log as JSON lines.
The step size is always sent together with the cap, because set_physics replaces the physics message.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perf_sampler import gz_stats, parse_cpuset, read_cpus, read_proc  # noqa: E402

WARN = re.compile(r'missed its desired rate|timed out waiting for update|timestamps differ|invalid source|'
                  r'Robot to stop due to invalid')


def set_physics(step, cap):
    req = f'max_step_size: {step}, real_time_factor: {cap:.4f}'
    out = subprocess.run(['gz', 'service', '-s', '/world/csa_factory/set_physics', '--reqtype', 'gz.msgs.Physics',
                          '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req', req],
                         capture_output=True, text=True, timeout=10).stdout
    return 'data: true' in out


class WarningCounter:
    """Incremental count of keep-up warnings in the Nav2 launch logs (reads only the bytes appended since last time)."""

    def __init__(self, directory):
        self.directory, self.offsets, self.total = directory, {}, 0

    def poll(self):
        new = 0
        for path in glob.glob(os.path.join(self.directory, '*.log')):
            try:
                with open(path, 'rb') as f:
                    f.seek(self.offsets.get(path, 0))
                    data = f.read()
                    self.offsets[path] = f.tell()
                new += len(WARN.findall(data.decode(errors='replace')))
            except OSError:
                pass
        self.total += new
        return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('auto', 'fixed'), default='auto')
    ap.add_argument('--step', type=float, default=0.001)
    ap.add_argument('--cap', type=float, default=0.20)
    ap.add_argument('--min', type=float, default=0.06)
    ap.add_argument('--max', type=float, default=0.60)
    ap.add_argument('--target-busy', type=float, default=0.70)
    ap.add_argument('--high-busy', type=float, default=0.82)
    ap.add_argument('--ros-cpus', default='')
    ap.add_argument('--nav2-logs', default='')
    ap.add_argument('--interval', type=float, default=5.0)
    ap.add_argument('--log', default='')
    args = ap.parse_args()
    log = open(args.log, 'a', buffering=1) if args.log else sys.stdout

    def emit(**row):
        log.write(json.dumps(dict(t=round(time.time() - t0, 1), **row)) + '\n')

    t0 = time.time()
    cap = args.cap
    applied = set_physics(args.step, cap)
    emit(event='initial', cap=cap, step=args.step, applied=applied)
    if args.mode == 'fixed':
        return 0 if applied else 1
    cpuset = parse_cpuset(args.ros_cpus)
    warnings = WarningCounter(args.nav2_logs) if args.nav2_logs else None
    ceiling, hold_until, prev = args.max, 0.0, read_cpus(cpuset)
    python_classes = ('lcr', 'harness', 'contact_monitor')
    prev_proc, prev_wall = read_proc(), time.time()
    last_rtf_check, rtf_seen, last_warning = 0.0, None, time.time()
    while True:
        time.sleep(args.interval)
        now, cur = time.time(), read_cpus(cpuset)
        busy = (cur[2] - prev[2]) / max(1, cur[3] - prev[3])
        prev = cur
        procs, wall = read_proc(), time.time()
        py_busy, py_who = 0.0, None
        for pid, (cls, cpu_s, _threads, _rss) in procs.items():
            if cls in python_classes and pid in prev_proc:
                fraction = (cpu_s - prev_proc[pid][1]) / max(0.1, wall - prev_wall)
                if fraction > py_busy:
                    py_busy, py_who = fraction, cls
        prev_proc, prev_wall = procs, wall
        python_driven = py_busy > busy
        busy = max(busy, py_busy)
        if now - last_rtf_check >= 15.0:
            rtf_seen, last_rtf_check = gz_stats().get('rtf_gz'), now
        new_warnings = warnings.poll() if warnings else 0
        target = cap
        if not new_warnings and now - last_warning > 120.0 and ceiling < args.max:
            ceiling, last_warning = min(args.max, ceiling * 1.1), now      # a clean 2 min earns the ceiling back, slowly
        reason = None
        who = f'{py_who}' if python_driven else 'cpuset'
        if new_warnings:
            target, reason = cap * 0.8, f'keepup_warnings={new_warnings}'
            ceiling = min(ceiling, cap * 1.05)
            hold_until, last_warning = now + 60.0, now
        elif busy > args.high_busy:
            target, reason = cap * max(0.8, args.target_busy / busy), f'busy={busy:.2f}({who})'
            hold_until = now + 20.0
        elif busy < args.target_busy and now >= hold_until and cap < ceiling:
            at_cap = rtf_seen is None or rtf_seen >= 0.9 * cap     # Gazebo is the limit otherwise: do not chase
            if at_cap:
                target, reason = cap * min(1.1, args.target_busy / max(busy, 0.05)), f'headroom busy={busy:.2f}'
        target = max(args.min, min(min(ceiling, args.max), target))
        if reason and abs(target - cap) / cap >= 0.03:
            if set_physics(args.step, target):
                emit(event='cap', old=round(cap, 4), new=round(target, 4), why=reason, busy=round(busy, 3),
                     rtf_gz=rtf_seen, ceiling=round(ceiling, 4), warnings_total=warnings.total if warnings else 0)
                cap = target
        elif int(now) % 60 < args.interval:
            emit(event='status', cap=round(cap, 4), busy=round(busy, 3), rtf_gz=rtf_seen,
                 ceiling=round(ceiling, 4), warnings_total=warnings.total if warnings else 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
