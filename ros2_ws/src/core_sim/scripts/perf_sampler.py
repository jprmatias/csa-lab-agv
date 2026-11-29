#!/usr/bin/env python3
"""Low-overhead performance sampler for one CSA run (CSA_PERF=1 in run_nav20_baseline.bash).

Every --interval seconds of wall time it appends one JSON line to --out with:
  per process class: CPU seconds used in the interval, process/thread counts, RSS (MiB);
  host: busy fraction (all vCPUs and the ROS cpuset), loadavg, MemAvailable and swap used (MiB);
  Gazebo: sim time, real-time factor and step size from /world/csa_factory/stats (every --gz-interval s).
It only reads /proc (plus one `gz topic -e -n 1` call per --gz-interval), so its own cost is a few ms per sample.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HZ = os.sysconf('SC_CLK_TCK')
PAGE_MIB = os.sysconf('SC_PAGE_SIZE') / 1048576.0
CLASSES = [  # first match wins
    ('gz_sim', r'gz-sim-main|gz sim|ruby .*gz'),
    ('nav2_container', r'component_container'),
    ('bridge', r'parameter_bridge'),
    ('robot_state_pub', r'robot_state_publisher'),
    ('lcr', r'local_conflict_resolver'),
    ('contact_monitor', r'contact_monitor_proc'),
    ('harness', r'test_fleet_navigation'),
    ('governor', r'rtf_governor'),
    ('ros2_launch', r'ros2 launch|launch\.py|/ros2$|bin/ros2'),
    ('spawn_create', r'ros_gz_sim/create|ros_gz_sim create|/create '),
]


def classify(cmd):
    if 'perf_sampler' in cmd:
        return None
    for name, pattern in CLASSES:
        if re.search(pattern, cmd):
            return name
    return None


def read_proc():
    """{pid: (class, cpu_seconds, threads, rss_mib)} for the processes of interest."""
    found = {}
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='replace')
            if not cmd:
                continue
            cls = classify(cmd)
            if cls is None:
                continue
            with open(f'/proc/{pid}/stat') as f:
                fields = f.read().rsplit(')', 1)[1].split()
            found[pid] = (cls, (int(fields[11]) + int(fields[12])) / HZ, int(fields[17]), int(fields[21]) * PAGE_MIB)
        except (OSError, IndexError, ValueError):
            continue
    return found


def read_cpus(wanted):
    """(busy_all, total_all, busy_set, total_set) jiffies from /proc/stat."""
    busy_all = total_all = busy_set = total_set = 0
    with open('/proc/stat') as f:
        for line in f:
            if not line.startswith('cpu') or line.startswith('cpu '):
                continue
            parts = line.split()
            cpu = int(parts[0][3:])
            values = list(map(int, parts[1:9]))
            total, idle = sum(values), values[3] + values[4]
            busy_all += total - idle
            total_all += total
            if wanted is None or cpu in wanted:
                busy_set += total - idle
                total_set += total
    return busy_all, total_all, busy_set, total_set


def parse_cpuset(text):
    if not text:
        return None
    cpus = set()
    for part in text.split(','):
        if '-' in part:
            lo, hi = part.split('-')
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def meminfo():
    values = {}
    with open('/proc/meminfo') as f:
        for line in f:
            key, rest = line.split(':', 1)
            values[key] = int(rest.split()[0]) / 1024.0
    return round(values['MemAvailable'], 0), round(values['SwapTotal'] - values['SwapFree'], 0)


def gz_stats():
    try:
        out = subprocess.run(['gz', 'topic', '-e', '-n', '1', '-t', '/world/csa_factory/stats'],
                             capture_output=True, text=True, timeout=8).stdout
        sim = re.search(r'sim_time \{\s*sec: (\d+)\s*(?:nsec: (\d+))?', out)
        rtf = re.search(r'real_time_factor: ([0-9.eE+-]+)', out)
        return {'sim_s': round(int(sim.group(1)) + int(sim.group(2) or 0) / 1e9, 3),
                'rtf_gz': round(float(rtf.group(1)), 4) if rtf else None}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--interval', type=float, default=5.0)
    ap.add_argument('--gz-interval', type=float, default=15.0)
    ap.add_argument('--ros-cpus', default='')
    args = ap.parse_args()
    wanted = parse_cpuset(args.ros_cpus)
    prev, prev_cpu, prev_gz = read_proc(), read_cpus(wanted), 0.0
    t0 = time.time()
    with open(args.out, 'a', buffering=1) as out:
        while True:
            time.sleep(args.interval)
            now, cur, cpu = time.time(), read_proc(), read_cpus(wanted)
            classes = {}
            for pid, (cls, cpu_s, threads, rss) in cur.items():
                entry = classes.setdefault(cls, {'cpu_s': 0.0, 'procs': 0, 'threads': 0, 'rss_mib': 0.0})
                entry['cpu_s'] += max(0.0, cpu_s - prev[pid][1]) if pid in prev else 0.0
                entry['procs'] += 1
                entry['threads'] += threads
                entry['rss_mib'] += rss
            for entry in classes.values():
                entry['cpu_s'], entry['rss_mib'] = round(entry['cpu_s'], 2), round(entry['rss_mib'], 0)
            row = {'t': round(now - t0, 1), 'dt': args.interval, 'classes': classes,
                   'host_busy': round((cpu[0] - prev_cpu[0]) / max(1, cpu[1] - prev_cpu[1]), 3),
                   'ros_cpuset_busy': round((cpu[2] - prev_cpu[2]) / max(1, cpu[3] - prev_cpu[3]), 3),
                   'loadavg': os.getloadavg()[0]}
            row['mem_avail_mib'], row['swap_used_mib'] = meminfo()
            if now - prev_gz >= args.gz_interval:
                row.update(gz_stats())
                prev_gz = now
            out.write(json.dumps(row) + '\n')
            prev, prev_cpu = cur, cpu


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
