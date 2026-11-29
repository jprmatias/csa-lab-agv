#!/usr/bin/env python3
"""Performance + keep-up summary of one run_nav20_baseline.bash log directory.

Usage: perf_summary.py RUN_LOG_DIR      (writes nothing; the run script redirects stdout to perf/summary.txt)
Reads perf/{perf.jsonl,timeline.txt,rtf_governor.jsonl}, nav2/*.log, lcr_report.json, reports/*.json, environment.txt.
"""
import glob
import json
import re
import statistics
import sys
from pathlib import Path

KEEPUP = {
    'controller_missed_rate': r'Control loop missed its desired rate',
    'costmap_timeout': r'Costmap timed out waiting for update',
    'cm_timestamps_differ': r'timestamps differ',
    'cm_invalid_source': r'invalid source',
}
INFO = {'message_filter_drops': r'Message Filter dropping message'}


def jsonl(path):
    rows = []
    try:
        for line in Path(path).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return rows


def window(rows, lo, hi):
    return [r for r in rows if lo <= r['t'] <= hi]


def cpu_table(rows):
    total_dt = sum(r['dt'] for r in rows) or 1.0
    table = {}
    for r in rows:
        for cls, v in r['classes'].items():
            e = table.setdefault(cls, {'cpu_s': 0.0, 'peak_rss_mib': 0.0, 'procs': 0, 'threads': 0})
            e['cpu_s'] += v['cpu_s']
            e['procs'], e['threads'] = max(e['procs'], v['procs']), max(e['threads'], v['threads'])
    for cls in table:  # peak RSS of the class = max over samples
        table[cls]['peak_rss_mib'] = max((r['classes'].get(cls, {}).get('rss_mib', 0) for r in rows), default=0)
        table[cls]['avg_cores'] = round(table[cls]['cpu_s'] / total_dt, 2)
        table[cls]['cpu_s'] = round(table[cls]['cpu_s'], 1)
    return table, total_dt


def main():
    root = Path(sys.argv[1])
    out = {'run': root.name}
    env = (root / 'environment.txt').read_text(errors='ignore') if (root / 'environment.txt').exists() else ''
    out['switches'] = {m.group(1): m.group(2) for m in re.finditer(r'^(CSA_[A-Z0-9_]+|FASTDDS[A-Z_]*|ROS_AUTOMATIC[A-Z_]*)=(.*)$', env, re.M)}
    out['host'] = dict(re.findall(r'^(nproc|gz_cpus|ros_cpus|world_max_step_size)=(\S*)', env, re.M))
    timeline = {}
    for line in (root / 'perf/timeline.txt').read_text().splitlines() if (root / 'perf/timeline.txt').exists() else []:
        k, v = line.split()
        timeline[k] = int(v)
    out['timeline_wall_s'] = timeline
    if {'spawn_done', 'nav2_fleet_ready'} <= timeline.keys():
        out['nav2_bringup_wall_s'] = timeline['nav2_fleet_ready'] - timeline['spawn_done']
    rows = jsonl(root / 'perf/perf.jsonl')
    if rows:
        # sampler time is relative to its own start (just after Gazebo is ready): convert via the timeline
        offset = timeline.get('gazebo_ready', 0)
        for r in rows:
            r['t'] += offset
        test_lo = timeline.get('resolver_ready_first_goal', 0)
        phases = {'whole_run': (0, 10 ** 9), 'test_phase': (test_lo, timeline.get('end', 10 ** 9)),
                  'nav2_bringup': (timeline.get('spawn_done', 0), test_lo or 10 ** 9)}
        out['cpu'] = {}
        for name, (lo, hi) in phases.items():
            sel = window(rows, lo, hi)
            if sel:
                table, dt = cpu_table(sel)
                busy = [r['host_busy'] for r in sel]
                ros_busy = [r['ros_cpuset_busy'] for r in sel]
                rtfs = [r['rtf_gz'] for r in sel if r.get('rtf_gz')]
                out['cpu'][name] = {
                    'seconds': round(dt), 'classes': table,
                    'host_busy_mean': round(statistics.mean(busy), 3), 'host_busy_p95': round(sorted(busy)[int(0.95 * (len(busy) - 1))], 3),
                    'ros_cpuset_busy_mean': round(statistics.mean(ros_busy), 3),
                    'loadavg_max': round(max(r['loadavg'] for r in sel), 1),
                    'rtf_gz_median': round(statistics.median(rtfs), 4) if rtfs else None,
                    'mem_avail_min_mib': min(r['mem_avail_mib'] for r in sel), 'swap_used_max_mib': max(r['swap_used_mib'] for r in sel),
                    'rss_total_peak_mib': round(max(sum(v['rss_mib'] for v in r['classes'].values()) for r in sel))}
    keep, info = dict.fromkeys(KEEPUP, 0), dict.fromkeys(INFO, 0)
    for path in glob.glob(str(root / 'nav2/*.log')):
        text = Path(path).read_text(errors='ignore')
        for key, pattern in KEEPUP.items():
            keep[key] += len(re.findall(pattern, text))
        for key, pattern in INFO.items():
            info[key] += len(re.findall(pattern, text))
    out['keepup_warnings'] = keep
    out['keepup_info'] = info
    startup = {'robot_active_s': re.findall(r'\[NAV2-ROBOT\] (agv_\d+) active \((?:batch )?try (\d+), (\d+)s\)', (root / 'nav2-start.log').read_text(errors='ignore') if (root / 'nav2-start.log').exists() else '')}
    out['nav2_start'] = {'robots_active': len(startup['robot_active_s']),
                         'retries': sum(1 for _, t, _ in startup['robot_active_s'] if t != '1'),
                         'failed_attempts': (root / 'nav2-start.log').read_text(errors='ignore').count('[NAV2-ROBOT-FAIL]') if (root / 'nav2-start.log').exists() else None}
    gov = jsonl(root / 'perf/rtf_governor.jsonl')
    if gov:
        caps = [g.get('new', g.get('cap')) for g in gov if g.get('new', g.get('cap')) is not None]
        out['governor'] = {'events': len(gov), 'cap_first': caps[0], 'cap_last': caps[-1], 'cap_min': min(caps), 'cap_max': max(caps),
                           'cap_reductions': sum(1 for g in gov if g.get('event') == 'cap' and g['new'] < g['old']),
                           'warnings_seen': max((g.get('warnings_total', 0) for g in gov), default=0)}
    try:
        lcr = json.loads((root / 'lcr_report.json').read_text())
        out['lcr'] = {'ticks': lcr.get('ticks'), 'tick_timing': lcr.get('tick_timing'),
                      'episodes': lcr.get('counts', {}).get('episodes', None)}
    except (OSError, ValueError):
        pass
    try:
        report = json.loads(Path(sorted(glob.glob(str(root / 'reports/*.json')))[-1]).read_text())
        out['harness'] = {'success': report.get('success'), 'agvs': report.get('agvs'),
                          'contacts_obstacle': report.get('physical_contacts', {}).get('obstacle_contact_count'),
                          'contact_topics': report.get('contact_topics'),
                          'contact_monitor_perf': report.get('contact_monitor_perf'),
                          'stages': [{k: s.get(k) for k in ('stage', 'completed', 'expected', 'sim_s', 'wall_s', 'rtf', 'min_robot_hull_gap')}
                                     | {'cm_standstill_max_s': max((v['s'] for v in s.get('cm_standstill_max_s', {}).values()), default=0),
                                        'amcl_vs_truth_max_m': max((s.get('amcl_vs_truth_m') or {0: 0}).values()),
                                        'amcl_over_0.3': sorted(k for k, v in (s.get('amcl_vs_truth_m') or {}).items() if v > 0.3)}
                                     for s in report['stages']]}
    except (IndexError, OSError, ValueError):
        pass
    print(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
