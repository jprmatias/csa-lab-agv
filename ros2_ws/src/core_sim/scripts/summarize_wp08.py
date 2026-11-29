#!/usr/bin/env python3
"""Summarize independent WP08 attempts, including cases that never started production."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def outcome(folder):
    summaries = sorted(folder.glob('*_summary.json'))
    if not summaries:
        if (folder / 'exit_code').is_file():
            return {'run': folder.name, 'status': 'NO_REPORT',
                    'exit_code': int((folder / 'exit_code').read_text())}
        return None
    path = summaries[-1]
    data = json.loads(path.read_text())
    experiment = data['experiment']
    safety = data['safety_metrics']
    agvs = list(data['agv_metrics'].values())
    traffic = data.get('traffic_coordination', {})
    permits = data.get('corridor_access', {})
    waits = [grant['wait_s'] for grant in permits.get('grants', [])]
    health = data.get('fleet_startup', {})
    return {
        'run': folder.name, 'scenario_id': data['scenario_id'],
        'status': 'PASS' if data['success'] else 'FAIL', 'reason': data['failure_reason'],
        'summary': str(path), 'agvs': data['agvs'],
        'ready': sum('error' not in checks for checks in health.values()),
        'controllers': sorted({checks['controller'] for checks in health.values() if 'controller' in checks}),
        'agvs_with_completed_tasks': sum(r['completed_tasks'] > 0 for r in agvs),
        'products': data['products_created'], 'terminal': data['products_terminal'],
        'tasks_created': data['tasks_created'], 'tasks_completed': data['tasks_completed'],
        'sim_s': data['sim_time_s'], 'rtf': experiment.get('real_time_factor'),
        'wall_s': experiment.get('wall_runtime_s'),
        'throughput': data['production_metrics']['terminal_per_sim_hour'],
        'utilization_percent': mean(r['utilization_percent'] for r in agvs),
        'transport_wait_s': data['production_metrics']['wait_for_transport_s'],
        'cycle_time': data['production_metrics']['cycle_time'],
        'fleet_distance_m': sum(r['distance_m'] for r in agvs),
        'peak_pending': data['queue_metrics']['peak'].get('pending_tasks', 0),
        'peak_active': data['queue_metrics']['peak'].get('active_tasks', 0),
        'stop': safety['collision_monitor_stop_events'], 'slow': safety['collision_monitor_slow_events'],
        'navigation_failures': safety.get('navigation_failures'),
        'potential_conflicts': len(traffic.get('episodes', ())),
        'traffic_outcomes': traffic.get('outcomes', {}),
        'congestion_agv_s': safety.get('congestion_agv_s'),
        'corridor_grants': len(waits), 'corridor_wait_s': sum(waits),
        'max_corridor_wait_s': max(waits, default=0),
        'unfinished_corridor_requests': len(permits.get('waiting', {})),
        'navigation_concurrency': data.get('navigation_concurrency'),
        'contact_coverage_verified': safety.get('physical_contact_coverage_verified', False),
        'contact_records': safety['physical_contact_count'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    rows = [r for folder in sorted(args.runs.iterdir()) if folder.is_dir() and (r := outcome(folder))]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print('| Run | Status | AGVs ready / worked | Products terminal / created | Tasks done / created | Sim s | RTF | Products/h | Fleet utilization % | Queue peak | STOP/SLOW | Contacts |')
    print('| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |')
    for r in rows:
        if 'sim_s' not in r:
            print(f"| {r['run']} | {r['status']} ({r['exit_code']}) | — | — | — | — | — | — | — | — | — | — |")
            continue
        contacts = r['contact_records'] if r['contact_coverage_verified'] else 'unverified'
        rtf = f"{r['rtf']:.2f}" if r['rtf'] is not None else '—'
        print(f"| {r['run']} | {r['status']} | {r['ready']} / {r['agvs_with_completed_tasks']} | "
              f"{r['terminal']} / {r['products']} | {r['tasks_completed']} / {r['tasks_created']} | "
              f"{r['sim_s']:.2f} | {rtf} | {r['throughput']:.2f} | {r['utilization_percent']:.2f} | "
              f"{r['peak_pending']} | {r['stop']} / {r['slow']} | {contacts} |")
    repeated = Counter(r['status'] for r in rows if r.get('scenario_id') == 'wp08-c-ten'
                       or r['run'].startswith('c-ten-'))
    if repeated:
        print('\nIndependent 10-product attempts:', dict(repeated))
    finite = Counter(r['status'] for r in rows if r['run'].startswith('rpp-five-')
                     and r['run'] != 'rpp-five-1')
    if finite:
        print('\nRepeated RPP five-product attempts (excluding initial pilot):', dict(finite))
    final_finite = Counter(r['status'] for r in rows if r['run'].startswith('final-five-'))
    if final_finite:
        print('\nFive-product attempts with queued-AGV yielding:', dict(final_finite))


if __name__ == '__main__':
    main()
