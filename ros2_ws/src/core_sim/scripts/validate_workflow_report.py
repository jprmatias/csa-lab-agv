#!/usr/bin/env python3
"""Validate terminal workflow, task ownership and physical bays in a V2 report."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from lifecycle_msgs.msg import State
import yaml

from run_factory_v2 import ROOT, SCENARIO, parse_test_sequence


ROUTES = {
    'OK': ('Warehouse', 'Assembly', 'Quality', 'Dispatch'),
    'REWORK': ('Warehouse', 'Assembly', 'Quality', 'Rework', 'Quality', 'Dispatch'),
    'REJECTED': ('Warehouse', 'Assembly', 'Quality', 'Rejected'),
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate(summary, tasks, sequence, *, concurrent=False, overlapping_processing=False):
    require(summary['success'] and summary['generation_finished'], 'Factory did not finish')
    require(not any(summary[key] for key in (
        'pending_tasks', 'assigned_tasks', 'in_transit_tasks', 'unresolved_tasks',
        'workstations_in_use', 'reserved_docks', 'products_in_progress',
    )), 'Unresolved work or reservations at shutdown')
    require(len(tasks) == summary['tasks_created'] == summary['tasks_completed'], 'Task count mismatch')
    require(len({row['task_id'] for row in tasks}) == len(tasks), 'Duplicate task identifiers')
    by_product = defaultdict(list)
    by_agv = defaultdict(list)
    for row in tasks:
        require(row['state'] == 'COMPLETED' and row['agv'] in summary['robots'], 'Invalid task owner or state')
        require(all(row[key] and '_' in row[key] for key in ('pickup_bay', 'delivery_bay')),
                'Missing physical bay')
        created, assigned, picked, delivered = (
            float(row[key]) for key in ('created_s', 'assigned_s', 'picked_s', 'delivered_s')
        )
        require(created <= assigned <= picked <= delivered, f"Invalid timestamps for {row['task_id']}")
        by_product[row['product_id']].append(row)
        by_agv[row['agv']].append((assigned, delivered))

    for spans in by_agv.values():
        ordered = sorted(spans)
        require(all(end <= start for (_, end), (start, _) in zip(ordered, ordered[1:])),
                'AGV assigned overlapping tasks')
    if concurrent:
        require(any(max(a, c) < min(b, d)
                    for i, spans in enumerate(by_agv.values())
                    for other in list(by_agv.values())[i + 1:]
                    for a, b in spans for c, d in other), 'No overlapping transports by distinct AGVs')

    products = summary['products']
    require(set(products) == set(by_product), 'Product and task accounting mismatch')
    require(len(products) == summary['products_created'] == summary['products_terminal'],
            'Product counts mismatch')
    require(all(not robot['task'] and not robot['action_termination_unverified']
                for robot in summary['robots'].values()), 'AGV still owns unresolved work')
    require(all(agv in summary['robots'] for agv in summary['occupied_docks'].values()),
            'Unrecognized AGV occupies a bay')
    rejected = 0
    catalogue = yaml.safe_load((ROOT / 'config/factory_core.yaml').read_text())['products']
    station_spans = defaultdict(list)
    processing_spans = []
    for index, (identifier, product) in enumerate(sorted(products.items(), key=lambda item: int(item[0][1:]))):
        variant, outcome = sequence[index % len(sequence)]
        route = ROUTES[outcome]
        terminal = 'REJECTED' if outcome == 'REJECTED' else 'COMPLETED'
        rejected += terminal == 'REJECTED'
        require((product['type'], product['location'], product['state']) == (variant, route[-1], terminal),
                f'{identifier} has an unexpected terminal state')
        legs = by_product[identifier]
        require([(r['pickup_bay'].rsplit('_', 1)[0], r['delivery_bay'].rsplit('_', 1)[0]) for r in legs]
                == list(zip(route, route[1:])), f'{identifier} has an unexpected physical route')
        require(all(a['delivery_bay'] == b['pickup_bay'] and float(a['delivered_s']) <= float(b['picked_s'])
                    for a, b in zip(legs, legs[1:])), f'{identifier} changed station without transport')
        history = product['history']
        starts = [e for e in history if e['event'] == 'processing_started']
        finishes = [e for e in history if e['event'] == 'processing_finished']
        require([e['station'] for e in starts] == [r['delivery_bay'] for r in legs[:-1]],
                f'{identifier} missing processing stages')
        require(len(starts) == len(finishes), f'{identifier} unfinished processing')
        require(history[0]['event'] == 'created', f'{identifier} missing creation event')
        require([e['sim_time_s'] for e in history if e['event'] == 'picked_up']
                == [float(row['picked_s']) for row in legs], f'{identifier} inconsistent pickup history')
        for start, finish, incoming, outgoing in zip(starts, finishes, legs, legs[1:]):
            area = start['station'].rsplit('_', 1)[0].lower()
            require(start['station'] == finish['station'] and
                    start['sim_time_s'] == float(incoming['delivered_s']) and
                    start['duration_s'] == catalogue[variant][area] and
                    start['sim_time_s'] + start['duration_s'] == finish['finish_due_s'] and
                    finish['finish_due_s'] <= finish['sim_time_s'] <= float(outgoing['picked_s']),
                    f'{identifier} incorrect processing timestamps')
            station_spans[start['station']].append((start['sim_time_s'], float(outgoing['picked_s'])))
            processing_spans.append((start['sim_time_s'], finish['finish_due_s'], identifier))
        decisions = [(e['after_rework'], e['next_area']) for e in history if e['event'] == 'quality_decision']
        expected = [(False, 'Rework'), (True, 'Dispatch')] if outcome == 'REWORK' else [(False, route[-1])]
        require(decisions == expected, f'{identifier} incorrect Quality outcomes')
        require(history[-1]['event'] == 'terminal_delivery' and
                history[-1]['sim_time_s'] == float(legs[-1]['delivered_s']), f'{identifier} premature terminal state')
    require(rejected == summary['products_rejected'] and len(products) - rejected == summary['products_dispatched'],
            'Terminal outcome counts mismatch')
    for station, spans in station_spans.items():
        ordered = sorted(spans)
        require(all(end <= start for (_, end), (start, _) in zip(ordered, ordered[1:])),
                f'{station} occupied by multiple products')
    if overlapping_processing:
        require(any(max(a, c) < min(b, d) and product != other
                    for i, (a, b, product) in enumerate(processing_spans)
                    for c, d, other in processing_spans[i + 1:]),
                'No overlapping processing of different products')


def validate_wp08(summary):
    """Check fleet, movement and contact evidence for an accepted WP08 run."""
    health = summary.get('fleet_startup', {})
    require(summary['agvs'] == 5 and set(health) == set(summary['robots']),
            'Expected five initialized AGVs')
    for name, checks in health.items():
        require(checks.get('controller', '').endswith('::RegulatedPurePursuitController'),
                f'{name} RPP controller was not verified')
        require(checks.get('navigate_to_pose_available') and
                checks.get('lifecycle', {}).get('collision_monitor') == State.PRIMARY_STATE_ACTIVE,
                f'{name} navigation or Collision Monitor startup was not verified')
        require(summary['agv_metrics'][name]['completed_tasks'] > 0,
                f'{name} did not complete any transport')
    require(summary.get('navigation_concurrency', {}).get('peak_observed_moving', 0) >= 2,
            'No simultaneous odometry-observed motion')
    access = summary.get('corridor_access')
    require(access and not access['claims'] and not access['waiting'],
            'Corridor permissions were missing or did not drain')
    require(not summary.get('protected_approaches') and
            not summary.get('traffic_coordination', {}).get('active_holding_claims'),
            'Approach or holding claims did not drain')
    safety = summary['safety_metrics']
    require(safety.get('physical_contact_coverage_verified') and safety['physical_contact_count'] == 0,
            'Physical-contact coverage was missing or non-ground contacts were recorded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--test-sequence', type=parse_test_sequence, default=SCENARIO)
    parser.add_argument('--products', type=int, required=True, help='Expected number of terminal products')
    parser.add_argument('--concurrent', action='store_true', help='Require two distinct AGVs to carry overlapping work')
    parser.add_argument('--wp08', action='store_true',
                        help='Verify five RPP AGVs, simultaneous measured motion, corridor drainage and contact coverage')
    parser.add_argument('--overlapping-processing', action='store_true',
                        help='Require simultaneous processing of different products')
    args = parser.parse_args()
    tasks = args.summary.with_name(args.summary.name.removesuffix('_summary.json') + '_tasks.csv')
    with tasks.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(args.summary.read_text())
    require(args.products > 0 and summary['products_created'] == args.products,
            'Run produced a different number of products than expected')
    validate(summary, rows, args.test_sequence, concurrent=args.concurrent or args.wp08,
             overlapping_processing=args.overlapping_processing)
    if args.wp08:
        validate_wp08(summary)
    print(f"[PASS] {summary['products_terminal']} terminal products and {len(rows)} physical transport legs")


if __name__ == '__main__':
    main()
