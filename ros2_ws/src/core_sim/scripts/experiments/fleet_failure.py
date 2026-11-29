"""Run the 60 matched WP03+ XL fleet-failure experiments and export every attempted run."""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from csa2d.cli import parse_config
from csa2d.engine import Simulation
from csa2d.metrics import export

PLANNERS = ('dijkstra_ca', 'aco_2b')
ALLOCATORS = ('core_fifo', 'rolling_horizon')
FLEETS = {'normal': 15, 'reduced': 10, 'stress': 15}
FAILURE_AT = 600.0
WINDOW = 1800.0


def run_case(output, planner, allocator, seed, scenario):
    args = ['--layout', 'wp03_plus_xl', '--agvs', str(FLEETS[scenario]), '--planner', planner,
            '--allocator', allocator, '--seed', str(seed), '--arrival-mode', 'dynamic',
            '--demand-arrivals', 'poisson', '--production-duration', str(WINDOW),
            '--lcr-policy', 'v6', '--cm-forward-polygon', '--final-return-home']
    if scenario == 'stress':
        args += ['--stress-test-at', str(FAILURE_AT), '--stress-test-seed', str(seed)]
    _, cfg, _ = parse_config(args)
    sim = Simulation(cfg)
    try:
        sim.run()
    except Exception as exc:
        sim.abort(f'{type(exc).__name__}: {exc}')
    directory = output / planner / allocator / str(seed) / scenario
    result = export(sim, directory)
    fault = result.get('fleet_failure', {})
    park, traffic = result['final_parking'], result['traffic']
    done = sim.completed_at
    before = sum(t < FAILURE_AT for t in done.values())
    after = {p: t for p, t in done.items() if t >= FAILURE_AT}
    after_window = sum(t <= WINDOW for t in after.values())
    leads = [t - sim.created_at[p] for p, t in after.items()]
    post_wall = min(WINDOW, sim.t) - FAILURE_AT
    row = {
        'planner': planner, 'allocator': allocator, 'seed': seed, 'scenario': scenario,
        'outcome': sim.outcome, 'reason': sim.reason, 'sim_s': sim.t, 'wall_s': round(sim.wall_elapsed, 2),
        'before_count': before, 'after_count_in_window': after_window, 'after_count_incl_drain': len(after),
        'before_per_h': before * 3600 / min(FAILURE_AT, sim.t) if sim.t else None,
        'after_per_h': after_window * 3600 / post_wall if post_wall > 0 else None,
        'post_cycle_mean_s': sum(leads) / len(leads) if leads else None,
        'first_terminal_delay_s': min(after.values()) - FAILURE_AT if after else None,
        'first_reassignment_delay_s': fault.get('first_reassignment_delay_s'),
        'recoverable': len(fault.get('recoverable_tasks', ())), 'reassigned': len(fault.get('reassigned_tasks', ())),
        'stranded': len(fault.get('stranded_products', ())), 'inaccessible': len(fault.get('inaccessible_resources', ())),
        'route_replans': result['traffic']['route_changes'], 'post_failure_route_replans': fault.get('post_failure_route_replans'),
        'lcr_waiting_s': traffic['held_time_s'], 'cm_stop_episodes': traffic['congestion']['cm_stop_episodes'],
        'robot_contacts': traffic['collision_count'], 'static_contacts': traffic['static_contact_count'],
        'near_misses': traffic['near_miss_count'], 'unresolved': len(traffic['unresolved']),
        'parked': park['parked_agvs'], 'parking_required': park['required_agvs'], 'offline': fault.get('offline_agvs', 0),
        'offline_ids': ' '.join(fault.get('robots', ())), 'out_dir': str(directory.relative_to(output)),
    }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--planners', nargs='+', choices=PLANNERS, default=PLANNERS)
    parser.add_argument('--allocators', nargs='+', choices=ALLOCATORS, default=ALLOCATORS)
    parser.add_argument('--scenarios', nargs='+', choices=tuple(FLEETS), default=tuple(FLEETS))
    parser.add_argument('--resume', action='store_true', help='keep finished cases in this output directory')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configurations = list(itertools.product(args.planners, args.allocators, args.seeds, args.scenarios))
    start = time.monotonic()
    rows = []
    report = args.out_dir / 'matrix.csv'
    if args.resume and report.exists():
        with report.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        finished = {(r['planner'], r['allocator'], int(r['seed']), r['scenario']) for r in rows}
        configurations = [case for case in configurations if case not in finished]
    total = len(rows) + len(configurations)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context('spawn')) as pool:
        futures = {pool.submit(run_case, args.out_dir, *case): case for case in configurations}
        for future in as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = dict(zip(('planner', 'allocator', 'seed', 'scenario'), case))
                row.update(outcome='harness_error', reason=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            cols = list(dict.fromkeys(k for record in rows for k in record))
            pending_report = report.with_suffix('.tmp')
            with pending_report.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=cols)
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda r: (r['planner'], r['allocator'], int(r['seed']), r['scenario'])))
            pending_report.replace(report)
            print(f'[{len(rows)}/{total}] {case} {row["outcome"]} ({time.monotonic()-start:.0f} s)',
                  flush=True)


if __name__ == '__main__':
    main()
