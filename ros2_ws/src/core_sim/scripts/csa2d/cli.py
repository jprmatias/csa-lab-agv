"""Shared configuration and result reporting for the two simulator entry points."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from production import distribution

from .allocation import ALLOCATORS
from .continuous import ARRIVAL_MODES, DEMAND_ARRIVALS, DemandProfile
from .engine import LCR_POLICIES, SCENARIO, SimConfig, Simulation
from .metrics import export, summarise
from .routing import PLANNERS

EXIT_CODES = {'completed': 0, 'window_closed': 0, 'timeout': 3, 'resource_stall': 4, 'deadlock': 5,
              'unrecoverable': 6, 'collision': 7, 'parking_failed': 8, 'parking_timeout': 9, 'degraded': 10, 'interrupted': 130}


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('expected a positive finite number')
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('expected a nonnegative finite number')
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


CONTINUOUS_FLAGS = (('production_duration', '--production-duration'), ('arrival_mode', '--arrival-mode'),
                    ('arrival_interval', '--arrival-interval'), ('arrival_rate', '--arrival-rate'),
                    ('arrival_seed', '--arrival-seed'),
                    ('drain_after_arrivals', '--drain-after-arrivals'), ('max_drain_time', '--max-drain-time'),
                    ('demand_profile', '--demand-profile'), ('demand_arrivals', '--demand-arrivals'))
FIXED_FLAGS = (('products', '--products'), ('interval', '--interval'), ('arrival_jitter', '--arrival-jitter'))


def _resolve_production(parser, args):
    """Fixed-product vs time-based continuous production; incompatible settings are rejected explicitly."""
    values = vars(args)
    kind = values.pop('production_kind')
    rate = values.pop('arrival_rate')
    continuous = kind == 'continuous' or (kind is None and args.arrival_mode is not None)
    given = [flag for key, flag in CONTINUOUS_FLAGS if (rate if key == 'arrival_rate' else values[key]) is not None]
    if not continuous:
        if given:
            parser.error(f'{", ".join(given)} require continuous production (--production-mode continuous '
                         f'or --arrival-mode)')
        for key, _ in CONTINUOUS_FLAGS:
            values.pop(key, None)
        args.products = 5 if args.products is None else args.products
        args.interval = 10.0 if args.interval is None else args.interval
        args.arrival_jitter = 0.0 if args.arrival_jitter is None else args.arrival_jitter
        args.max_time = 7200.0 if args.max_time is None else args.max_time
        return
    fixed = [flag for key, flag in FIXED_FLAGS if values[key] is not None]
    if fixed:
        parser.error(f'{", ".join(fixed)} define the fixed-product workload; in continuous production the arrival '
                     f'process sets the number of products (use --production-duration and --arrival-*)')
    for key, _ in FIXED_FLAGS:
        values.pop(key)
    mode = args.arrival_mode = args.arrival_mode or 'periodic'
    if mode != 'dynamic':
        for key, flag in (('demand_profile', '--demand-profile'), ('demand_arrivals', '--demand-arrivals')):
            if values[key] is not None:
                parser.error(f'{flag} applies to --arrival-mode dynamic only')
        values['demand_profile'] = None
        values['demand_arrivals'] = 'deterministic'
    if mode == 'dynamic':
        if args.arrival_interval is not None or rate is not None:
            parser.error('--arrival-interval / --arrival-rate do not apply to --arrival-mode dynamic '
                         '(the demand profile sets the rate of each phase)')
        try:
            profile = DemandProfile.parse('default' if args.demand_profile is None else args.demand_profile)
        except (OSError, ValueError) as exc:
            parser.error(f'--demand-profile: {exc}')
        if args.production_duration is None:
            args.production_duration = profile.total_s
        elif abs(args.production_duration - profile.total_s) > 1e-6:
            parser.error(f'--production-duration {args.production_duration:g} s does not match the demand profile '
                         f'({profile.total_s:g} s = sum of the phase durations); omit it or change the phases')
        args.demand_profile = profile.as_tuple()
        args.demand_arrivals = args.demand_arrivals or 'deterministic'
        args.arrival_interval = 0.0
    elif args.production_duration is None:
        parser.error('continuous production requires --production-duration SECONDS (the arrival window)')
    if mode in ('saturated', 'dynamic'):
        if mode == 'saturated' and (args.arrival_interval is not None or rate is not None):
            parser.error('--arrival-interval / --arrival-rate do not apply to --arrival-mode saturated '
                         '(the Warehouse is kept stocked: every pickup is replaced at once)')
        args.arrival_interval = 0.0
    else:
        if args.arrival_interval is not None and rate is not None:
            parser.error('--arrival-interval and --arrival-rate are mutually exclusive')
        if args.arrival_interval is None and rate is None:
            parser.error(f'--arrival-mode {mode} requires --arrival-interval SECONDS or --arrival-rate ORDERS_PER_HOUR')
        args.arrival_interval = args.arrival_interval if rate is None else 3600.0 / rate
    drain = args.drain_after_arrivals = True if args.drain_after_arrivals is None else args.drain_after_arrivals
    if not drain:
        if args.max_drain_time is not None:
            parser.error('--max-drain-time requires the drain (remove --no-drain-after-arrivals)')
        if args.final_return_home:
            parser.error('--final-return-home requires the drain (remove --no-drain-after-arrivals)')
        args.max_drain_time = 0.0
    elif args.max_drain_time is None:
        args.max_drain_time = 1800.0
    if args.max_time is None:     # the drain budget, not the global limit, ends a slow drain
        args.max_time = args.production_duration + ((args.max_drain_time or 7200.0) if drain else 0.0) + 60.0
    elif args.max_time <= args.production_duration:
        parser.error('--max-time must exceed --production-duration')


def parse_config(argv=None, *, gui=False):
    parser = argparse.ArgumentParser(description=f'Run the CSA 2D factory simulator ({"GUI" if gui else "headless"}).')
    if gui:
        parser.add_argument('--ui-scale', type=int, choices=(100, 115, 130, 150), default=100,
                            help='dashboard scale in percent')
        parser.add_argument('--execution', choices=('sync', 'process'), default='sync',
                            help='run on the GUI thread or in an isolated simulation process')
    parser.add_argument('--layout', choices=('wp03', 'wp03_plus', 'wp03_plus_xl'),
                        default='wp03_plus_xl' if gui else 'wp03_plus',
                        help='wp03 (8 Homes), wp03_plus (16 Homes, up to 15 AGVs + 1 spare), wp03_plus_xl (WP03+ '
                             'with 30 Homes: fleet scalability 5 / 15 / 20 / 25 / 30)')
    parser.add_argument('--agvs', type=int, choices=range(1, 31), default=15 if gui else 5, metavar='1..30',
                        help='fleet size; at most one AGV per spawn/Home of the layout (8 / 16 / 30)')
    parser.add_argument('--products', type=int, default=None, help='fixed-product workload size (default 5)')
    parser.add_argument('--planner', '--routing', choices=PLANNERS, default='dijkstra')
    parser.add_argument('--planner-param', action='append', default=[], metavar='KEY=VALUE',
                        help='traffic planner parameter (dijkstra_ca, aco_2b), repeatable; e.g. n_ants=8, joint=false')
    parser.add_argument('--route-cost', choices=('distance', 'time'), default='distance')
    parser.add_argument('--allocator', '--allocation', choices=ALLOCATORS, default='core_fifo')
    parser.add_argument('--allocator-param', action='append', default=[], metavar='KEY=VALUE',
                        help='allocation policy parameter (rolling_horizon), repeatable; e.g. horizon_s=300')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stress-test-at', type=nonnegative, metavar='SECONDS',
                        help='shut down five AGVs at the first step at or after this time (15 AGVs only)')
    parser.add_argument('--stress-test-seed', type=int, help='dedicated AGV selection seed (defaults to --seed)')
    parser.add_argument('--max-time', type=positive, default=None, metavar='SECONDS',
                        help='simulated-time hard stop (default 7200; continuous: window + drain budget + 60)')
    parser.add_argument('--dt', type=positive, default=0.05, metavar='SECONDS')
    parser.add_argument('--interval', type=positive, default=None, metavar='SECONDS',
                        help='fixed-product mode: time between admissions (default 10)')
    parser.add_argument('--arrival-jitter', type=float, default=None, metavar='SECONDS',
                        help='fixed-product mode: seeded +/- variation in the generation interval')
    cont = parser.add_argument_group('time-based continuous production')
    cont.add_argument('--production-mode', dest='production_kind', choices=('fixed', 'continuous'), default=None,
                      help='fixed: --products workload (default); continuous: orders arrive during a time window')
    cont.add_argument('--production-duration', type=positive, default=None, metavar='SECONDS',
                      help='arrival window in simulated seconds (required in continuous mode)')
    cont.add_argument('--arrival-mode', choices=ARRIVAL_MODES, default=None,
                      help='periodic: fixed interval; stochastic: seeded Poisson process; saturated: every '
                           'Warehouse bay always stocked, restocked at each pickup; dynamic: piecewise demand '
                           'profile (normal / overload / recovery phases) (implies continuous mode)')
    cont.add_argument('--demand-profile', default=None, metavar='default|FILE.json|NAME:TYPE:DURATION_S:RATE_PER_H,...',
                      help='dynamic demand phases (default: 5-phase 1800 s profile); the window is their total')
    cont.add_argument('--demand-arrivals', choices=DEMAND_ARRIVALS, default=None,
                      help='dynamic: deterministic arrivals at Lambda(t) = k (default) or a seeded '
                           'non-homogeneous Poisson process')
    cont.add_argument('--arrival-interval', type=positive, default=None, metavar='SECONDS',
                      help='periodic spacing, or stochastic mean inter-arrival time')
    cont.add_argument('--arrival-rate', type=positive, default=None, metavar='ORDERS_PER_HOUR',
                      help='alternative to --arrival-interval (interval = 3600 / rate)')
    cont.add_argument('--arrival-seed', type=int, default=None,
                      help='seed of the dedicated arrival streams (default: --seed)')
    cont.add_argument('--drain-after-arrivals', action=argparse.BooleanOptionalAction, default=None,
                      help='after the window, finish admitted and queued work (default on)')
    cont.add_argument('--max-drain-time', type=nonnegative, default=None, metavar='SECONDS',
                      help='drain budget after the window end (default 1800; 0 = bounded by --max-time only)')
    parser.add_argument('--max-in-system', type=positive_int, default=25, metavar='COUNT',
                        help='Factory Core WIP admission limit (run_factory_v2 default 25)')
    parser.add_argument('--product-distribution', type=distribution, metavar='A:WEIGHT,B:WEIGHT,...',
                        help='seeded variant weights using the standard quality outcomes')
    parser.add_argument('--shuffle-spawns', action='store_true', help='seeded selection and ordering of spawn poses')
    parser.add_argument('--park-arrival-check', choices=('auto', 'at_rest', 'pose'), default='auto',
                        help="Final Return-to-Home arrival check: 'at_rest' also requires zero speed in the arrival step "
                             "(historical; spuriously fails when a route ends at approach speed), 'pose' checks position "
                             "and heading (the robot stops in the next step); 'auto' = the layout manifest (pose on "
                             "wp03_plus_xl, at_rest otherwise)")
    parser.add_argument('--detour-check', choices=('auto', 'samples', 'segments'), default='auto',
                        help="local detour validity: 'samples' checks map clearance at the 0.1 m path samples only "
                             "(historical; a short lateral ramp can cut a corner), 'segments' also checks every detour "
                             "segment continuously; 'auto' = the layout manifest (segments on wp03_plus_xl)")
    parser.add_argument('--spawn-pool', choices=('all', 'fleet'), default='all',
                        help="with --shuffle-spawns: 'all' samples from every spawn (historical); 'fleet' permutes the "
                             'AGV ids over Home_01..Home_N only (same occupied Homes for every seed)')
    parser.add_argument('--scenario-events', type=Path, metavar='JSON', help='scheduled orders, priorities and processing-station availability')
    parser.add_argument('--planning-period', type=float, default=0, metavar='SECONDS')
    parser.add_argument('--max-moving', type=int, default=0, metavar='COUNT', help='0 uses the full fleet')
    parser.add_argument('--docking', '--docking-mode', dest='docking_mode', choices=('physical', 'simplified'),
                        default='physical')
    parser.add_argument('--parking', '--park-policy', dest='park_policy', choices=('terminal', 'all', 'none'),
                        default='terminal')
    parser.add_argument('--final-return-home', '--final-parking', action=argparse.BooleanOptionalAction,
                        default=False, help='return the fleet to Home positions after production (WP03+ / WP03+ XL)')
    parser.add_argument('--final-parking-timeout', type=positive, default=900, metavar='SECONDS',
                        help='simulated-time budget after production closes (default: 900)')
    parser.add_argument('--f3', dest='lcr_f3', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--lcr-policy', choices=tuple(LCR_POLICIES), default='original',
                        help="LCR reliability policy: 'original' = historical behaviour (reproduces all traces), "
                             "'v2' = reliability fixes (docs/csa2d/CSA_LCR_RELIABILITY_OPTIMIZATION_REPORT.md)")
    parser.add_argument('--lcr-held-obstacle', action=argparse.BooleanOptionalAction, default=None,
                        help='override H1 of the policy: FREE robots stop before a held robot they cannot pass')
    parser.add_argument('--escape-path-check', action=argparse.BooleanOptionalAction, default=None,
                        help="override E1 of the policy: a lock escape never moves into a goal robot's next path")
    parser.add_argument('--lcr-stalled-peer', action=argparse.BooleanOptionalAction, default=None,
                        help='override S2 of the policy: nobody yields to a FREE robot the Collision Monitor has kept '
                             'stopped for >= 20 s; it is treated as a static obstacle instead')
    parser.add_argument('--lcr-cm-clearance', action=argparse.BooleanOptionalAction, default=None,
                        help='override H1b of the policy: obstacle / escape checks keep the Collision Monitor stop '
                             'reach (0.68 m) instead of PHYS_CLEAR (0.60 m)')
    parser.add_argument('--skip-stuck-assign', action=argparse.BooleanOptionalAction, default=None,
                        help='override T1 of the policy: no new task for a robot whose last leg failed in place while '
                             'its blocking neighbour is still within 1 m')
    parser.add_argument('--lcr-aging-persist', action=argparse.BooleanOptionalAction, default=None,
                        help='override P1 of the policy: the LCR aging counter survives a goal change that only '
                             'retries the same navigation from the same place')
    parser.add_argument('--exit-reenter', action=argparse.BooleanOptionalAction, default=None,
                        help='override K3 of the policy: a robot stuck part-way out of its bay, whose exit is blocked by '
                             'a CM-locked robot, drives back into its bay before exiting again (needs --exit-gate)')
    parser.add_argument('--exit-gate', action=argparse.BooleanOptionalAction, default=None,
                        help='override K2 of the policy: a bay EXIT (BackUp) does not start while the emulated '
                             'Collision Monitor would stop it on its sweep')
    parser.add_argument('--cm-forward-polygon', action=argparse.BooleanOptionalAction, default=False,
                        help='D1, CSA 2D Collision Monitor emulation only (explicit opt-in, changes the emulated '
                             'safety model): add a straight_forward stop polygon mirroring straight_reverse, so '
                             'points only behind a robot do not stop a near-straight forward motion')
    parser.add_argument('--out-dir', type=Path, default=None if gui else Path('csa2d_results'))
    args = parser.parse_args(argv)
    if args.stress_test_at is not None and args.agvs != 15:
        parser.error('--stress-test-at requires exactly 15 AGVs')
    _resolve_production(parser, args)
    if getattr(args, 'products', 1) < 1:
        parser.error('--products must be at least 1')
    if args.dt > 0.05 or args.dt < 0.001:
        parser.error('--dt must be between 0.001 and 0.05 seconds')
    if 'interval' in vars(args) and not 0 <= args.arrival_jitter < args.interval:
        parser.error('--arrival-jitter must be nonnegative and smaller than --interval')
    if not math.isfinite(args.planning_period) or args.planning_period < 0:
        parser.error('--planning-period must be finite and nonnegative')
    if not 0 <= args.max_moving <= args.agvs:
        parser.error('--max-moving must be between 0 and the fleet size')
    if args.product_distribution and args.product_distribution.keys() - dict(SCENARIO).keys():
        parser.error('--product-distribution supports the baseline variants A, B, C and D')
    values = vars(args)
    if gui:
        parser.gui_options = {key: values.pop(key) for key in ('ui_scale', 'execution')}
    params = {}
    for item in values.pop('planner_param'):
        key, sep, value = item.partition('=')
        if not sep or not key:
            parser.error(f'--planner-param expects KEY=VALUE, got {item!r}')
        params[key.strip()] = value.strip()
    values['planner_params'] = params
    aparams = {}
    for item in values.pop('allocator_param'):
        key, sep, value = item.partition('=')
        if not sep or not key:
            parser.error(f'--allocator-param expects KEY=VALUE, got {item!r}')
        aparams[key.strip()] = value.strip()
    if aparams and args.allocator != 'rolling_horizon':
        parser.error('--allocator-param requires --allocator rolling_horizon')
    values['allocator_params'] = aparams
    out_dir = values.pop('out_dir')
    event_path = values.pop('scenario_events')
    if event_path is not None:
        try:
            values['scenario_events'] = json.loads(event_path.read_text())
        except (OSError, ValueError) as exc:
            parser.error(f'{event_path}: {exc}')
    return parser, SimConfig(**values, stop_on_collision=True), out_dir


def finish(sim, out_dir):
    summary = export(sim, out_dir) if out_dir is not None else summarise(sim)
    prod, traffic = summary['production'], summary['traffic']
    outcome = summary['run']['outcome']
    speed = summary['performance']['sim_to_wall_ratio']
    print(f'{outcome.upper()} | {sim.layout.name} | {len(sim.agvs)} AGVs | '
          f'{sim.planner.name} / {sim.allocator.name} | seed {sim.cfg.seed}')
    print(f'Products {prod["terminal"]}/{prod["generated"]} terminal '
          f'({prod["completed"]} dispatched, {prod["rejected"]} rejected) | '
          f'tasks {prod["tasks_completed"]}/{prod["tasks"]}')
    print(f'Simulated {sim.t:.2f} s | engine wall {sim.wall_elapsed:.3f} s | '
          f'{speed or 0:.2f}x | collisions {traffic["collision_count"]} | '
          f'map contacts {traffic["static_contact_count"]} | near misses {traffic["near_miss_count"]} | unresolved {len(traffic["unresolved"])}')
    failure = summary.get('fleet_failure')
    if failure is not None:
        print(f'Fleet failure at {failure["time_s"]:g} s (seed {failure["seed"]}) | '
              f'{failure["operational_agvs"]} operational | {failure["offline_agvs"]} offline | '
              f'{len(failure["stranded_products"])} stranded | '
              f'{len(failure["reassigned_tasks"])}/{len(failure["recoverable_tasks"])} recoverable tasks reassigned')
    parking = summary['final_parking']
    if parking['started_s'] is not None:
        makespan = prod['makespan_s']
        duration = parking['duration_s']
        shutdown = parking['fleet_shutdown_time_s']
        if prod.get('stranded'):
            print(f'Recoverable work drained at {parking["started_s"]:.2f} s')
        else:
            print(f'Production makespan {makespan:.2f} s' if makespan is not None else 'Production completed')
        print(f'Parked {parking["parked_agvs"]}/{parking["required_agvs"]} AGVs | '
              + (f'final parking {duration:.2f} s | fleet shutdown {shutdown:.2f} s' if shutdown is not None
                 else f'parking elapsed {parking["elapsed_s"]:.2f} s'))
    cp = summary.get('continuous')
    if cp is not None:
        arr, cnt, win, drain = cp['arrival'], cp['counts'], cp['window'], cp['drain']
        if arr['rate_per_h']:
            rate = f'{arr["rate_per_h"]:.1f}/h'
        elif arr['mode'] == 'dynamic':
            dd = cp['dynamic_demand']
            rate = (f'{len(dd["profile"])} demand phases, {dd["arrivals"]}, {arr["orders_planned"]} orders planned, '
                    f'{arr["restocks"]} Warehouse restocks')
        else:
            rate = (f'{arr["warehouse_bays"]} Warehouse bays stocked, {arr["restocks"]} restocks, '
                    f'{arr["stock_retired_at_cutoff"]} unused stock retired')
        print(f'Continuous {arr["mode"]} ({rate}) | window {arr["production_duration_s"]:g} s | phase {cp["phase"]}')
        print(f'Orders {cnt["orders_generated"]} generated | {cnt["orders_waiting_admission"]} waiting admission | '
              f'{cnt["products_admitted"]} admitted | {cnt["products_in_progress"]} in progress | '
              f'{cnt["completed"]} dispatched, {cnt["rejected"]} rejected | {cnt["unfinished"]} unfinished')
        cut = cp['cutoff'] or {}
        print(f'Window throughput {win["throughput_per_h"] or 0:.1f}/h terminal ({win["terminal_in_window"]} in window)'
              f' | cutoff backlog {cut.get("orders_waiting_admission", 0) + cut.get("at_warehouse", 0)} at Warehouse/queue,'
              f' {cut.get("products_in_progress", 0)} in progress')
        if drain['enabled']:
            dur = drain['duration_s']
            print(f'Drain {drain["status"]}' + (f' | drain {dur:.2f} s | all work done {cp["total_time_to_complete_s"]:.2f} s'
                                                 if dur is not None else ''))
        if arr['mode'] == 'dynamic':
            for ph in cp['dynamic_demand']['phases']:
                rec = ph['recovery']
                print(f'  {ph["name"]:<18} {ph["type"]:<9} {ph["start_s"]:6.0f}-{ph["end_s"]:<6.0f} demand '
                      f'{ph["rate_per_h"]:5.0f}/h | arrived {ph["orders_arrived"]:3d} | throughput '
                      f'{ph["throughput_per_h"] or 0:5.1f}/h | backlog {ph["order_backlog_start"]}->'
                      f'{ph["order_backlog_end"]} (max {ph["order_backlog_max"]})'
                      + (f' | recovery {rec["status"]}' + (f' {rec["recovery_time_s"]:.0f} s'
                                                          if rec['recovery_time_s'] is not None else '')
                         if rec else ''))
        parking = summary['final_parking']
        if cp['phase'] in ('fleet_parked', 'production_completed') or sim.status == 'failed':
            print(f'All products completed: {"yes" if cnt["unfinished"] == 0 and sim.status != "failed" else "no"}'
                  + (f' | all AGVs parked: {"yes" if parking["parked_agvs"] == parking["required_agvs"] else "no"}'
                     if parking['started_s'] is not None else ''))
        if cp['failure']:
            print(f'Failure cause: {cp["failure"]["likely_cause"]}')
    if sim.reason not in ('production_finished', 'fleet_parked'):
        print(sim.reason)
    if out_dir is not None:
        print(f'Results {out_dir.resolve()}')
    return EXIT_CODES[outcome]


def main(argv=None):
    parser, cfg, out_dir = parse_config(argv)
    try:
        sim = Simulation(cfg)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        sim.run()
    except KeyboardInterrupt:
        sim.abort('interrupted', outcome='interrupted')
    except Exception as exc:
        sim.abort(f'{type(exc).__name__}: {exc}')
    try:
        return finish(sim, out_dir)
    except OSError as exc:
        parser.exit(6, f'Could not write results: {exc}\n')
