"""Metrics of one CSA 2D run: production, robots, traffic, algorithms, performance. JSON + CSV export."""
from __future__ import annotations

import csv
import json
import resource
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from experiment_metrics import stats  # reused summary helper (count/mean/median/min/max)

TIME_CATEGORIES = ('idle', 'task_wait', 'travel', 'docking', 'held', 'retreat', 'cm_stop', 'start', 'blocked',
                   'retry', 'unresolved')


class Metrics:
    def __init__(self, agv_names):
        self.robot_time = {n: Counter() for n in agv_names}
        self.cm_episodes = {n: Counter() for n in agv_names}
        self.cm_time = {n: Counter() for n in agv_names}
        self.planner_calls = []          # dicts: agv, purpose, planner, compute_s, cost, status, length_m
        self.alloc_calls = []            # dicts: trigger, compute_s, decisions, committed, rejected
        self.legs = []                   # dicts: agv, task, leg, t_start, eta, t_arrive, est_s, actual_s, length
        self.route_changes = Counter()
        self.detours = Counter()
        self.costmap_replans = Counter()
        self.recoveries = Counter()
        self.requeued = Counter()
        self.escapes = Counter()
        self.escape_rejects = Counter()  # E1: escape candidates rejected because they enter a goal robot's next path
        self.exit_gate_waits = Counter() # K2: bay EXIT starts deferred (episodes)
        self.exit_gate_s = Counter()     # K2: time spent deferred inside the bay
        self.exit_gate_max_s = 0.0
        self.reentries = Counter()       # K3: bay re-entries after a blocked exit
        self.retries = Counter()
        self.corridor_multi_s = 0.0      # sim s with >= 2 AGVs on the same corridor
        self.corridor_peak = Counter()   # corridor -> max simultaneous AGVs
        self.edge_traversals = []        # (agv, edge_id, t_in, t_out)
        self.perf = Counter()            # wall seconds per subsystem
        self.station_busy = Counter()    # station -> sim s PROCESSING
        self.loaded_m = Counter()        # agv -> odometry while carrying a product (task IN_TRANSIT)
        self.max_standstill = Counter()  # agv -> longest continuous standstill with an active navigation goal (s)
        self._edge_entries = {}

    def observe_corridors(self, t, dt, agvs, graph):
        load = Counter()
        for n, a in agvs.items():
            edge = a.edge_id if a.phase == 'ROUTE' and a.goal_active else None
            previous = self._edge_entries.get(n)
            if previous is not None and previous[0] != edge:
                self.edge_traversals.append((n, previous[0], previous[1], t))
                del self._edge_entries[n]
            if edge is not None:
                if n not in self._edge_entries:
                    self._edge_entries[n] = (edge, t)
                load[graph.edges[graph.edge_index[edge]].meta.get('corridor')] += 1
        if any(v >= 2 for v in load.values()):
            self.corridor_multi_s += dt
        for c, v in load.items():
            if v > self.corridor_peak[c]:
                self.corridor_peak[c] = v


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(x, n)


def _fleet(sim, robots):
    """Fleet totals from the per-robot records (no new measurement)."""
    if not robots:
        return {}
    tasks = [r['tasks_completed'] for r in robots.values()]
    worst = max(robots, key=lambda n: (robots[n]['longest_standstill_s'] or 0.0, n))
    tot = lambda k: _r(sum(r[k] or 0.0 for r in robots.values()), 2)
    return {'agvs': len(robots), 'distance_m': tot('distance_m'), 'loaded_distance_m': tot('loaded_distance_m'),
            'empty_distance_m': tot('empty_distance_m'),
            'tasks_completed': {'total': sum(tasks), 'mean': _r(mean(tasks), 3), 'min': min(tasks), 'max': max(tasks),
                                'agvs_without_tasks': sum(t == 0 for t in tasks)},
            'idle_s': _r(sum(r['time_s']['idle'] for r in robots.values()), 2),
            'lcr_held_s': _r(sum(r['time_s']['held'] + r['time_s']['retreat'] for r in robots.values()), 2),
            'cm_stop_s': _r(sum(r['time_s']['cm_stop'] for r in robots.values()), 2),
            'longest_standstill_s': robots[worst]['longest_standstill_s'], 'longest_standstill_agv': worst,
            'standstill_definition': 'longest continuous interval with |v| <= 0.01 m/s and |w| <= 0.02 rad/s while '
                                     'the AGV has an active navigation goal'}


def summarise(sim) -> dict:
    m: Metrics = sim.metrics
    T = sim.t
    fac = sim.factory
    retired = sim.continuous.retired if sim.continuous is not None else ()   # saturated: unused Warehouse stock
    prods = [p for p in fac.products.values() if p.product_id not in retired]
    completed = [p for p in prods if p.state == 'COMPLETED']
    rejected = [p for p in prods if p.state == 'REJECTED']
    terminal = completed + rejected
    lead = [sim.completed_at[p.product_id] - sim.created_at[p.product_id] for p in terminal
            if p.product_id in sim.completed_at]
    makespan = max(sim.completed_at.values()) if sim.completed_at else None
    production_t = sim.production_completed_at if sim.production_completed_at is not None else T
    stations = {s: _r(m.station_busy[s] / production_t if production_t else 0.0) for s in sorted(fac.stations)}
    parking = sim.final_parking
    parked = parking.parked if parking else {}
    parked_at = parking.finished_at if parking else None
    parking_started = parking.started_at if parking else None
    robots = {}
    for n, a in sorted(sim.agvs.items()):
        tt = m.robot_time[n]
        busy = sum(v for k, v in tt.items() if k not in ('idle', 'offline'))
        robots[n] = {
            'distance_m': _r(a.body.odo), 'loaded_distance_m': _r(m.loaded_m[n]),
            'empty_distance_m': _r(a.body.odo - m.loaded_m[n]), 'tasks_completed': a.tasks_done,
            'longest_standstill_s': _r(m.max_standstill[n], 2),
            'time_s': {k: _r(tt.get(k, 0.0), 2) for k in TIME_CATEGORIES},
            'travel_s': _r(tt['travel'], 2), 'waiting_s': _r(tt['held'] + tt['cm_stop'] + tt['blocked'] + tt['start']
                                                             + tt['task_wait'] + tt['retreat'], 2),
            'docking_s': _r(tt['docking'], 2), 'idle_s': _r(tt['idle'], 2),
            'utilisation': _r(busy / T if T else 0.0), 'dock_entries': a.dock_entries, 'dock_exits': a.dock_exits,
            'retries': m.retries[n], 'route_changes': m.route_changes[n], 'detours': m.detours[n],
            'cm_episodes': dict(m.cm_episodes[n]), 'cm_time_s': {k: _r(v, 2) for k, v in m.cm_time[n].items()},
            'final_stage': a.stage, 'final_pose': [_r(a.body.x), _r(a.body.y), _r(a.body.yaw)],
        }
        if a.stage == 'OFFLINE':
            robots[n]['time_s']['offline'] = _r(tt['offline'], 2)
            robots[n]['shutdown'] = sim.fleet_failure.robots[n]
    arb = sim.lcr.arb.counts if sim.lcr else {}
    ev = sim.bus.counts
    lcr_events = Counter(e.data.get('event') for e in (sim.bus.log or []) if e.kind == 'lcr_event')
    held_total = sum(m.robot_time[n]['held'] + m.robot_time[n]['retreat'] for n in sim.agvs)
    plan_t = [c['compute_s'] for c in m.planner_calls]
    route_costs = [c['cost'] for c in m.planner_calls if c['status'] == 'ok']
    alloc_t = [c['compute_s'] for c in m.alloc_calls]
    leg_err = [l['actual_s'] - l['est_s'] for l in m.legs if l.get('actual_s') is not None]
    plan_err = [l['actual_s'] - l['planner_est_s'] for l in m.legs
                if l.get('actual_s') is not None and l.get('planner_est_s') is not None]
    perf_wall = sim.wall_elapsed
    out = {
        'run': {'status': sim.status, 'reason': sim.reason, 'outcome': sim.outcome, 'layout': sim.layout.name, 'agvs': len(sim.agvs),
                'planner': sim.planner.name, 'allocator': sim.allocator.name, 'seed': sim.cfg.seed,
                'docking_mode': sim.cfg.docking_mode, 'lcr': bool(sim.lcr), 'lcr_policy': sim.cfg.lcr_policy, 'lcr_features': dict(sim.pol), 'cm_emulation': sim.cfg.cm_emulation, 'cm_forward_polygon': sim.cfg.cm_forward_polygon,
                'dt_s': sim.cfg.dt, 'sim_time_s': _r(T, 3), 'steps': sim.k, 'config': sim.cfg.public(),
                'f3': bool(sim.lcr and sim.lcr.params.CYCLE_RESOLVE)},
        'production': {
            'base_generated': sim.generated_base, 'extra_orders_admitted': len(prods) - sim.generated_base,
            'generated': len(prods), 'completed': len(completed), 'rejected': len(rejected),
            'terminal': len(terminal), 'in_progress': len(prods) - len(terminal),
            'throughput_per_h': _r(len(terminal) / production_t * 3600 if production_t else 0.0, 2),
            'makespan_s': _r(makespan, 2) if sim.production_completed_at is not None else None,
            'lead_time_s': {k: _r(v, 2) for k, v in stats(lead).items()},
            'completion_times_s': {p: _r(sim.completed_at[p], 2) for p in sorted(sim.completed_at)},
            'tasks': len(sim.manager.tasks),
            'tasks_completed': sum(t.state == 'COMPLETED' for t in sim.manager.tasks.values()),
            'task_lead_time_s': {k: _r(v, 2) for k, v in stats(
                [d['delivery'] - d['created'] for d in sim.task_times.values() if 'delivery' in d]
            ).items()},
            'station_utilisation': stations,
            'products': {p.product_id: {'variant': p.variant, 'quality': p.quality_result, 'state': p.state,
                                        'created_s': _r(sim.created_at.get(p.product_id), 2),
                                        'finished_s': _r(sim.completed_at.get(p.product_id), 2),
                                        'reworked': p.reworked} for p in prods},
        },
        'final_parking': {
            'enabled': sim.cfg.final_return_home,
            'status': sim.parking_status,
            'parked_agvs': len(parked),
            'required_agvs': sum(a.stage != 'OFFLINE' for a in sim.agvs.values()) if sim.cfg.final_return_home else 0,
            'homes': parked,
            'production_completed_s': _r(sim.production_completed_at),
            'started_s': _r(parking_started),
            'duration_s': _r(parked_at - parking_started) if parked_at is not None else None,
            'elapsed_s': _r(T - parking_started) if parking_started is not None else None,
            'fleet_shutdown_time_s': _r(parked_at),
        },
        'robots': robots,
        'fleet': _fleet(sim, robots),
        'traffic': {
            'lcr_counts': dict(arb), 'lcr_events': dict(lcr_events),
            'conflicts': ev.get('conflict_detected', 0), 'yields': ev.get('yield_started', 0),
            'held_time_s': _r(held_total, 2),
            'deadlocks': {'joint_unresolved': lcr_events.get('joint_unresolved', 0),
                          'terminated': arb.get('terminated', 0), 'abs_timeout': lcr_events.get('abs_timeout', 0),
                          'gridlock_abort': sim.reason.startswith('gridlock') if sim.reason else False},
            'static_contact_count': len(sim.collisions.static_hits),
            'collisions': [list(c) for c in sim.collisions.collisions],
            'collision_count': len(sim.collisions.collisions),
            'collision_model': 'oriented physical hull (HullApproach - 0.02 m)',
            'near_miss_count': len(sim.collisions.near_misses),
            'near_misses': [list(c) for c in sim.collisions.near_misses],
            'static_contacts': [list(c) for c in sim.collisions.static_hits],
            'min_robot_gap_m': _r(sim.collisions.min_gap),
            'pair_time_below_phys_clear_s': _r(sim.collisions.near_s, 2),
            'congestion': {'corridor_multi_occupancy_s': _r(m.corridor_multi_s, 2),
                           'corridor_peak': dict(sorted(m.corridor_peak.items(), key=lambda kv: -kv[1])[:10]),
                           'cm_stop_episodes': sum(c.get('stop', 0) for c in m.cm_episodes.values()),
                           'cm_slow_episodes': sum(c.get('slow', 0) for c in m.cm_episodes.values()),
                           'cm_stop_time_s': _r(sum(c.get('stop', 0.0) for c in m.cm_time.values()), 2)},
            'route_changes': sum(m.route_changes.values()), 'detours': sum(m.detours.values()), 'costmap_replans': sum(m.costmap_replans.values()),
            'recovery_rounds': sum(m.recoveries.values()), 'requeued_tasks': sum(m.requeued.values()),
            'lock_escapes': sum(m.escapes.values()),
            'escape_rejects': sum(m.escape_rejects.values()),
            'exit_gate_waits': sum(m.exit_gate_waits.values()), 'exit_gate_s': _r(sum(m.exit_gate_s.values()), 1),
            'exit_gate_max_s': _r(m.exit_gate_max_s, 1), 'reentries': sum(m.reentries.values()),
            'retries': sum(m.retries.values()),
            'unresolved': [n for n, a in sim.agvs.items() if a.stage == 'UNRESOLVED'],
        },
        'algorithms': {
            'planner': {'name': sim.planner.name, 'calls': len(plan_t),
                        'compute_s': {k: _r(v, 6) for k, v in stats(plan_t).items()},
                        'total_compute_s': _r(sum(plan_t), 4),
                        'route_cost_mean': _r(mean(route_costs) if route_costs else None),
                        'by_purpose': dict(Counter(c['purpose'] for c in m.planner_calls)),
                        'failures': sum(c['status'] != 'ok' for c in m.planner_calls)},
            'coordination': sim.planner.stats() if callable(getattr(sim.planner, 'stats', None)) else None,
            'travel_estimate': {'legs': len(m.legs), 'arrivals': len(leg_err), 'actual_minus_estimated_s': {k: _r(v, 3) for k, v in stats(leg_err).items()},
                                'mean_abs_error_s': _r(mean(abs(x) for x in leg_err) if leg_err else None),
                                'planner_prediction': {
                                    'arrivals': len(plan_err),
                                    'actual_minus_predicted_s': {k: _r(v, 3) for k, v in stats(plan_err).items()},
                                    'mean_abs_error_s': _r(mean(abs(x) for x in plan_err) if plan_err else None)}},
            'replanning': {'route_changes': sum(m.route_changes.values()), 'retries': sum(m.retries.values())},
            'allocator': {'name': sim.allocator.name, 'calls': len(alloc_t),
                          'decisions': sum(c['decisions'] for c in m.alloc_calls),
                          'committed': sum(c['committed'] for c in m.alloc_calls),
                          'rejected': sum(c['rejected'] for c in m.alloc_calls),
                          'compute_s': {k: _r(v, 6) for k, v in stats(alloc_t).items()},
                          'total_compute_s': _r(sum(alloc_t), 4), 'queued_starts': sim.queued_starts,
                          'plan_updates': sum(c['updates'] for c in m.alloc_calls)},
            'allocation_policy': (sim.allocator.stats() if callable(getattr(sim.allocator, 'stats', None))
                                  else None),
            'lcr': {'ticks': sim.lcr.ticks if sim.lcr else 0,
                    'compute_s_total': _r(sim.lcr.compute_s, 4) if sim.lcr else 0.0},
        },
        'performance': {
            'wall_s': _r(perf_wall, 3), 'cpu_s': _r(sim.cpu_elapsed, 3), 'sim_s': _r(T, 2),
            'sim_to_wall_ratio': _r(T / perf_wall if perf_wall else None, 2),
            'peak_rss_mb': _r(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            'subsystem_wall_s': {k: _r(v, 4) for k, v in sorted(m.perf.items())},
        },
        'events': dict(sorted(ev.items())),
    }
    if sim.continuous is not None:            # time-based continuous production only (fixed mode: unchanged)
        from .continuous import summarise as continuous_summary
        out['continuous'] = continuous_summary(sim.continuous)
    if sim.fleet_failure is not None:
        out['fleet_failure'] = sim.stress_test_readout()
        stranded = len(sim.fleet_failure.stranded)
        out['production']['stranded'] = stranded
        out['production']['in_progress'] -= stranded
        out['production']['unfinished'] = len(prods) - len(terminal)
        if stranded:
            out['production']['makespan_s'] = None
            out['production']['last_terminal_s'] = _r(makespan, 2)
            out['production']['recoverable_drained_s'] = _r(sim.production_completed_at)
            out['final_parking']['production_completed_s'] = None
    return out


def export(sim, out_dir) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(sim)
    (out_dir / 'metrics.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
    with open(out_dir / 'robots.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['agv', 'distance_m', 'tasks', 'utilisation', 'travel_s', 'waiting_s', 'docking_s', 'idle_s',
                    'held_s', 'cm_stop_s', 'retries', 'route_changes', 'detours', 'final_stage'])
        for n, r in summary['robots'].items():
            w.writerow([n, r['distance_m'], r['tasks_completed'], r['utilisation'], r['travel_s'], r['waiting_s'],
                        r['docking_s'], r['idle_s'], r['time_s']['held'], r['time_s']['cm_stop'], r['retries'],
                        r['route_changes'], r['detours'], r['final_stage']])
    with open(out_dir / 'products.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['product', 'variant', 'quality', 'state', 'created_s', 'finished_s', 'lead_s', 'reworked'])
        for pid, p in summary['production']['products'].items():
            lead = (p['finished_s'] - p['created_s']) if p['finished_s'] is not None else ''
            w.writerow([pid, p['variant'], p['quality'], p['state'], p['created_s'], p['finished_s'], lead,
                        p['reworked']])
    with open(out_dir / 'tasks.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['task', 'product', 'pickup', 'destination', 'state', 'agv', 'created_s', 'assigned_s',
                    'pickup_s', 'delivery_s', 'pickup_bay', 'delivery_bay'])
        for tid, t in sim.manager.tasks.items():
            tt = sim.task_times.get(tid, {})
            w.writerow([tid, t.product_id, t.pickup, t.destination, t.state, t.agv_id, tt.get('created'),
                        tt.get('assigned'), tt.get('pickup'), tt.get('delivery'), tt.get('pickup_bay'),
                        tt.get('delivery_bay')])
    with open(out_dir / 'legs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        keys = ['agv', 'task', 'leg', 'purpose', 'planner', 't_start', 'eta', 't_end', 'outcome', 't_arrive', 'est_s', 'actual_s',
                'length_m']
        w.writerow(keys)
        for l in sim.metrics.legs:
            w.writerow([l.get(k) for k in keys])
    with open(out_dir / 'edges.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['agv', 'edge_id', 'entered_s', 'left_s'])
        w.writerows(sim.metrics.edge_traversals)
        w.writerows((agv, edge, entered, None) for agv, (edge, entered) in sim.metrics._edge_entries.items())
    with open(out_dir / 'planner.csv', 'w', newline='') as f:
        keys = ['t', 'agv', 'purpose', 'planner', 'start', 'goal', 'status',
                'compute_s', 'cost', 'cost_units', 'length_m']
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows([call.get(k) if k != 'cost' or call['status'] == 'ok' else None for k in keys]
                    for call in sim.metrics.planner_calls)
    rounds = getattr(sim.planner, 'rounds', None)
    if rounds:
        keys = sorted({k for r in rounds for k in r})
        with open(out_dir / 'coordination.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(keys)
            w.writerows([r.get(k) for k in keys] for r in rounds)
    steps = getattr(sim.allocator, 'steps', None)
    if steps:
        keys = list(steps[0])
        with open(out_dir / 'negotiation.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(keys)
            w.writerows([r.get(k) for k in keys] for r in steps)
    decisions = getattr(sim.allocator, 'decisions', None)
    if decisions:
        with open(out_dir / 'negotiation_decisions.jsonl', 'w') as f:
            for d in decisions:
                f.write(json.dumps(d, default=str) + '\n')
    if sim.continuous is not None:
        from .continuous import export_csv as continuous_csv
        continuous_csv(sim.continuous, out_dir)
    if sim.bus.log is not None:
        with open(out_dir / 'events.jsonl', 'w') as f:
            for e in sim.bus.log:
                f.write(json.dumps({'t': e.t, 'kind': e.kind, 'data': e.data}, default=str) + '\n')
    return summary
