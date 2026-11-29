#!/usr/bin/env python3
"""Per-run metrics of the final campaign (existing v6d1 runs + results/final_campaign/runs) -> rows.json / rows.csv.

Window = first 1800 s; drain = 1800 s -> production completed; parking afterwards. Fleet LCR seconds are split with the
event reconstruction below, rescaled per run to the recorded total (validated: |error| <= 1.6 %, see 'lcr_rec_err').
Tasks belong to the phase in which they are delivered, products to the one in which they become terminal.
"""
from __future__ import annotations
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import final_campaign as C

W, PRE, POST = 1800.0, 1.1, 0.4
OUTD = C.OUT.parents[1]
CONFIGS = ('fifo_dca', 'rh_dca', 'fifo_dcahm', 'rh_dcahm', 'fifo_aco2b', 'rh_aco2b', 'fifo_aco2c', 'rh_aco2c')


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def intervals(d, tend):
    op, iv, esc = {}, [], {}
    for line in open(d / 'events.jsonl'):
        if not any(k in line for k in ('"lcr_event"', '"retry"', '"unresolved"', 'ESCAPE', '"park_finished"',
                                       '"navigation_failed"', '"task_started"')):
            continue
        e = json.loads(line)
        t, k, x = e['t'], e['kind'], e['data']
        if k == 'lcr_event':
            ev, r = x.get('event'), x.get('robot')
            if ev == 'paused':
                op.setdefault(r, t - PRE)
            elif ev in ('resolved', 'joint_release', 'cycle_release') and r in op:
                iv.append((r, op.pop(r), t + POST))
            elif ev in ('goal_changed', 'goal_ended') and r in op:
                iv.append((r, op.pop(r), t))
            elif ev == 'lock_escape':
                if r in op:
                    iv.append((r, op.pop(r), t))
                esc[r] = t
        elif k in ('retry', 'unresolved', 'navigation_failed') or (k == 'park_finished' and x.get('failed')):
            if x.get('agv') in op:
                iv.append((x['agv'], op.pop(x['agv']), t))
        elif ((k == 'docking_finished' and x.get('maneuver') == 'ESCAPE') or k == 'task_started') and x['agv'] in esc:
            iv.append((x['agv'], esc.pop(x['agv']), t))
    iv += [(r, t0, tend) for r, t0 in (*op.items(), *esc.items())]
    out = {}
    for r, a, b in sorted(iv):
        merged, a = out.setdefault(r, []), max(a, 0)
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return out


def clip(iv, a, b):
    return sum(max(0, min(y, b) - max(x, a)) for L in iv.values() for x, y in L)


def one(job):
    mode, n, s, c = job
    d = C.run_dir(*job)
    if not (d / 'metrics.json').is_file():
        return None
    m = json.loads((d / 'metrics.json').read_text())
    k, r, tr, fl, alg, perf, park = (m['continuous'], m['run'], m['traffic'], m['fleet'], m['algorithms'],
                                     m['performance'], m['final_parking'])
    cnt, win, T = k['counts'], k['window'], r['sim_time_s']
    cols = k['samples_columns']
    sm = [x for x in k['samples'] if x[0] <= W]
    col = lambda q: [x[cols.index(q)] for x in sm]
    f = lambda v: float(v) if v not in ('', None) else None
    tasks = list(csv.DictReader(open(d / 'tasks.csv')))
    done = [f(t['delivery_s']) for t in tasks if t['state'] == 'COMPLETED' and t['delivery_s']]
    tw, td = sum(x <= W for x in done), sum(x > W for x in done)
    orders = [(f(o['admitted_s']), f(o['terminal_s'])) for o in csv.DictReader(open(d / 'orders.csv')) if o['terminal_s']]
    iv = intervals(d, T)
    raw, tot = clip(iv, 0, T), fl['lcr_held_s']
    sc = tot / raw if raw else 0.0
    ok = r['outcome'] == 'completed'
    D = park['production_completed_s'] if ok else T
    first_unres = next((json.loads(l)['t'] for l in open(d / 'events.jsonl') if '"kind": "unresolved"' in l), None)
    nav_fail = sum('"kind": "navigation_failed"' in l for l in open(d / 'events.jsonl'))
    # empty distance delivered inside the window: from legs (pickup legs that ended in the window), full run kept too
    co = alg.get('coordination') or {}
    te = alg.get('travel_estimate') or {}
    pp = te.get('planner_prediction') or {}
    src = co.get('route_sources') or {}
    hm = co.get('hold_memory') or {}
    req = src.get('td_seed', 0) + src.get('ant', 0)
    rc = src.get('coord:td_seed', 0) + src.get('coord:ant', 0)
    sub = perf['subsystem_wall_s']
    wr = cnt['unfinished'] == 0
    return dict(
        mode=mode, n=n, seed=s, config=c, reused=str(d).startswith(str(C.OLD)), dir=str(d.relative_to(C.L.stats.WORKSPACE)),
        outcome=r['outcome'], reason=r['reason'][:140],
        success=ok and tr['collision_count'] == 0 and wr and park['parked_agvs'] == n and not tr['unresolved'],
        contacts=tr['collision_count'] + tr['static_contact_count'], near_misses=tr['near_miss_count'],
        min_gap_m=tr['min_robot_gap_m'],
        unresolved=len(tr['unresolved']), first_unresolved_s=first_unres,
        clean_window=first_unres is None or first_unres >= W, navigation_failed=nav_fail,
        resource_stall=r['outcome'] == 'resource_stall', deadlock=r['outcome'] == 'deadlock' or tr['deadlocks']['gridlock_abort'],
        products_done=wr, parked=park['parked_agvs'], home_ok=park['parked_agvs'] == n,
        # production
        thr=win['throughput_per_h'], terminal_window=win['terminal_in_window'],
        cycle_w=mean([t - a for a, t in orders if t <= W]), cycle_full=mean([t - a for a, t in orders]),
        tasks_w=tw, tasks_d=td, tasks=len(done),
        empty_task=fl['empty_distance_m'] / len(done) if done else None, empty_frac=fl['empty_distance_m'] / fl['distance_m'],
        empty_m=fl['empty_distance_m'], util=100 * mean([x['utilisation'] or 0 for x in m['robots'].values()]),
        active_mean=mean(col('agvs_active')), active_frac=100 * mean(col('agvs_active')) / n,
        pending_mean=mean(col('pending_tasks')), pending_max=max(col('pending_tasks')),
        wip_mean=mean(col('products_in_progress')), no_free_asm=100 * mean([x == 0 for x in col('assembly_free')]),
        # traffic
        lcr_w=sc * clip(iv, 0, W), lcr_d=sc * clip(iv, W, D), lcr_p=sc * clip(iv, D, T), lcr_full=tot,
        lcr_rec_err=(raw - tot) / tot if tot else 0.0,
        lcr_w_task=sc * clip(iv, 0, W) / tw if tw else None, lcr_w_agv=sc * clip(iv, 0, W) / n,
        held_mean_agvs=mean(col('agvs_lcr_held')),
        conflicts=tr['conflicts'], retries=tr['retries'], lcr_terminated=tr['lcr_counts'].get('terminated', 0),
        joint_unresolved=tr['deadlocks']['joint_unresolved'], lock_escapes=tr['lock_escapes'],
        cm_stop_s=tr['congestion']['cm_stop_time_s'], multi_occ_s=tr['congestion']['corridor_multi_occupancy_s'],
        route_changes=tr['route_changes'], coord_changes=co.get('coordination_route_changes'),
        predicted_conflict_s=co.get('predicted_conflict_mean_s'),
        eta_planner_mae=pp.get('mean_abs_error_s'), eta_planner_bias=(pp.get('actual_minus_predicted_s') or {}).get('mean_s'),
        eta_nominal_mae=te.get('mean_abs_error_s'),
        td_seed_pct=100 * src.get('td_seed', 0) / req if req and 'aco' in c else None,
        coord_td_seed_pct=100 * src.get('coord:td_seed', 0) / rc if rc and 'aco' in c else None,
        fallbacks=co.get('fallbacks'),
        hm_observations=hm.get('observations'), hm_held_s=hm.get('observed_held_s'), hm_nodes=hm.get('nodes_with_hold'),
        hm_top_s=max(hm['expected_hold_top_s'].values()) if hm.get('expected_hold_top_s') else None,
        hm_top_node=next(iter(hm['expected_hold_top_s'])) if hm.get('expected_hold_top_s') else None,
        # time
        drain=k['drain']['duration_s'] if ok else None, drain_status=k['drain']['status'],
        parking_s=park.get('duration_s'), sim_s=T,
        wall_s=perf['wall_s'], cpu_s=perf['cpu_s'], rtf=perf['sim_to_wall_ratio'], rss_mb=perf['peak_rss_mb'],
        planner_s=sub.get('planner', 0.0), coord_s=sub.get('coordination', 0.0), alloc_s=sub.get('allocator', 0.0),
        lcr_s=sub.get('lcr', 0.0),
        routing_ms_per_sim_s=1000 * (sub.get('planner', 0.0) + sub.get('coordination', 0.0)) / T,
        alloc_ms_per_sim_s=1000 * sub.get('allocator', 0.0) / T,
        schedule_sha=k['arrival']['schedule_sha256'][:16], mix_sha=k['arrival']['mix_sha256'][:16])


def main():
    jobs = [(m, n, s, c) for m in ('SAT', 'DYN') for n in (*C.FLEETS, 35) for s in (*C.DEV, *C.REST) for c in CONFIGS]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        rows = [r for r in ex.map(one, jobs, chunksize=8) if r]
    (OUTD / 'tables').mkdir(exist_ok=True)
    (OUTD / 'tables/rows.json').write_text(json.dumps(rows, indent=0))
    with open(OUTD / 'tables/rows.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'rows; max |LCR reconstruction error|', round(max(abs(r['lcr_rec_err']) for r in rows), 4))


if __name__ == '__main__':
    main()
