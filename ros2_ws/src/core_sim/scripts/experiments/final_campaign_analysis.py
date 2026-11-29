#!/usr/bin/env python3
"""Summary tables and paired statistics of the final campaign (reads tables/rows.json written by
final_campaign_extract.py). Seeds paired; 95 % CI = percentile bootstrap (10 000) of the mean paired difference;
p = sign-flip permutation; Holm inside each (comparison, metric, scope) family. Failed runs are never dropped from the
'all' statistics; 'clean' uses the seeds where both runs of a pair succeeded.

  python experiments/final_campaign_analysis.py            all available matched seeds
  python experiments/final_campaign_analysis.py --seeds 5  seeds 1-5 only (preliminary)
"""
from __future__ import annotations
import argparse, csv, json, math
import numpy as np
import final_campaign as C

OUTD = C.OUT.parents[1] / 'tables'
R = json.loads((OUTD / 'rows.json').read_text())
METRICS = ['thr', 'cycle_w', 'cycle_full', 'tasks_w', 'empty_task', 'util', 'active_mean', 'active_frac', 'pending_mean',
           'pending_max', 'lcr_w', 'lcr_w_task', 'lcr_d', 'lcr_full', 'held_mean_agvs', 'multi_occ_s', 'retries',
           'lcr_terminated', 'navigation_failed', 'conflicts', 'route_changes', 'coord_changes', 'predicted_conflict_s',
           'eta_planner_mae', 'eta_planner_bias', 'eta_nominal_mae', 'td_seed_pct', 'coord_td_seed_pct', 'hm_held_s', 'hm_nodes', 'hm_top_s',
           'drain', 'parking_s', 'wall_s', 'cpu_s', 'rtf', 'rss_mb', 'routing_ms_per_sim_s', 'alloc_ms_per_sim_s',
           'no_free_asm', 'wip_mean']
PAIRED = ['thr', 'cycle_w', 'lcr_w_task', 'empty_task', 'util', 'pending_mean', 'retries', 'lcr_d', 'drain', 'predicted_conflict_s',
          'eta_planner_mae', 'routing_ms_per_sim_s']
PAIRS = [('aco2c', 'aco2b', 'hold memory given ACO'), ('dcahm', 'dca', 'hold memory given Dijkstra'),
         ('aco2b', 'dca', 'ant search, no hold memory'), ('aco2c', 'dcahm', 'ant search, hold memory'),
         ('aco2c', 'dca', 'ACO 2C vs Dijkstra CA')]
rng = np.random.default_rng(20261129)


def arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], float)


def ci(d, n=10000):
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return (np.nan, np.nan)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def perm(d, n=20000):
    d = d[~np.isnan(d)]
    if len(d) < 2 or not np.any(d):
        return 1.0
    if len(d) <= 12:
        s = ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1) * 2 - 1
        return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
    s = rng.integers(0, 2, (n, len(d))) * 2 - 1
    return float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (n + 1))


def holm(ps):
    order, out, m = np.argsort(ps), [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        m = max(m, ps[j] * (len(ps) - i))
        out[j] = min(1.0, m)
    return out


def write(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUTD / f'{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUTD / f'{name}.json').write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, choices=(5, 25), default=25)
    a = ap.parse_args()
    seeds = C.DEV if a.seeds == 5 else C.DEV + C.REST
    tag = '_seeds5' if a.seeds == 5 else ''
    I = {(r['mode'], r['n'], r['seed'], r['config']): r for r in R if r['seed'] in seeds}
    cells = sorted({(m, n, c) for m, n, _, c in I}, key=lambda x: (x[0] != 'SAT', x[1], x[2]))
    g = lambda m, n, c: [I[(m, n, s, c)] for s in seeds if (m, n, s, c) in I]
    rnd = lambda v: None if v is None or not math.isfinite(v) else round(float(v), 4)
    # ---- one row per completed configuration
    summ = []
    for m, n, c in cells:
        z = g(m, n, c)
        ok = [r for r in z if r['success']]
        row = dict(mode=m, agvs=n, config=c, runs=len(z), success=len(ok), clean_window=sum(r['clean_window'] for r in z),
                   contacts=sum(r['contacts'] for r in z), deadlock=sum(bool(r['deadlock']) for r in z),
                   resource_stall=sum(r['resource_stall'] for r in z), unresolved_runs=sum(r['unresolved'] > 0 for r in z),
                   home_ok=sum(r['home_ok'] for r in z), parking_failures=sum(r['outcome'].startswith('parking') for r in z),
                   failures='; '.join(f"s{r['seed']}:{r['outcome']}" for r in z if not r['success']))
        for k in METRICS:
            v = arr([r[k] for r in z])
            v = v[~np.isnan(v)]
            row[k] = rnd(v.mean()) if len(v) else None
            row[k + '_sd'] = rnd(v.std(ddof=1)) if len(v) > 1 else None
        row['pending_max_overall'] = max(r['pending_max'] for r in z)
        for k in ('thr', 'cycle_w', 'lcr_w_task'):
            v = arr([r[k] for r in ok])
            row[k + '_clean'] = rnd(np.nanmean(v)) if len(v) else None
        summ.append(row)
    write('summary' + tag, summ)

    # ---- paired comparisons, per fleet and pooled (seed-clustered)
    out = []

    def compare(family, label, get_a, get_b, scopes, extra):
        fam = []
        for scope, units in scopes:                          # units: list of lists (per-seed clusters) of (A, B) rows
            for k in PAIRED:
                d, base, dc = [], [], []
                for cl in units:
                    dd = [(x[k], y[k], x['success'] and y['success']) for x, y in cl
                          if x[k] is not None and y[k] is not None]
                    if dd:
                        d.append(np.mean([p - q for p, q, _ in dd]))
                        base.append(np.mean([q for _, q, _ in dd]))
                        good = [p - q for p, q, o in dd if o]
                        if good:
                            dc.append(np.mean(good))
                if len(d) < 2:
                    continue
                d, dc = np.array(d), np.array(dc)
                lo, hi = ci(d)
                fam.append(dict(family=family, comparison=label, **extra, scope=scope, metric=k, pairs=len(d),
                                base=rnd(np.mean(base)), diff=rnd(d.mean()), diff_pct=rnd(100 * d.mean() / np.mean(base))
                                if np.mean(base) else None, ci_lo=rnd(lo), ci_hi=rnd(hi), p=rnd(perm(d)),
                                diff_clean=rnd(dc.mean()) if len(dc) else None, pairs_clean=len(dc)))
        for k in PAIRED:
            per = [f for f in fam if f['metric'] == k and f['scope'].startswith('n')]
            for f, h in zip(per, holm([f['p'] for f in per]) if per else []):
                f['p_holm'] = rnd(h)
        for f in fam:
            f['significant'] = bool(f.get('p_holm', f['p']) < 0.05)
        out.extend(fam)

    for m in ('SAT', 'DYN'):
        for al in ('fifo', 'rh'):
            for A, B, why in PAIRS:
                ns = [n for n in (*C.FLEETS, 35)]
                pairs = {n: [(s, I.get((m, n, s, f'{al}_{A}')), I.get((m, n, s, f'{al}_{B}'))) for s in seeds] for n in ns}
                pairs = {n: [(s, x, y) for s, x, y in v if x and y] for n, v in pairs.items()}
                scopes = [(f'n{n:02d}', [[(x, y)] for _, x, y in pairs[n]]) for n in ns if len(pairs[n]) > 1]
                for nm, sub in (('pooled 5-30', C.FLEETS), ('pooled 5-10', (5, 10)), ('pooled 15-30', (15, 20, 25, 30))):
                    cl = [[(x, y) for n in sub for s2, x, y in pairs[n] if s2 == s] for s in seeds]
                    cl = [c for c in cl if c]
                    if cl:
                        scopes.append((nm, cl))
                if scopes:
                    compare('planner', f'{A} - {B}', None, None, scopes, dict(mode=m, allocator=al, effect=why))
            # FIFO -> RH with the routing fixed is done below; 30 -> 35 with everything else fixed:
        for pl in ('dca', 'dcahm', 'aco2b', 'aco2c'):
            scopes = []
            for n in (*C.FLEETS, 35):
                u = [[(I[(m, n, s, f'rh_{pl}')], I[(m, n, s, f'fifo_{pl}')])] for s in seeds
                     if (m, n, s, f'rh_{pl}') in I and (m, n, s, f'fifo_{pl}') in I]
                if len(u) > 1:
                    scopes.append((f'n{n:02d}', u))
            if scopes:
                compare('allocator', f'rh - fifo ({pl})', None, None, scopes, dict(mode=m, allocator='both', effect='RH vs FIFO'))
    fam35 = []
    for m in ('SAT', 'DYN'):
        for c in ('fifo_dca', 'rh_dca', 'fifo_dcahm', 'rh_dcahm', 'fifo_aco2b', 'rh_aco2b', 'fifo_aco2c', 'rh_aco2c'):
            for n0 in (20, 25, 30):
                u = [[(I[(m, 35, s, c)], I[(m, n0, s, c)])] for s in seeds if (m, 35, s, c) in I and (m, n0, s, c) in I]
                if len(u) > 1:
                    compare('fleet35', f'35 - {n0}', None, None, [('all', u)], dict(mode=m, allocator=c, effect='fleet size'))
        for n0 in (20, 25, 30):     # pooled over the four stable configurations, seed-clustered
            u = [[(I[(m, 35, s, c)], I[(m, n0, s, c)]) for c in C.BASE35 if (m, 35, s, c) in I and (m, n0, s, c) in I]
                 for s in seeds]
            u = [x for x in u if x]
            if len(u) > 1:
                compare('fleet35', f'35 - {n0}', None, None, [('pooled', u)], dict(mode=m, allocator='4 base configs', effect='fleet size'))
    write('paired' + tag, out)

    # ---- 2x2 factorial: hold memory (HM) x ant search (ANT), per mode / allocator, seed-clustered
    fact = []
    for m in ('SAT', 'DYN'):
        for al in ('fifo', 'rh'):
            for scope, ns in (('5-30', C.FLEETS), ('5-10', (5, 10)), ('15-30', (15, 20, 25, 30)),
                              *((f'n{n}', (n,)) for n in (*C.FLEETS, 35))):
                for k in ('thr', 'cycle_w', 'lcr_w_task', 'retries', 'predicted_conflict_s', 'eta_planner_mae', 'empty_task'):
                    H, N, X, base = [], [], [], []
                    for s in seeds:
                        hh, nn, xx, bb = [], [], [], []
                        for n in ns:
                            q = [I.get((m, n, s, f'{al}_{p}')) for p in ('dca', 'dcahm', 'aco2b', 'aco2c')]
                            if all(q) and all(x[k] is not None for x in q):
                                d, dh, b, c = (x[k] for x in q)
                                hh.append(((dh - d) + (c - b)) / 2)
                                nn.append(((b - d) + (c - dh)) / 2)
                                xx.append((c - b) - (dh - d))
                                bb.append(d)
                        if hh:
                            H.append(np.mean(hh)); N.append(np.mean(nn)); X.append(np.mean(xx)); base.append(np.mean(bb))
                    if len(H) < 2:
                        continue
                    for nm, v in (('hold_memory', H), ('ant_search', N), ('interaction', X)):
                        v = np.array(v)
                        lo, hi = ci(v)
                        fact.append(dict(mode=m, allocator=al, fleets=scope, metric=k, effect=nm, seeds=len(v),
                                         base_dca=rnd(np.mean(base)), mean=rnd(v.mean()), pct=rnd(100 * v.mean() / np.mean(base)),
                                         ci_lo=rnd(lo), ci_hi=rnd(hi), p=rnd(perm(v)), ci_excludes_0=bool(lo > 0 or hi < 0)))
    write('factorial' + tag, fact)
    print(len(summ), 'cells,', len(out), 'paired rows,', len(fact), 'factorial rows; seeds', a.seeds)


if __name__ == '__main__':
    main()
