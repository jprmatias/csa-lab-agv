#!/usr/bin/env python3
"""Reliability inventory of the final campaign: every failed run, success per planner with Wilson 95 % CI, and exact
McNemar tests on matched (mode, fleet, seed, allocator) runs. Reads tables/rows.json. -> tables/failures.csv/json,
reliability.csv/json."""
import csv, json, math
import final_campaign as C

T = C.OUT.parents[1] / 'tables'
R = json.loads((T / 'rows.json').read_text())
PL = ('dca', 'dcahm', 'aco2b', 'aco2c')


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(T / f'{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    (T / f'{name}.json').write_text(json.dumps(rows, indent=1))


I = {(r['mode'], r['n'], r['seed'], r['config']): r for r in R}
fails = [{k: r[k] for k in ('mode', 'n', 'seed', 'config', 'outcome', 'reason', 'contacts', 'near_misses', 'unresolved',
                            'products_done', 'parked', 'clean_window', 'thr', 'sim_s', 'reused', 'dir')}
         for r in sorted(R, key=lambda r: (r['config'].split('_')[1], r['n'], r['mode'], r['seed'])) if not r['success']]
write('failures', fails)
out = []
for scope, ns in (('5-30', (5, 10, 15, 20, 25, 30)), ('35', (35,))):
    for pl in PL:
        z = [r for r in R if r['n'] in ns and r['config'].endswith('_' + pl)]
        if z:
            k = sum(r['success'] for r in z); lo, hi = wilson(k, len(z))
            out.append(dict(kind='success', scope=scope, planner=pl, runs=len(z), success=k, pct=round(100 * k / len(z), 2),
                            ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2), contacts=sum(r['contacts'] for r in z),
                            near_misses=sum(r['near_misses'] for r in z), clean_window=sum(r['clean_window'] for r in z)))
    for A, B in (('aco2c', 'aco2b'), ('aco2c', 'dca'), ('aco2c', 'dcahm'), ('dcahm', 'dca'), ('aco2b', 'dca')):
        p = [(x['success'], I[k]['success']) for (m, n, s, c), x in I.items() if n in ns and c.endswith('_' + A)
             and (k := (m, n, s, c.replace(A, B))) in I and c.split('_')[1] == A]
        b, c_ = sum(x and not y for x, y in p), sum(y and not x for x, y in p)
        nn = b + c_
        pv = min(1.0, 2 * sum(math.comb(nn, i) for i in range(min(b, c_) + 1)) / 2 ** nn) if nn else 1.0
        out.append(dict(kind='mcnemar', scope=scope, planner=f'{A} vs {B}', runs=len(p), only_A_ok=b, only_B_ok=c_, p=round(pv, 4)))
write('reliability', out)
if __name__ == '__main__':
    for r in fails:
        print(r['mode'], r['n'], 's%d' % r['seed'], r['config'], r['outcome'], '|', str(r['reason'])[:90], '| parked', r['parked'], 'clean_window', r['clean_window'])
    for r in out:
        print(r)
