#!/usr/bin/env python3
"""Equal-load routing compute benchmark (idle machine, 4 runs in parallel, SAT seed 1): -> tables/compute_benchmark.json.
Uses the campaign runner and extractor; results live in runs_bench/ so they never mix with the matrix."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import final_campaign as C
import final_campaign_extract as X

B = C.OUT.parents[1] / 'runs_bench'
C.run_dir = lambda *j: B / C.rel(*j)
JOBS = [('SAT', n, 1, f'{a}_{p}') for n in (15, 30, 35) for a in ('fifo', 'rh') for p in ('dca', 'dcahm', 'aco2b', 'aco2c')]

if __name__ == '__main__':
    with ThreadPoolExecutor(4) as pool:
        for r in pool.map(lambda j: C.execute(j, C.run_dir(*j), j[1] > 30), JOBS):
            print(r[1], round(r[2], 1), r[0], flush=True)
    rows = [X.one(j) for j in JOBS]
    (C.OUT.parents[1] / 'tables/compute_benchmark.json').write_text(json.dumps(rows, indent=1))
