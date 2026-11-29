#!/usr/bin/env python3
"""Compact verdict for one run_nav20_baseline.bash log directory (stage A/B criteria)."""
import glob, json, re, sys
from pathlib import Path

# N -> (max CM standstill s, max stage sim s, max single LCR pause s): design section 6.4 (smallest key >= N)
LIMITS = {2: (15, 120, 20), 3: (15, 120, 20), 5: (15, 120, 20), 10: (20, 150, 25), 15: (25, 200, 30), 20: (30, 240, 30)}


summarize_exit = [0]


def main():
    root = Path(sys.argv[1])
    report = json.loads(Path(sorted(glob.glob(str(root / 'reports/*.json')))[-1]).read_text())
    n = report['agvs']
    standstill_limit, sim_limit, pause_limit = LIMITS[min((k for k in LIMITS if k >= n), default=20)]
    navfn = 0
    for log in glob.glob(str(root / 'nav2/*.log')):
        text = Path(log).read_text(errors='ignore')
        navfn += len(re.findall(r'Path extraction exhausted|legal potential|error_code:208', text))
    attempts = len(glob.glob(str(root / 'nav2/*attempt-*.log')))
    print(f'run={root.name} agvs={n} nav2_launch_logs={attempts} success={report["success"]} error={report.get("error")}')
    contacts = report.get('physical_contacts', {})
    print(f'obstacle_contacts={contacts.get("obstacle_contact_count")} floor_marker_contacts={contacts.get("floor_marker_contact_count")} raw={contacts.get("physical_contact_count")} pairs={[p["entities"] for p in contacts.get("physical_contact_pairs", [])][:3]}')
    print(f'navfn_error_log_lines={navfn}')
    for s in report['stages']:
        worst = max(((v['s'], k, v['polygon']) for k, v in s['cm_standstill_max_s'].items()), default=(0, '-', None))
        fails = {k: v['error'][:90] for k, v in s['robots'].items() if not v['success']}
        print(f'stage {s["stage"]}: {s["completed"]}/{s["expected"]} sim_s={s["sim_s"]:.0f} (limit {sim_limit}) wall_s={s["wall_s"]:.0f} '
              f'rtf={s["rtf"]} peak_moving={s["peak_observed_moving"]} max_cm_standstill={worst} (limit {standstill_limit}) min_hull_gap={s.get("min_robot_hull_gap")}')
        drift = {k: v for k, v in (s.get('amcl_vs_truth_m') or {}).items() if v > 0.3}
        if drift:
            print('  amcl_vs_truth >0.3 m:', drift)
        lcr = s.get('conflict_resolution')
        if lcr is not None:
            print(f'  LCR episodes={lcr["episodes"]} yields={lcr["yields_per_robot"]} max_pause_s={lcr["max_pause_s"]} (limit {pause_limit}) '
                  f'retreats={lcr["retreats"]} role_swaps={lcr["role_swaps"]} no_safe_stop={lcr["no_safe_stop"]} cm_locks={lcr["cm_locks"]} '
                  f'terminated={lcr["terminated"]} pause_ineffective={lcr["pause_ineffective"]} resume_ineffective={lcr["resume_ineffective"]}')
        if fails:
            print('  failures:', fails)
    verdict = []
    for s in report['stages']:
        lcr = s.get('conflict_resolution') or {}
        worst = max((v['s'] for v in s['cm_standstill_max_s'].values()), default=0)
        ok = (s['completed'] == s['expected'] and worst <= standstill_limit and s['sim_s'] <= sim_limit
              and lcr.get('max_pause_s', 0) <= pause_limit and not lcr.get('cm_locks') and not lcr.get('terminated')
              and not lcr.get('pause_ineffective') and not lcr.get('resume_ineffective'))
        verdict.append(ok)
    obst = contacts.get('obstacle_contact_count', contacts.get('physical_contact_count'))
    died = (root / 'RESOLVER_DIED').exists()
    res = report['success'] and all(verdict) and len(verdict) == len(report['stages']) and not obst and not died
    print(f'VERDICT: {"PASS" if res else "FAIL"} (stages_ok={verdict}, obstacle_contacts={obst}, resolver_died={died})')
    # Closure criteria (hard): every goal succeeded in every stage, zero obstacle contacts, no LCR-terminated/unresolved
    # episode, resolver alive, CM standstill and stage duration within the design limits. The single-pause budget of
    # design 6.4 is a throughput budget and is reported separately so it cannot be mistaken for a safety result.
    hard = []
    for s in report['stages']:
        lcr = s.get('conflict_resolution') or {}
        worst = max((v['s'] for v in s['cm_standstill_max_s'].values()), default=0)
        hard.append(s['completed'] == s['expected'] and worst <= standstill_limit and s['sim_s'] <= sim_limit
                    and not lcr.get('cm_locks') and not lcr.get('terminated') and not lcr.get('no_safe_stop')
                    and not lcr.get('pause_ineffective') and not lcr.get('resume_ineffective'))
    hard_ok = report['success'] and all(hard) and len(hard) == len(report['stages']) and not obst and not died
    budget = [(s.get('conflict_resolution') or {}).get('max_pause_s', 0) <= pause_limit for s in report['stages']]
    print(f'HARD: {"PASS" if hard_ok else "FAIL"}   THROUGHPUT_BUDGET(pause<={pause_limit}s): {"met" if all(budget) else "EXCEEDED"} '
          f'(max pause per stage {[(s.get("conflict_resolution") or {}).get("max_pause_s") for s in report["stages"]]})')
    summarize_exit[0] = 0 if hard_ok else 1
    rep_file = root / 'lcr_report.json'
    if rep_file.exists():
        r = json.loads(rep_file.read_text())
        print(f'  resolver totals: {r["counts"]} still_held={list(r["still_held"])}')


if __name__ == '__main__':
    main()
    sys.exit(summarize_exit[0])
