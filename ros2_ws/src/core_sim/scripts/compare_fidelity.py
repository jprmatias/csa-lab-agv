#!/usr/bin/env python3
"""Compare two fidelity_traj.py results (1 ms reference vs 2 ms candidate). Usage: compare_fidelity.py REF.json CAND.json"""
import json
import math
import sys


def load(path):
    return json.load(open(path))


def main():
    ref, cand = load(sys.argv[1]), load(sys.argv[2])
    a, b = ref['summary'], cand['summary']
    # Align the ground-truth series on schedule time and express both runs relative to their own start pose.
    def relative(series):
        x0, y0, yaw0, _ = series[0]['gt']
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        return {row['t']: (c * (row['gt'][0] - x0) - s * (row['gt'][1] - y0), s * (row['gt'][0] - x0) + c * (row['gt'][1] - y0),
                           math.remainder(row['gt'][2] - yaw0, math.tau)) for row in series}
    ra, rb = relative(ref['series']), relative(cand['series'])
    common = sorted(set(ra) & set(rb))
    dpos = [math.hypot(ra[t][0] - rb[t][0], ra[t][1] - rb[t][1]) for t in common]
    dyaw = [abs(math.remainder(ra[t][2] - rb[t][2], math.tau)) for t in common]
    rms = math.sqrt(sum(d * d for d in dpos) / len(dpos))
    print(f'observed step: ref {a["observed_step_s"]} s, cand {b["observed_step_s"]} s; samples {a["samples"]} / {b["samples"]}')
    rows = [('gt_path_len_m', 'ground-truth path length'), ('odom_vs_gt_final_m', 'odom vs GT final error'),
            ('odom_vs_gt_max_m', 'odom vs GT max error'), ('odom_vs_gt_final_yaw_rad', 'odom vs GT final yaw error'),
            ('odom_drift_ratio', 'odom drift ratio (final err / path)'), ('amcl_vs_gt_mean_m', 'AMCL vs GT mean'),
            ('amcl_vs_gt_max_m', 'AMCL vs GT max'), ('amcl_vs_gt_final_m', 'AMCL vs GT final'),
            ('tilt_max_rad', 'max tilt'), ('straight_leg_yaw_step_std_rad', 'yaw-step std on straight legs')]
    for key, label in rows:
        va, vb = a.get(key), b.get(key)
        print(f'  {label:38s} ref {va!s:>10}  cand {vb!s:>10}')
    print(f'  final GT pose ref {a["final_gt_pose"]} cand {b["final_gt_pose"]}')
    print(f'GT trajectory difference (same schedule time): RMS {rms * 1000:.1f} mm, max {max(dpos) * 1000:.1f} mm, '
          f'final {dpos[-1] * 1000:.1f} mm; yaw max {max(dyaw):.4f} rad, final {dyaw[-1]:.4f} rad')
    path = a['gt_path_len_m'] or 1.0
    print(f'  final-position difference = {dpos[-1] / path * 100:.2f} % of the path length')
    drift_a, drift_b = a['odom_vs_gt_final_m'], b['odom_vs_gt_final_m']
    allowed = max(0.10 * drift_a, 0.01)    # plan criterion: odometry drift within 10 % (1 cm floor: below that is sensor noise)
    verdict = abs(drift_b - drift_a) <= allowed
    print(f'  odometry-drift criterion: |{drift_b:.4f} - {drift_a:.4f}| = {abs(drift_b - drift_a):.4f} m <= {allowed:.4f} m -> '
          f'{"PASS" if verdict else "FAIL"}')
    return 0 if verdict else 1


if __name__ == '__main__':
    sys.exit(main())
