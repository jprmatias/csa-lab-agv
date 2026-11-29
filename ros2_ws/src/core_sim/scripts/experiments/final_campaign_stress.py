#!/usr/bin/env python3
"""Fleet Failure Stress Test with ACO 2C: same harness, seeds, cases and settings as experiments/fleet_failure.py (which
is not modified); only the planner list differs. ACO 2B is re-run next to it as the matched control.
  PYTHONPATH=. python experiments/final_campaign_stress.py --out-dir ../../../../results/final_campaign/stress --jobs 14
"""
import fleet_failure as F

F.PLANNERS = ('aco_2b', 'aco_2c')
if __name__ == '__main__':
    F.main()
