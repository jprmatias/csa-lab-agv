"""Factory runner deadlines: operational deadlines on SIMULATION time, wall-clock watchdogs for liveness (no ROS).

Why: at RTF 0.14 a 420 s wall-clock goal deadline is 60 s of simulated motion, so the N=15 factory run aborted on
deadlines that measured the computer, not the robots. Mission deadlines (goal result, action feedback, recovery per
leg, retry back-off) therefore follow sim time. Liveness stays on wall time:
  * the /clock watchdog (sim time not advancing for --clock-timeout wall s -> abort: frozen simulation),
  * action acknowledgement / cancel acknowledgement (--ack-timeout wall s: dead server or lost communication),
  * --overall-timeout and the startup health deadline (wall s),
  * a wall BACKSTOP on every sim deadline: timeout / min_rtf wall seconds, so a simulation that crawls below the
    declared minimum RTF (clock still ticking, watchdog silent) cannot hang a leg indefinitely.
clock='wall' restores the previous behaviour (every deadline in wall seconds, no backstop).
"""
from __future__ import annotations

SIM, WALL = 'sim', 'wall'


def expired(timeout, start_sim, start_wall, sim_now, wall_now, clock=SIM, min_rtf=0.05):
    """None if the deadline has not expired, else which clock expired it: 'sim', 'wall' or 'wall_backstop'."""
    if clock == WALL:
        return WALL if wall_now - start_wall > timeout else None
    if start_sim is not None and sim_now is not None and sim_now - start_sim > timeout:
        return SIM
    if wall_now - start_wall > timeout / min_rtf:
        return 'wall_backstop'
    return None

