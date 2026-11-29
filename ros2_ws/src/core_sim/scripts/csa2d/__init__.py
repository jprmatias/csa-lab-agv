"""CSA 2D factory simulator: ROS-free execution backend for the CSA Factory Core, LCR, ACO and allocators.

One factory, one set of production rules, one implementation of each algorithm, multiple execution backends:
this package REUSES factory_core, task_manager, production, docking_manager, conflict_resolution (patched LCR,
F1/F2), aco_graph and aco_routing from the parent scripts directory unchanged and adds only the 2D plant,
the pluggable routing / allocation interfaces, metrics and a pygame-ce GUI.
"""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
CORE_DIR = SCRIPTS.parent            # ros2_ws/src/core_sim
WS = SCRIPTS.parents[2]              # ros2_ws
LAYOUTS = WS / 'layouts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

__all__ = ['SCRIPTS', 'CORE_DIR', 'WS', 'LAYOUTS']
