"""Pytest setup for the CSA test suite.

The tests import the flat modules in ``scripts/`` (factory_core, conflict_resolution, csa2d, ...) and the experiment
harnesses in ``scripts/experiments/``, exactly as the ROS-side runners do. Run from ``scripts/``:

    python -m pytest            # testpaths = tests (pytest.ini)
"""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
for path in (SCRIPTS, SCRIPTS / 'experiments'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
