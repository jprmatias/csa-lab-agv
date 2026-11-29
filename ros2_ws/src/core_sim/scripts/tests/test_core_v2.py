
#!/usr/bin/env python3
"""Logic-only regression test. No ROS, Gazebo or robot movement needed."""

from pathlib import Path
from types import SimpleNamespace

from docking_manager import DockingManager
from factory_core import FactoryCore
from task_manager import TaskManager

ROOT = Path(__file__).resolve().parents[2]

factory = FactoryCore(
    ROOT / 'config/factory_core.yaml'
)

docks = DockingManager(
    ROOT / 'config/substation_nav_poses.yaml'
)

manager = TaskManager(
    factory,
    num_agvs=5
)

assert len(factory.stations) == 23
assert len(docks.poses) == 50

# Check exclusive and atomic docking reservations.
a = SimpleNamespace(
    task_id='probe_A',
    pickup='Warehouse',
    destination='Assembly_01'
)

b = SimpleNamespace(
    task_id='probe_B',
    pickup='Warehouse',
    destination='Assembly_01'
)

assert docks.reserve(a, (-2.8, -3.5)) is not None
assert docks.reserve(b, (-1.4, -3.5)) is None
assert len(docks.held) == 2

docks.release('probe_A')

assert docks.reserve(b, (-1.4, -3.5)) is not None

docks.release('probe_B')
assert not docks.held

# Test all workflow branches.
for variant, result in [
    ('A', 'OK'),
    ('B', 'REWORK'),
    ('C', 'REJECTED'),
    ('D', 'OK'),
    ('A', 'OK')
]:
    factory.create_product(variant, result)

# Logical transport only: no Nav2.
for second in range(200):

    manager.discover_tasks()

    for agv_id in manager.agvs:

        if manager.agvs[agv_id] is not None:
            continue

        for task_id in list(manager.pending):

            task = manager.tasks[task_id]

            pair = docks.reserve(
                task,
                (0, -3.5)
            )

            if not pair:
                continue

            manager.pending.remove(task_id)

            task.state = 'ASSIGNED'
            task.agv_id = agv_id

            manager.agvs[agv_id] = task_id

            manager.confirm_pickup(agv_id)
            manager.confirm_delivery(agv_id)

            docks.release(task_id)
            break

    if all(
        p.state in ('COMPLETED', 'REJECTED')
        for p in factory.products.values()
    ):
        break

    factory.advance_time(1)

assert len(manager.tasks) == 17

assert all(
    t.state == 'COMPLETED'
    for t in manager.tasks.values()
)

assert not docks.held

assert all(
    s.state == 'AVAILABLE'
    for s in factory.stations.values()
)

assert [
    p.state for p in factory.products.values()
] == [
    'COMPLETED',
    'COMPLETED',
    'REJECTED',
    'COMPLETED',
    'COMPLETED'
]

print(
    '[PASS] 50 docking bays, '
    '23 processing workstations, '
    'FIFO + 17 tasks'
)

print(
    '[PASS] OK, REWORK, REJECTED '
    'and automatic station release'
)

print(
    '[NOTE] No Nav2 movement or '
    'inter-robot collision avoidance tested'
)
