"""Pluggable task allocation behind one interface (contracts.Allocator).

CoreFifoAllocator   the EXISTING Factory Core executor policy (run_factory_v2.FactoryFleetV2.dispatch): AGVs in
                    name order (the AGV that just delivered first), FIFO over pending tasks, the first task whose
                    (pickup, delivery) dock pair can be reserved atomically; destination may move to another free
                    station of the same area before pickup. Single-task here because that IS the existing policy -
                    the interface itself returns task SEQUENCES.
SequenceMockAllocator  test double for multi-task sequences (test C): gives each available AGV up to `k` pending
                    tasks at once, executed back to back by the engine's per-AGV queue.
RollingHorizonAllocator (rolling_horizon.py) implements the same allocate(ctx): it is called on every tick with pending work, on
robot_available / task_available events and on periodic planning_tick events, may return sequences for busy AGVs
(replace_queue) and can use ctx.travel_estimate(...) for bids / petals.
"""
from __future__ import annotations

from .contracts import Assignment


class CoreFifoAllocator:
    name = 'core_fifo'

    def allocate(self, ctx):
        out = []
        budget = ctx.max_new
        taken = set()
        for agv in ctx.available:
            if budget <= 0:
                break
            for task in ctx.pending:
                if task.task_id in taken or task.queued_by is not None:
                    continue
                pair = ctx.reserve(task.task_id, agv)
                if pair is None:
                    continue
                out.append(Assignment(agv, [task.task_id], meta={'pair': pair, 'policy': self.name}))
                taken.add(task.task_id)
                budget -= 1
                break
        return out


class SequenceMockAllocator:
    """Multi-task sequences: the first task is reserved now, the rest are queued (re-validated when started)."""
    name = 'mock_sequence'

    def __init__(self, k=2):
        self.k = k
        self.calls = 0

    def allocate(self, ctx):
        self.calls += 1
        out, budget = [], ctx.max_new
        agvs = ctx.agvs
        revised = set()
        if ctx.trigger == 'planning_tick':
            priority_by_id = {task.task_id: task.priority for task in ctx.pending}
            for agv in agvs.values():
                ordered = sorted((tid for tid in agv.queue if tid in priority_by_id),
                                 key=lambda tid: -priority_by_id[tid])
                if ordered != list(agv.queue):
                    out.append(Assignment(agv.id, ordered))
                    revised.add(agv.id)
        free = [t for t in ctx.pending if t.queued_by is None]
        for agv in ctx.available:
            if budget <= 0 or not free:
                break
            if agv in revised or agvs[agv].queue:
                continue
            first = None
            for i, task in enumerate(free):
                pair = ctx.reserve(task.task_id, agv)
                if pair is not None:
                    first = free.pop(i)
                    break
            if first is None:
                continue
            seq = [first.task_id] + [t.task_id for t in free[:self.k - 1]]
            del free[:self.k - 1]
            out.append(Assignment(agv, seq, meta={'policy': self.name}))
            budget -= 1
        return out


def _rolling_horizon(seed=0, params=None):
    from .rolling_horizon import RollingHorizonAllocator       # lazy: keeps the baseline import path unchanged
    return RollingHorizonAllocator(seed=seed, params=params)


ALLOCATORS = {'core_fifo': CoreFifoAllocator, 'mock_sequence': SequenceMockAllocator,
              'rolling_horizon': _rolling_horizon}


def make_allocator(name, seed=0, params=None):
    if name not in ALLOCATORS:
        raise ValueError(f'unknown allocator {name}')
    if name == 'rolling_horizon':
        return ALLOCATORS[name](seed=seed, params=params)
    if params:
        raise ValueError(f'allocator {name} takes no parameters')
    return ALLOCATORS[name]()
