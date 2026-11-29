"""One-shot loss of five AGVs. The engine invokes this before motion on a fixed-step boundary."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from conflict_resolution import Params

from .plant import PathLine
from .traffic import plan_detour

INITIAL_FLEET = 15
FAILED_FLEET = 5
OFFLINE = 'OFFLINE'
STRANDED = 'STRANDED'


def segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return math.dist(point, start)
    fraction = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2
    u = min(1.0, max(0.0, fraction))
    return math.dist(point, (start[0] + u * dx, start[1] + u * dy))


@dataclass
class FleetFailure:
    t: float
    seed: int
    robots: dict = field(default_factory=dict)
    recoverable: set = field(default_factory=set)
    stranded: dict = field(default_factory=dict)
    reassigned: dict = field(default_factory=dict)
    inaccessible: dict = field(default_factory=dict)
    closed_edges: set = field(default_factory=set)
    route_replans: int = 0

    def observe(self, event):
        if event.kind == 'task_assigned' and event.data['task'] in self.recoverable:
            task = event.data['task']
            if task not in self.reassigned:
                self.reassigned[task] = {'agv': event.data['agv'], 't': event.t}
        elif event.kind == 'route_changed':
            self.route_replans += 1

    def readout(self, sim):
        cutoff = sim.continuous.duration if sim.continuous else sim.t
        end = min(sim.t, cutoff)
        before_span = min(self.t, end)
        pre = sum(t < self.t for t in sim.completed_at.values())
        pre_window = sum(t < self.t and t <= end for t in sim.completed_at.values())
        post = {p: t for p, t in sim.completed_at.items() if t >= self.t}
        in_window = sum(t <= end for t in post.values())
        span = end - self.t
        lead = [t - sim.created_at[p] for p, t in post.items()]
        return {
            'time_s': self.t, 'seed': self.seed, 'initial_agvs': INITIAL_FLEET,
            'remaining_agvs': INITIAL_FLEET - len(self.robots),
            'operational_agvs': sum(a.stage not in (OFFLINE, 'UNRESOLVED') for a in sim.agvs.values()),
            'offline_agvs': len(self.robots),
            'robots': self.robots, 'stranded_products': self.stranded,
            'recoverable_tasks': sorted(self.recoverable), 'reassigned_tasks': self.reassigned,
            'inaccessible_resources': self.inaccessible, 'closed_edges': sorted(self.closed_edges),
            'post_failure_route_replans': self.route_replans,
            'terminal_before': pre, 'terminal_after': len(post), 'terminal_after_in_window': in_window,
            'throughput_before_per_h': pre_window * 3600 / before_span if before_span > 0 else None,
            'throughput_after_per_h': in_window * 3600 / span if span > 0 else None,
            'post_failure_cycle_time_mean_s': sum(lead) / len(lead) if lead else None,
            'first_reassignment_delay_s': min((r['t'] - self.t for r in self.reassigned.values()), default=None),
            'first_terminal_delay_s': min((t - self.t for t in post.values()), default=None),
        }


def activate(sim):
    eligible = [n for n, a in sorted(sim.agvs.items()) if a.stage not in (OFFLINE, 'UNRESOLVED')]
    if len(eligible) < FAILED_FLEET:
        sim.emit('fleet_failure_unavailable', reason='Fewer than five operational AGVs remain')
        return
    seed = sim.cfg.stress_test_seed if sim.cfg.stress_test_seed is not None else sim.cfg.seed
    names = sorted(random.Random(seed).sample(eligible, FAILED_FLEET))
    failure = FleetFailure(sim.t, seed)
    sim.fleet_failure = failure
    sim.emit('fleet_failure_started', robots=names, seed=seed, time_s=sim.t, initial_agvs=len(sim.agvs))
    for name in names:
        shutdown(sim, sim.agvs[name], failure)

    sim.delayed = [item for item in sim.delayed if item[3] not in failure.robots]
    if sim.lcr is not None:
        sim.lcr.remove_offline(failure.robots)
    block_obstacles(sim, failure)
    sim.bus.subscribe('task_assigned', failure.observe)
    sim.bus.subscribe('route_changed', failure.observe)
    for a in sim.agvs.values():
        if (a.goal_active and a.retreat is None and failure.closed_edges.intersection(sim._remaining_edges(a))):
            sim.emit('plan_invalidated', agv=a.name, reason='fleet_failure_closed_edge')
            if sim.request_replan(a.name, 'fleet_failure') is None and not sim.redirect_blocked_delivery(a):
                sim.emit('fleet_failure_route_inaccessible', agv=a.name, target=a.target)
    sim.request_allocation('fleet_failure')


def shutdown(sim, a, failure):
    name, b = a.name, a.body
    task = sim.manager.tasks.get(a.task_id)
    task_state = task.state if task else None
    carried = task.product_id if task_state == 'IN_TRANSIT' else None
    future = list(a.queue)
    failure.recoverable.update(future)
    action = 'stranded' if carried else 'requeued' if task_state == 'ASSIGNED' else None
    record = {'pose': (b.x, b.y, b.yaw), 'stage': a.stage, 'phase': a.phase, 'bay': a.inside or None,
              'task': a.task_id, 'task_state': task_state, 'product': carried,
              'task_disposition': action, 'future_tasks': future, 'time_s': sim.t}
    failure.robots[name] = record
    sim.emit('agv_offline', agv=name, **record)
    sim._close_leg(a, 'offline')
    if task_state == 'ASSIGNED':
        with sim._quiet():
            sim.manager.retry_before_pickup(name)
        failure.recoverable.add(task.task_id)
        sim.metrics.requeued[name] += 1
        sim.emit('task_requeued', agv=name, task=task.task_id, product=task.product_id, reason='fleet_failure')
    elif carried:
        station = sim.factory.strand_transport(carried, name)
        task.state = STRANDED
        sim.manager.agvs[name] = None
        sim.manager.active_products.remove(carried)
        sim.active_product_ids.pop(carried)
        failure.stranded[carried] = {'agv': name, 'task': task.task_id, 'pose': record['pose']}
        sim.emit('product_stranded', agv=name, product=carried, task=task.task_id, pose=record['pose'])
        if station:
            sim.emit('reservation_released', agv=name, task=task.task_id, station=station)
        sim._sync_station_outages()
    for reservation in (a.task_id, a.park_id):
        if reservation in sim.docks.by_task:
            bays = sim.docks.by_task[reservation]
            sim.docks.release(reservation)
            sim.emit('reservation_released', agv=name, task=reservation, bays=bays)
    if future:
        sim.emit('plan_invalidated', agv=name, tasks=future, reason='fleet_failure')
    for bay, owner in tuple(sim.docks.occupied.items()):
        if owner == name and bay != a.inside and math.dist(b.xy, sim.docks.centers[bay]) > sim.docks.exit_distance:
            del sim.docks.occupied[bay]
    sim.docks.clear_approaches(name, b.xy)
    a.stage, a.phase = OFFLINE, 'NONE'
    a.task_id = a.target = a.dest_node = a.leg = a.park_id = a.retry_at = None
    a.route = a.edge_id = a.closure_exit_edge = a.retreat = a.behavior = a.bypass = None
    a.route_nodes, a.queue, a.docks = [], [], ()
    a.next_phase = a.goal_id = a.cm_since = a.cm_cap = None
    a.goal_active = a.paused = a.braking = False
    a.cm_action = 0
    b.path = b.straight = None
    b.v = b.w = b.v_sm = b.w_sm = b.v_cmd = b.w_cmd = 0.0


def block_obstacles(sim, failure):
    """A dock sweep is fixed. On a corridor edge, check the existing geometric bypass before closing it."""
    clearance = Params().PASS_CLEAR
    poses = {n: row['pose'][:2] for n, row in failure.robots.items()}
    for bay, pose in sim.docks.poses.items():
        center = sim.docks.centers[bay]
        approach = pose.get('approach', pose)
        mouth = (approach['x'], approach['y'])
        blockers = tuple(n for n, xy in poses.items() if segment_distance(xy, center, mouth) < clearance)
        if blockers:
            failure.inaccessible[bay] = blockers
            sim.emit('resource_inaccessible', bay=bay, robots=list(blockers), reason='offline_agv')
    graph = sim.graph
    incoming_blockers = {}
    for edge in graph.edges:
        start, end = graph.node(edge.start).xy, graph.node(edge.end).xy
        affected = [(n, xy) for n, xy in poses.items() if segment_distance(xy, start, end) < clearance]
        for name, xy in affected:
            if min(math.dist(xy, start), math.dist(xy, end)) >= clearance:
                others = [q for n, q in poses.items() if n != name]
                status, _, _ = plan_detour(PathLine([start, end]), 0.0, start, xy, sim.layout.geo, others,
                                           segment_check=True)
                if status != 'blocked':
                    continue
            failure.closed_edges.add(edge.id)
            incoming_blockers.setdefault(edge.end, set()).update(n for n, _ in affected)
            break
    sim.blocked.update(failure.closed_edges)
    reachable_nodes = {edge.end for edge in graph.edges if edge.id not in sim.blocked}
    for bay, node in sim.layout.station_node.items():
        node_id = graph.node(node).id
        if bay not in failure.inaccessible and node_id in incoming_blockers and node_id not in reachable_nodes:
            names = sorted(incoming_blockers[node_id])
            failure.inaccessible[bay] = names
            sim.emit('resource_inaccessible', bay=bay, robots=names, reason='offline_agv_access_edges')
    sim.docks.inaccessible.update(failure.inaccessible)
    if failure.closed_edges:
        sim.emit('blockage_changed', edges=sorted(failure.closed_edges), blocked=True, reason='offline_agv')
