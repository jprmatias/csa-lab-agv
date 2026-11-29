"""Simulated-time accounting for production and navigation experiments."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from statistics import mean, median


def stats(values):
    return {'count': len(values), 'mean_s': mean(values) if values else None,
            'median_s': median(values) if values else None,
            'min_s': min(values) if values else None, 'max_s': max(values) if values else None}


@dataclass
class AgvMetrics:
    times: Counter = field(default_factory=Counter)
    safety_counts: Counter = field(default_factory=Counter)
    safety_state: int = 0
    odom: tuple | None = None
    distance_m: float = 0
    odom_samples: int = 0
    retries: int = 0
    recoveries: int = 0
    slow_since: float | None = None
    congested: bool = False
    congestion_count: int = 0
    congestion_s: float = 0
    peer_congestion_s: float = 0
    safety_samples: int = 0

    def observe_odom(self, stamp, x, y, speed):
        if not all(math.isfinite(value) for value in (stamp, x, y, speed)):
            return
        if self.odom:
            previous, px, py, _ = self.odom
            dt = stamp - previous
            if dt <= 0:
                return
            distance = math.hypot(x - px, y - py)
            if dt <= 2 and distance <= max(0.03, 2 * dt):
                self.distance_m += distance
        self.odom = stamp, x, y, speed
        self.odom_samples += 1

    def safety(self, state):
        self.safety_samples += 1
        if state != self.safety_state and state in (1, 2):
            self.safety_counts['stop' if state == 1 else 'slow'] += 1
        self.safety_state = state

    def observe_interval(self, start, end, state, speed, peer, *, threshold, window):
        dt = end - start
        self.times[state] += dt
        if state != 'navigation' or speed is None or speed > threshold:
            self.slow_since = None
            self.congested = False
            return
        if self.slow_since is None:
            self.slow_since = start
        duration = max(0, end - max(start, self.slow_since + window))
        if duration:
            if not self.congested:
                self.congestion_count += 1
                self.congested = True
            self.congestion_s += duration
            self.peer_congestion_s += duration if peer else 0


class ExperimentMetrics:
    def __init__(self, names, args):
        self.robots = {name: AgvMetrics() for name in names}
        self.threshold = getattr(args, 'congestion_speed', 0.03)
        self.window = getattr(args, 'congestion_window', 4.0)
        self.peer_radius = getattr(args, 'congestion_peer_radius', 1.0)
        self.queue_peak = Counter()
        self.queue = {}
        self.admission_wait_s = 0.0
        self.workstation_wait_s = Counter()
        self.product_workstation_wait_s = Counter()
        self.resource_wait_s = Counter()
        self.task_resource_wait_s = Counter()

    def observe_queues(self, **counts):
        self.queue.update(counts)
        for name, count in counts.items():
            self.queue_peak[name] = max(self.queue_peak[name], count)

    def report(self, fleet):
        elapsed = fleet.factory.time
        rate = lambda count: count * 3600 / elapsed if elapsed else 0
        cycles = defaultdict(list)
        station_busy = Counter()
        station_visits = Counter()
        station_configured = Counter()
        station_reworked = Counter()
        by_product = defaultdict(list)
        completed = Counter()
        for task in fleet.manager.tasks.values():
            by_product[task.product_id].append(fleet.task_times.get(task.task_id, {}))
            if task.state == 'COMPLETED':
                completed[task.agv_id] += 1
        product_rows = []
        for product in fleet.factory.products.values():
            key = product.product_id
            created = fleet.created_at.get(key, product.history[0]['sim_time_s'])
            terminal = fleet.completed_at.get(key)
            cycle = terminal - created if terminal is not None else None
            if cycle is not None:
                cycles[product.variant].append(cycle)
            processing = Counter()
            active = None
            reworked = False
            for event in product.history:
                if event['event'] == 'processing_started':
                    active = event
                elif event['event'] == 'processing_finished':
                    station = fleet.factory.stations[event['station']]
                    duration = active['duration_s']
                    station_busy[station.station_id] += duration
                    station_configured[station.station_id] += duration
                    station_visits[station.station_id] += 1
                    station_reworked[station.station_id] += station.area == 'Rework' or (
                        station.area == 'Quality' and reworked
                    )
                    reworked |= station.area == 'Rework'
                    processing[station.area] += duration
                    active = None
            if active:
                key_station = active['station']
                partial = max(0, min(elapsed, active['finish_due_s']) - active['sim_time_s'])
                station_busy[key_station] += partial
                processing[fleet.factory.stations[key_station].area] += partial
            transport_wait = loaded = 0
            for task in by_product[key]:
                if 'created' in task:
                    transport_wait += task.get('pickup', elapsed) - task['created']
                if 'pickup' in task:
                    loaded += task.get('delivery', elapsed) - task['pickup']
            product_rows.append({
                'product_id': key, 'type': product.variant, 'state': product.state,
                'location': product.location, 'created_s': created,
                'terminal_s': terminal, 'cycle_s': cycle,
                'wait_for_transport_s': transport_wait,
                'wait_for_workstation_s': self.product_workstation_wait_s[key],
                'loaded_transport_s': loaded, 'assembly_s': processing['Assembly'],
                'quality_s': processing['Quality'], 'rework_s': processing['Rework'],
                'completed_rework_cycles': sum(e['event'] == 'quality_decision' and e['after_rework']
                                               for e in product.history),
            })

        def station_row(ids, available):
            busy = sum(station_busy[key] for key in ids)
            visits = sum(station_visits[key] for key in ids)
            rework = sum(station_reworked[key] for key in ids)
            queue = sum(self.resource_wait_s[key] for key in ids)
            return {'processed': visits, 'busy_s': busy, 'total_time_s': available,
                    'available_s': max(0, available - busy),
                    'utilization_percent': min(100, 100 * busy / available) if available else 0,
                    'mean_processing_s': sum(station_configured[key] for key in ids) / visits if visits else None,
                    'docking_queue_wait_s': queue, 'rework_visits': rework,
                    'rework_frequency': rework / visits if visits else None}

        stations = {s.station_id: station_row([s.station_id], elapsed) for s in fleet.factory.stations.values()}
        areas = {}
        for area in sorted({s.area for s in fleet.factory.stations.values()}):
            ids = [s.station_id for s in fleet.factory.stations.values() if s.area == area]
            areas[area] = {**station_row(ids, elapsed * len(ids)),
                           'wait_for_workstation_s': self.workstation_wait_s[area],
                           'wait_for_dock_s': self.resource_wait_s[area]}

        agvs = {}
        for name, m in self.robots.items():
            robot = fleet.robots[name]
            task_seconds = sum(m.times[s] for s in ('navigation', 'task_wait', 'recovery'))
            agvs[name] = {
                'distance_m': m.distance_m if m.odom_samples else robot.distance_m,
                'distance_source': 'odometry' if m.odom_samples >= 2 else (
                    'insufficient_odometry' if m.odom_samples else 'navigation_feedback_estimate'),
                'completed_tasks': completed[name], 'navigation_s': m.times['navigation'],
                'task_execution_s': task_seconds, 'idle_s': m.times['idle'],
                'operational_wait_s': m.times['waiting'], 'task_wait_s': m.times['task_wait'],
                'recovery_s': m.times['recovery'], 'unresolved_s': m.times['unresolved'],
                'recovery_episode_s': m.times['recovery'] + m.times['recovery_episode'],
                'shared_resource_wait_estimate_s': m.times['resource_wait'],
                'utilization_percent': min(100, 100 * task_seconds / elapsed) if elapsed else 0,
                'navigation_failures': robot.nav_failures, 'retries': m.retries,
                'successful_recoveries': m.recoveries,
                'unresolved_recoveries': int(robot.task_id != '' and robot.recovery_started is not None),
                'service_arrivals': robot.service_arrivals, 'dock_entries': robot.dock_entries,
                'safety_samples': m.safety_samples,
                'safety_stop_events': m.safety_counts['stop'], 'safety_slow_events': m.safety_counts['slow'],
                'congestion_episodes': m.congestion_count, 'congestion_s': m.congestion_s,
                'potential_peer_blocking_s': m.peer_congestion_s,
            }
        finished = [r for r in product_rows if r['cycle_s'] is not None]
        production = {
            'generated': len(product_rows), 'completed': sum(r['state'] == 'COMPLETED' for r in product_rows),
            'rejected': sum(r['state'] == 'REJECTED' for r in product_rows),
            'in_progress': len(product_rows) - len(finished),
            'tasks_generated': len(fleet.manager.tasks), 'tasks_completed': sum(completed.values()),
            'terminal_per_sim_hour': rate(len(finished)),
            'dispatch_per_sim_hour': rate(sum(r['state'] == 'COMPLETED' for r in product_rows)),
            'cycle_time': stats([r['cycle_s'] for r in finished]),
            'cycle_time_by_type': {k: stats(cycles[k]) for k in sorted({r['type'] for r in product_rows})},
            'wait_for_transport_s': sum(r['wait_for_transport_s'] for r in product_rows),
            'wait_for_workstation_s': sum(self.workstation_wait_s.values()),
            'completed_rework_cycles': sum(r['completed_rework_cycles'] for r in product_rows),
            'processing_s_by_station_type': {area: row['busy_s'] for area, row in areas.items()},
        }
        return production, stations, areas, agvs, product_rows
