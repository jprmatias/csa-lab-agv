"""Validated, reproducible production events consumed at factory ticks."""
from __future__ import annotations

import math
from collections import deque


def schedule(rows, factory):
    if not isinstance(rows, list):
        raise ValueError('scenario events must be a JSON array')
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('each scenario event must be an object')
        at = row.get('at')
        if type(at) not in (int, float) or not math.isfinite(at) or at < 0:
            raise ValueError('scenario event "at" must be a nonnegative simulated time')
        kind = row.get('kind')
        priority = row.get('priority', 0)
        if type(priority) is not int:
            raise ValueError('scenario priority must be an integer')
        if kind == 'order':
            variant, quality = row.get('variant'), row.get('quality', 'OK')
            if not isinstance(variant, str) or variant not in factory.catalogue or quality not in ('OK', 'REWORK', 'REJECTED'):
                raise ValueError(f'invalid order variant or quality: {row}')
            units = row.get('count', 1)
            if type(units) is not int or units < 1:
                raise ValueError('order count must be a positive integer')
        elif kind == 'priority':
            targets = [key for key in ('product', 'task') if key in row]
            if len(targets) != 1 or not isinstance(row[targets[0]], str) or 'priority' not in row:
                raise ValueError('priority event requires a priority and one product or task ID')
        elif kind in ('warehouse_unavailable', 'warehouse_restored'):
            pass                      # Warehouse inbound/outbound closure (admission paused, no new pickups)
        elif kind in ('station_unavailable', 'station_restored'):
            station = row.get('station')
            if not isinstance(station, str) or station not in factory.stations:
                raise ValueError('station events require a Factory Core processing station ID')
        else:
            raise ValueError(f'unknown scenario event kind: {kind}')
    return deque(dict(row) for row in sorted(rows, key=lambda row: row['at']))
