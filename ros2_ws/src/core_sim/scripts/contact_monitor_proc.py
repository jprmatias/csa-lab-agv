#!/usr/bin/env python3
"""Stand-alone Gazebo contact monitor process (P4). Used by gazebo_contacts.GazeboContactsProcess.

It runs the unchanged GazeboContacts class (same 252-topic subscription, same ground filter, same coverage check,
same report fields) in its own interpreter, so the gz-transport callbacks no longer share a GIL with the fleet harness.
Protocol on stdin/stdout, one JSON object per line:
  start:  child -> {"ok": true, "topics": [...], "covered": true}   or {"ok": false, "error": "..."}
  parent -> "report"  child -> {"report": {...GazeboContacts.report()...}, "perf": {"callbacks": n, "cpu_s": s}}
  parent -> "close" (or EOF)  child unsubscribes and exits.
Usage: contact_monitor_proc.py WORLD_SDF AGV_NAME [AGV_NAME ...]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from gazebo_contacts import GazeboContacts
    world, names = sys.argv[1], sys.argv[2:]
    out = sys.stdout
    try:
        monitor = GazeboContacts(names, world)
    except Exception as exc:  # RuntimeError('Incomplete Gazebo contact coverage ...') is retried by the harness
        out.write(json.dumps({'ok': False, 'error': f'{exc}'}) + '\n')
        out.flush()
        return 1
    out.write(json.dumps({'ok': True, 'topics': list(monitor.topics), 'covered': monitor.covered}) + '\n')
    out.flush()
    t0 = time.monotonic()
    for line in sys.stdin:
        command = line.strip()
        if command == 'report':
            out.write(json.dumps({'report': monitor.report(),
                                  'perf': {'cpu_s': round(time.process_time(), 2),
                                           'wall_s': round(time.monotonic() - t0, 1)}}) + '\n')
            out.flush()
        elif command == 'close':
            break
    monitor.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
