#!/usr/bin/env python3
"""Stop descendants identified by this supervisor's unique inherited run token."""

import os
from pathlib import Path
import signal
import sys
import time


def members(token):
    marker = os.fsencode('CSA_NAV_RUN_TOKEN=' + token)
    result = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name) in (os.getpid(), os.getppid()):
            continue
        try:
            if marker in proc.joinpath('environ').read_bytes().split(b'\0'):
                result.append(int(proc.name))
        except (OSError, ProcessLookupError):
            continue
    return result


def main():
    token = sys.argv[1]
    if not token or token != os.environ.get('CSA_NAV_RUN_TOKEN'):
        raise SystemExit('Cleanup requires the current run token')
    for sig, grace in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        for pid in members(token):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        until = time.monotonic() + grace
        while members(token) and time.monotonic() < until:
            time.sleep(.2)
    remaining = members(token)
    print(f'[CLEANUP] remaining owned processes={remaining}')
    return int(bool(remaining))


if __name__ == '__main__':
    raise SystemExit(main())
