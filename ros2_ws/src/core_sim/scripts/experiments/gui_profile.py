#!/usr/bin/env python3
"""Measure the CSA 2D GUI frame loop (docs/csa2d/CSA_2D_GUI_REDESIGN_AND_PERFORMANCE_REPORT.md).

Runs the REAL FactoryApp loop of csa2d.gui.main (events -> advance(elapsed) -> draw -> flip, clock.tick(fps)) on a
deterministic, pre-rolled scenario and records, per frame: wall time of each part, simulated time advanced, and the
engine's own per-subsystem wall time (Simulation.metrics.perf). Every (fleet, speed, view) measurement starts from a
deep copy of the same pre-rolled state, so before/after runs see identical simulations.

  python experiments/gui_profile.py --label before --fleets 5,15,25,30 --speeds 5,10,20,40 --seconds 12
  python experiments/gui_profile.py --label before --display real ...    (opens a window: WSLg / X11 cost included)

Views: normal (default flags), routes (Routes on), overlay / tabs (only when the app supports them).
Output: results/gui_perf/<label>_<display>.json and a markdown table on stdout.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
OUT = HERE.parents[3] / 'results' / 'gui_perf'


def rss_mb(pid='self'):
    with open(f'/proc/{pid}/statm') as f:
        return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2 ** 20


def pct(xs, q):
    if not xs:
        return float('nan')
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def scenario(n, planner, allocator, duration=1800):
    from csa2d.cli import parse_config
    from csa2d.gui import gui_config
    argv = ['--agvs', str(n), '--arrival-mode', 'saturated', '--production-duration', str(duration), '--seed', '1',
            '--planner', planner, '--allocator', allocator, '--lcr-policy', 'v6', '--cm-forward-polygon']
    parser, cfg, _ = parse_config(argv, gui=True)
    return gui_config(parser, cfg, argv)


def wrap(obj, name, acc, key):
    fn = getattr(obj, name, None)
    if fn is None:
        return

    def timed(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t0
    setattr(obj, name, timed)


def apply_view(app, view):
    """Configure one measured view. Returns False if the app does not support it (then it is skipped)."""
    if view == 'normal':
        return True
    if view == 'routes':
        if 'Routes' not in app.flags:
            return False
        app.flags['Routes'] = True
        return True
    if view in ('global', 'destination'):
        if not hasattr(app, 'pher_mode') and view == 'global':
            return False
        if hasattr(app, 'pher_mode'):
            app.pher_mode = view
        app.set_tab('congestion')
        return app.set_overlay('pheromone')
    if view.startswith('overlay:'):
        fn = getattr(app, 'set_overlay', None)
        return bool(fn and fn(view.split(':', 1)[1]))
    if view.startswith('tab:'):
        fn = getattr(app, 'set_tab', None)
        return bool(fn and fn(view.split(':', 1)[1]))
    return False


def load_gui(path):
    """csa2d.gui, or a frozen GUI module file (e.g. results/gui_perf/legacy/gui_before.py) loaded inside the csa2d
    package so its relative imports resolve against the current engine."""
    if not path:
        from csa2d import gui
        return gui
    import importlib.util
    import csa2d
    spec = importlib.util.spec_from_file_location('csa2d._gui_frozen', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def measure(pg, gui, base_sim, cfg, speed, view, seconds, fps, size, execution='sync', full_run=False):
    screen = pg.display.set_mode(size, pg.RESIZABLE)
    process = execution == 'process'
    if process:
        app = gui.FactoryApp(screen, cfg, paused=True, execution='process', starting_sim=base_sim)
    else:
        app = gui.FactoryApp(screen, cfg, paused=True)
        app.sim = copy.deepcopy(base_sim)
        if hasattr(app, 'on_sim_replaced'):
            app.on_sim_replaced()
    try:
        app.speed_index = gui.SPEEDS.index(speed)
        if not apply_view(app, view):
            return None
        if process:
            deadline = time.perf_counter() + 25
            while not hasattr(app.sim, 'worker_stats') or app._live is None:
                app.advance(0)
                if app.worker.process.exitcode is not None:
                    raise RuntimeError(f'worker exited {app.worker.process.exitcode}')
                if time.perf_counter() > deadline:
                    raise RuntimeError('worker startup exceeded 25 s')
                time.sleep(.005)
        return sample_frames(pg, app, speed, view, seconds, fps, process, full_run)
    finally:
        if process:
            app.close()


def sample_frames(pg, app, speed, view, seconds, fps, process, full_run):
    app.draw()  # cold-view allocation is outside the sustained-play window, for each execution mode
    parts = {}
    for name, key in (('draw_map', 'map'), ('sidebar', 'sidebar'), ('toolbar', 'toolbar'),
                      ('map_surface', 'map_static')):
        wrap(app, name, parts, key)
    steps = {}
    if not process:
        real_step = app.sim.step

        def timed_step():
            before = time.perf_counter()
            try:
                return real_step()
            finally:
                steps[app.sim.k] = (time.perf_counter() - before) * 1000

        app.sim.step = timed_step
    state = lambda: app._live if process else app.sim
    worker_stats = lambda: app.sim.worker_stats
    wmetrics = worker_stats() if process else None
    perf0 = dict(wmetrics.engine_perf if process else app.sim.metrics.perf)
    sim_w0 = wmetrics.wall_elapsed if process else app.sim.wall_elapsed
    previous_cpu = wmetrics.cpu_s if process else 0.0
    publish0 = wmetrics.publishing if process else (0, 0, 0.0, 0.0)
    ipc_perf0 = app.perf.get('ipc_detail_bytes', 0), app.perf.get('ipc_details', 0)
    t_sim0, k0 = state().t, state().k
    k_seen = k0
    clock = pg.time.Clock()
    frames, sim_dt, adv_t, draw_t, flip_t, ev_t = [], [], [], [], [], []
    latency, updates, motion_times, engine_age, delivery_age, sizes = [], [], [], [], [], []
    old_poses = None
    c0, w0 = time.process_time(), time.perf_counter()
    rss0 = rss_mb()
    pid = app.worker.process.pid if process else 'self'
    child_peak = rss_mb(pid) if process else 0
    last = last_update = last_motion = w0
    sample_at = w0
    input_due = w0 + .037
    app.playing = True
    monitor_phase = {}
    timing_sample_i = -1
    done = False
    while time.perf_counter() - w0 < seconds and not done:
        elapsed = clock.tick(fps) / 1000
        t1 = time.perf_counter()
        # Estimate input queue delay for arrivals independent of frame boundaries.
        while input_due <= t1:
            latency.append((t1 - input_due) * 1000)
            input_due += .037
        for event in pg.event.get():
            app.handle(event)
        if not app.running:
            raise KeyboardInterrupt('GUI window closed')
        t2 = time.perf_counter()
        app.advance(elapsed)
        t3 = time.perf_counter()
        step = state()
        if step.k != k_seen:
            updates.append((t3 - last_update) * 1000)
            last_update = t3
            k_seen = step.k
        if process:
            if app.worker_samples and app.worker_samples[-1][1] != timing_sample_i:
                _, timing_sample_i, age, delivery, nbytes, _ = app.worker_samples[-1]
                engine_age.append(age)
                delivery_age.append(delivery)
                sizes.append(nbytes)
            stats = worker_stats()
            steps.update((k, ms) for k, ms in stats.steps if k > k0)
        pose = app.display_poses()
        if old_poses is not None and any(abs(x - old_poses[n][0]) + abs(y - old_poses[n][1]) > .002
                                         for n, (x, y, _) in pose.items()):
            motion_times.append((t3 - last_motion) * 1000)
            last_motion = t3
        old_poses = pose
        app.draw()
        t4 = time.perf_counter()
        pg.display.flip()
        t5 = time.perf_counter()
        done = app.sim.finished
        cp = app.sim.continuous
        phase = cp.phase if cp is not None else app.sim.parking_status
        monitor_phase[phase] = monitor_phase.get(phase, 0) + t5 - last
        if process and t5 - sample_at > .5:
            child_peak = max(child_peak, rss_mb(pid))
            sample_at = t5
        frames.append(t5 - last)
        ev_t.append(t2 - t1)
        adv_t.append(t3 - t2)
        draw_t.append(t4 - t3)
        flip_t.append(t5 - t4)
        sim_dt.append(step.t)
        last = t5
    wall = time.perf_counter() - w0
    cpu = time.process_time() - c0
    wmetrics = worker_stats() if process else None
    worker_cpu = wmetrics.cpu_s - previous_cpu if process else 0
    latest_perf = wmetrics.engine_perf if process else app.sim.metrics.perf
    perf = {k: v - perf0.get(k, 0.0) for k, v in latest_perf.items()}
    sim_wall = (wmetrics.wall_elapsed if process else app.sim.wall_elapsed) - sim_w0
    n = len(frames)
    mean_ms = lambda xs: 1000 * statistics.fmean(xs) if xs else 0.0
    frame_ms = [1000 * f for f in frames]
    step_ms = list(steps.values())
    app_perf = getattr(app, 'perf_totals', lambda: {})()
    sim_end = state()
    if full_run and not app.sim.finished:
        print(f'# run did not terminate within {seconds:g} wall seconds', flush=True)
    achieved = (sim_end.t - t_sim0) / wall
    communications = {}
    if process:
        published = [v - v0 for v, v0 in zip(wmetrics.publishing, publish0)]
        detail_count = app.perf.get('ipc_details', 0) - ipc_perf0[1]
        detail_bytes = app.perf.get('ipc_detail_bytes', 0) - ipc_perf0[0]
        communications = {
            'state_age_ms_p95': pct(engine_age, 95), 'ipc_delivery_to_ui_ms_p95': pct(delivery_age, 95),
            'mean_fast_packet_kib': statistics.fmean(sizes) / 1024 if sizes else 0,
            'mean_detail_packet_kib': detail_bytes / detail_count / 1024 if detail_count else 0,
            'worker_snapshot_ms_per_wall_s': 1000 * (published[2] + published[3]) / wall,
            'ui_ipc_receive_ms_per_frame': 1000 * app.perf.get('ipc_reads', 0) / n,
        }
    return {
        'agvs': len(app.sim.agvs), 'speed': speed, 'view': view, 'frames': n, 'wall_s': round(wall, 2),
        'fps': round(n / wall, 1), 'execution': 'process' if process else 'sync',
        'frame_ms_mean': round(statistics.fmean(frame_ms), 2), 'frame_ms_p50': round(pct(frame_ms, 50), 2),
        'frame_ms_p95': round(pct(frame_ms, 95), 2), 'frame_ms_p99': round(pct(frame_ms, 99), 2),
        'frame_ms_max': round(max(frame_ms), 2), 'sim_s_per_wall_s': round(achieved, 2), 'requested': speed,
        'speed_ratio': round(achieved / speed, 3), 'pose_update_hz': round(len(updates) / wall, 2),
        'pose_gap_p95_ms': pct(updates, 95), 'pose_gap_max_ms': max(updates, default=0),
        'visible_motion_gap_p95_ms': pct(motion_times, 95), 'visible_motion_gap_max_ms': max(motion_times, default=0),
        'input_p95_ms': pct(latency, 95), 'input_p99_ms': pct(latency, 99),
        'cpu_util': round((cpu + worker_cpu) / wall, 3), 'gui_cpu_util': round(cpu / wall, 3),
        'rss_mb_start': round(rss0, 1), 'rss_mb_end': round(rss_mb(), 1), 'worker_rss_sample_peak_mb': child_peak,
        'maxrss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), **communications,
        'ms_per_frame': {'events': round(mean_ms(ev_t), 3), 'advance': round(mean_ms(adv_t), 3),
                         'draw': round(mean_ms(draw_t), 3), 'flip': round(mean_ms(flip_t), 3),
                         **{k: round(1000 * v / n, 3) for k, v in parts.items()},
                         **{f'app.{k}': round(1000 * v / n, 3) for k, v in app_perf.items() if 'bytes' not in k}},
        'engine_ms_per_frame': {k: round(1000 * v / n, 3) for k, v in sorted(perf.items())},
        'engine_step_ms_per_frame': round(1000 * sim_wall / n, 3),
        'sim_t_start': t_sim0, 'sim_t_end': round(sim_end.t, 3), 'steps': sim_end.k - k0,
        'step_samples': len(step_ms), 'step_ms_p50': round(pct(step_ms, 50), 3),
        'step_ms_p99': round(pct(step_ms, 99), 3), 'step_ms_max': round(max(step_ms, default=0), 2),
        'steps_over_16ms': sum(s > 16 for s in step_ms),
        'phase_wall_s': {k: round(v, 2) for k, v in monitor_phase.items()},
        'outcome': app.sim.outcome, 'finished': app.sim.finished,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', required=True)
    ap.add_argument('--fleets', default='5,15,25,30')
    ap.add_argument('--speeds', default='5,10,20,40')
    ap.add_argument('--views', default='normal')
    ap.add_argument('--seconds', type=float, default=12.0)
    ap.add_argument('--preroll', type=float, default=600.0, help='simulated seconds run headless before measuring')
    ap.add_argument('--planner', default='aco_2b')
    ap.add_argument('--allocator', default='rolling_horizon')
    ap.add_argument('--display', choices=('dummy', 'real'), default='dummy')
    ap.add_argument('--size', default='1600x900')
    ap.add_argument('--fps', type=int, default=60)
    ap.add_argument('--execution', choices=('sync', 'process'), default='sync')
    ap.add_argument('--out-dir', type=Path, default=OUT)
    ap.add_argument('--checkpoint', type=Path, help='folder containing a frozen csa2d GUI package subset')
    ap.add_argument('--duration', type=float, default=1800, help='saturated arrival window in simulated seconds')
    ap.add_argument('--full-run', action='store_true', help='record run phases until termination or --seconds')
    ap.add_argument('--gui-file', default='', help='measure a frozen GUI module file instead of csa2d.gui')
    a = ap.parse_args(argv)
    if a.display == 'dummy':
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ.setdefault('PYTHONHASHSEED', '0')
    import pygame as pg
    if a.checkpoint:
        import csa2d
        csa2d.__path__.insert(0, str(a.checkpoint.resolve() / 'csa2d'))
    from csa2d.engine import Simulation
    pg.display.init()
    pg.font.init()
    size = tuple(int(v) for v in a.size.split('x'))
    gui = load_gui(a.gui_file)
    rows = []
    try:
        for n in [int(x) for x in a.fleets.split(',')]:
            cfg = scenario(n, a.planner, a.allocator, a.duration)
            base = Simulation(cfg)
            t0 = time.perf_counter()
            while base.t < a.preroll and not base.finished:
                base.step()
            print(f'# preroll n={n} to t={base.t:.0f} in {time.perf_counter() - t0:.1f}s', flush=True)
            for view in a.views.split(','):
                for sp in [float(x) if '.' in x else int(x) for x in a.speeds.split(',')]:
                    r = measure(pg, gui, base, cfg, sp, view, a.seconds, a.fps, size, a.execution, a.full_run)
                    if r is None:
                        print(f'# view {view} not supported', flush=True)
                        break
                    r.update(label=a.label, display=a.display, planner=a.planner, allocator=a.allocator,
                             size=a.size, video_driver=pg.display.get_driver(), gui_file=a.gui_file or 'csa2d/gui.py')
                    rows.append(r)
                    print(json.dumps({k: r[k] for k in ('agvs', 'speed', 'view', 'fps', 'frame_ms_p95', 'frame_ms_max',
                                                         'sim_s_per_wall_s', 'cpu_util')}), flush=True)
    finally:
        pg.quit()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    path = a.out_dir / f'{a.label}_{a.display}_{a.planner}_{a.allocator}.json'
    with path.open('w') as output:
        json.dump(rows, output, indent=1)
    print(f'# {len(rows)} rows -> {path}')
    print('| AGVs | speed | view | FPS | frame ms mean / p95 / p99 / max | sim s per wall s (requested) | advance ms | draw ms | flip ms | CPU |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        m = r['ms_per_frame']
        print(f"| {r['agvs']} | {r['speed']}× | {r['view']} | {r['fps']} | {r['frame_ms_mean']} / {r['frame_ms_p95']} / "
              f"{r['frame_ms_p99']} / {r['frame_ms_max']} | {r['sim_s_per_wall_s']} ({r['speed']}) | {m['advance']} | "
              f"{m['draw']} | {m['flip']} | {r['cpu_util']:.0%} |")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
