#!/usr/bin/env python3
"""Real screenshots of the CSA 2D dashboard (docs/csa2d/CSA_2D_GUI_REDESIGN_AND_PERFORMANCE_REPORT.md).

Renders the actual FactoryApp (SDL dummy display, off-screen) after running a deterministic scenario through the GUI's
own advance() loop, then saves the window surface for each view. Nothing is drawn or edited outside the application.

  python experiments/gui_screenshots.py --out ../../../../docs/csa2d/figs/gui_redesign
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE.parents[3] / 'docs' / 'csa2d' / 'figs' / 'gui_redesign'))
    ap.add_argument('--agvs', type=int, default=15)
    ap.add_argument('--until', type=float, default=900.0)
    ap.add_argument('--size', default='1600x900')
    ap.add_argument('--presentation', action='store_true', help='capture the final presentation set')
    ap.add_argument('--display', choices=('dummy', 'real'), default='dummy')
    a = ap.parse_args(argv)
    if a.display == 'dummy':
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ.setdefault('PYTHONHASHSEED', '0')
    import pygame as pg
    from csa2d import gui
    from csa2d.cli import parse_config
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    argv = ['--agvs', str(a.agvs), '--arrival-mode', 'saturated', '--production-duration', '1800', '--seed', '1',
            '--planner', 'aco_2b', '--allocator', 'rolling_horizon', '--lcr-policy', 'v6', '--cm-forward-polygon']
    parser, cfg, _ = parse_config(argv, gui=True)
    cfg = gui.gui_config(parser, cfg, argv)
    pg.display.init()
    pg.font.init()
    size = tuple(int(v) for v in a.size.split('x'))
    app = gui.FactoryApp(pg.display.set_mode(size), cfg, paused=False)
    app.speed_index = gui.SPEEDS.index(10)
    while app.sim.t < a.until and not app.sim.finished:
        app.advance(.05, wall_budget=None)
    app.playing = False
    sim = app.sim

    def shot(name):
        app.panel.dirty = True
        app.overlay_dirty = True
        app.draw()
        app.draw()
        pg.image.save(app.screen, str(out / f'{name}.png'))
        print('saved', out / f'{name}.png')

    if a.presentation:
        app.action('Fit')
        app.set_tab('overview')
        shot('01_overview')
        app.set_tab('metrics')
        shot('02_metrics')
        app.set_tab('tasks')
        decisions = [d for d in sim.allocator.decisions if 'winner' in d and len(d.get('bidders', {})) >= 2]
        if decisions:
            app.panel.click('decision', id(decisions[-1]))
        shot('03_rolling_horizon')
        app.panel.task_view = 'plans'
        shot('03b_petals')
        app.highlight_items((), None)
        app.set_tab('congestion')
        app.set_overlay('pheromone')
        app.pher_mode = 'global'
        shot('04_global_pheromones')
        app.pher_mode = 'destination'
        app.pher_follow = False
        app._pher_goal = max(sim.planner.colony.pher,
                             key=lambda g: max(sim.planner.colony.pher[g][0]) / sim.planner.colony.pher[g][1])
        shot('05_destination_pheromones')
        app.set_overlay('occupancy')
        shot('06_congestion_heatmap')
        app.set_overlay('off')
        app.action('Sidebar')
        app.action('Fit')
        shot('07_factory_fit')
        app.action('Sidebar')
        app.screen = pg.display.set_mode((1920, 1080))
        app.set_ui_scale(150)
        app.set_tab('overview')
        shot('08_overview_150_percent')
        pg.quit()
        return 0

    # an AGV that is driving a route, preferably involved in an active conflict
    pairs = sim.active_conflicts()
    routed = [n for n, x in sorted(sim.agvs.items()) if x.phase == 'ROUTE' and x.goal_active]
    pick = next((n for p in pairs for n in p if n in routed), routed[0] if routed else sorted(sim.agvs)[0])
    app.set_tab('overview')
    shot('01_overview')
    app.set_tab('metrics')
    shot('02_metrics')
    app.set_tab('congestion')
    app.set_overlay('occupancy')
    shot('03_congestion_traffic_density')
    app.set_overlay('lcr_wait')
    shot('03b_congestion_lcr_waiting')
    app.select(pick)
    app.pher_follow = True
    app.set_overlay('pheromone')
    shot('04_aco_pheromone')
    app.set_overlay('off')
    app.set_tab('tasks')
    dec = [d for d in sim.allocator.decisions if 'winner' in d and len(d.get('bidders', {})) >= 2]
    if dec:
        app.panel.click('decision', id(dec[-1]))
    shot('05_task_allocation_rolling_horizon')
    app.set_tab('traffic')
    if pairs:
        app.panel.click('conflict', pairs[0])
    shot('06_traffic_lcr')
    app.highlight_items((), None)
    app.select(None)
    app.action('Fit')
    app.set_tab('fleet')
    shot('07_fit_view_fleet')
    app.select(pick, show=True)
    app.camera.zoom(2.2, app.camera.screen(sim.agvs[pick].body.xy))
    shot('08_agv_inspector')
    app.action('Fit')
    app.set_tab('routing')
    shot('09_routing')
    app.set_tab('events')
    shot('10_events')
    pg.quit()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
