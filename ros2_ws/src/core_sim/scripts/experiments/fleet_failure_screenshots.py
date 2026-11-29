"""Capture the actual interactive dashboard before and after the 600 s shutdown."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from csa2d.cli import parse_config
from csa2d.engine import Simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    import pygame as pg
    from csa2d.gui import FactoryApp

    _, cfg, _ = parse_config(['--layout', 'wp03_plus_xl', '--agvs', '15', '--planner', 'dijkstra_ca',
                              '--allocator', 'core_fifo', '--seed', '3', '--arrival-mode', 'dynamic',
                              '--demand-arrivals', 'poisson', '--lcr-policy', 'v6', '--cm-forward-polygon',
                              '--final-return-home', '--stress-test-seed', '3'])
    sim = Simulation(cfg)
    sim.run(max_steps=11999)
    assert sim.t == 599.95 and not sim.finished
    pg.display.init()
    pg.font.init()
    app = FactoryApp(pg.display.set_mode((1600, 900)), cfg, ui_scale=115)
    app.sim = sim
    app.on_sim_replaced()
    try:
        app.draw()
        pg.image.save(app.screen, args.out_dir / '01_before.png')
        button = next(r for r, name in app.buttons if name == 'Stress Test')
        app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=button.center))
        app.advance(cfg.dt, wall_budget=None)
        assert sim.fleet_failure and sim.fleet_failure.t == 600
        while sim.t < 660 and not sim.finished:
            sim.step()
            app.monitor.after_step()
        app.panel.dirty = True
        app._fps.clear()  # capture frames are separated by headless stepping, outside a normal GUI loop
        app.draw()
        pg.image.save(app.screen, args.out_dir / '02_after.png')
        app.select(next(iter(sim.fleet_failure.robots)), show=True)
        app._fps.clear()
        app.draw()
        pg.image.save(app.screen, args.out_dir / '03_offline_inspector.png')
        print(f'{sim.t:.2f} s, five offline: {", ".join(sim.fleet_failure.robots)}')
    finally:
        app.close()
        pg.quit()


if __name__ == '__main__':
    main()
