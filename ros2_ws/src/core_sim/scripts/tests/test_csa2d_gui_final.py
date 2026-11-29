"""Presentation scaling, persistent ACO readouts and the optional engine process."""
from __future__ import annotations

import copy
import json
import math
import time

import pytest

from csa2d.engine import SimConfig, Simulation
from csa2d.gui import FactoryApp, UI_SCALES
from csa2d.gui_monitor import pheromone_global_view, pheromone_view
from csa2d.gui_panels import TABS
from csa2d.gui_worker import POSE_HISTORY
from csa2d.metrics import export


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame
    pygame.display.init()
    pygame.font.init()
    yield pygame
    pygame.quit()


def config(**changes):
    options = dict(layout='wp03_plus_xl', agvs=5, products=2, planner='aco_2b', allocator='rolling_horizon',
                   lcr_policy='v6', cm_forward_polygon=True, final_return_home=True, seed=3)
    options.update(changes)
    return SimConfig(**options)


@pytest.mark.parametrize('size', [(1366, 768), (1600, 900), (1920, 1080)])
def test_scaled_ui_geometry_and_hit_testing(pg, size, monkeypatch):
    app = FactoryApp(pg.display.set_mode(size), config(arrival_mode='dynamic', production_duration=1800), paused=True)
    initial = app.sim.snapshot()
    assert app.font.get_height() > 15 and app.kpi.get_height() > app.title.get_height()
    previous = 0
    for scale in UI_SCALES:
        app.set_ui_scale(scale)
        app.draw()
        assert app.font.get_height() > previous
        previous = app.font.get_height()
        toolbar = pg.Rect(0, 0, size[0], app.bar_height)
        buttons = [rect for rect, _ in app.buttons]
        assert all(toolbar.contains(rect) for rect in buttons)
        for i, rect in enumerate(buttons):
            assert not any(rect.colliderect(other) for other in buttons[i + 1:])
        side, map_rect = app.panel.rect, app.camera.viewport
        assert side.right == map_rect.left and map_rect.top == toolbar.bottom
        keys = list(app.panel.tab_rects)
        assert len(keys) == len(TABS)
        for rect, name in keys:
            assert side.contains(rect) and rect.bottom < app.panel.body.top
            label = dict(TABS)[name]
            assert app.font.size(label)[0] <= rect.width - app.px(6)
            app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=rect.center))
            assert app.panel.tab == name
            app.draw()
        app.set_tab('metrics')
        app.panel.scroll['metrics'] = 0
        app.draw()
        monkeypatch.setattr(pg.mouse, 'get_pos', lambda: app.panel.body.center)
        app.handle(pg.event.Event(pg.MOUSEWHEEL, y=-5, x=0))
        expect = max(0, app.panel.content_h - app.panel.body.height)
        assert app.panel.scroll['metrics'] == min(expect, 5 * app.px(58))
        app.handle(pg.event.Event(pg.MOUSEWHEEL, y=-999, x=0))
        assert app.panel.scroll['metrics'] == expect
        app.action('Settings')
        app.draw()
        assert pg.Rect((0, 0), size).contains(app.settings.rect)
        assert all(app.settings.rect.contains(rect) for rect, _, _ in app.settings.widgets)
        app.settings.scroll = app.settings.content_h
        app.draw()
        assert any(kind == 'field' and payload == 'drain' for _, kind, payload in app.settings.widgets)
        app.action('Settings')
        app.action('Sidebar')
        app.draw()
        assert app.camera.viewport.left == app.px(26)
        app.action('Sidebar')
        app.action('Fit')
        app.draw()
        assert app.camera.scale == pytest.approx(app.camera.fit_scale)
    assert app.sim.snapshot() == initial


@pytest.mark.parametrize('planner', ['aco_2b', 'aco_2c'])
def test_destination_decay_and_global_max_are_read_only(pg, planner, monkeypatch):
    app = FactoryApp(pg.display.set_mode((1366, 768)), config(planner=planner), paused=True)
    p, graph = app.sim.planner, app.sim.graph
    size = len(graph.edges)
    a, b = [2.] * size, [5.] * size
    a[0], b[0] = 4, 20
    a[3], b[3] = 12, 1
    p.colony.pher.update({0: [a, 2., 5.], 2: [b, 5., 15.]})
    memory = copy.deepcopy(p.colony.pher)
    now = 23.
    v1, _ = pheromone_view(p, 0, now)
    v2, _ = pheromone_view(p, 2, now)
    all_values, info = pheromone_global_view(p, now)
    assert v1[3] == pytest.approx(1 + 5 * math.exp(-(now - 5) / p.ap.memory_s))
    assert all_values == {i: max(v1[i], v2[i]) for i in range(size)}
    assert info['destinations'] == 2 and all_values[1] == 1
    assert p.colony.pher == memory
    app.sim.t = now
    app.set_tab('congestion')
    assert app.set_overlay('pheromone') and app.pher_mode == 'global'
    counted = []
    line = pg.draw.line

    def capture(surface, colour, start, end, width=1):
        if colour == '#53606e':
            counted.append((start, end))
        return line(surface, colour, start, end, width)

    monkeypatch.setattr(pg.draw, 'line', capture)
    app.draw()
    assert len(counted) == len(set(app.monitor.edge_key.values()))
    assert len(app._overlay_data[1]) <= 2
    assert app.overlay_info['vmin'] == 1
    app.panel.click('pher_mode', 'destination')
    app.panel.click('pher_goal', 1)
    app.draw()
    assert app.overlay_info['goal'] == app.pher_goal_index()
    assert p.colony.pher == memory
    app.reset(config(planner='dijkstra_ca'))
    assert pheromone_global_view(app.sim.planner, now) is None and not app.set_overlay('pheromone')


def poll_until(app, cond, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.advance(.016)
        if cond():
            return
        assert app.worker.process.exitcode is None, app.notice
        time.sleep(.008)
    pytest.fail(f'worker did not reach condition (step {app.sim.k})')


def deterministic_metrics(data):
    if isinstance(data, dict):
        return {k: deterministic_metrics(v) for k, v in data.items()
                if k not in ('performance', 'coordination_round_max_s')
                and not any(token in k for token in ('compute', 'wall', 'runtime'))}
    if isinstance(data, list):
        return [deterministic_metrics(e) for e in data]
    return data


@pytest.mark.parametrize('policy', ['v3', 'v6'])
def test_process_matches_headless_and_sync_with_ui_changes(pg, policy, tmp_path):
    cfg = config(lcr_policy=policy, cm_forward_polygon=policy == 'v6')
    headless = Simulation(cfg)
    headless.run()
    expected = export(headless, tmp_path / 'headless')
    sync = FactoryApp(pg.display.set_mode((1366, 768)), cfg)
    sync.speed_index = 6
    while not sync.sim.finished:
        sync.advance(.11, wall_budget=None)
    assert sync.sim.snapshot() == headless.snapshot()
    assert sync.sim.bus.log == headless.bus.log

    app = FactoryApp(pg.display.get_surface(), cfg, paused=True, execution='process', out_dir=tmp_path / 'process')
    process = app.worker.process
    receiver = app.worker._receiver
    try:
        poll_until(app, lambda: app._live is not None and hasattr(app.sim, 'worker_stats'))
        assert app._live.k == 0
        app.speed_index = 6
        app.action('Play')
        poll_until(app, lambda: app._live.k > 30)
        app.action('Play')
        poll_until(app, lambda: app._applied_controls is not None and not app._applied_controls.playing)
        time.sleep(.15)
        app.advance(0)
        paused_at = app._live.k
        time.sleep(.12)
        app.advance(0)
        assert app._live.k == paused_at
        app.action('Reset')
        poll_until(app, lambda: app._live is not None and hasattr(app.sim, 'worker_stats'))
        assert app._live.k == app.sim.k == 0 and not app.monitor.events
        assert app.worker.frames._maxsize == app.worker.details._maxsize == 1
        app.action('Play')
        deadline = time.monotonic() + 35
        for i in range(5000):
            assert time.monotonic() < deadline, app.notice
            app.advance(.013)
            if i % 17 == 0:
                tab = TABS[(i // 17) % len(TABS)][0]
                app.set_tab(tab)
                app.select('agv_01')
                app.flags['Traffic'] = True
                app.set_overlay(('off', 'pheromone', 'occupancy', 'lcr_wait')[(i // 17) % 4])
                app.pher_mode = 'destination' if i % 2 else 'global'
                app.set_ui_scale(UI_SCALES[(i // 17) % len(UI_SCALES)])
                app.draw()
            if app.sim.finished and app._live.finished:
                break
            assert len(app._live.history) <= POSE_HISTORY
            assert process.exitcode is None, app.notice
            time.sleep(.007)
        assert app.sim.finished
        assert app.sim.outcome == headless.outcome and app.sim.t == headless.t
        assert app._live.history[-1][2] == tuple((a.body.x, a.body.y, a.body.yaw) for a in headless.agvs.values())
        assert app.sim.final_parking.parked == headless.final_parking.parked
        result = tmp_path / 'process'
        assert (result / 'events.jsonl').read_bytes() == (tmp_path / 'headless' / 'events.jsonl').read_bytes()
        assert deterministic_metrics(json.loads((result / 'metrics.json').read_text())) == deterministic_metrics(expected)
    finally:
        app.close()
    assert not process.is_alive() and process.exitcode == 0
    assert not receiver.is_alive()
