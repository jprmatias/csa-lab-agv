"""GUI redesign: left tabbed monitoring sidebar, analysis overlays, zoom >= Fit, passive instrumentation.

See docs/csa2d/CSA_2D_GUI_REDESIGN_AND_PERFORMANCE_REPORT.md. Every test runs on the SDL dummy display.
"""
from __future__ import annotations

import copy
import math

import pytest

from csa2d.contracts import EVENT_KINDS
from csa2d.engine import SimConfig, Simulation


def cfg_small(**kw):
    base = dict(layout='wp03_plus_xl', agvs=5, planner='dijkstra_ca', allocator='core_fifo', arrival_mode='saturated',
                production_duration=150.0, drain_after_arrivals=True, max_drain_time=900.0, final_return_home=True,
                max_time=2400.0, lcr_policy='v6', cm_forward_polygon=True, seed=3)
    base.update(kw)
    return SimConfig(**base)


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame
    pygame.display.init()
    pygame.font.init()
    yield pygame
    pygame.quit()


def make_app(pg, cfg, size=(1600, 900)):
    from csa2d.gui import FactoryApp
    app = FactoryApp(pg.display.set_mode(size), cfg, paused=True)
    app.draw()
    return app


def roll(app, t):
    app.playing = True
    while app.sim.t < t and not app.sim.finished:
        app.advance(.05, wall_budget=None)
    app.playing = False


def click_widget(pg, app, kind, payload=None, pick=None):
    """Click a sidebar widget through real mouse events (scrolling it into view first)."""
    panel = app.panel
    app.draw()
    cands = [(r, k, p) for r, k, p in panel.widgets if k == kind and (payload is None or p == payload)]
    assert cands, (kind, payload)
    r, _, _ = cands[pick or 0]
    panel.scroll[panel.tab] = max(0, r.y - 20)
    app.draw()
    pos = (panel.body.x + r.centerx, panel.body.y + r.centery - panel.scroll[panel.tab])
    app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=pos))
    app.draw()


# ------------------------------------------------------------------------------------------------ layout
@pytest.mark.parametrize('size', [(1366, 768), (1600, 900), (1920, 1080)])
def test_layout_left_sidebar_and_fitted_map_at_common_resolutions(pg, size):
    app = make_app(pg, cfg_small(), size)
    w, h = size
    side, view = app.panel.rect, app.camera.viewport
    assert side.x == 0 and side.right == view.left and view.right == w and view.bottom == h
    assert .32 <= side.width / w <= .38
    cam = app.camera
    xmin, xmax, ymin, ymax = cam.bounds
    # aspect preserved and centred: the layout centre is the viewport centre, the layout fits inside the viewport
    cx, cy = cam.screen(((xmin + xmax) / 2, (ymin + ymax) / 2))
    assert abs(cx - view.centerx) <= 1 and abs(cy - view.centery) <= 1
    tl, br = cam.screen((xmin, ymax)), cam.screen((xmax, ymin))
    assert view.left <= tl[0] and br[0] <= view.right and view.top <= tl[1] and br[1] <= view.bottom
    # every tab is reachable and fits in the sidebar
    for rect, key in app.panel.tab_rects:
        assert side.contains(rect)


def test_tab_navigation_by_click_and_keys(pg):
    from csa2d.gui_panels import TABS
    app = make_app(pg, cfg_small())
    for rect, key in list(app.panel.tab_rects):
        app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=rect.center))
        app.draw()
        assert app.panel.tab == key
    for i, (key, _) in enumerate(TABS):
        app.handle(pg.event.Event(pg.KEYDOWN, key=getattr(pg, f'K_{i + 1}'), mod=0, unicode=str(i + 1)))
        assert app.panel.tab == key
    assert app.panel.tab != 'overview' and app.set_tab('overview') and not app.set_tab('nope')


def test_collapse_expand_and_resize_recompute_fit(pg):
    from csa2d.gui import COLLAPSED
    app = make_app(pg, cfg_small())
    fit_open = app.camera.scale
    app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=app.handle_rect().center))
    app.draw()
    assert app.sidebar_collapsed and app.camera.viewport.left == COLLAPSED
    assert app.camera.fitted and app.camera.scale == pytest.approx(app.camera.fit_scale) and app.camera.scale >= fit_open
    app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=app.handle_rect().center))
    app.draw()
    assert not app.sidebar_collapsed and app.camera.scale == pytest.approx(fit_open)
    # window resize: a fitted view is re-fitted; a user zoom is kept unless it falls below the new Fit
    app.screen = pg.display.set_mode((1366, 768))
    app.draw()
    assert app.camera.scale == pytest.approx(app.camera.fit_scale)
    app.camera.zoom(2.0, app.camera.viewport.center)
    zoomed = app.camera.scale
    app.screen = pg.display.set_mode((1920, 1080))
    app.draw()
    assert app.camera.scale == pytest.approx(max(zoomed, app.camera.fit_scale)) and not app.camera.fitted
    # dragging the sidebar edge changes its width (bounded) and the map follows
    edge = app.panel.rect.right
    app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=(edge, 500)))
    app.handle(pg.event.Event(pg.MOUSEMOTION, pos=(edge + 200, 500), rel=(200, 0), buttons=(1, 0, 0)))
    app.handle(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=(edge + 200, 500)))
    app.draw()
    assert app.panel.rect.right > edge and app.panel.rect.width <= .45 * 1920 + 1
    assert app.camera.viewport.left == app.panel.rect.right


def test_zoom_minimum_is_fit_and_fit_recentres(pg):
    app = make_app(pg, cfg_small())
    cam = app.camera
    fit, centre = cam.scale, (cam.x, cam.y)
    cam.zoom(.5, cam.viewport.center)
    assert cam.scale == pytest.approx(fit) and (cam.x, cam.y) == pytest.approx(centre)
    cam.zoom(3.0, (cam.viewport.x + 50, cam.viewport.y + 60))
    cam.pan(120, -80)
    assert cam.scale > fit and (cam.x, cam.y) != pytest.approx(centre)
    for _ in range(20):
        cam.zoom(1 / 1.2, (cam.viewport.right - 10, cam.viewport.bottom - 10))
    assert cam.scale == pytest.approx(fit) and (cam.x, cam.y) == pytest.approx(centre) and cam.fitted
    cam.zoom(2.0, cam.viewport.center)
    cam.pan(10_000, 10_000)                      # pan is clamped: the view centre stays inside the layout
    xmin, xmax, ymin, ymax = cam.bounds
    assert xmin <= cam.x <= xmax and ymin <= cam.y <= ymax
    app.action('Fit')
    assert cam.scale == pytest.approx(fit) and (cam.x, cam.y) == pytest.approx(centre)


def test_coordinate_transforms_render_and_hit_test_agree(pg):
    app = make_app(pg, cfg_small())
    roll(app, 30)
    cam = app.camera
    graph = app.sim.graph
    for factor, pan in ((1.0, (0, 0)), (2.7, (35, -20)), (9.0, (-140, 90))):
        if factor > 1:
            cam.zoom(factor, cam.viewport.center)
            cam.pan(*pan)
        app.draw()
        surf, pos = app.map_surface()
        for node in graph.nodes[::7]:
            sx, sy = cam.screen(node.xy)
            wx, wy = cam.world((sx, sy))
            assert abs(wx - node.x) <= 1 / cam.scale and abs(wy - node.y) <= 1 / cam.scale
            if app._map_whole:                  # the cached static map is drawn where the camera says
                xmin, _, _, ymax = cam.bounds
                lx = round((node.x - xmin) * cam.scale) + pos[0]
                ly = round((ymax - node.y) * cam.scale) + pos[1]
                assert abs(lx - sx) <= 1 and abs(ly - sy) <= 1
        # clicking an AGV at its drawn position selects it and opens the inspector
        name, (x, y, _) = next(iter(app.display_poses().items()))
        p = cam.screen((x, y))
        if cam.viewport.collidepoint(p):
            app.panel.set_tab('fleet')
            app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=p))
            app.handle(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=p))
            assert app.selected == name and app.panel.tab == 'agv'


# ------------------------------------------------------------------------------------------------ selection
def test_selection_persists_across_tabs_and_items_highlight(pg):
    app = make_app(pg, cfg_small())
    roll(app, 90)
    app.set_tab('fleet')
    click_widget(pg, app, 'select_agv', 'agv_03')
    assert app.selected == 'agv_03' and app.panel.tab == 'agv'
    for tab in ('overview', 'metrics', 'routing', 'traffic', 'events', 'tasks', 'congestion'):
        app.set_tab(tab)
        app.draw()
        assert app.selected == 'agv_03'
    app.set_tab('agv')                           # inspector entered from Congestion: Back returns there
    click_widget(pg, app, 'back')
    assert app.panel.tab == 'congestion'
    # task selection highlights the task's AGV and its destination station
    app.set_tab('tasks')
    app.draw()
    task = next(t for t in app.sim.manager.tasks.values() if t.state in ('ASSIGNED', 'IN_TRANSIT'))
    app.panel.click('task', task.task_id)
    assert app.highlight == ((task.agv_id,), task.destination)
    app.draw()
    # event selection highlights the event's AGVs
    app.set_tab('events')
    app.draw()
    rect, kind, payload = next(w for w in app.panel.widgets if w[1] == 'event' and w[2][1])
    app.panel.click(kind, payload)
    assert app.highlight[0] == payload[1] and app.panel.selected_event == payload[0]
    app.panel.click('clear_highlight', None)
    assert app.highlight == ((), None)


def test_every_sidebar_widget_and_toolbar_button_works(pg):
    from csa2d.gui_panels import TABS
    app = make_app(pg, cfg_small(planner='aco_2b', allocator='rolling_horizon'))
    roll(app, 120)
    app.select('agv_02')
    for key, _ in TABS:
        app.set_tab(key)
        app.draw()
        seen = set()
        for _ in range(3):                       # widgets change after clicks (expanded rows, filters)
            for rect, kind, payload in list(app.panel.widgets):
                if (kind, repr(payload)) in seen or kind == 'tab':
                    continue
                seen.add((kind, repr(payload)))
                app.panel.click(kind, payload)
                app.draw()
            app.set_tab(key)
        if key in ('congestion', 'tasks', 'routing', 'fleet', 'events', 'agv'):
            assert seen, key
    before = (app.sim.t, app.sim.k)
    for rect, key in list(app.buttons):
        if key in ('Reset', 'Settings', 'Play'):
            continue
        app.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=rect.center))
        app.draw()
    assert (app.sim.t, app.sim.k) == before


# ------------------------------------------------------------------------------------------------ overlays
def test_overlays_analysis_mode_and_restore(pg):
    app = make_app(pg, cfg_small(planner='aco_2b', allocator='rolling_horizon'))
    roll(app, 150)
    app.select('agv_01')
    app.camera.zoom(1.6, app.camera.viewport.center)
    scale, centre = app.camera.scale, (app.camera.x, app.camera.y)
    flags = dict(app.flags)
    app.set_tab('congestion')
    for kind in ('occupancy', 'lcr_wait', 'conflicts', 'pheromone'):
        click_widget(pg, app, 'overlay', kind)
        assert app.overlay == kind
        app.overlay_dirty = True
        app.draw()
        assert app._map_key[1][2] is True                      # simplified analysis map
        assert app.overlay_layer() is not None and app.overlay_info['vmax'] >= 0
        for recent in (True, False):
            if kind != 'pheromone':
                app.panel.click('overlay_recent', recent)
                app.draw()
    click_widget(pg, app, 'overlay', 'off')
    assert app.overlay == 'off' and app._map_key[1][2] is False
    assert app.selected == 'agv_01' and app.flags == flags
    assert app.camera.scale == scale and (app.camera.x, app.camera.y) == centre


def test_pheromone_overlay_only_for_persistent_colony(pg):
    from csa2d.gui_monitor import pheromone_support
    for planner, ok in (('dijkstra_ca', False), ('dijkstra', False), ('aco_2a', False), ('aco_2b', True),
                        ('aco_2c', True)):
        sim = Simulation(cfg_small(planner=planner))
        assert pheromone_support(sim.planner)[0] is ok, planner
    app = make_app(pg, cfg_small())
    assert not app.set_overlay('pheromone') and app.overlay == 'off'
    app.set_tab('congestion')
    app.draw()
    assert ('overlay', 'pheromone') not in [(k, p) for _, k, p in app.panel.widgets]


# ------------------------------------------------------------------------------------------------ data accuracy
def test_monitor_data_matches_engine_records():
    from csa2d.gui_monitor import EVENT_CAP, KIND_CATEGORY, SKIP_KINDS, Monitor, event_agvs
    assert set(EVENT_KINDS) - set(SKIP_KINDS) <= set(KIND_CATEGORY)
    sim = Simulation(cfg_small())
    mon = Monitor(sim)
    routed = 0
    while sim.t < 300 and not sim.finished:
        sim.step()
        mon.after_step()
        if sim.k % mon.every == 0:
            routed += sum(a.phase == 'ROUTE' and a.goal_active and a.edge_id is not None for a in sim.agvs.values())
    # occupancy: AGV-seconds on edges = routed AGV samples x sample period
    assert sum(mon.occupancy.total.values()) == pytest.approx(routed * mon.every * sim.cfg.dt)
    # ... and agrees with the engine's own edge traversal records (completed traversals only)
    trav = sum(t_out - t_in for _, _, t_in, t_out in sim.metrics.edge_traversals if t_out is not None)
    assert trav > 0 and abs(sum(mon.occupancy.total.values()) - trav) / trav < .15
    # conflicts: one count per conflict_detected event that names an AGV
    n_conf = sum(1 for e in sim.bus.log if e.kind == 'conflict_detected' and event_agvs(e.data))
    assert sum(mon.conflicts.total.values()) == n_conf
    # event index: every non-skipped event, in order, bounded
    kept = [e for e in sim.bus.log if e.kind not in SKIP_KINDS]
    assert [r[2] for r in mon.events] == [e.kind for e in kept][-EVENT_CAP:]
    assert mon.events.maxlen == EVENT_CAP and all(q.maxlen for q in mon.agv_events.values())
    # recent window is a subset of the cumulative totals
    rec = mon.heat('occupancy', True)
    assert all(v <= mon.occupancy.total[k] + 1e-9 for k, v in rec.items())


def test_pheromone_view_equals_colony_decay():
    from csa2d.gui_monitor import pheromone_goals, pheromone_view
    sim = Simulation(cfg_small(planner='aco_2b'))
    while sim.t < 120:
        sim.step()
    pl = sim.planner
    goals = pheromone_goals(pl)
    assert goals
    now = sim.t + 37.0
    for g in goals[:5]:
        stored = copy.deepcopy(pl.colony.pher[g])
        view, info = pheromone_view(pl, g, now)
        assert pl.colony.pher[g] == stored                           # read-only
        twin = copy.deepcopy(pl.colony)
        tau, tau0, _ = twin._tau(g, None, now, len(stored[0]))        # the colony's own decay
        assert info['tau0'] == tau0
        for i, v in view.items():
            assert v == pytest.approx(tau[i] / tau0, rel=1e-12)


def test_rolling_horizon_decisions_shown_are_the_allocator_records(pg):
    app = make_app(pg, cfg_small(planner='dijkstra_ca', allocator='rolling_horizon', agvs=10))
    roll(app, 200)
    alloc = app.sim.allocator
    decided = [d for d in alloc.decisions if 'winner' in d and d.get('bidders')]
    assert decided
    for d in decided:          # the recorded winner has the minimum score (records are rounded to 0.1 s)
        best = min(b['score'] for b in d['bidders'].values())
        assert d['bidders'][d['winner']]['score'] <= best + .1
    app.set_tab('tasks')
    drawn = []
    text = app.text
    app.text = lambda m, *a, **k: (drawn.append(str(m)), text(m, *a, **k))[1]
    d = decided[-1]
    app.panel.click('decision', id(d))
    app.draw()
    for agv, b in d['bidders'].items():
        assert f'{b["score"]:.0f}' in drawn and f'{b["J_with"]:.0f}' in drawn


def test_overview_cards_show_engine_values(pg):
    from conflict_resolution import STOPPED_MODES
    app = make_app(pg, cfg_small(agvs=10))
    roll(app, 160)
    drawn = []
    text = app.text
    app.text = lambda m, *a, **k: (drawn.append(str(m)), text(m, *a, **k))[1]
    app.panel.dirty = True
    app.draw()
    sim = app.sim
    active = sum(a.stage not in ('IDLE', 'WAITING', 'UNRESOLVED') for a in sim.agvs.values())
    held = sum(1 for n, a in sim.agvs.items() if a.paused or sim.lcr.mode(n) in STOPPED_MODES)
    completed = sum(p.state == 'COMPLETED' for p in sim.factory.products.values())
    for label, value in (('Active AGVs', active), ('LCR-held AGVs', held), ('Completed', completed),
                         ('Active conflicts', len(sim.active_conflicts())),
                         ('Orders', sim.continuous.generated)):
        i = drawn.index(label)
        assert drawn[i + 1] == str(value), label


# ------------------------------------------------------------------------------------------------ passivity
@pytest.mark.parametrize('kw', [dict(), dict(lcr_policy='v3', cm_forward_polygon=False),
                                dict(lcr_policy='original', cm_forward_polygon=False),
                                dict(planner='aco_2b', allocator='rolling_horizon', production_duration=90.0)])
def test_dashboard_is_passive_gui_run_equals_headless(pg, kw):
    from csa2d.gui_panels import TABS
    cfg = cfg_small(**kw)
    headless = Simulation(cfg)
    headless.run()
    app = make_app(pg, cfg)
    app.action('Play')
    app.action('+')
    frames = (.013, .071, .027, .05)
    tabs = [k for k, _ in TABS]
    overlays = ['occupancy', 'lcr_wait', 'conflicts', 'pheromone', 'off']
    i = 0
    while not app.sim.finished:
        app.advance(frames[i % 4], wall_budget=None)
        if i % 7 == 0:
            app.set_tab(tabs[(i // 7) % len(tabs)])
            app.set_overlay(overlays[(i // 13) % len(overlays)])
            app.overlay_dirty = True
            app.panel.dirty = True
            if i % 21 == 0 and app.sim.agvs:
                app.select(sorted(app.sim.agvs)[(i // 21) % len(app.sim.agvs)])
            app.draw()
        i += 1
    app.draw()
    assert app.sim.bus.log == headless.bus.log
    assert app.sim.snapshot() == headless.snapshot()


def test_interpolation_is_display_only_and_speed_is_reported(pg):
    app = make_app(pg, cfg_small())
    roll(app, 40)
    app.playing = True
    app.speed_index = 1                        # 1x: about one engine step every three frames
    app.advance(.02, wall_budget=None)
    poses = app.display_poses()
    assert 0.0 <= app._alpha <= 1.0
    for n, a in app.sim.agvs.items():
        px, py, _ = app._prev_pose[n] if app._prev_pose else (a.body.x, a.body.y, 0)
        x, y, _ = poses[n]
        lo_x, hi_x = sorted((px, a.body.x))
        lo_y, hi_y = sorted((py, a.body.y))
        assert lo_x - 1e-9 <= x <= hi_x + 1e-9 and lo_y - 1e-9 <= y <= hi_y + 1e-9
    snap = app.sim.snapshot()
    app.draw()
    assert app.sim.snapshot() == snap                                  # drawing does not touch the engine
    app.playing = False
    assert app.actual_speed is None
    assert all(app.display_poses()[n][:2] == (a.body.x, a.body.y) for n, a in app.sim.agvs.items())
