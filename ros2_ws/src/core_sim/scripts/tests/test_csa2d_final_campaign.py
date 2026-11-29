"""Final campaign: ACO 2C as the GUI's 'ACO' option (ACO 2B command-line only, unchanged) and the derived 35-Home virtual layout."""
from __future__ import annotations

from pathlib import Path

import pytest

from csa2d.cli import parse_config
from csa2d.engine import SimConfig, Simulation

RESULTS = Path(__file__).resolve().parents[5] / 'results' / 'final_campaign'


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    import pygame
    pygame.display.init()
    pygame.font.init()
    yield pygame
    pygame.quit()


def config(**changes):
    options = dict(layout='wp03_plus_xl', agvs=5, products=2, planner='aco_2c', allocator='rolling_horizon',
                   lcr_policy='v6', cm_forward_polygon=True, final_return_home=True, seed=3)
    options.update(changes)
    return SimConfig(**options)


def test_gui_offers_one_aco_and_defaults_are_unchanged(pg):
    from csa2d.gui import gui_config
    from csa2d.gui_settings import GUI_CLI_ROUTING, GUI_ROUTING, LABELS
    assert GUI_ROUTING == (('Dijkstra', 'dijkstra'), ('Dijkstra CA', 'dijkstra_ca'), ('ACO', 'aco_2c'))
    assert dict(GUI_CLI_ROUTING) == {'ACO 2A': 'aco_2a', 'ACO 2B': 'aco_2b', 'Dijkstra CA HM': 'dijkstra_ca_hm'}
    assert LABELS['aco_2b'] == 'ACO 2B' and LABELS['aco_2c'] == 'ACO'
    base = parse_config([], gui=True)[1]
    assert base.planner not in ('aco_2b', 'aco_2c')           # no default silently changed
    for planner in ('aco_2b', 'aco_2c', 'dijkstra_ca_hm'):
        argv = ['--agvs', '15', '--planner', planner]
        parser, cfg, _ = parse_config(argv, gui=True)
        assert gui_config(parser, cfg, argv).planner == planner


@pytest.mark.parametrize('allocator', ['core_fifo', 'rolling_horizon'])
def test_settings_switch_between_2b_and_2c(pg, allocator):
    from csa2d.gui import FactoryApp
    from csa2d.aco_phase2b import Aco2bPlanner
    app = FactoryApp(pg.display.set_mode((1366, 768)),
                     config(planner='aco_2b', agvs=15, products=None, arrival_mode='saturated', allocator=allocator,
                            production_duration=60.0), paused=True)
    app.action('Settings')
    app.draw()
    assert app.settings.draft.cli_planner == 'aco_2b'         # 2B is command-line only, kept as an extra button
    for planner, hm in (('aco_2c', True), ('aco_2b', False), ('aco_2c', True)):
        app.settings.click('choice', ('routing', planner))
        assert app.settings.apply()
        assert app.sim.cfg.planner == planner and app.sim.cfg.allocator == allocator
        assert isinstance(app.sim.planner, Aco2bPlanner) and (app.sim.planner.hmem is not None) is hm
        app.action('Settings')


def test_all_routing_buttons_fit_the_panel(pg):
    from csa2d.gui import FactoryApp
    for size in ((1366, 768), (1920, 1080)):
        app = FactoryApp(pg.display.set_mode(size), config(agvs=15), paused=True)
        app.action('Settings')
        app.draw()
        rects = [r for r, kind, p in app.settings.widgets if kind == 'choice' and p[0] == 'routing']
        assert len(rects) == 3
        assert all(r.right <= app.settings.body.right and r.left >= app.settings.body.left for r in rects)
        assert not any(a.colliderect(b) for i, a in enumerate(rects) for b in rects[i + 1:])


@pytest.mark.parametrize('allocator', ['core_fifo', 'rolling_horizon'])
def test_aco_2c_gui_run_equals_headless(pg, allocator):
    from csa2d.gui import FactoryApp
    cfg = config(allocator=allocator)
    headless = Simulation(cfg)
    headless.run()
    app = FactoryApp(pg.display.set_mode((1366, 768)), cfg)
    app.speed_index = 6
    n = 0
    while not app.sim.finished:
        app.advance(.11, wall_budget=None)
        if n % 20 == 0:
            app.set_overlay(('off', 'pheromone')[(n // 20) % 2])
            app.draw()
        n += 1
    assert headless.outcome == 'completed'
    assert app.sim.bus.log == headless.bus.log and app.sim.snapshot() == headless.snapshot()


def test_virtual_home_layout_only_adds_homes():
    """35-AGV exploratory layout: 5 extra Homes, every original node / edge unchanged, WP03+ XL itself untouched."""
    derived = RESULTS / 'virtual_homes' / 'wp03_plus_xl_v35'
    if not derived.exists():
        pytest.skip('results/final_campaign/virtual_homes not generated')
    from csa2d.layout import load_layout
    base, big = load_layout('wp03_plus_xl'), load_layout(str(derived))
    assert len(base.homes) == 30 and len(big.homes) == 35
    assert set(big.homes) - set(base.homes) == {f'Home_{i}' for i in range(31, 36)}
    n = len(base.graph.nodes)
    assert [(a.name, a.x, a.y) for a in big.graph.nodes[:n]] == [(a.name, a.x, a.y) for a in base.graph.nodes]
    assert len(big.graph.nodes) == n + 5
    assert len(big.graph.edges) > len(base.graph.edges)
    assert base.spawns == big.spawns[:30]
