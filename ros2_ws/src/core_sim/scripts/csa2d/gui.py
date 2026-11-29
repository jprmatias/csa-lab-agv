"""Pygame monitoring dashboard for the fixed-step CSA 2D engine.

Layout: toolbar (top), tabbed monitoring sidebar (left, collapsible, resizable by dragging its edge) and the factory map
(right, aspect-preserving, zoom >= Fit, pan clamped to the layout).

Determinism: the GUI only advances the engine with whole Simulation.step() calls and only reads engine state. Every
visual aid (sidebar, overlays, the passive Monitor, pose interpolation) reads after the steps of a frame, consumes no
random numbers and writes nothing back, so a GUI run equals the headless run with the same configuration.

Frame pipeline (main): clock.tick(60) -> events -> advance(frame time) -> draw -> flip.
  advance  whole engine steps for frame time x requested speed; per-frame wall allowance adapts to the measured draw
           cost (16 ms while the run is behind the requested speed, never below 6 ms); bounded catch-up (at most
           speed/4 + dt simulated seconds of debt) so a slow frame never triggers a burst. The achieved speed is shown.
  draw     cached static map (re-rendered only on zoom / resize / map options), cached overlay layer (rebuilt at most
           once per second while the data changes), sidebar re-rendered at 2.5-4 Hz or on interaction, AGVs drawn at
           display-interpolated poses (between the last two engine states; display only).
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pygame as pg

from conflict_resolution import STOPPED_MODES

from .cli import finish, parse_config
from .engine import Simulation
from .gui_monitor import (CELL, Monitor, pheromone_global_view, pheromone_goals, pheromone_support,
                          pheromone_view)
from .gui_panels import TABS, Sidebar
from .gui_settings import (GUI_ALLOCATION, GUI_CLI_ROUTING, GUI_FLEET_SIZES, GUI_LAYOUT, GUI_PRODUCTION, GUI_ROUTING,
                           SettingsDraft, SettingsPanel, gui_max_time)
from .layout import AREA_COLOURS, area_of
from .routing import route_timing
from .gui_worker import POSE_PERIOD, Controls, SimulationWorker, production_readout

BG = '#10171e'
PANEL = '#18222c'
LINE = '#334554'
INK = '#e7eef4'
MUTED = '#b5c5d2'
ACCENT = '#63dfc7'
WARN = '#ffbc6d'
BAD = '#fc7979'
STATUS = {'IDLE': '#88adbc', 'WAITING': '#88adbc', 'PICKUP': '#55ded0',
          'DELIVERY': '#6fb8ff', 'PARKING': '#bcacf4', 'RETRY': WARN, 'UNRESOLVED': BAD, 'OFFLINE': '#a33d49'}
SPEEDS = (0.5, 1, 2, 5, 10, 20, 40)
THEME = {'BG': BG, 'PANEL': PANEL, 'LINE': LINE, 'INK': INK, 'MUTED': MUTED, 'ACCENT': ACCENT, 'WARN': WARN,
         'BAD': BAD, 'ON': '#21504e', 'NORMAL': '#2c5f7c', 'OVERLOAD': '#8f4a2a', 'RECOVERY': '#2b6e57'}
UI_SCALES = (100, 115, 130, 150)
SIDEBAR_FRAC = .35                       # default sidebar width (share of the window), user-adjustable .26-.45
SIDEBAR_MIN, SIDEBAR_MAX = 300, 680
COLLAPSED = 26
FRAME_S = 1 / 60
BEHIND_ALLOWANCE_S = .016   # engine wall time per frame while behind the requested speed (26 ms measured: same
                             # achieved speed, 30 % lower FPS; results/gui_perf/cap*)
WORLD_SURFACE_MAX_PX = 8_000_000        # static map pre-rendered for the whole layout up to this size (else viewport)
OVERLAY_REFRESH_S = 1.0
RAMPS = {'occupancy': ('#16384a', '#5fe3ff'), 'lcr_wait': ('#4a3212', '#ffc46b'), 'conflicts': ('#4a1a1a', '#ff7b7b'),
         'pheromone': ('#2b2150', '#c9a6ff')}


class Camera:
    """World (m, y up) <-> screen (px, y down) for the map viewport. Uniform scale (aspect preserved); the minimum
    scale is the Fit scale of the current viewport; the view centre stays inside the layout bounds."""

    MAX_SCALE = 220.0
    MARGIN = .97

    def __init__(self, bounds, viewport):
        self.bounds = bounds
        self.viewport = pg.Rect(viewport)
        self.fitted = True
        self.fit()

    @property
    def fit_scale(self):
        xmin, xmax, ymin, ymax = self.bounds
        return max(1e-6, self.MARGIN * min(self.viewport.width / (xmax - xmin), self.viewport.height / (ymax - ymin)))

    def fit(self):
        xmin, xmax, ymin, ymax = self.bounds
        self.x, self.y = (xmin + xmax) / 2, (ymin + ymax) / 2
        self.scale = self.fit_scale
        self.fitted = True

    def set_viewport(self, rect):
        """New viewport (resize, sidebar collapse / width). A fitted view is re-fitted; otherwise the user's zoom and
        centre are kept, raised to the new Fit scale only if they fall below it. True if the viewport changed."""
        rect = pg.Rect(rect)
        if rect == self.viewport:
            return False
        self.viewport = rect
        if self.fitted:
            self.fit()
        else:
            self.scale = max(self.scale, self.fit_scale)
            self.clamp()
        return True

    def clamp(self):
        xmin, xmax, ymin, ymax = self.bounds
        self.x = min(xmax, max(xmin, self.x))
        self.y = min(ymax, max(ymin, self.y))

    def screen(self, xy):
        return (round(self.viewport.centerx + (xy[0] - self.x) * self.scale),
                round(self.viewport.centery - (xy[1] - self.y) * self.scale))

    def world(self, xy):
        return (self.x + (xy[0] - self.viewport.centerx) / self.scale,
                self.y - (xy[1] - self.viewport.centery) / self.scale)

    def pan(self, dx, dy):
        self.x -= dx / self.scale
        self.y += dy / self.scale
        self.fitted = False
        self.clamp()

    def zoom(self, factor, xy):
        """Zoom about a screen point (that world point stays under it). Zooming out to the minimum is Fit."""
        x, y = self.world(xy)
        scale = min(self.MAX_SCALE, self.scale * factor)
        if scale <= self.fit_scale * (1 + 1e-9):
            self.fit()
            return
        self.scale = scale
        nx, ny = self.world(xy)
        self.x += x - nx
        self.y += y - ny
        self.fitted = False
        self.clamp()


def _ramp(kind):
    lo, hi = (pg.Color(c) for c in RAMPS.get(kind, RAMPS['occupancy']))

    def f(frac):
        c = lo.lerp(hi, max(0.0, min(1.0, frac)))
        return (c.r, c.g, c.b)
    return f


class FactoryApp:
    def __init__(self, screen, cfg, *, paused=False, ui_scale=100, execution='sync', out_dir=None,
                 starting_sim=None):
        self.screen = screen
        self.ui_scale = ui_scale
        self._fonts()
        self.flags = {'Graph': False, 'Routes': False, 'Conflicts': True, 'Labels': True, 'Traffic': False}
        self.playing = not paused
        self.speed_index = 4
        self.drag = None
        self.buttons = []
        self.notice = ''
        self.running = True
        self.theme = THEME
        self.bar_height = self.px(115)
        self._target = None                  # off-screen surface for cached panels (None = screen)
        self.sidebar_frac = SIDEBAR_FRAC
        self.sidebar_collapsed = False
        self.overlay = 'off'
        self.overlay_recent = False
        self.pher_mode = 'global'
        self.pher_follow = True
        self._pher_goal = None
        self.perf = {}
        self.execution = execution
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.worker = None
        self._run_id = 0
        self._live = None
        self.worker_samples = deque(maxlen=2400)
        self.settings = SettingsPanel(self)
        self.panel = Sidebar(self)
        self.reset(cfg, starting_sim=starting_sim)

    def px(self, value):
        return round(value * self.ui_scale / 100)

    def _fonts(self):
        for role, size, bold in (('font', 16, False), ('small', 14, False), ('tiny', 14, False),
                                 ('bold', 18, True), ('kpi', 28, True), ('title', 24, True)):
            setattr(self, role, pg.font.SysFont('DejaVu Sans', self.px(size), bold=bold))

    def set_ui_scale(self, percent):
        if percent not in UI_SCALES:
            raise ValueError(f'UI scale must be one of {UI_SCALES}')
        self.ui_scale = percent
        self._fonts()
        self._label.cache_clear()
        self._toolbar_key = self._map_key = None
        self.panel.dirty = True
        self.settings.invalidate()

    # ------------------------------------------------------------------ run lifecycle
    @property
    def speed(self):
        return SPEEDS[self.speed_index]

    def reset(self, cfg=None, *, starting_sim=None):
        cfg = cfg or self.sim.cfg
        previous = getattr(self, 'sim', None)
        layout = previous.layout if previous is not None and previous.cfg.layout == cfg.layout else None
        self.sim = Simulation(cfg, layout=layout)
        self._cfg = cfg
        self._run_id += 1
        self._live = self._applied_controls = None
        self._stress_requested = False
        self.worker_samples.clear()
        self.selected = None
        self.drag = None
        self.notice = ''
        self.camera = Camera(self.sim.layout.bounds(), self.viewport())
        self._label.cache_clear()
        self.on_sim_replaced()
        if self.execution == 'process':
            if self.worker is None:
                self.worker = SimulationWorker(self._controls(), self.out_dir, starting_sim=starting_sim)
            else:
                self.worker.send(self._controls())

    def on_sim_replaced(self):
        """(Re)build every view cache for self.sim (after reset, or when a caller swaps the Simulation)."""
        self.budget = 0.0
        self.monitor = Monitor(self.sim)
        self.monitor.catch_up()
        self.highlight = ((), None)
        self._prev_pose = None
        self._alpha = 1.0
        self._speed_samples = deque(maxlen=240)
        self._draw_ema = 0.004
        self._behind = False
        self._map_key = self._map_surface = None
        self._overlay_key = self._overlay_surface = None
        self.overlay_info = {}
        self.overlay_dirty = True
        self._overlay_t = -1e9
        self._pred_cache = (None, -1e9)
        self._toolbar_key = self._toolbar_surface = None
        self._fps = deque(maxlen=60)
        self.panel.selected_task = self.panel.selected_conflict = None
        self.panel.selected_event = self.panel.selected_decision = None
        self.panel.dirty = True
        if self.overlay == 'pheromone' and not pheromone_support(self.sim.planner)[0]:
            self.overlay = 'off'

    # ------------------------------------------------------------------ geometry
    def sidebar_width(self):
        w = self.screen.get_width()
        if self.sidebar_collapsed:
            return self.px(COLLAPSED)
        sw = round(w * self.sidebar_frac)
        sw = max(SIDEBAR_MIN, min(SIDEBAR_MAX, sw))
        return max(self.px(COLLAPSED), min(sw, w - 280))

    def viewport(self):
        w, h = self.screen.get_size()
        sw = self.sidebar_width()
        return pg.Rect(sw, self.bar_height, max(1, w - sw), max(1, h - self.bar_height))

    def sidebar_rect(self):
        h = self.screen.get_height()
        return pg.Rect(0, self.bar_height, self.sidebar_width(), max(1, h - self.bar_height))

    def handle_rect(self):
        """Collapse / expand tab on the sidebar edge."""
        width = self.px(COLLAPSED)
        return pg.Rect(self.sidebar_width() - (width if self.sidebar_collapsed else 0),
                       self.bar_height + self.px(8), width, self.px(44))

    # ------------------------------------------------------------------ simulation stepping
    def _controls(self):
        normal = self.overlay == 'off'
        return Controls(self._run_id, self._cfg, self.playing, self.speed,
                        selected=self.selected, task=self.panel.selected_task,
                        highlight=self.highlight[0] if normal else (),
                        all_routes=normal and self.flags['Routes'], predict=normal and self.flags['Traffic'],
                        events_for_agv=self.panel.event_agv_only, event_category=self.panel.event_cat,
                        stopped_modes=tuple(STOPPED_MODES), stress=self._stress_requested)

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def _poll_worker(self):
        worker = self.worker
        worker.send(self._controls())
        start = time.perf_counter()
        frame, detail = worker.poll()
        now = time.perf_counter()
        recv_ms = (now - start) * 1000
        if frame is not None:
            (run, published, controls, live), length = frame
            if run == self._run_id:
                if self._live is None or live.k != self._live.k:
                    self.worker_samples.append((now, live.k, (now - live.history[-1][0]) * 1000,
                                                (now - published) * 1000, length, recv_ms))
                self._live, self._applied_controls = live, controls
        if detail is not None:
            (run, _published, _controls, (view, monitor)), length = detail
            if run == self._run_id:
                view.cfg, view.layout, view.graph = self._cfg, self.sim.layout, self.sim.graph
                view.collisions = self.sim.collisions
                self.sim = view
                self.monitor.sim = view
                vars(self.monitor).update(vars(monitor))
                self.perf_add('ipc_detail_bytes', length)
                self.perf_add('ipc_details', 1)
        self.perf_add('ipc_reads', now - start)
        if self.playing and not self.display_finished:
            self._speed_samples.append((now, self._live.t if self._live is not None else self.sim.t))
        else:
            self._speed_samples.clear()
        if worker.process.exitcode not in (None, 0):
            self.notice = f'Simulation process exited ({worker.process.exitcode})'
            self.playing = False
            self.panel.dirty = True

    @property
    def display_finished(self):
        return self._live.finished if self._live is not None else self.sim.finished

    def production_readout(self):
        view = getattr(self.sim, 'production_readout', None)
        return view if view is not None else production_readout(self.sim)

    def advance(self, seconds, wall_budget='auto'):
        """Translate frame time into whole engine ticks (never partial steps, never skipped physics).

        The requested speed sets how much simulated time a wall second asks for. Debt is bounded (speed/4 + dt) so a
        slow frame does not trigger a catch-up burst; when the engine cannot keep up the achieved speed (shown in the
        toolbar and Overview) is lower than requested. wall_budget: 'auto' (adaptive, see module doc), seconds, or
        None (no wall limit; tests)."""
        if self.worker is not None:
            self._poll_worker()
            return
        sim = self.sim
        dt = sim.cfg.dt
        if not self.playing or sim.finished:
            self._speed_samples.clear()
            self._alpha = 1.0
            return
        self.budget = min(self.budget + seconds * self.speed, self.speed / 4 + dt)
        if wall_budget == 'auto':
            cap = BEHIND_ALLOWANCE_S if self._behind else FRAME_S - .002
            wall_budget = max(.006, min(cap, FRAME_S - self._draw_ema - .002) if not self._behind else cap)
        deadline = time.perf_counter() + wall_budget if wall_budget is not None else math.inf
        mon = self.monitor
        agvs = sim.agvs
        stepped = False
        while self.budget + 1e-9 >= dt and not sim.finished:
            self._prev_pose = {n: (a.body.x, a.body.y, a.body.yaw) for n, a in agvs.items()}
            sim.step()
            mon.after_step()
            stepped = True
            self.budget -= dt
            if time.perf_counter() >= deadline:
                break
        self._behind = self.budget >= 2 * dt
        self._alpha = 1.0 if self.budget >= dt or not stepped and self._prev_pose is None else max(0.0, self.budget / dt)
        now = time.perf_counter()
        self._speed_samples.append((now, sim.t))

    @property
    def actual_speed(self):
        s = self._speed_samples
        if len(s) < 2 or not self.playing:
            return None
        w1, t1 = s[-1]
        i = 0
        while i < len(s) - 2 and w1 - s[i][0] > 2.0:
            i += 1
        w0, t0 = s[i]
        return (t1 - t0) / (w1 - w0) if w1 - w0 >= .5 else None

    def display_poses(self):
        """Poses drawn this frame: interpolated between the engine state before and after the last step of the frame
        (alpha = unspent step budget / dt). Display only; the engine state is not touched."""
        if self._live is not None:
            history = self._live.history
            target = time.perf_counter() - 2 * POSE_PERIOD
            poses = history[-1][2]
            if self.playing and not self._live.finished and target < history[-1][0]:
                poses = history[0][2]
                for (stamp, k, before), (next_stamp, next_k, after) in zip(history, history[1:]):
                    if stamp <= target < next_stamp:
                        poses = before
                        if next_k == k + 1:
                            alpha = (target - stamp) / (next_stamp - stamp)
                            poses = [self._mix_pose(a, b, alpha) for a, b in zip(before, after)]
                        break
            return {n: final if self._live.styles[n][0] == 'OFFLINE' else pose
                    for n, pose, final in zip(self._live.names, poses, history[-1][2])}
        out = {}
        prev, al = self._prev_pose, self._alpha
        for n, a in self.sim.agvs.items():
            b = a.body
            if prev is None or al >= 1.0 or not self.playing or n not in prev or a.stage == 'OFFLINE':
                out[n] = (b.x, b.y, b.yaw)
                continue
            out[n] = self._mix_pose(prev[n], (b.x, b.y, b.yaw), al)
        return out

    @staticmethod
    def _mix_pose(before, after, alpha):
        x, y, yaw = before
        dx, dy = after[0] - x, after[1] - y
        da = math.remainder(after[2] - yaw, math.tau)
        return x + dx * alpha, y + dy * alpha, yaw + da * alpha

    # ------------------------------------------------------------------ actions / selection
    @property
    def failure_time(self):
        if self._live is not None:
            return self._live.failure_time
        failure = getattr(self.sim, 'fleet_failure', None)
        return failure.t if failure is not None else None

    def stress_test_readout(self):
        if self.worker is not None and hasattr(self.sim, 'failure'):
            return self.sim.failure
        return self.sim.stress_test_readout()

    @property
    def stress_test_unavailable(self):
        if self._cfg.agvs != 15:
            return 'Requires exactly 15 AGVs'
        if self.failure_time is not None or self._stress_requested:
            return 'Stress test already activated'
        if self._live is not None:
            return self._live.stress_unavailable
        return getattr(self.sim, 'stress_test_unavailable', 'Start production to enable')

    @staticmethod
    def _offline_mark(surface, x, y, radius):
        pg.draw.line(surface, INK, (x - radius, y - radius), (x + radius, y + radius), 2)
        pg.draw.line(surface, INK, (x - radius, y + radius), (x + radius, y - radius), 2)

    def action(self, key):
        if key == 'Play':
            self.playing = not self.playing
        elif key == 'Reset':
            self.reset()
        elif key == 'Stress Test':
            unavailable = self.stress_test_unavailable
            if unavailable:
                self.notice = unavailable
            elif self.worker is not None:
                self._stress_requested = True
                self.playing = True
            elif self.sim.request_fleet_failure():
                self.playing = True
                self.notice = ''
        elif key == 'Settings':
            self.settings.toggle()
        elif key == 'UI Scale':
            self.set_ui_scale(UI_SCALES[(UI_SCALES.index(self.ui_scale) + 1) % len(UI_SCALES)])
        elif key == 'Fit':
            self.camera.fit()
        elif key in ('-', '+'):
            self.speed_index = max(0, min(len(SPEEDS) - 1, self.speed_index + (1 if key == '+' else -1)))
            self._speed_samples.clear()
        elif key in self.flags:
            self.flags[key] = not self.flags[key]
        elif key == 'Sidebar':
            self.sidebar_collapsed = not self.sidebar_collapsed
        self.panel.dirty = True

    def select(self, name, show=False):
        self.selected = name if name in self.sim.agvs else None
        if show and self.selected is not None:
            self.panel.set_tab('agv')
        if self.overlay == 'pheromone' and self.pher_follow:
            self.overlay_dirty = True
        self.panel.dirty = True

    def highlight_items(self, agvs, station):
        self.highlight = (tuple(a for a in agvs if a in self.sim.agvs), station)

    def set_tab(self, tab):
        return self.panel.set_tab(tab)

    def set_overlay(self, kind):
        valid = {'off', 'occupancy', 'lcr_wait', 'conflicts', 'pheromone'}
        if kind not in valid:
            return False
        if kind == 'pheromone' and not pheromone_support(self.sim.planner)[0]:
            return False
        self.overlay = kind
        self.overlay_dirty = True
        self.panel.dirty = True
        return True

    def pher_goal_index(self):
        pl = self.sim.planner
        goals = pheromone_goals(pl)
        if not goals:
            return None
        if self.pher_follow and self.selected is not None:
            node = self.sim.agvs[self.selected].dest_node
            if node is not None:
                try:
                    idx = self.sim.graph.node_index[self.sim.graph.node(node).id]
                except (KeyError, AttributeError):
                    idx = None
                if idx in pl.colony.pher:
                    return idx
        if self._pher_goal in pl.colony.pher:
            return self._pher_goal
        return goals[0]

    def pher_goal_step(self, d):
        goals = sorted(pheromone_goals(self.sim.planner))
        if not goals or not d:
            return
        cur = self.pher_goal_index()
        i = goals.index(cur) if cur in goals else 0
        self._pher_goal = goals[(i + d) % len(goals)]
        self.pher_follow = False
        self.overlay_dirty = True

    def agv_route_info(self, n):
        """(remaining route length m, time to arrival s) from the engine's nominal route timing, or (None, None)."""
        if hasattr(self.sim, 'routes'):
            return self.sim.routes.get(n, (None, None))
        a = self.sim.agvs[n]
        b = a.body
        p = b.path
        if a.phase == 'ROUTE' and p is not None and a.goal_active:
            eta = route_timing(b, self.sim.eta, self.sim.t, a.goal_start_at)[1][-1]
            return p.length - b.s, max(0.0, eta - self.sim.t)
        return None, None

    # ------------------------------------------------------------------ input
    def handle(self, event):
        if event.type == pg.QUIT:
            self.running = False
            return
        pos = getattr(event, 'pos', None)
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and pos[1] < self.bar_height:
            for rect, key in self.buttons:                 # toolbar first: it stays usable over the settings
                if rect.collidepoint(pos):
                    self.action(key)
                    return
        if self.settings.handle(event):
            return
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            if self.handle_rect().collidepoint(pos):
                self.action('Sidebar')
                return
            edge = self.sidebar_width()
            if not self.sidebar_collapsed and pos[1] > self.bar_height and abs(pos[0] - edge) <= 4:
                self.drag = (pos, 'edge', True)
                return
        if self.drag and self.drag[1] == 'edge':
            if event.type == pg.MOUSEMOTION:
                w = self.screen.get_width()
                self.sidebar_frac = max(.26, min(.45, event.pos[0] / max(1, w)))
            elif event.type == pg.MOUSEBUTTONUP:
                self.drag = None
            return
        if not self.sidebar_collapsed and self.panel.handle(event):
            return
        if event.type == pg.KEYDOWN:
            keys = {pg.K_SPACE: 'Play', pg.K_r: 'Reset', pg.K_s: 'Settings', pg.K_f: 'Fit',
                    pg.K_g: 'Graph', pg.K_p: 'Routes', pg.K_c: 'Conflicts', pg.K_l: 'Labels',
                    pg.K_t: 'Traffic', pg.K_MINUS: '-', pg.K_EQUALS: '+', pg.K_KP_PLUS: '+', pg.K_KP_MINUS: '-',
                    pg.K_b: 'Sidebar', pg.K_u: 'UI Scale'}
            tab_keys = {getattr(pg, f'K_{i + 1}'): key for i, (key, _) in enumerate(TABS)}
            if event.key == pg.K_ESCAPE:
                self.running = False
            elif event.key in keys:
                self.action(keys[event.key])
            elif event.key in tab_keys:
                self.set_tab(tab_keys[event.key])
                if self.sidebar_collapsed:
                    self.sidebar_collapsed = False
        elif event.type == pg.MOUSEWHEEL:
            mpos = pg.mouse.get_pos()
            if self.camera.viewport.collidepoint(mpos):
                self.camera.zoom(1.2 ** event.y, mpos)
        elif event.type == pg.MOUSEBUTTONDOWN:
            if event.button == 1:
                for rect, key in self.buttons:
                    if rect.collidepoint(pos):
                        self.action(key)
                        return
            if self.camera.viewport.collidepoint(pos) and event.button in (1, 2, 3):
                self.drag = (pos, event.button, False)
        elif event.type == pg.MOUSEMOTION and self.drag:
            start, button, moved = self.drag
            if moved or math.dist(start, event.pos) > 3:
                self.camera.pan(*event.rel)
                self.drag = (start, button, True)
        elif event.type == pg.MOUSEBUTTONUP and self.drag and event.button == self.drag[1]:
            if event.button == 1 and not self.drag[2]:
                self.select(self.agv_at(event.pos), show=True)
            self.drag = None

    def agv_at(self, pos):
        cam = self.camera
        poses = self.display_poses()
        best, dist = None, math.inf
        for n, (x, y, _) in poses.items():
            d = math.dist(pos, cam.screen((x, y)))
            if d < dist:
                best, dist = n, d
        return best if dist <= max(12, cam.scale * .25) else None

    # ------------------------------------------------------------------ text
    @lru_cache(maxsize=4096)
    def _label(self, message, colour, font):
        return font.render(str(message), True, colour)

    def text(self, message, pos, colour=INK, font=None, width=None):
        font = font or self.font
        msg = str(message)
        target = self._target if self._target is not None else self.screen
        if width is not None and font.size(msg)[0] > width:
            if font.size('…')[0] > width:
                return pg.Rect(*pos, 0, 0)
            low, high = 0, len(msg)
            while low < high:
                middle = (low + high + 1) // 2
                if font.size(msg[:middle] + '…')[0] <= width:
                    low = middle
                else:
                    high = middle - 1
            msg = msg[:low] + '…'
        return target.blit(self._label(msg, colour, font), pos)

    def perf_add(self, key, seconds):
        self.perf[key] = self.perf.get(key, 0.0) + seconds

    def perf_totals(self):
        return dict(self.perf)

    # ------------------------------------------------------------------ toolbar
    def _ensure_toolbar(self):
        sw, cp = self.screen.get_width(), self.sim.continuous
        key = (sw, self.ui_scale, self.playing, self.speed_index, tuple(self.flags.values()), self.settings.is_open,
               self.sim.layout.name, cp.demand_index if cp is not None and cp.profile is not None else None,
               cp.closed_at is not None if cp is not None else None, self.stress_test_unavailable, self.failure_time)
        if key != self._toolbar_key:
            self._build_toolbar(sw, cp)
            self._toolbar_key = key

    def toolbar(self):
        sw, sim, cp = self.screen.get_width(), self.sim, self.sim.continuous
        self.screen.blit(self._toolbar_surface, (0, 0))
        hover = pg.mouse.get_pos()
        for rect, _ in self.buttons:
            if rect.collidepoint(hover):
                pg.draw.rect(self.screen, ACCENT, rect, 1, border_radius=self.px(5))
        if cp is not None and cp.profile is not None and self._timeline_rect is not None:
            r = self._timeline_rect
            cx = r.x + round(min(sim.t, cp.duration) * r.width / cp.duration)
            pg.draw.line(self.screen, INK, (cx, r.y - 3), (cx, r.bottom + 3), 2)
            if self.failure_time is not None and self.failure_time <= cp.duration:
                fx = r.x + round(self.failure_time * r.width / cp.duration)
                pg.draw.line(self.screen, BAD, (fx, r.y - 4), (fx, r.bottom + 4), 3)
        actual = self.actual_speed
        sim_t = self._live.t if self._live is not None else sim.t
        label = f'{sim_t:,.1f} s    ·    {self.speed:g}× requested'
        x, y = self.px(14), self._readout_y
        self.text(label, (x, y), INK, self.font, width=max(0, sw - x))
        x += self.font.size(label)[0] + self.px(18)
        if self.playing and not self.display_finished:
            ach = f'{actual:.1f}× achieved' if actual is not None else 'Measuring speed…'
            colour = WARN if actual is not None and actual < .85 * self.speed else MUTED
        else:
            ach, colour = ('Finished' if self.display_finished else 'Paused'), MUTED
        self.text(ach, (x, y), colour, width=max(0, sw - x - self.px(92)))
        if len(self._fps) > 1:
            fps = (len(self._fps) - 1) / max(1e-6, self._fps[-1] - self._fps[0])
            label = f'{fps:.0f} FPS'
            self.text(label, (sw - self.font.size(label)[0] - self.px(14), y), MUTED)

    def _build_toolbar(self, sw, cp):
        px = self.px
        margin, gap, height = px(12), px(6), px(34)
        groups = [('Play', 'Pause' if self.playing else 'Play'), ('Reset', 'Reset'), ('Settings', 'Settings'),
                  ('-', '−'), ('+', '+'), ('Fit', 'Fit'), *((key, key) for key in self.flags)]
        if self._cfg.agvs == 15:
            title = '5 AGVs Offline' if self.failure_time is not None else 'Stress Test'
            groups.append(('Stress Test', title))
        controls = []
        x, y = margin, px(48)
        for key, label in groups:
            width = max(px(36), self.font.size(label)[0] + px(18))
            if x + width > sw - margin and x > margin:
                x, y = margin, y + height + gap
            controls.append((pg.Rect(x, y, width, height), key, label))
            x += width + gap
        self._readout_y = y + height + px(8)
        self.bar_height = self._readout_y + self.font.get_linesize() + px(8)
        surf = pg.Surface((max(1, sw), self.bar_height))
        surf.fill(PANEL)
        previous, self._target = self._target, surf
        try:
            self.buttons = []
            title = 'CSA Factory Simulator'
            tag = {'wp03_plus': 'WP03+', 'wp03_plus_xl': 'WP03+ XL'}.get(self.sim.layout.name, 'WP03')
            scale_label = f'UI {self.ui_scale}%'
            width = self.font.size(scale_label)[0] + px(18)
            scale = pg.Rect(max(margin, sw - margin - width), px(7), width, height)
            self.text(title, (margin, px(8)), font=self.title, width=max(0, scale.x - 2 * margin))
            tag_x = margin + self.title.size(title)[0] + px(16)
            self.text(tag, (tag_x, px(12)), ACCENT, self.bold, width=max(0, scale.x - tag_x - gap))
            start = tag_x + self.bold.size(tag)[0] + px(16)
            self._timeline_rect = None
            if cp is not None and cp.profile is not None and scale.x - start > px(130):
                self._timeline_rect = pg.Rect(start, px(8), scale.x - start - gap, px(30))
                self.demand_timeline(surf, self._timeline_rect, cp)
            elif scale.x - start > px(100):
                self.text('Scroll to zoom · Drag to pan · 1–9 tabs', (start, px(15)), MUTED, self.small,
                          width=scale.x - start - gap)
            for rect, key, label in [*controls, (scale, 'UI Scale', scale_label)]:
                self.buttons.append((rect, key))
                active = self.flags.get(key) or key == 'Play' or (key == 'Settings' and self.settings.is_open)
                failed = key == 'Stress Test' and self.failure_time is not None
                disabled = key == 'Stress Test' and self.stress_test_unavailable is not None
                pg.draw.rect(surf, THEME['ON'] if active else BG, rect, border_radius=px(5))
                pg.draw.rect(surf, ACCENT if active and key in self.flags else LINE, rect, 1, border_radius=px(5))
                self.text(label, (rect.centerx - self.font.size(label)[0] // 2,
                                  rect.centery - self.font.get_height() // 2),
                          BAD if failed else MUTED if disabled else INK)
        finally:
            self._target = previous
        self._toolbar_surface = surf

    def demand_timeline(self, surf, rect, cp):
        """Compact demand-phase timeline: phase boundaries, done / current / upcoming phases (cursor drawn live)."""
        prof, D = cp.profile, cp.duration
        colours = {'normal': THEME['NORMAL'], 'overload': THEME['OVERLOAD'], 'recovery': THEME['RECOVERY']}
        scale = rect.width / D
        for i, ph in enumerate(prof.phases):
            a, b = prof.start_s(i), prof.end_s(i)
            seg = pg.Rect(rect.x + round(a * scale), rect.y, max(1, round(b * scale) - round(a * scale)), rect.height)
            done = cp.closed_at is not None or i < cp.demand_index
            current = i == cp.demand_index and cp.closed_at is None
            colour = pg.Color(colours[ph.kind])
            if done:
                colour = colour.lerp(pg.Color(PANEL), .55)
            pg.draw.rect(surf, colour, seg)
            if current:
                pg.draw.rect(surf, INK, seg, 2)
            label = f'{"✓ " if done else ""}{ph.name} · {ph.rate_per_h:g}/h'
            if self.small.size(label)[0] > seg.width - 8:
                label = f'{ph.rate_per_h:g}/h'
            if self.small.size(label)[0] <= seg.width - 6:
                self.text(label, (seg.x + 5, seg.centery - self.small.get_height() // 2), INK if not done else MUTED, self.small)
            if i:
                pg.draw.line(surf, PANEL, (seg.x, rect.y), (seg.x, rect.bottom - 1), 2)
        pg.draw.rect(surf, LINE, rect, 1)

    # ------------------------------------------------------------------ static map
    def map_surface(self):
        """(surface, screen position). Pre-rendered for the whole layout at the current zoom so panning only moves the
        blit; re-rendered on zoom, resize or map-option changes. Very deep zoom falls back to a viewport-sized render."""
        cam, lay = self.camera, self.sim.layout
        xmin, xmax, ymin, ymax = cam.bounds
        simple = self.overlay != 'off'
        opts = (self.flags['Graph'], self.flags['Labels'], simple, self.overlay == 'pheromone', lay.name, self.ui_scale)
        ww, wh = math.ceil((xmax - xmin) * cam.scale) + 2, math.ceil((ymax - ymin) * cam.scale) + 2
        whole = ww * wh <= WORLD_SURFACE_MAX_PX
        key = (cam.scale, opts, whole) + (() if whole else (tuple(cam.viewport), cam.x, cam.y))
        if key != self._map_key:
            t0 = time.perf_counter()
            if whole:
                surface = pg.Surface((ww, wh))

                def local(xy):
                    return round((xy[0] - xmin) * cam.scale), round((ymax - xy[1]) * cam.scale)
            else:
                surface = pg.Surface(cam.viewport.size)

                def local(xy):
                    x, y = cam.screen(xy)
                    return x - cam.viewport.x, y - cam.viewport.y
            self._render_static(surface, local, simple)
            self._map_key, self._map_surface, self._map_whole = key, surface, whole
            self.perf_add('map_build', time.perf_counter() - t0)
        if self._map_whole:
            return self._map_surface, cam.screen((xmin, ymax))
        return self._map_surface, cam.viewport.topleft

    def _render_static(self, surface, local, simple):
        cam, lay = self.camera, self.sim.layout
        surface.fill(BG)
        for shape in sorted(lay.shapes, key=lambda s: s.kind not in ('zone', 'home_zone', 'home_plate')):
            if shape.kind in ('zone', 'home_zone'):
                colour = tuple(int(a * (.16 if simple else .22) + 18) for a in shape.colour)
            elif simple:
                colour = '#3a4852' if shape.kind == 'wall' else None
            else:
                colour = '#73818b' if shape.kind == 'wall' else '#596c78'
            if colour is not None:
                pg.draw.polygon(surface, colour, [local(p) for p in shape.corners()])
        graph = lay.graph
        for e in graph.edges:
            if e.id > e.meta.get('reverse_edge_id', e.id):
                continue
            ab = [local(graph.node(n).xy) for n in (e.start, e.end)]
            if e.meta.get('kind') not in ('dock_access', 'service_spur'):
                pg.draw.line(surface, '#1f2c35' if simple else '#22313b', *ab, max(2, round(.52 * cam.scale)))
            if self.overlay == 'pheromone':
                pg.draw.line(surface, '#53606e', *ab, max(1, self.px(2)))
            elif self.flags['Graph'] and not simple:
                pg.draw.line(surface, '#658394', *ab, 1)
        for n in (() if simple else graph.nodes):
            if self.flags['Graph'] or n.kind == 'intersection':
                pg.draw.circle(surface, '#7794a6' if self.flags['Graph'] else '#334957', local(n.xy), 2)
        for name, st in (() if simple else lay.stations.items()):
            x, y, yaw = st['x'], st['y'], st['yaw']
            hx, hy = (st.get('depth', .62) / 2, st.get('width', .63) / 2)
            corners = [local((x + a * math.cos(yaw) - b * math.sin(yaw), y + a * math.sin(yaw) + b * math.cos(yaw)))
                       for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
            colour = AREA_COLOURS[area_of(name)]
            pg.draw.polygon(surface, colour, corners, 1)
            if 'approach' in st:
                ap = st['approach']
                pg.draw.line(surface, colour, local((ap['x'], ap['y'])), local((x, y)), 1)
        if self.flags['Labels'] or simple:
            prev, self._target = self._target, surface
            try:
                for name, st in (() if simple else lay.stations.items()):
                    area, num = name.rsplit('_', 1)
                    x, y = local((st['x'], st['y']))
                    if cam.scale >= self.px(24) or (area == 'Home' and cam.scale >= self.px(19)):
                        label = name if cam.scale >= 82 or area == 'Home' else num
                        dx = -self.small.size(label)[0] - 7 if area == 'Home' and st['x'] < 0 else 5
                        self.text(label, (x + dx, y - 6), INK, self.small)
                for area, colour in AREA_COLOURS.items():
                    if area == 'Home':
                        continue
                    stations = [st for name, st in lay.stations.items() if area_of(name) == area]
                    x = sum(st['x'] for st in stations) / len(stations)
                    y = sum(st['y'] for st in stations) / len(stations)
                    yaw = stations[0]['yaw']           # offset area captions away from the face of each row
                    x, y = local((x + math.cos(yaw) * .85, y + math.sin(yaw) * .85))
                    self.text(area, (x - self.bold.size(area)[0] // 2, y - 8), colour, self.bold)
            finally:
                self._target = prev

    # ------------------------------------------------------------------ overlay layer
    def overlay_ramp(self):
        return _ramp(self.overlay)

    def _overlay_values(self):
        """(kind 'edge' | 'cell', {key: value}, info) for the active overlay; read-only."""
        sim, mon = self.sim, self.monitor
        if self.overlay == 'pheromone':
            pl = sim.planner
            g = self.pher_goal_index() if self.pher_mode == 'destination' else None
            res = (pheromone_view(pl, g, sim.t) if self.pher_mode == 'destination'
                   else pheromone_global_view(pl, sim.t))
            if res is None:
                return 'edge', {}, {}
            view, info = res
            merged = {}
            edges = sim.graph.edges
            for i, v in view.items():
                if (self.pher_mode == 'global' and v <= 1.0 + 1e-6) or abs(v - 1.0) < 1e-6:
                    continue
                k = mon.edge_key.get(edges[i].id)
                if k is not None and v > merged.get(k, -math.inf):
                    merged[k] = v
            return 'edge', merged, {**info, 'goal': g}
        if self.overlay == 'occupancy':
            return 'edge', dict(mon.heat('occupancy', self.overlay_recent)), {}
        return 'cell', dict(mon.heat(self.overlay, self.overlay_recent)), {}

    def overlay_layer(self):
        if self.overlay == 'off':
            return None
        cam = self.camera
        now = time.perf_counter()
        cam_key = (tuple(cam.viewport), cam.x, cam.y, cam.scale)
        stale = self.overlay_dirty or (now - self._overlay_t >= OVERLAY_REFRESH_S
                                       and self._overlay_ver != (self.monitor.version, self.sim.k))
        if not stale and cam_key == self._overlay_key and self._overlay_surface is not None:
            return self._overlay_surface
        t0 = time.perf_counter()
        if stale or not hasattr(self, '_overlay_data'):
            self._overlay_data = self._overlay_values()
            self._overlay_t = now
            self._overlay_ver = (self.monitor.version, self.sim.k)
            self.overlay_dirty = False
            self.panel.dirty = True if self.panel.tab == 'congestion' else self.panel.dirty
        kind, values, info = self._overlay_data
        surf = pg.Surface(cam.viewport.size, pg.SRCALPHA)
        ox, oy = cam.viewport.topleft
        ramp = self.overlay_ramp()
        vals = [v for v in values.values() if v > 0]
        vmin = min([1.0, *vals]) if self.overlay == 'pheromone' else 0.0
        vmax = max([1.0, *vals]) if self.overlay == 'pheromone' else max(vals, default=0.0)
        span = (vmax - vmin) or 1.0
        graph = self.sim.graph
        top = []
        if kind == 'edge':
            width = max(3, round((.18 if self.overlay == 'pheromone' else .42) * cam.scale))
            for k, v in sorted(values.items(), key=lambda kv: kv[1]):
                if v <= 0:
                    continue
                e = graph.edges[k]
                a, b = graph.node(e.start), graph.node(e.end)
                pa, pb = cam.screen(a.xy), cam.screen(b.xy)
                frac = (v - vmin) / span
                c = ramp(frac)
                pg.draw.line(surf, (*c, int(110 + 145 * frac)), (pa[0] - ox, pa[1] - oy), (pb[0] - ox, pb[1] - oy),
                             width)
                top.append((f'{a.name} – {b.name}', v))
        else:
            px = max(1, math.ceil(CELL * cam.scale))
            for (i, j), v in values.items():
                if v <= 0:
                    continue
                x, y = cam.screen((i * CELL, (j + 1) * CELL))
                frac = v / (vmax or 1.0)
                c = ramp(frac)
                surf.fill((*c, int(90 + 165 * frac)), (x - ox, y - oy, px, px))
                top.append((f'x {i * CELL:.1f} y {j * CELL:.1f} m', v))
        top.sort(key=lambda kv: -kv[1])
        self.overlay_info = {**info, 'vmax': vmax, 'vmin': vmin, 'n': len(vals), 'top': top[:8]}
        self._overlay_surface, self._overlay_key = surf, cam_key
        self.perf_add('overlay_build', time.perf_counter() - t0)
        return surf

    # ------------------------------------------------------------------ dynamic map
    def _prediction(self):
        if self.worker is not None:
            return getattr(self.sim, 'prediction', None) if self._live is not None else None
        pred, t = self._pred_cache
        now = time.perf_counter()
        if pred is None or now - t > .25:
            pred = self.sim.prediction()
            self._pred_cache = (pred, now)
        return pred

    def draw_map(self, poses):
        sim, cam, scr = self.sim, self.camera, self.screen
        t0 = time.perf_counter()
        scr.fill(BG, cam.viewport)
        surf, pos = self.map_surface()
        scr.set_clip(cam.viewport)
        scr.blit(surf, pos)
        graph = sim.graph
        analysis = self.overlay != 'off'
        hl_agvs, hl_station = self.highlight
        live = self._live
        for eid in (live.blocked if live is not None else getattr(sim, 'blocked', ())):
            e = graph.edges[graph.edge_index[eid]]
            pg.draw.line(scr, BAD, cam.screen(graph.node(e.start).xy), cam.screen(graph.node(e.end).xy), 3)
        if analysis:
            layer = self.overlay_layer()
            if layer is not None:
                scr.blit(layer, cam.viewport.topleft)
        elif self.flags['Traffic']:
            pred = self._prediction()
            for eid, windows in (pred.edge_windows.items() if pred is not None else ()):
                imminent = {w.agv_id for w in windows if w.t_in < sim.t + 12}
                if imminent:
                    e = graph.edges[graph.edge_index[eid]]
                    pg.draw.line(scr, WARN if len(imminent) > 1 else '#479983',
                                 cam.screen(graph.node(e.start).xy), cam.screen(graph.node(e.end).xy), 3)
            for _, window, _ in (pred.head_on_conflicts() if pred is not None else ()):
                e = graph.edges[graph.edge_index[window.edge_id]]
                pg.draw.line(scr, BAD, cam.screen(graph.node(e.start).xy), cam.screen(graph.node(e.end).xy), 3)
        if live is not None:
            styles = live.styles
        else:
            lcr = sim.lcr
            styles = {n: (a.stage, a.paused or a.cm_action == 1 or
                          (lcr is not None and lcr.mode(n) in STOPPED_MODES)) for n, a in sim.agvs.items()}
        colours = {n: WARN if held else STATUS.get(stage, ACCENT) for n, (stage, held) in styles.items()}
        t1 = time.perf_counter()
        if not analysis:
            routes = live.routes if live is not None else self._local_routes(poses)
            for n, points in routes.items():
                if len(points) < 2:
                    continue
                if n != self.selected and n not in hl_agvs and not self.flags['Routes']:
                    continue
                colour = colours[n]
                pg.draw.lines(scr, colour, False, [cam.screen(p) for p in points], 3 if n == self.selected else 2)
                if n == self.selected or n in hl_agvs:
                    pg.draw.circle(scr, colour, cam.screen(points[-1]), max(4, round(cam.scale * .12)), 2)
        t2 = time.perf_counter()
        if self.flags['Conflicts'] and not analysis:
            for a, b in (live.conflicts if live is not None else sim.active_conflicts()):
                pg.draw.line(scr, WARN, cam.screen(poses[a][:2]), cam.screen(poses[b][:2]), 2)
        if hl_station is not None and hl_station in sim.layout.stations:
            st = sim.layout.stations[hl_station]
            pg.draw.circle(scr, ACCENT, cam.screen((st['x'], st['y'])), max(12, round(cam.scale * .5)), 2)
        x0, x1, y0, y1 = sim.collisions.hull
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        labels = self.flags['Labels'] and not analysis
        for n, (ax, ay, yaw) in poses.items():
            offline = styles[n][0] == 'OFFLINE'
            x, y = cam.screen((ax, ay))
            sel = n == self.selected
            if analysis:
                r = max(3, round(cam.scale * .2))
                pg.draw.circle(scr, STATUS['OFFLINE'] if offline else ACCENT if sel else '#d5dee5',
                               (x, y), r + (2 if sel else 0))
                if offline:
                    self._offline_mark(scr, x, y, r)
                if sel or n in hl_agvs:
                    pg.draw.circle(scr, INK, (x, y), r + 6, 2)
                continue
            colour = colours[n]
            if sel or n in hl_agvs or (self.flags['Conflicts'] and colour == WARN):
                ring = INK if sel else (ACCENT if n in hl_agvs else WARN)
                pg.draw.circle(scr, ring, (x, y), max(10, round(cam.scale * .31)) + (3 if sel else 0), 2 if sel else 1)
            c, s = math.cos(yaw), math.sin(yaw)
            poly = [cam.screen((ax + c * dx - s * dy, ay + s * dx + c * dy)) for dx, dy in corners]
            pg.draw.polygon(scr, colour, poly)
            pg.draw.line(scr, colour, (x, y), cam.screen((ax + .43 * c, ay + .43 * s)), 2)
            if offline:
                self._offline_mark(scr, x, y, max(4, min(10, round(cam.scale * .19))))
            if labels or sel or n in hl_agvs:
                label = n if cam.scale >= 45 or sel else n[-2:]
                if offline and sel:
                    label += ' OFFLINE'
                dx = -self.small.size(label)[0] - 5 if ax > 9.5 else 8
                self.text(label, (x + dx, y - 14), colour, self.small)
        if analysis:
            self._analysis_badge()
        scr.set_clip(None)
        t3 = time.perf_counter()
        self.perf_add('map_layers', t1 - t0)
        self.perf_add('routes', t2 - t1)
        self.perf_add('agvs', t3 - t2)

    def _local_routes(self, poses):
        out = {}
        for n, a in self.sim.agvs.items():
            if not (self.flags['Routes'] or n == self.selected or n in self.highlight[0]):
                continue
            path = getattr(a.body, 'path', None)
            if a.phase == 'ROUTE' and a.goal_active and path is not None:
                out[n] = path.remaining(a.body.s, poses[n][:2])
        return out

    def _analysis_badge(self):
        cam = self.camera
        names = {'occupancy': 'Traffic Density', 'lcr_wait': 'LCR Waiting', 'conflicts': 'Conflicts',
                 'pheromone': 'Global Pheromones' if self.pher_mode == 'global' else 'Pheromones by Destination'}
        label = names[self.overlay] + (' · last 5 min' if self.overlay_recent and self.overlay != 'pheromone' else '')
        info = self.overlay_info
        lo, hi = info.get('vmin', 0), info.get('vmax', 0)
        unit = {'occupancy': 'AGV·s', 'lcr_wait': 'AGV·s', 'conflicts': 'events', 'pheromone': 'τ/τ₀'}[self.overlay]
        span = f'{lo:.2f}–{hi:.2f} {unit}'
        w = min(cam.viewport.width - 16, max(self.bold.size(label)[0], self.small.size(span)[0]) + self.px(24))
        if w < 30:
            return
        x, y = cam.viewport.right - w - 8, cam.viewport.top + 8
        h = self.bold.get_linesize() + self.small.get_linesize() + self.px(26)
        r = pg.Rect(x, y, w, h)
        pg.draw.rect(self.screen, PANEL, r, border_radius=self.px(6))
        pg.draw.rect(self.screen, LINE, r, 1, border_radius=self.px(6))
        self.text(label, (x + self.px(10), y + self.px(5)), INK, self.bold, width=w - self.px(20))
        gy = y + self.bold.get_linesize() + self.px(8)
        pad = self.px(10)
        gradient = self._legend_surface(self.overlay, w - 2 * pad, self.px(7))
        self.screen.blit(gradient, (x + pad, gy))
        self.text(span, (x + pad, gy + self.px(10)), MUTED, self.small, width=w - 2 * pad)

    @lru_cache(maxsize=24)
    def _legend_surface(self, kind, width, height):
        surf = pg.Surface((width, height))
        ramp = _ramp(kind)
        for x in range(width):
            pg.draw.line(surf, ramp(x / max(1, width - 1)), (x, 0), (x, height - 1))
        return surf

    # ------------------------------------------------------------------ sidebar
    def sidebar(self):
        if self.sidebar_collapsed:
            self.panel.layout(pg.Rect(0, self.bar_height, 0, 0))
            r = self.sidebar_rect()
            pg.draw.rect(self.screen, PANEL, r)
            pg.draw.line(self.screen, LINE, (r.right - 1, r.y), (r.right - 1, r.bottom))
        else:
            self.panel.layout(self.sidebar_rect())
            self.panel.draw(self.screen)
        h = self.handle_rect()
        pg.draw.rect(self.screen, PANEL, h, border_top_right_radius=6, border_bottom_right_radius=6)
        pg.draw.rect(self.screen, LINE, h, 1, border_top_right_radius=6, border_bottom_right_radius=6)
        cx, cy = h.centerx, h.centery
        tri = [(cx + 3, cy - 6), (cx + 3, cy + 6), (cx - 4, cy)] if not self.sidebar_collapsed else \
            [(cx - 3, cy - 6), (cx - 3, cy + 6), (cx + 4, cy)]
        pg.draw.polygon(self.screen, MUTED, tri)

    # ------------------------------------------------------------------ frame
    def draw(self):
        t0 = time.perf_counter()
        self._fps.append(t0)
        self._ensure_toolbar()
        if self.camera.set_viewport(self.viewport()):
            self._overlay_key = None
        poses = self.display_poses()
        self.draw_map(poses)
        self.sidebar()
        if self.settings.is_open:
            self.settings.draw()
        self.toolbar()
        self._draw_ema = .9 * self._draw_ema + .1 * (time.perf_counter() - t0)


def gui_config(parser, cfg, argv):
    """The GUI runs WP03+ XL, the validated fleet sizes, Saturated / Periodic / Dynamic Demand, the GUI routing and
    allocation choices (plus the CLI-only planners dijkstra_ca_hm / aco_2a / aco_2b when given on the command line), the post-window drain and Final Return-to-Home. Everything else stays CLI-only (run_csa2d.py); a GUI launch
    never silently drops an explicit CLI setting."""
    argv = list(argv) if argv is not None else __import__('sys').argv[1:]
    given = lambda *flags: [f for f in flags if any(a == f or a.startswith(f + '=') for a in argv)]
    cli_only = 'use run_csa2d.py for this setting'
    if cfg.layout != GUI_LAYOUT:
        parser.error(f'the GUI uses the WP03+ XL layout (wp03_plus_xl, 30 Homes) only; {cli_only}')
    if cfg.agvs not in GUI_FLEET_SIZES:
        parser.error(f'the GUI runs the validated fleet sizes {" / ".join(map(str, GUI_FLEET_SIZES))} AGVs; '
                     f'{cli_only}')
    if cfg.planner not in dict(map(reversed, GUI_ROUTING + GUI_CLI_ROUTING)):
        parser.error(f'GUI routing: dijkstra, dijkstra_ca, aco_2c (ACO), or from the command line '
                     f'{", ".join(v for _, v in GUI_CLI_ROUTING)}; {cli_only}')
    if cfg.allocator not in dict(map(reversed, GUI_ALLOCATION)):
        parser.error(f'GUI task allocation: core_fifo or rolling_horizon; {cli_only}')
    if given('--no-final-return-home', '--no-final-parking', '--no-drain-after-arrivals'):
        parser.error('GUI runs always drain the backlog and return the fleet to Home; ' + cli_only)
    if cfg.arrival_mode and cfg.arrival_mode not in dict(map(reversed, GUI_PRODUCTION)):
        parser.error(f'GUI production modes: saturated, periodic, dynamic (stochastic: {cli_only})')
    if not cfg.arrival_mode:
        fixed = given('--products', '--interval', '--arrival-jitter')
        if fixed:
            parser.error(f'{", ".join(fixed)}: the GUI runs Saturated, Periodic or Dynamic Demand production; '
                         f'fixed-product runs: {cli_only}')
        cfg = SettingsDraft(cfg).to_config(cfg)            # GUI default production (Dynamic Demand, 1800 s)
    return replace(cfg, final_return_home=True, drain_after_arrivals=True,
                   max_time=max(cfg.max_time, gui_max_time(cfg.production_duration, cfg.max_drain_time,
                                                           cfg.final_parking_timeout)))


def main(argv=None):
    parser, cfg, out_dir = parse_config(argv, gui=True)
    cfg = gui_config(parser, cfg, argv)
    pg.display.init()
    pg.font.init()
    try:
        info = pg.display.Info()
        w = min(1600, max(1100, (info.current_w or 1600) - 80))
        h = min(900, max(700, (info.current_h or 900) - 120))
        screen = pg.display.set_mode((w, h), pg.RESIZABLE)
        pg.display.set_caption('CSA Factory Simulator')
        try:
            app = FactoryApp(screen, cfg, ui_scale=parser.gui_options['ui_scale'],
                             execution=parser.gui_options['execution'], out_dir=out_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        clock = pg.time.Clock()
        exported = None
        while app.running:
            elapsed = clock.tick(60) / 1000
            for event in pg.event.get():
                if event.type in (pg.VIDEORESIZE, pg.WINDOWSIZECHANGED):
                    app.screen = pg.display.get_surface()
                app.handle(event)
            if not app.running:
                break
            try:
                app.advance(elapsed)
            except Exception as exc:
                if app.worker is not None:
                    raise
                app.sim.abort(f'{type(exc).__name__}: {exc}')
            app.draw()
            pg.display.flip()
            if app.worker is None and app.sim.finished and exported is not app.sim:
                finish(app.sim, out_dir)
                exported = app.sim
        if app.worker is None and not app.sim.finished and out_dir is not None:
            app.sim.abort('window closed', outcome='interrupted')
            finish(app.sim, out_dir)
        return 0
    finally:
        if 'app' in locals():
            app.close()
        pg.quit()
