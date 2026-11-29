"""Left monitoring sidebar of the CSA 2D dashboard: tabs, widgets and the per-tab views.

Every value shown comes from the engine, its metrics / event log, the allocator or planner records, or the passive
Monitor (gui_monitor.py). Nothing is estimated or invented here; where an algorithm does not expose a quantity the
panel says so. The sidebar is rendered into a cached off-screen surface at a bounded rate (REFRESH_S per tab, or at
once after an interaction or a production / parking phase change) and blitted every frame.
"""
from __future__ import annotations

import math
import time
from statistics import fmean

import pygame as pg

from conflict_resolution import STOPPED_MODES

from .continuous import PHASE_LABELS
from .gui_monitor import CATEGORIES, CATEGORY_LABELS, event_text, pheromone_goals, pheromone_support
from .gui_settings import KIND_LABELS, LABELS, mmss

TABS = (('overview', 'Overview'), ('metrics', 'Metrics'), ('congestion', 'Congestion'), ('tasks', 'Tasks'),
        ('routing', 'Routing'), ('traffic', 'Traffic'), ('fleet', 'Fleet'), ('events', 'Events'), ('agv', 'AGV Inspector'))
REFRESH_S = {'overview': .25, 'metrics': .5, 'congestion': .5, 'tasks': .5, 'routing': .25, 'traffic': .25,
             'fleet': .4, 'events': .4, 'agv': .25}
OVERLAYS = (('off', 'Off'), ('occupancy', 'Traffic density'), ('lcr_wait', 'LCR waiting'),
            ('conflicts', 'Conflicts'), ('pheromone', 'ACO pheromone'))
OVERLAY_INFO = {
    'occupancy': ('AGV-seconds on each corridor edge (both directions), sampled every 0.5 s of simulated time while '
                  'the AGV drives a route.', 'AGV·s'),
    'lcr_wait': ('AGV-seconds in an LCR stopped mode or paused by the LCR, per 0.5 m cell at the AGV position.',
                 'AGV·s'),
    'conflicts': ('conflict_detected events per 0.5 m cell, at the midpoint of the involved AGVs.', 'events'),
    'pheromone': ('τ/τ₀', 'τ/τ₀'),
}
TAB_ROW_H = 34


def decision_key(record):
    return record.get('step'), record.get('task'), record.get('winner')


def text_lines(text, font, width):
    """Wrap words and split overly wide tokens so narrow columns retain their data."""
    out, line = [], ''
    for word in str(text).split():
        candidate = f'{line} {word}'.strip()
        if line and font.size(candidate)[0] > width:
            out.append(line)
            line = ''
        while len(word) > 1 and font.size(word)[0] > width:
            cut = len(word) - 1
            while cut > 1 and font.size(word[:cut])[0] > width:
                cut -= 1
            out.append(word[:cut])
            word = word[cut:]
        line = f'{line} {word}'.strip()
    return out + ([line] if line else [])


class Sidebar:
    def __init__(self, app):
        self.app = app
        self.tab = 'overview'
        self.prev_tab = 'overview'
        self.scroll = {k: 0 for k, _ in TABS}
        self.surface = None
        self.content_h = 0
        self.widgets = []                 # (content rect, kind, payload)
        self.tab_rects = []
        self.rect = pg.Rect(0, 0, 0, 0)
        self.body = pg.Rect(0, 0, 0, 0)
        self.dirty = True
        self.last_build = -1e9
        self.last_key = None
        self.builds = 0
        # view state
        self.event_cat = None
        self.event_agv_only = False
        self.fleet_sort = 'id'
        self.fleet_filter = 'all'
        self.task_view = 'decisions'
        self.show_scoring = False
        self.selected_task = None
        self.selected_decision = None
        self.selected_conflict = None
        self.selected_event = None

    # ------------------------------------------------------------------ geometry / input
    def layout(self, rect):
        if rect != self.rect:
            self.rect = pg.Rect(rect)
            self.dirty = True
        app = self.app
        gap = app.px(4)
        widest = max(app.font.size(label)[0] for _, label in TABS) + app.px(12)
        self.tab_cols = max(1, min(5, (rect.width - app.px(16) + gap) // (widest + gap)))
        rows = math.ceil(len(TABS) / self.tab_cols)
        tabs_h = rows * (app.px(TAB_ROW_H) + gap) + app.px(12)
        self.body = pg.Rect(rect.x, rect.y + tabs_h, rect.width, max(1, rect.height - tabs_h))

    def set_tab(self, tab):
        if tab not in dict(TABS):
            return False
        if tab != self.tab:
            if tab == 'agv' and self.tab != 'agv':
                self.prev_tab = self.tab
            self.tab = tab
        self.dirty = True
        return True

    def handle(self, event):
        """True if the sidebar consumed the event."""
        if self.rect.width <= 1:
            return False
        if event.type == pg.MOUSEWHEEL:
            pos = pg.mouse.get_pos()
            if self.body.collidepoint(pos):
                limit = max(0, self.content_h - self.body.height)
                self.scroll[self.tab] = max(0, min(limit, self.scroll[self.tab] - self.app.px(58) * event.y))
                return True
            return False
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            for r, key in self.tab_rects:
                if r.collidepoint(event.pos):
                    self.set_tab(key)
                    return True
            if self.body.collidepoint(event.pos):
                cx, cy = event.pos[0] - self.body.x, event.pos[1] - self.body.y + self.scroll[self.tab]
                for r, kind, payload in self.widgets:
                    if r.collidepoint(cx, cy):
                        self.click(kind, payload)
                        break
            return True
        if event.type in (pg.MOUSEBUTTONUP, pg.MOUSEMOTION) and getattr(event, 'pos', None) is not None:
            return self.rect.collidepoint(event.pos)
        return False

    def click(self, kind, payload):
        app = self.app
        self.dirty = True
        if kind == 'tab':
            self.set_tab(payload)
        elif kind == 'back':
            self.set_tab(self.prev_tab if self.prev_tab != 'agv' else 'overview')
        elif kind == 'select_agv':
            app.select(payload, show=True)
        elif kind == 'overlay':
            app.set_overlay(payload)
        elif kind == 'overlay_recent':
            app.overlay_recent = payload
            app.overlay_dirty = True
        elif kind == 'pher_mode':
            app.pher_mode = payload
            app.overlay_dirty = True
        elif kind == 'pher_goal':
            app.pher_goal_step(payload)
        elif kind == 'pher_follow':
            app.pher_follow = not app.pher_follow
            app.overlay_dirty = True
        elif kind == 'event_cat':
            self.event_cat = payload
        elif kind == 'event_agv':
            self.event_agv_only = not self.event_agv_only
        elif kind == 'event':
            self.selected_event = payload[0]
            app.highlight_items(payload[1], payload[2])
        elif kind == 'fleet_sort':
            self.fleet_sort = payload
        elif kind == 'fleet_filter':
            self.fleet_filter = payload
        elif kind == 'task_view':
            self.task_view = payload
        elif kind == 'scoring':
            self.show_scoring = not self.show_scoring
        elif kind == 'task':
            self.selected_task = payload
            task = app.sim.manager.tasks.get(payload)
            agvs = (task.agv_id,) if task is not None and task.agv_id else ()
            station = task.destination if task is not None else None
            app.highlight_items(agvs, station)
        elif kind == 'decision':
            d = next((d for d in app.sim.allocator.decisions
                      if 'winner' in d and (decision_key(d) == payload or id(d) == payload)), None)
            if d is not None:
                key = decision_key(d)
                self.selected_decision = None if self.selected_decision == key else key
                self.selected_task = d['task']
                task = app.sim.manager.tasks.get(d['task'])
                app.highlight_items(tuple(d.get('bidders', {})) or (d['winner'],),
                                    task.destination if task is not None else None)
        elif kind == 'conflict':
            self.selected_conflict = payload
            app.highlight_items(payload, None)
        elif kind == 'flag':
            app.flags[payload] = not app.flags[payload]
        elif kind == 'clear_highlight':
            app.highlight_items((), None)
            self.selected_task = self.selected_conflict = self.selected_event = self.selected_decision = None

    # ------------------------------------------------------------------ drawing
    def state_key(self):
        sim = self.app.sim
        cp = sim.continuous
        return (sim.status, sim.finished, sim.parking_status, sim.production_completed_at is not None,
                cp.phase if cp is not None else None, getattr(cp, 'demand_index', None),
                self.app.selected, self.app.playing)

    def draw(self, screen):
        app = self.app
        r = self.rect
        if r.width <= 1:
            return
        th = app.theme
        pg.draw.rect(screen, th['PANEL'], r)
        self._tabs(screen)
        now = time.perf_counter()
        key = self.state_key()
        due = now - self.last_build >= REFRESH_S.get(self.tab, .3) and app.sim.k != getattr(self, '_last_k', None)
        if self.dirty or key != self.last_key or due or self.surface is None \
                or self.surface.get_width() != self.body.width:
            self._build()
            self.last_build, self.last_key, self.dirty = now, key, False
            self._last_k = app.sim.k
        h = self.body.height
        limit = max(0, self.content_h - h)
        self.scroll[self.tab] = max(0, min(self.scroll[self.tab], limit))
        screen.blit(self.surface, self.body.topleft, pg.Rect(0, self.scroll[self.tab], self.body.width, h))
        pg.draw.line(screen, th['LINE'], (r.right - 1, r.y), (r.right - 1, r.bottom))
        if self.content_h > h:
            bar_h = min(h, max(app.px(24), int(h * h / self.content_h)))
            y = self.body.y + int((h - bar_h) * self.scroll[self.tab] / limit)
            pg.draw.rect(screen, th['BG'], (r.right - app.px(8), self.body.y, app.px(5), h))
            pg.draw.rect(screen, '#6e8496', (r.right - app.px(8), y, app.px(5), bar_h), border_radius=2)

    def _tabs(self, screen):
        app, th = self.app, self.app.theme
        self.tab_rects = []
        r = self.rect
        px = app.px
        per_row = self.tab_cols
        gap, margin, height = px(4), px(8), px(TAB_ROW_H)
        w = (r.width - 2 * margin - (per_row - 1) * gap) // per_row
        hover = pg.mouse.get_pos()
        for i, (key, label) in enumerate(TABS):
            row, col = divmod(i, per_row)
            rect = pg.Rect(r.x + margin + col * (w + gap), r.y + px(6) + row * (height + gap), w, height)
            active = key == self.tab
            pg.draw.rect(screen, th['ON'] if active else th['BG'], rect, border_radius=px(5))
            border = th['ACCENT'] if active or rect.collidepoint(hover) else th['LINE']
            pg.draw.rect(screen, border, rect, 1, border_radius=px(5))
            tw = app.font.size(label)[0]
            app.text(label, (rect.x + max(px(3), (w - tw) // 2), rect.centery - app.font.get_height() // 2),
                     th['INK'] if active else th['MUTED'], width=w - px(6))
            self.tab_rects.append((rect, key))
        pg.draw.line(screen, th['LINE'], (r.x, self.body.y - 4), (r.right, self.body.y - 4))

    def _build(self):
        app = self.app
        w = self.body.width
        if self.surface is None or self.surface.get_width() != w:
            self.surface = pg.Surface((max(1, w), max(800, self.body.height)))
        self.builds += 1
        w0 = time.perf_counter()
        while True:
            self.widgets = []
            ui = UI(app, self, self.surface, w)
            prev, app._target = app._target, self.surface
            try:
                # Clear newly used pixels as layout grows, including after switching tabs.
                self.surface.fill(app.theme['PANEL'])
                getattr(self, f'view_{self.tab}')(ui)
            finally:
                app._target = prev
            self.content_h = ui.y + app.px(16)
            if self.content_h <= self.surface.get_height():
                break
            self.surface = pg.Surface((w, max(self.content_h, self.surface.get_height() * 2)))
        app.perf_add('sidebar_build', time.perf_counter() - w0)

    # ================================================================== views
    def view_overview(self, ui):
        app, sim = self.app, self.app.sim
        th = app.theme
        cp = sim.continuous
        snap_parking = sim.parking_status
        status = (sim.outcome.replace('_', ' ').title() if sim.finished else 'Running' if app.playing else 'Paused')
        if cp is None and sim.final_parking is not None:
            ui.line('Production Completed', th['ACCENT'], app.bold)
            if snap_parking == 'returning_home':
                status = 'Returning Home' if app.playing else 'Returning Home (Paused)'
            elif snap_parking == 'fleet_parked':
                status = 'Fleet Parked'
        if cp is not None:
            self._phase_strip(ui, cp)
        ui.status_line(status, sim.status == 'failed')
        ui.kv('Simulation time', f'{mmss(sim.t)}  ({sim.t:,.1f} s)')
        actual = app.actual_speed
        ui.kv('Speed', f'{app.speed:g}× requested' + (f'  ·  {actual:.1f}× achieved' if actual is not None else ''),
              th['WARN'] if actual is not None and app.playing and actual < .85 * app.speed else th['INK'])
        mode = LABELS.get(sim.cfg.arrival_mode, 'Fixed products') if sim.cfg.arrival_mode else 'Fixed products'
        ui.kv('Production mode', mode)
        ui.kv('Configuration', f'{len(sim.agvs)} AGVs · {LABELS.get(sim.planner.name, sim.planner.name)} · '
              f'{LABELS.get(sim.allocator.name, sim.allocator.name)} · LCR {sim.cfg.lcr_policy}'
              + (' + D1' if sim.cfg.cm_forward_polygon else ''), th['MUTED'])
        agvs = sim.agvs.values()
        active = sum(a.stage not in ('IDLE', 'WAITING', 'UNRESOLVED', 'OFFLINE') for a in agvs)
        idle = sum(a.stage in ('IDLE', 'WAITING') for a in agvs)
        unresolved = sum(a.stage == 'UNRESOLVED' for a in agvs)
        held = sum(1 for n, a in sim.agvs.items() if a.paused or (sim.lcr and sim.lcr.mode(n) in STOPPED_MODES))
        production = app.production_readout()
        in_progress = getattr(sim.manager, 'active', None)
        if in_progress is None:
            in_progress = sum(t.state in ('ASSIGNED', 'IN_TRANSIT') for t in sim.manager.tasks.values())
        completed, rejected, generated = production.dispatched, production.rejected, production.generated
        conflicts = len(sim.active_conflicts())
        span, recent = production.span, production.recent
        failure = app.stress_test_readout()
        operational = failure['operational_agvs'] if failure else len(sim.agvs)
        if failure:
            ui.section('Fleet failure')
            ui.kv('Shutdown', f'{failure["time_s"]:.2f} s · seed {failure["seed"]}')
            ui.kv('Fleet', f'{failure["initial_agvs"]} initial · {operational} operational · '
                  f'{failure["offline_agvs"]} offline', th['BAD'])
            ui.kv('Stranded products', str(len(failure['stranded_products'])))
            ui.kv('Redistributed tasks', f'{len(failure["reassigned_tasks"])} / {len(failure["recoverable_tasks"])}')
            ui.kv('Terminal products', f'{failure["terminal_before"]} before · {failure["terminal_after"]} after')
        ui.section('Fleet and production')
        ui.cards([('Active AGVs', f'{active}', f'of {operational}', None),
                  ('Idle AGVs', f'{idle}', f'{unresolved} unresolved' if unresolved else '', th['WARN'] if unresolved else None),
                  ('Active tasks', f'{in_progress}', f'{getattr(sim.manager, "pending_count", len(sim.manager.pending))} pending', None),
                  ('Completed', f'{completed}', f'{rejected} rejected', None),
                  ('Orders', f'{generated}', 'Generated', None),
                  ('Throughput', f'{recent * 3600 / span if span else 0:.0f}/h', 'last 5 min', None),
                  ('Active conflicts', f'{conflicts}', '', th['WARN'] if conflicts else None),
                  ('LCR-held AGVs', f'{held}', '', th['WARN'] if held else None)])
        if sim.cfg.final_return_home:
            ui.section('Return to Home')
            parking = sim.final_parking
            parked = len(parking.parked) if parking is not None else 0
            if parking is None:
                ui.line('Starts when production completes', th['MUTED'], app.small)
            else:
                required = failure['remaining_agvs'] if failure else operational
                ui.progress(parked / max(1, required), f'{parked}/{required} AGVs at Home',
                            th['ACCENT'] if parking.finished_at is not None else th['INK'])
                ui.line(f'Parked AGVs     {parked} / {required}', th['MUTED'], app.small)
                ui.line(f'Final parking     {sim.t - parking.started_at:.2f} s', th['MUTED'], app.small)
        if cp is not None and cp.profile is not None:
            self._dynamic_rows(ui, cp)
        elif cp is not None:
            self._continuous_rows(ui, cp)
        else:
            ui.section('Fixed production')
            terminal = production.terminal
            production_t = sim.production_completed_at if sim.production_completed_at is not None else sim.t
            ui.kv('Terminal', f'{terminal} / {production.factory_total} generated')
            ui.kv('Throughput', f'{terminal * 3600 / production_t if production_t else 0:.1f} / h  (run so far)')
            if sim.production_completed_at is not None:
                ui.kv('Makespan', f'{production.last_completed:.2f} s')
        if cp is not None and sim.finished:
            s = cp.status()
            ok = sim.status != 'failed' and s['unfinished'] == 0
            ui.kv('Products', 'all completed' if ok else f'{s["unfinished"]} unfinished',
                  th['ACCENT'] if ok else th['WARN'])
        if app.notice or sim.status == 'failed':
            ui.wrap(app.notice or sim.reason, th['WARN'])

    def _phase_strip(self, ui, cp):
        app, th = self.app, self.app.theme
        order = ['receiving_orders', 'draining_backlog', 'production_completed']
        if app.sim.cfg.final_return_home:
            order += ['returning_home', 'fleet_parked']
        phase = cp.phase
        if phase in ('window_closed', 'failed'):
            ui.line(PHASE_LABELS[phase], th['WARN'], app.bold)
            reached = 1 if cp.closed_at is not None else 0
        else:
            reached = order.index(phase) if phase in order else 0
        ui.steps([PHASE_LABELS[p] for p in order], reached, phase == 'fleet_parked')

    def _dynamic_rows(self, ui, cp):
        """Dynamic Demand: configured demand (phase, rate) shown separately from the measured throughput."""
        app, sim, th = self.app, self.app.sim, self.app.theme
        s = cp.status()
        prof, D = cp.profile, cp.duration
        ui.section('Dynamic demand')
        ph = cp.demand_phase
        if cp.closed_at is None and ph is not None:
            ui.kv('Phase', f'{ph.name}  ({cp.demand_index + 1}/{len(prof.phases)})', th['ACCENT'])
            ui.kv('', f'{KIND_LABELS[ph.kind]}  ·  ends in {mmss(cp.phase_remaining_s())}', th['MUTED'])
            ui.kv('Demand', f'{ph.rate_per_h:g} orders/h', th['ACCENT'])
        else:
            ui.kv('Phase', 'window closed', th['MUTED'])
            ui.kv('Demand', '0 orders/h  (no new orders)', th['MUTED'])
        p = app.production_readout()
        span, recent = p.span, p.recent
        in_window, elapsed = p.window_done, p.window_s
        ui.kv('Throughput', f'{recent * 3600 / span if span else 0:.0f}/h actual  (last {max(1, round(span / 60))} min)')
        ui.kv('', f'{in_window * 3600 / elapsed if elapsed else 0:.0f}/h over the window so far', th['MUTED'])
        ui.kv('Window', f'{mmss(D)}  ·  {mmss(cp.remaining_window_s())} left')
        ui.kv('Orders', f'{s["orders_generated"]} generated')
        ui.kv('Waiting', f'{s["orders_waiting_admission"]} for admission')
        ui.kv('Warehouse', f'{s["warehouse_stock"]}/{len(cp.warehouse_bays)} bays stocked  ·  {cp.restocks} restocks')
        ui.kv('In progress', f'{s["products_in_progress"]}  ({s["processing"]} proc · {s["in_transport"]} moving)')
        ui.kv('Completed', f'{s["completed"]} dispatched  ·  {s["rejected"]} rejected')
        ui.kv('Backlog', f'{s["unfinished"]} orders not finished', th['WARN'] if s['unfinished'] > 20 else th['INK'])
        self._drain_rows(ui, cp)
        held = sum(sim.lcr.mode(n) in STOPPED_MODES for n in sim.agvs) if sim.lcr else 0
        ui.kv('AGVs', f'{s["agvs_active"]} active  ·  {s["agvs_idle"]} idle'
              + (f'  ·  {s["agvs_unresolved"]} unresolved' if s['agvs_unresolved'] else ''),
              th['WARN'] if s['agvs_unresolved'] else th['INK'])
        ui.kv('Congestion', f'{len(sim.active_conflicts())} conflicts  ·  {held} LCR-held')

    def _continuous_rows(self, ui, cp):
        app, sim, th = self.app, self.app.sim, self.app.theme
        s = cp.status()
        D, gen = cp.duration, cp.generator
        ui.section(f'{LABELS.get(gen.mode, gen.mode)} production')
        ui.kv('Window', f'{D:,.0f} s  ·  remaining {cp.remaining_window_s():,.0f} s')
        if gen.mode == 'saturated':
            ui.kv('Stock', f'{len(cp.bay_stock)}/{len(cp.warehouse_bays)} bays  ·  {cp.restocks} restocks')
        else:
            ui.kv('Arrivals', f'{gen.mode} {gen.rate_per_h:.0f}/h  ·  now {cp.measured_rate_per_h():.0f}/h')
        ui.kv('Orders', f'{s["orders_generated"]} generated  ·  {s["orders_waiting_admission"]} to admit')
        ui.kv('Backlog', f'{s["at_warehouse"]} at Warehouse  ·  {s["pending_tasks"]} tasks')
        ui.kv('In progress', f'{s["products_in_progress"]}  ({s["processing"]} proc · {s["in_transport"]} moving)')
        ui.kv('Completed', f'{s["completed"]} dispatched  ·  {s["rejected"]} rejected')
        p = app.production_readout()
        in_window, elapsed = p.window_done, p.window_s
        ui.kv('Throughput', f'{in_window * 3600 / elapsed if elapsed > 0 else 0:.1f} / h  '
              f'(window{", final" if sim.t >= D else ""})')
        self._drain_rows(ui, cp)

    def _drain_rows(self, ui, cp):
        sim, th = self.app.sim, self.app.theme
        D = cp.duration
        if cp.closed_at is None:
            return
        s = cp.status()
        if cp.drain_completed_at is not None:
            last = self.app.production_readout().last_completed
            ui.kv('All done', f'{max(D, last):,.1f} s  ·  drain {max(0.0, last - D):,.1f} s')
        elif cp.drain:
            budget = f' / {cp.max_drain:,.0f}' if cp.max_drain else ''
            ui.kv('Draining', f'{sim.t - D:,.1f}{budget} s  ·  {s["unfinished"]} unfinished')
        else:
            ui.kv('Stopped', f'at cutoff  ·  {s["unfinished"]} unfinished', th['WARN'])

    # ------------------------------------------------------------------ metrics
    def view_metrics(self, ui):
        app, sim, mon, th = self.app, self.app.sim, self.app.monitor, self.app.theme
        m = sim.metrics
        T = sim.t
        ui.section('Throughput')
        cp = sim.continuous
        p = app.production_readout()
        ui.cards([('Cumulative', f'{p.window_done * 3600 / p.window_s if p.window_s else 0:.1f}/h',
                   'Arrival window' if cp is not None else 'Since start', None),
                  ('Recent', f'{p.recent * 3600 / p.span if p.span else 0:.1f}/h', 'Last 5 min', th['ACCENT'])])
        ui.spark(p.histogram, 'Completed products per simulated minute (last 30 min)', th['ACCENT'])
        ui.section('Orders and products')
        ui.progress(p.terminal / p.generated if p.generated else 0, f'{p.terminal} terminal / {p.generated} generated',
                    th['ACCENT'])
        if p.lead_times:
            mean, mid, p95, last = p.lead_times
            ui.kv('Cycle time', f'mean {mean:.0f} s · median {mid:.0f} s · p95 {p95:.0f} s')
            ui.kv('', f'Last 20 products · mean {last:.0f} s', th['MUTED'])
        else:
            ui.kv('Cycle time', 'Awaiting first completed product', th['MUTED'])
        backlog = cp.status()['unfinished'] if cp is not None else p.factory_total - p.terminal
        ui.kv('Backlog', f'{backlog} unfinished orders · {getattr(sim.manager, "pending_count", len(sim.manager.pending))} pending tasks')
        req = sum(m.requeued.values())
        unresolved = sim.bus.counts.get('unresolved', 0)
        tasks_done = getattr(sim.manager, 'completed', None)
        if tasks_done is None:
            tasks_done = sum(t.state == 'COMPLETED' for t in sim.manager.tasks.values())
        ui.kv('Tasks', f'{tasks_done} completed · {req} requeued · {unresolved} unresolved events')
        ui.section('AGVs')
        names = sorted(sim.agvs)
        util = [sum(v for k, v in m.robot_time[n].items() if k != 'idle') / T if T else 0.0 for n in names]
        if util:
            ui.kv('Utilisation', f'mean {100 * fmean(util):.0f} % · min {100 * min(util):.0f} % · '
                  f'max {100 * max(util):.0f} %')
            ui.bars([(n[-2:], u) for n, u in zip(names, util)], 'busy share of simulated time per AGV', th['NORMAL'])
        wait_keys = ('held', 'cm_stop', 'blocked', 'start', 'task_wait', 'retreat')
        waits = [sum(m.robot_time[n][k] for k in wait_keys) for n in names]
        if waits:
            ui.kv('Waiting time', f'mean {fmean(waits):.0f} s · max {max(waits):.0f} s per AGV (cumulative)')
        odo = sum(a.body.odo for a in sim.agvs.values())
        loaded = sum(m.loaded_m.values())
        ui.kv('Travel distance', f'{odo:,.0f} m total · {loaded:,.0f} m loaded')
        ui.section('Traffic')
        held_s = sum(m.robot_time[n]['held'] + m.robot_time[n]['retreat'] for n in names)
        ui.kv('LCR hold time', f'{held_s:,.0f} AGV·s total · {held_s / max(1, len(names)):.0f} s per AGV')
        c_now = sim.bus.counts.get('conflict_detected', 0)
        c_rec, c_span = mon.recent_rate('conflicts')
        ui.kv('Conflicts', f'{c_now} detected' + (f' · {c_rec} in the last {c_span / 60:.0f} min' if c_span else ''))
        r_now = sum(m.retries.values())
        r_rec, r_span = mon.recent_rate('retries')
        ui.kv('Navigation retries', f'{r_now}' + (f' · {r_rec} in the last {r_span / 60:.0f} min' if r_span else ''))
        cm_n = sum(c['stop'] for c in m.cm_episodes.values())
        cm_s = sum(c['stop'] for c in m.cm_time.values())
        ui.kv('CM stops', f'{cm_n} episodes · {cm_s:,.0f} AGV·s stopped')
        ui.kv('Recoveries', f'{sum(m.recoveries.values())} rounds · {sum(m.escapes.values())} lock escapes')
        if sim.pol.get('exit_gate'):
            ui.kv('Bay exit gate', f'{sum(m.exit_gate_waits.values())} waits · {sum(m.exit_gate_s.values()):,.0f} s · '
                  f'{sum(m.reentries.values())} re-entries')
        if mon.series:
            ui.spark([r['held'] for r in list(mon.series)[-60:]], 'LCR-held AGVs (10 s samples, last 10 min)',
                     th['WARN'])

    # ------------------------------------------------------------------ congestion / overlays
    def view_congestion(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        ok, why = pheromone_support(sim.planner)
        ui.section('Map overlay')
        ui.chips([(label, 'overlay', key, app.overlay == key, key != 'pheromone' or ok) for key, label in OVERLAYS])
        if app.overlay in ('occupancy', 'lcr_wait', 'conflicts'):
            ui.chips([('Cumulative', 'overlay_recent', False, not app.overlay_recent, True),
                      ('Last 5 min', 'overlay_recent', True, app.overlay_recent, True)])
        if not ok:
            ui.note('ACO pheromone: ' + why)
        if app.overlay == 'off':
            ui.note('Choose an overlay to colour the main map. The map switches to a simplified analysis view while '
                    'an overlay is on and returns to the detailed view (with your previous options) when it is off.')
            return
        desc, unit = OVERLAY_INFO[app.overlay]
        info = app.overlay_info
        if app.overlay == 'pheromone':
            ui.section('Pheromone view')
            ui.chips([(label, 'pher_mode', mode, app.pher_mode == mode, True)
                      for mode, label in (('global', 'Global Pheromones'), ('destination', 'By Destination'))])
            goals = pheromone_goals(sim.planner)
            if not goals:
                ui.note('The first ACO planning calls will populate destination pheromones.')
            elif app.pher_mode == 'global':
                ui.kv('Destinations', info.get('destinations', len(goals)))
                ui.note('Viewer aggregation · maximum τ/τ₀ per corridor after decay, across destinations and directions.')
            else:
                g = app.pher_goal_index()
                name = sim.graph.nodes[g].name if g is not None else '—'
                ui.chips([('◀', 'pher_goal', -1, False, True), (name, 'pher_goal', 0, True, True),
                          ('▶', 'pher_goal', 1, False, True),
                          ('Follow selected AGV', 'pher_follow', None, app.pher_follow, True)])
                if 'tau0' in info:
                    ui.kv('Initial τ₀', f'{info["tau0"]:.4g}')
                    ui.kv('Last reinforcement', f'{info["last"]:,.1f} s')
            ui.note('1 = initial level. Above 1 = reinforced. Neutral lines show the navigation graph.')
        else:
            ui.note(desc)
        ui.section('Legend')
        ui.legend(app.overlay_ramp(), info.get('vmax', 0.0) if info else 0.0, unit,
                  info.get('vmin', 0.0) if info else 0.0)
        if info and info.get('top'):
            ui.section('Strongest corridors' if app.overlay == 'pheromone' else 'Hotspots')
            for label, v in info['top'][:8]:
                ui.kv(label, f'{v:,.3f} {unit}' if app.overlay == 'pheromone' else f'{v:,.1f} {unit}', label_w=190)

    # ------------------------------------------------------------------ task allocation
    def view_tasks(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        alloc = sim.allocator
        rh = callable(getattr(alloc, 'plans', None))
        ui.section(f'Allocator: {LABELS.get(alloc.name, alloc.name)}')
        if not rh:
            ui.note('FIFO (core_fifo): each available AGV, in order, takes the first pending task whose pickup and '
                    'delivery docks can be reserved. There are no costs or bids: the rule is the whole decision.')
            ui.chips([('Pending / active', 'task_view', 'decisions', True, True)])
        else:
            st = alloc.steps[-1] if alloc.steps else None
            board = alloc.board
            ui.kv('Negotiation', f'{getattr(alloc.steps, "total", len(alloc.steps))} steps · {len(board.awards)} awards · '
                  f'{sum(board.msgs.values())} messages · {alloc.reassignments} reassignments')
            if st:
                ui.kv('Last step', f'@{st["t"]:.0f} s · {st["trigger"]} · {st["participants"]} AGVs · '
                      f'{st["tasks"]} tasks ({st["anticipated"]} anticipated)')
                ui.kv('', f'{st["rounds"]} rounds · {st["conflicts"]} contested · {st["messages"]} msgs · '
                      f'{st["compute_ms"]:.1f} ms', th['MUTED'])
            ui.chips([('Decisions', 'task_view', 'decisions', self.task_view == 'decisions', True),
                      ('Plans', 'task_view', 'plans', self.task_view == 'plans', True),
                      ('Tasks', 'task_view', 'tasks', self.task_view == 'tasks', True)])
        if self.selected_task and (not rh or self.task_view != 'decisions'):
            self._task_detail(ui, self.selected_task)
        if rh and self.task_view == 'decisions':
            ui.section('Contested awards')
            ui.chips([('Scoring details', 'scoring', None, self.show_scoring, True)])
            if self.show_scoring:
                ui.note('Rule: the task goes to the bidder with the lowest score = J_with − J_without + switch '
                    '(minimises the sum of the competitors\' petal costs). J = Σ w_k (C_k − now) − V Σ w_k: weighted '
                    'completion time of the bidder\'s petal minus a value credit per task (s, can be negative). '
                    'bid = removal marginal J(petal) − J(petal without the task). pruned = bidders not asked because '
                    'their bid + switch could not beat the best score. Uncontested tasks go to their only bidder.')
            selected = next((d for d in reversed(alloc.decisions) if 'winner' in d
                             and decision_key(d) == self.selected_decision), None)
            if selected is not None:
                d = selected
                ui.kv('Winner', f'{d["task"]} · {d["winner"]}', th['ACCENT'])
                ui.row(['AGV', 'bid', 'J_with', 'J_without', 'switch', 'score'], (46, 50, 62, 70, 48, 0),
                       None, None, False, th['MUTED'])
                for agv, b in sorted(d.get('bidders', {}).items(), key=lambda kv: kv[1]['score']):
                    ui.row([agv[-2:] + (' ★' if agv == d['winner'] else ''), f'{b["bid"]:.0f}',
                            f'{b["J_with"]:.0f}', f'{b["J_without"]:.0f}', f'{b["switch"]:.0f}',
                            f'{b["score"]:.0f}'], (46, 50, 62, 70, 48, 0), 'select_agv', agv, False,
                           th['ACCENT'] if agv == d['winner'] else th['INK'])
                if d.get('incumbent'):
                    ui.note(f'Incumbent owner before this step: {d["incumbent"]}.')
            ui.section('Recent awards')
            ui.row(['Sim. s', 'Task', 'Winner', 'Participants'], (60, 72, 72, 0), None, None, False, th['MUTED'])
            shown = 0
            for d in reversed(alloc.decisions):
                if shown >= 25:
                    break
                shown += 1
                if 'winner' not in d:
                    if 'commit_blocked' in d:
                        ui.row([f'{d["t"]:.0f}', d['commit_blocked'], f'{d.get("agv", "")[-2:]}',
                                'commit blocked: docks not reservable, plan repaired'], (44, 70, 56, 0), 'task',
                               d['commit_blocked'], d['commit_blocked'] == self.selected_task, th['MUTED'])
                    continue
                key = decision_key(d)
                sel = key == self.selected_decision
                ui.row([f'{d["t"]:.0f}', d['task'], d['winner'][-2:],
                        f'{len(d.get("bidders", {}))} bids' + (f' · {d["pruned"]} pruned' if d.get('pruned') else '')],
                       (60, 72, 72, 0), 'decision', key, sel, th['ACCENT'] if sel else None)
            if not shown:
                ui.note('No contested task yet (every task had a single bidder).')
            if self.selected_task:
                self._task_detail(ui, self.selected_task)
        elif rh and self.task_view == 'plans':
            ui.section('Current petals')
            ui.note('* anticipated task · @ predicted completion time (s). J = petal cost.')
            for agv, plan in alloc.plans().items():
                if not plan['plan']:
                    continue
                seq = ' → '.join(f'{t}{"*" if k != "real" else ""}' + (f' @{c:.0f}' if i < len(plan['C']) else '')
                                 for i, (t, k, c) in enumerate(zip(plan['plan'], plan['kinds'],
                                                                   plan['C'] + [0] * len(plan['plan']))))
                ui.row([agv[-2:], f'J {plan["J"]}', seq], (34, 70, 0), 'select_agv', agv, agv == app.selected)
        else:
            self._task_lists(ui)

    def _task_lists(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        tasks = sim.manager.tasks
        active = [t for t in tasks.values() if t.state in ('ASSIGNED', 'IN_TRANSIT')]
        ui.section(f'Active tasks ({len(active)})')
        ui.row(['task', 'state', 'AGV', 'pickup → delivery'], (64, 78, 36, 0), None, None, False, th['MUTED'])
        for t in sorted(active, key=lambda t: t.task_id)[:40]:
            ui.row([t.task_id, t.state.lower().replace('_', ' '), (t.agv_id or '—')[-2:],
                    f'{t.pickup} → {t.destination}'], (64, 78, 36, 0), 'task', t.task_id, t.task_id == self.selected_task)
        pending = list(sim.manager.pending)
        ui.section(f'Pending tasks ({getattr(sim.manager, "pending_count", len(pending))})')
        for tid in pending[:30]:
            t = tasks.get(tid)
            if t is not None:
                ui.row([t.task_id, 'pending', '—', f'{t.pickup} → {t.destination}'], (64, 78, 36, 0), 'task',
                       t.task_id, t.task_id == self.selected_task)
        ui.section('Recent assignments')
        for t, agv, task, pu, dl, src in list(reversed(app.monitor.assignments))[:20]:
            ui.row([f'{t:.0f}', task or '', (agv or '—')[-2:], f'{pu} → {dl}'], (44, 70, 30, 0), 'task', task,
                   task == self.selected_task)

    def _task_detail(self, ui, tid):
        app, sim, th = self.app, self.app.sim, self.app.theme
        t = sim.manager.tasks.get(tid)
        ui.section(f'Task {tid}')
        if t is None:
            ui.note('Anticipated task: no Task Manager entry yet (it becomes real when the product is ready).')
            return
        ui.kv('State', t.state.title().replace('_', ' '))
        ui.kv('Product', t.product_id)
        ui.kv('Pickup → delivery', f'{t.pickup} → {t.destination}')
        ui.kv('Assigned AGV', t.agv_id or '—', th['ACCENT'] if t.agv_id else th['MUTED'])
        award = getattr(sim.allocator, 'board', None)
        aw = award.awards.get(tid) if award is not None else None
        if aw is not None:
            ui.kv('RH award', f'{aw.agv} · value {aw.value:.0f} · step {aw.step} @{aw.t:.0f} s')
        ui.chips([('Clear highlight', 'clear_highlight', None, False, True)])

    # ------------------------------------------------------------------ routing
    def view_routing(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        pl = sim.planner
        ui.section(f'Planner: {LABELS.get(pl.name, pl.name)}')
        stats = getattr(pl, 'stats_c', None)
        if stats is not None:
            ui.kv('Coordination', f'{stats.get("triggered_rounds", 0)} rounds · {stats.get("route_changes", 0)} route '
                  f'changes · {getattr(pl, "fallback_count", len(getattr(pl, "fallbacks", ())))} fallbacks')
            ui.kv('Requests', f'{stats.get("requests", 0)} · {stats.get("rate_limited", 0)} rate-limited')
        hm = getattr(pl, 'hmem', None)
        if hm is not None and getattr(pl, 'sm', None) is not None:
            ui.kv('Hold memory', f'{hm.total_held_s:,.0f} held AGV·s · {hm.total_passes} passes · '
                  f'{hm.observations} observations')
        calls = sim.metrics.planner_calls
        if calls:
            ct = [c['compute_s'] for c in calls[-200:]]
            ui.kv('Planning calls', f'{getattr(calls, "total", len(calls))} · mean {1000 * fmean(ct):.1f} ms (last 200)')
        ok, why = pheromone_support(pl)
        ui.note(('Pheromones: available in Congestion → ACO pheromone. ' if ok else 'Pheromones: ') + why)
        ui.chips([('Show all routes', 'flag', 'Routes', app.flags['Routes'], True)])
        n = app.selected
        if n is None:
            ui.note('Select an AGV (map or Fleet tab) for its route, ETA and planning history.')
            return
        a = sim.agvs[n]
        ui.section(f'{n} route')
        ui.kv('Destination', f'{a.target or "—"}' + (f'  (node {a.dest_node})' if a.dest_node else ''))
        ui.kv('Route state', f'{a.stage} / {a.phase}' + ('  · goal active' if a.goal_active else ''))
        rem, eta = app.agv_route_info(n)
        ui.kv('Remaining', f'{rem:.1f} m' if rem is not None else '—')
        ui.kv('ETA', f'{eta:.1f} s  (arrival at sim {sim.t + eta:,.0f} s, nominal)' if eta is not None else '—')
        ui.kv('Route changes', f'{sim.metrics.route_changes[n]} · detours {sim.metrics.detours[n]} · '
              f'costmap replans {sim.metrics.costmap_replans[n]}')
        nodes = a.route_nodes[a.node_idx:] if a.phase == 'ROUTE' else ()
        if nodes:
            ui.wrap(' → '.join(nodes), th['MUTED'])
        mine = [c for c in calls[-400:] if c.get('agv') == n][-6:]
        if mine:
            ui.section('Planning calls (newest last)')
            ui.row(['purpose', 'status', 'cost', 'length', 'ms'], (90, 70, 70, 60, 0), None, None, False, th['MUTED'])
            for c in mine:
                cost = c.get('cost')
                ui.row([str(c.get('purpose', '')), str(c.get('status', '')),
                        f'{cost:.1f}' if isinstance(cost, (int, float)) else '—',
                        f'{c.get("length_m", 0) or 0:.1f} m', f'{1000 * c["compute_s"]:.1f}'],
                       (90, 70, 70, 60, 0), None, None, False)
            ui.note('cost = the planner\'s own objective (units depend on the planner: time-based planners use s).')
        ev = [e for e in app.monitor.agv_events.get(n, ()) if e[3] in ('routing', 'navigation')][-8:]
        if ev:
            ui.section('Navigation events')
            for seq, t, kind, cat, agvs, data in reversed(ev):
                ui.row([f'{t:.0f}', kind.replace('_', ' '), event_text(kind, data)], (44, 96, 0), None, None, False)

    # ------------------------------------------------------------------ traffic / LCR
    def view_traffic(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        ui.section(f'LCR policy {sim.cfg.lcr_policy}' + ('  ·  CM forward polygon (D1)' if sim.cfg.cm_forward_polygon
                                                          else ''))
        feats = [k for k, v in sorted(sim.pol.items()) if v]
        ui.note('Features: ' + (', '.join(feats) if feats else 'none (historical behaviour)'))
        if sim.lcr is None:
            ui.note('LCR disabled in this run.')
            return
        arb = sim.lcr.arb
        modes = {}
        for n in sim.agvs:
            modes.setdefault(sim.lcr.mode(n), []).append(n)
        ui.kv('LCR modes', '  '.join(f'{k} {len(v)}' for k, v in sorted(modes.items())))
        cm = [n for n, a in sorted(sim.agvs.items()) if a.cm_action == 1]
        ui.kv('CM STOP', ', '.join(x[-2:] for x in cm) if cm else 'none', th['WARN'] if cm else th['INK'])
        m = sim.metrics
        ui.kv('Retries', f'{sum(m.retries.values())} · recoveries {sum(m.recoveries.values())} · '
              f'requeued {sum(m.requeued.values())}')
        if sim.pol.get('exit_gate'):
            waiting = [n[-2:] for n, a in sorted(sim.agvs.items()) if getattr(a, 'exit_wait_since', None) is not None]
            ui.kv('Exit gate', f'{len(waiting)} waiting now' + (f' ({", ".join(waiting)})' if waiting else '')
                  + f' · {sum(m.reentries.values())} re-entries')
        pairs = sim.active_conflicts()
        ui.section(f'Active conflicts ({len(pairs)})')
        if pairs:
            ui.row(['pair', 'modes', 'held for', 'reason'], (70, 120, 60, 0), None, None, False, th['MUTED'])
        for a, b in pairs[:30]:
            ra, rb = arb.rec.get(a), arb.rec.get(b)
            ma = ra.mode if ra else 'FREE'
            mb = rb.mode if rb else 'FREE'
            yielder = a if ma in STOPPED_MODES and (ra and ra.peer == b) else b if mb in STOPPED_MODES else None
            since = min((r.hold_start for r in (ra, rb) if r is not None and r.hold_start is not None), default=None)
            reason = next((r.reason for r in (ra, rb) if r is not None and r.reason), '') or ''
            ui.row([f'{a[-2:]}·{b[-2:]}', f'{ma[:8]}/{mb[:8]}',
                    f'{sim.t - since:.0f} s' if since is not None else '—', str(reason)],
                   (70, 120, 60, 0), 'conflict', (a, b), (a, b) == self.selected_conflict)
            if (a, b) == self.selected_conflict:
                for n, r in ((a, ra), (b, rb)):
                    if r is None:
                        continue
                    ui.note(f'{n}: mode {r.mode} · peer {r.peer or "—"} · reason {r.reason or r.s_reason or "—"} · '
                            f'pause attempts {r.pause_attempts} · yields this goal {r.yields_goal} · '
                            f'retreat used {"yes" if r.retreat_used else "no"}')
        if not pairs:
            ui.note('No active conflict.')
        ui.section('Recent LCR events')
        shown = 0
        for seq, t, kind, cat, agvs, data in reversed(app.monitor.events):
            if kind != 'lcr_event':          # conflict_detected / yield_started / resumed are derived from these
                continue
            if data.get('event') in ('hold_reason',):
                continue
            ui.row([f'{t:.0f}', '·'.join(x[-2:] for x in agvs[:2]), event_text(kind, data)], (44, 44, 0), 'event',
                   (seq, agvs, None), seq == self.selected_event)
            shown += 1
            if shown >= 30:
                break

    # ------------------------------------------------------------------ fleet
    def view_fleet(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        ui.chips([('All', 'fleet_filter', 'all', self.fleet_filter == 'all', True),
                  ('Active', 'fleet_filter', 'active', self.fleet_filter == 'active', True),
                  ('Idle', 'fleet_filter', 'idle', self.fleet_filter == 'idle', True),
                  ('LCR-held', 'fleet_filter', 'held', self.fleet_filter == 'held', True),
                  ('CM stop', 'fleet_filter', 'cm', self.fleet_filter == 'cm', True),
                  ('Offline', 'fleet_filter', 'offline', self.fleet_filter == 'offline', True)])
        ui.chips([('Sort: id', 'fleet_sort', 'id', self.fleet_sort == 'id', True),
                  ('state', 'fleet_sort', 'state', self.fleet_sort == 'state', True),
                  ('LCR', 'fleet_sort', 'lcr', self.fleet_sort == 'lcr', True),
                  ('speed', 'fleet_sort', 'speed', self.fleet_sort == 'speed', True)])
        rows = []
        offline = (app.stress_test_readout() or {}).get('robots', {})
        for n, a in sim.agvs.items():
            mode = sim.lcr.mode(n) if sim.lcr else 'FREE'
            held = a.paused or mode in STOPPED_MODES
            f = self.fleet_filter
            if f == 'offline' and a.stage != 'OFFLINE':
                continue
            if f == 'active' and a.stage in ('IDLE', 'WAITING', 'OFFLINE'):
                continue
            if f == 'idle' and a.stage not in ('IDLE', 'WAITING'):
                continue
            if f == 'held' and not held:
                continue
            if f == 'cm' and a.cm_action != 1:
                continue
            rows.append((n, a, mode, held))
        key = {'id': lambda r: r[0], 'state': lambda r: (r[1].stage, r[0]), 'lcr': lambda r: (r[2], r[0]),
               'speed': lambda r: (-abs(r[1].body.v), r[0])}[self.fleet_sort]
        rows.sort(key=key)
        cols = (36, 112, 58, 0)
        ui.row(['AGV', 'state', 'task', 'destination · LCR · CM · v'], cols, None, None, False, th['MUTED'])
        for n, a, mode, held in rows:
            if n in offline:
                row = offline[n]
                ui.row([n[-2:], 'OFFLINE', row['task'] or '—', f'At {row["time_s"]:.2f} s'],
                       cols, 'select_agv', n, n == app.selected, th['BAD'])
                continue
            cm = ('clear', 'STOP', 'slow', 'appr')[a.cm_action] if a.cm_action in (0, 1, 2, 3) else str(a.cm_action)
            colour = th['WARN'] if held or a.cm_action == 1 else (th['ACCENT'] if n == app.selected else th['INK'])
            ui.row([n[-2:], f'{a.stage}/{a.phase}'.lower(), a.task_id or '—',
                    f'{a.target or "—"} · {mode} · {cm} · {a.body.v:.2f}'], cols, 'select_agv', n,
                   n == app.selected, colour)
        ui.note(f'{len(rows)} of {len(sim.agvs)} AGVs. Click a row to inspect the AGV.')

    # ------------------------------------------------------------------ events
    def view_events(self, ui):
        app, th, mon = self.app, self.app.theme, self.app.monitor
        ui.chips([('All', 'event_cat', None, self.event_cat is None, True)]
                 + [(CATEGORY_LABELS[c], 'event_cat', c, self.event_cat == c, True) for c in CATEGORIES])
        ui.chips([(f'Only {app.selected}' if app.selected else 'Only selected AGV (none selected)', 'event_agv', None,
                   self.event_agv_only, app.selected is not None)])
        shown = 0
        cols = (48, 58, 0)
        for seq, t, kind, cat, agvs, data in reversed(mon.events):
            if self.event_cat is not None and cat != self.event_cat:
                continue
            if self.event_agv_only and app.selected and app.selected not in agvs:
                continue
            station = data.get('bay') or data.get('target') or data.get('delivery') or data.get('at')
            station = station if isinstance(station, str) and station in app.sim.layout.stations else None
            ui.row([f'{t:.1f}', '·'.join(x[-2:] for x in agvs[:2]) or '—',
                    f'{kind.replace("_", " ")}  {event_text(kind, data)}'], cols, 'event', (seq, agvs, station),
                   seq == self.selected_event)
            shown += 1
            if shown >= 120:
                break
        ui.note(f'Showing {shown} of the last {len(mon.events)} recorded events (waypoint and planning-tick events '
                'are not listed). Click an event to highlight its AGVs and station.')

    # ------------------------------------------------------------------ AGV inspector
    def view_agv(self, ui):
        app, sim, th = self.app, self.app.sim, self.app.theme
        ui.chips([(f'◀ Back to {dict(TABS)[self.prev_tab]}', 'back', None, False, True)])
        n = app.selected
        if n is None or n not in sim.agvs:
            ui.note('No AGV selected. Click an AGV on the map or a row in the Fleet tab.')
            return
        a = sim.agvs[n]
        b = a.body
        mode = sim.lcr.mode(n) if sim.lcr else 'FREE'
        task = sim.manager.tasks.get(a.task_id)
        ui.line(n, th['ACCENT'], app.bold)
        offline = (app.stress_test_readout() or {}).get('robots', {}).get(n)
        if offline:
            x, y, yaw = offline['pose']
            ui.kv('OFFLINE since', f'{offline["time_s"]:.2f} s', th['BAD'])
            ui.kv('Shutdown pose', f'x {x:.2f} · y {y:.2f} m · yaw {math.degrees(yaw):.0f}°')
            ui.kv('At shutdown', f'{offline["stage"]} / {offline["phase"]}')
            ui.kv('Task', f'{offline["task"] or "—"} · {offline["task_state"] or "—"}')
            ui.kv('Task disposition', offline['task_disposition'] or 'No active task')
            ui.kv('Onboard product', offline['product'] or '—')
            if offline['future_tasks']:
                ui.kv('Released plan', ', '.join(offline['future_tasks']))
            return
        ui.kv('Pose', f'x {b.x:.2f}  y {b.y:.2f} m  ·  yaw {math.degrees(b.yaw):.0f}°')
        ui.kv('State', f'{a.stage} / {a.phase}  ·  {b.v:.2f} m/s')
        ui.kv('LCR', f'{"Paused · " if a.paused else ""}{mode}',
              th['WARN'] if a.paused or mode in STOPPED_MODES else th['INK'])
        ui.kv('Collision Monitor', ('clear', 'STOP', 'slow', 'approach')[a.cm_action]
              if a.cm_action in (0, 1, 2, 3) else str(a.cm_action), th['WARN'] if a.cm_action == 1 else th['INK'])
        ui.kv('Task', f'{a.task_id or "—"}' + (f'  ·  product {task.product_id}' if task else ''))
        ui.kv('Destination', a.target or '—')
        rem, eta = app.agv_route_info(n)
        ui.kv('Route', (f'{rem:.1f} m left' if rem is not None else '—') + (f'  ·  ETA {eta:.1f} s' if eta is not None
                                                                              else ''))
        if a.queue:
            ui.kv('Queue', ' → '.join(a.queue))
        if a.inside:
            ui.kv('In bay', a.inside)
        m = sim.metrics
        tt = m.robot_time[n]
        ui.kv('Distance', f'{b.odo:,.0f} m · {m.loaded_m[n]:,.0f} m loaded · {a.tasks_done} tasks done')
        ui.kv('Time', f'travel {tt["travel"]:.0f} s · held {tt["held"]:.0f} s · CM stop {tt["cm_stop"]:.0f} s · '
              f'docking {tt["docking"]:.0f} s')
        ui.kv('Retries', f'{m.retries[n]} · route changes {m.route_changes[n]} · longest standstill '
              f'{m.max_standstill[n]:.0f} s')
        alloc = sim.allocator
        if callable(getattr(alloc, 'plans', None)):
            plan = alloc.plans().get(n) or {}
            if plan.get('plan'):
                ui.section('Rolling Horizon petal')
                times = plan.get('C') or []
                ui.wrap('  →  '.join(f'{t}{"*" if k != "real" else ""}' + (f' @{c:.0f}' if i < len(times) else '')
                                     for i, (t, k, c) in enumerate(zip(plan['plan'], plan['kinds'],
                                                                       times + [0] * len(plan['plan'])))), th['MUTED'])
                ui.note(f'J {plan.get("J")} · * anticipated · @ predicted completion (s)')
            last = next((d for d in reversed(alloc.decisions)
                         if n in d.get('bidders', {}) or d.get('winner') == n), None)
            if last is not None and n in last.get('bidders', {}):
                me = last['bidders'][n]
                ui.kv('Last negotiation', f'{last["task"]} @{last["t"]:.0f} s: '
                      + ('won' if last['winner'] == n else f'lost to {last["winner"]}'))
                ui.kv('', f'bid {me["bid"]:.0f} · J {me["J_with"]:.0f} / without {me["J_without"]:.0f} · '
                      f'score {me["score"]:.0f}', th['MUTED'])
        hist = app.monitor.task_hist.get(n)
        if hist:
            ui.section('Task history')
            for t, tid, what in list(reversed(hist))[:10]:
                ui.row([f'{t:.0f}', tid, what], (44, 70, 0), 'task', tid, tid == self.selected_task)
        ev = app.monitor.agv_events.get(n)
        if ev:
            ui.section('Recent events')
            for seq, t, kind, cat, agvs, data in list(reversed(ev))[:15]:
                ui.row([f'{t:.0f}', kind.replace('_', ' '), event_text(kind, data)], (44, 110, 0), 'event',
                       (seq, agvs, None), seq == self.selected_event)


# ------------------------------------------------------------------------------------------------ widgets
class UI:
    """Immediate-mode layout helper writing onto the sidebar surface (content coordinates)."""

    def __init__(self, app, sidebar, surface, width):
        self.app, self.sb, self.s = app, sidebar, surface
        self.th, self.px = app.theme, app.px
        self.x = self.px(14)
        self.w = max(1, width - 2 * self.x - self.px(8))
        self.y = self.px(10)

    def _text(self, msg, pos, colour=None, font=None, width=None):
        return self.app.text(msg, pos, colour or self.th['INK'], font or self.app.font, width=width)

    def section(self, title):
        self.y += self.px(12)
        self.wrap(title, self.th['ACCENT'], self.app.bold)
        pg.draw.line(self.s, self.th['LINE'], (self.x, self.y), (self.x + self.w, self.y))
        self.y += self.px(8)

    def line(self, msg, colour=None, font=None, gap=None):
        font = font or self.app.font
        self._text(msg, (self.x, self.y), colour, font, width=self.w)
        self.y += max(font.get_linesize() + self.px(3), self.px(gap) if gap is not None else 0)

    def status_line(self, status, bad):
        th, f = self.th, self.app.bold
        pad = self.px(10)
        r = pg.Rect(self.x, self.y, min(self.w, f.size(status)[0] + 2 * pad), f.get_linesize() + self.px(8))
        pg.draw.rect(self.s, th['ON'] if not bad else '#5a3b1e', r, border_radius=self.px(7))
        self._text(status, (r.x + pad, r.centery - f.get_height() // 2),
                   th['WARN'] if bad else th['ACCENT'], f, width=r.width - 2 * pad)
        self.y += r.height + self.px(7)

    def kv(self, label, value, colour=None, label_w=128):
        f = self.app.font
        label_w = min(self.px(label_w), round(self.w * .43))
        if label:
            label_lines = text_lines(label, self.app.small, max(8, label_w - self.px(8)))
            for i, line in enumerate(label_lines):
                self._text(line, (self.x, self.y + i * f.get_linesize()), self.th['MUTED'], self.app.small,
                           width=label_w - self.px(5))
        else:
            label_lines = []
        shift = label_w if label else 0
        lines = text_lines(value, f, max(8, self.w - shift))
        for i, line in enumerate(lines):
            self._text(line, (self.x + shift, self.y + i * f.get_linesize()), colour, f, width=self.w - shift)
        self.y += max(1, len(lines), len(label_lines)) * f.get_linesize() + self.px(6)

    def note(self, msg):
        self.wrap(msg, self.th['MUTED'], self.app.small)

    def wrap(self, msg, colour=None, font=None):
        font = font or self.app.small
        for line in text_lines(msg, font, self.w):
            self._text(line, (self.x, self.y), colour, font, width=self.w)
            self.y += font.get_linesize() + self.px(1)
        self.y += self.px(5)

    def cards(self, items):
        th, app, px = self.th, self.app, self.px
        cols = max(1, min(3, self.w // px(137)))
        gap, pad = px(8), px(10)
        cw = (self.w - (cols - 1) * gap) // cols
        ch = app.small.get_linesize() * 2 + app.kpi.get_linesize() + px(19)
        for i, (label, value, sub, colour) in enumerate(items):
            r, c = divmod(i, cols)
            rect = pg.Rect(self.x + c * (cw + gap), self.y + r * (ch + gap), cw, ch)
            pg.draw.rect(self.s, th['BG'], rect, border_radius=px(6))
            pg.draw.rect(self.s, th['LINE'], rect, 1, border_radius=px(6))
            x, y, width = rect.x + pad, rect.y + px(6), cw - 2 * pad
            self._text(label, (x, y), th['MUTED'], app.small, width=width)
            y += app.small.get_linesize()
            self._text(value, (x, y), colour or th['INK'], app.kpi, width=width)
            if sub:
                self._text(sub, (x, y + app.kpi.get_linesize()), th['MUTED'], app.small, width=width)
        self.y += math.ceil(len(items) / cols) * (ch + gap) + px(5)

    def progress(self, frac, label, colour=None):
        th, px = self.th, self.px
        r = pg.Rect(self.x, self.y + px(2), self.w, px(8))
        pg.draw.rect(self.s, th['BG'], r, border_radius=px(4))
        if frac > 0:
            pg.draw.rect(self.s, colour or th['ACCENT'], (r.x, r.y, max(px(4), int(r.w * min(1.0, frac))), r.h),
                         border_radius=px(4))
        self.y += px(14)
        self.wrap(label, th['INK'], self.app.small)

    def steps(self, labels, reached, all_done):
        th, f = self.th, self.app.small
        x, y, gap = self.x, self.y, self.px(8)
        for i, label in enumerate(labels):
            done = i < reached or (all_done and i <= reached)
            cur = i == reached and not all_done
            mark = '✓ ' if done else ('● ' if cur else '')
            text = mark + label + (' →' if i < len(labels) - 1 else '')
            w = f.size(text)[0]
            if x + w > self.x + self.w and x != self.x:
                x, y = self.x, y + f.get_linesize() + self.px(4)
            self._text(text, (x, y), th['ACCENT'] if cur else (th['INK'] if done else th['MUTED']), f,
                       width=self.w - (x - self.x))
            x += w + gap
        self.y = y + f.get_linesize() + gap

    def chips(self, items):
        """items: (label, kind, payload, active, enabled)."""
        th, f, px = self.th, self.app.small, self.px
        x, y, gap, pad = self.x, self.y, px(6), px(9)
        h = f.get_linesize() + px(10)
        for label, kind, payload, active, enabled in items:
            w = min(self.w, f.size(label)[0] + 2 * pad)
            if x + w > self.x + self.w and x > self.x:
                x, y = self.x, y + h + gap
            r = pg.Rect(x, y, w, h)
            pg.draw.rect(self.s, th['ON'] if active else th['BG'], r, border_radius=px(6))
            pg.draw.rect(self.s, th['ACCENT'] if active else th['LINE'], r, 1, border_radius=px(6))
            self._text(label, (r.x + pad, r.centery - f.get_height() // 2),
                       th['INK'] if enabled else th['MUTED'], f, width=w - 2 * pad)
            if enabled:
                self.sb.widgets.append((r, kind, payload))
            x += w + gap
        self.y = y + h + gap

    def row(self, cells, widths, kind, payload, selected, colour=None):
        th, f, px = self.th, self.app.small, self.px
        desired = [px(w) if w else px(90) for w in widths[:len(cells)]]
        desired += [px(90)] * (len(cells) - len(desired))
        shrink = min(1, self.w / sum(desired))
        cols = [int(w * shrink) for w in desired[:-1]]
        cols.append(self.w - sum(cols))
        gap = px(5)
        lines = [text_lines(cell, f, max(8, w - gap)) for cell, w in zip(cells, cols)]
        h = max(1, *(len(cell) for cell in lines)) * f.get_linesize() + px(7)
        r = pg.Rect(self.x - px(4), self.y, self.w + px(8), h)
        if selected:
            pg.draw.rect(self.s, th['ON'], r, border_radius=px(4))
        elif kind is not None:
            pg.draw.line(self.s, th['LINE'], r.bottomleft, r.bottomright)
        x = self.x
        for w, cell in zip(cols, lines):
            for i, line in enumerate(cell):
                self._text(line, (x, self.y + px(3) + i * f.get_linesize()),
                           colour or th['INK'], f, width=max(0, w - gap))
            x += w
        if kind is not None:
            self.sb.widgets.append((r, kind, payload))
        self.y += h

    def spark(self, values, label, colour):
        th, px = self.th, self.px
        h = px(48)
        self.wrap(label, th['MUTED'], self.app.small)
        r = pg.Rect(self.x, self.y, self.w, h)
        pg.draw.rect(self.s, th['BG'], r, border_radius=px(4))
        if values:
            vmax = max(values) or 1
            n = len(values)
            bw = (r.w - 4) / n
            for i, v in enumerate(values):
                bh = int((h - px(5)) * v / vmax)
                if bh > 0:
                    pg.draw.rect(self.s, colour, (r.x + 2 + int(i * bw), r.bottom - 3 - bh, max(1, int(bw) - 1), bh))
        self.y += h + px(4)
        self.line(f'Peak {max(values):g}' if values else 'No samples yet', th['MUTED'], self.app.small)

    def bars(self, items, label, colour):
        th, px, f = self.th, self.px, self.app.small
        h = px(62)
        self.wrap(label + ' · scale 0–100%', th['MUTED'], f)
        r = pg.Rect(self.x, self.y, self.w, h)
        pg.draw.rect(self.s, th['BG'], r, border_radius=px(4))
        if items:
            bw = (r.w - 4) / len(items)
            text_y = r.bottom - f.get_linesize()
            stride = max(1, math.ceil((f.size('00')[0] + px(3)) / bw))
            for i, (name, v) in enumerate(items):
                bh = int((h - f.get_linesize() - px(5)) * max(0.0, min(1.0, v)))
                x = r.x + 2 + int(i * bw)
                if bh > 0:
                    pg.draw.rect(self.s, colour, (x, text_y - bh, max(1, int(bw) - 2), bh))
                if i % stride == 0:
                    self._text(name, (x, text_y), th['MUTED'], f, width=r.right - x)
        self.y += h + px(8)

    def legend(self, ramp, vmax, unit, vmin=0.0):
        th = self.th
        r = pg.Rect(self.x, self.y, self.w, self.px(12))
        for i in range(r.w):
            pg.draw.line(self.s, ramp(i / max(1, r.w - 1)), (r.x + i, r.y), (r.x + i, r.bottom))
        self.y += self.px(16)
        self._text(f'{vmin:,.2f}' if vmin else '0', (self.x, self.y), th['MUTED'], self.app.small)
        hi = f'{vmax:,.2f} {unit}' if vmax < 100 else f'{vmax:,.0f} {unit}'
        self._text(hi, (self.x + self.w - self.app.small.size(hi)[0], self.y), th['MUTED'], self.app.small)
        self.y += self.app.small.get_linesize() + self.px(8)


