"""Simulation Settings for the CSA 2D GUI: a validated draft (pure logic) and its Pygame panel.

Structural parameters (layout, fleet, routing, allocation, production mode and its parameters, seed, drain budget)
are edited in a *draft*; nothing touches the running experiment until **Apply & Restart** builds a new run from the
draft.  Visualisation toggles stay on the toolbar and never restart the run.

The GUI exposes exactly three production modes (Saturated, Periodic, Dynamic Demand), one layout (WP03+ XL: WP03+
with 30 Homes, the fleet-scalability configuration) and the validated fleet sizes in ``GUI_FLEET_SIZES``
(5 / 10 / 15 / 20 / 25 / 30, chosen in a dropdown; a single entry renders the field locked).  ACO Phase 2A, the
stochastic arrival mode, other layouts and other fleet sizes stay available through the CLI (`run_csa2d.py`).
"""
from __future__ import annotations

import math
from dataclasses import replace

import pygame as pg

from .continuous import DEFAULT_DEMAND_PROFILE, DEMAND_KINDS, DemandProfile

GUI_LAYOUT = 'wp03_plus_xl'         # WP03+ with 30 Homes (generate_wp03_plus_xl.py)
GUI_LAYOUT_LABEL = 'WP03+ XL'
GUI_FLEET_SIZES = (5, 10, 15, 20, 25, 30)   # validated fleet sizes offered by the GUI (one entry = locked field)
GUI_DEFAULT_FLEET = 15
GUI_ROUTING = (('Dijkstra', 'dijkstra'), ('Dijkstra CA', 'dijkstra_ca'),
               ('ACO', 'aco_2c'))     # the final ACO = aco_2c (2B + Hold Memory); no default changed
GUI_ALLOCATION = (('FIFO', 'core_fifo'), ('Rolling Horizon', 'rolling_horizon'))
GUI_PRODUCTION = (('Saturated', 'saturated'), ('Periodic', 'periodic'), ('Dynamic Demand', 'dynamic'))
GUI_DEFAULTS = {'production': 'dynamic', 'duration': 1800.0, 'interval': 30.0, 'drain': 1800.0}
MAX_WINDOW_S = 86400.0
KIND_LABELS = {'normal': 'Normal', 'overload': 'Overload', 'recovery': 'Recovery'}
# Planners accepted from the command line only (no Settings button); a CLI launch with one of them keeps it on Apply.
# ('aco', the legacy name of ACO 2A, stays rejected.)
GUI_CLI_ROUTING = (('ACO 2A', 'aco_2a'), ('ACO 2B', 'aco_2b'), ('Dijkstra CA HM', 'dijkstra_ca_hm'))
LABELS = {value: label for label, value in GUI_ROUTING + GUI_CLI_ROUTING + GUI_ALLOCATION + GUI_PRODUCTION}


def _num(text):
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _fmt(value):
    return f'{value:g}' if value is not None else ''


def mmss(seconds):
    seconds = max(0, int(round(seconds)))
    return f'{seconds // 60}:{seconds % 60:02d}'


def gui_max_time(duration, drain, parking_timeout):
    """Hard stop for a GUI run: window + drain budget (2 h if unlimited) + final parking budget + margin."""
    return duration + (drain or 7200.0) + parking_timeout + 60.0


class SettingsDraft:
    """Editable, validated copy of the structural settings. Field values are kept as the text the user typed."""

    def __init__(self, cfg):
        mode = cfg.arrival_mode if cfg.arrival_mode in LABELS else GUI_DEFAULTS['production']
        self.cli_planner = cfg.planner if cfg.planner in dict(map(reversed, GUI_CLI_ROUTING)) else None
        self.choice = {
            'fleet': cfg.agvs if cfg.agvs in GUI_FLEET_SIZES else GUI_DEFAULT_FLEET,
            'routing': (cfg.planner if cfg.planner in dict(map(reversed, GUI_ROUTING + GUI_CLI_ROUTING))
                        else 'dijkstra_ca'),
            'allocation': cfg.allocator if cfg.allocator in dict(map(reversed, GUI_ALLOCATION)) else 'core_fifo',
            'production': mode,
        }
        continuous = cfg.arrival_mode in LABELS
        duration = cfg.production_duration if continuous and mode != 'dynamic' else GUI_DEFAULTS['duration']
        interval = (cfg.arrival_interval if cfg.arrival_mode == 'periodic' and cfg.arrival_interval
                    else GUI_DEFAULTS['interval'])
        drain = cfg.max_drain_time if continuous and cfg.drain_after_arrivals else GUI_DEFAULTS['drain']
        self.values = {'duration': _fmt(duration), 'interval': _fmt(interval), 'seed': str(cfg.seed),
                       'drain': _fmt(drain)}
        self.phases = []
        self.restore_default_profile()
        if cfg.arrival_mode == 'dynamic' and cfg.demand_profile:
            self.phases = [{'name': n, 'kind': k, 'duration': _fmt(d), 'rate': _fmt(r)}
                           for n, k, d, r in cfg.demand_profile]

    # ---- editing
    def restore_default_profile(self):
        self.phases = [{'name': n, 'kind': k, 'duration': _fmt(d), 'rate': _fmt(r)}
                       for n, k, d, r in DEFAULT_DEMAND_PROFILE]

    def add_phase(self):
        self.phases.append({'name': f'Phase {len(self.phases) + 1}', 'kind': 'normal', 'duration': '300',
                            'rate': '60'})

    def remove_phase(self, i):
        if len(self.phases) > 1:
            del self.phases[i]

    def cycle_kind(self, i):
        kind = self.phases[i]['kind']
        self.phases[i]['kind'] = DEMAND_KINDS[(DEMAND_KINDS.index(kind) + 1) % len(DEMAND_KINDS)]

    def get(self, key):
        return self.phases[key[1]][key[2]] if isinstance(key, tuple) else self.values[key]

    def set(self, key, text):
        if isinstance(key, tuple):
            self.phases[key[1]][key[2]] = text
        else:
            self.values[key] = text

    # ---- derived values
    def phase_starts(self):
        """Start of each phase (derived from the durations); None after the first invalid duration."""
        out, t = [], 0.0
        for ph in self.phases:
            out.append(t)
            d = _num(ph['duration'])
            t = t + d if t is not None and d is not None and d > 0 else None
        return out, t

    def duration(self):
        if self.choice['production'] == 'dynamic':
            return self.phase_starts()[1]
        return _num(self.values['duration'])

    def profile(self):
        return DemandProfile([(ph['name'], ph['kind'], _num(ph['duration']), _num(ph['rate']))
                              for ph in self.phases])

    def fields(self):
        """Editable fields visible for the current production mode, in Tab order."""
        mode = self.choice['production']
        keys = []
        if mode in ('saturated', 'periodic'):
            keys.append('duration')
        if mode == 'periodic':
            keys.append('interval')
        if mode == 'dynamic':
            for i in range(len(self.phases)):
                keys += [('phase', i, 'name'), ('phase', i, 'duration'), ('phase', i, 'rate')]
        return keys + ['seed', 'drain']

    def errors(self):
        """Field key -> message for every invalid visible field ('profile' for whole-profile problems)."""
        e = {}
        mode = self.choice['production']
        if mode in ('saturated', 'periodic'):
            d = _num(self.values['duration'])
            if d is None or d <= 0:
                e['duration'] = 'Production duration must be a positive number of seconds'
            elif d > MAX_WINDOW_S:
                e['duration'] = f'Production duration must be at most {MAX_WINDOW_S:g} s (24 h)'
        if mode == 'periodic':
            i = _num(self.values['interval'])
            d = _num(self.values['duration'])
            if i is None or i <= 0:
                e['interval'] = 'Arrival interval must be a positive number of seconds (e.g. 30)'
            elif d is not None and d > 0 and i > d:
                e['interval'] = f'Arrival interval must not exceed the production duration ({d:g} s)'
        if mode == 'dynamic':
            if not self.phases:
                e['profile'] = 'Add at least one demand phase'
            for i, ph in enumerate(self.phases):
                if not ph['name'].strip():
                    e[('phase', i, 'name')] = f'Phase {i + 1}: name required'
                d, r = _num(ph['duration']), _num(ph['rate'])
                if d is None or d <= 0:
                    e[('phase', i, 'duration')] = f'Phase {i + 1}: duration must be a positive number of seconds'
                if r is None or r < 0:
                    e[('phase', i, 'rate')] = f'Phase {i + 1}: arrival rate must be a number ≥ 0 orders/h'
            if not e:
                total = self.phase_starts()[1]
                if total > MAX_WINDOW_S:
                    e['profile'] = f'Total production duration {total:g} s exceeds {MAX_WINDOW_S:g} s (24 h)'
                elif not any(_num(ph['rate']) > 0 for ph in self.phases):
                    e['profile'] = 'At least one phase needs a positive arrival rate'
        seed = str(self.values['seed']).strip()
        if not (seed.isdigit() and int(seed) < 2 ** 31):
            e['seed'] = 'Random seed must be a whole number ≥ 0'
        drain = _num(self.values['drain'])
        if drain is None or drain < 0:
            e['drain'] = 'Drain timeout must be a number of seconds ≥ 0 (0 = no limit)'
        return e

    def to_config(self, base):
        """New SimConfig for a fresh run (ValueError with the first message if the draft is invalid)."""
        errors = self.errors()
        if errors:
            raise ValueError(next(iter(errors.values())))
        mode = self.choice['production']
        planner, allocator = self.choice['routing'], self.choice['allocation']
        drain = _num(self.values['drain'])
        profile = self.profile().as_tuple() if mode == 'dynamic' else None
        duration = self.duration()
        fleet = self.choice['fleet']
        max_time = gui_max_time(duration, drain, base.final_parking_timeout)
        scheduled = base.stress_test_at
        if fleet != 15 or (scheduled is not None and scheduled >= max_time):
            scheduled = None
        return replace(
            base, layout=GUI_LAYOUT, agvs=fleet, stress_test_at=scheduled,
            planner=planner, planner_params=base.planner_params if planner == base.planner else {},
            allocator=allocator, allocator_params=base.allocator_params if allocator == base.allocator else {},
            production_mode='finite', arrival_mode=mode, production_duration=float(duration),
            arrival_interval=_num(self.values['interval']) if mode == 'periodic' else 0.0,
            demand_profile=profile, demand_arrivals='deterministic', seed=int(self.values['seed']),
            arrival_seed=None, drain_after_arrivals=True, max_drain_time=drain, final_return_home=True,
            max_time=max_time)


class SettingsPanel:
    """Modal Simulation Settings panel drawn over the map. Edits a SettingsDraft; Apply restarts the run."""

    def __init__(self, app):
        self.app = app
        self.is_open = False
        self.draft = None
        self.focus = None
        self.scroll = 0
        self.widgets = []
        self.rect = pg.Rect(0, 0, 0, 0)
        self.body = pg.Rect(0, 0, 0, 0)
        self.message = ''
        self.content_h = 0
        self.dropdown = None              # name of the open dropdown ('fleet') or None
        self._content_key = None
        self._content_surface = None
        self._content_widgets = []

    def invalidate(self):
        self._content_key = None

    # ---- lifecycle
    def open(self):
        self.draft = SettingsDraft(self.app.sim.cfg)
        self.is_open, self.focus, self.scroll, self.message = True, None, 0, ''
        self.dropdown = None

    def close(self):
        self.is_open = False
        self.set_focus(None)

    def toggle(self):
        self.close() if self.is_open else self.open()

    def apply(self):
        try:
            cfg = self.draft.to_config(self.app.sim.cfg)
            self.app.reset(cfg)
        except ValueError as exc:
            self.message = str(exc)
            return False
        self.close()
        self.app.notice = ''
        return True

    def set_focus(self, key):
        if key is not None and self.focus is None:
            pg.key.start_text_input()
        elif key is None and self.focus is not None:
            pg.key.stop_text_input()
        self.focus = key

    # ---- events
    def handle(self, event):
        """True if the panel consumed the event."""
        if not self.is_open:
            return False
        if event.type == pg.MOUSEWHEEL:
            if self.rect.collidepoint(pg.mouse.get_pos()):
                self.scroll = max(0, min(max(0, self.content_h - self.body.height), self.scroll - self.app.px(50) * event.y))
            return True
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            if not self.rect.collidepoint(event.pos):
                return False                      # toolbar stays usable (visualisation toggles, Play, Settings)
            for rect, kind, payload in self.widgets:
                if rect.collidepoint(event.pos):
                    self.click(kind, payload)
                    return True
            self.set_focus(None)
            self.dropdown = None
            return True
        if event.type in (pg.MOUSEBUTTONUP, pg.MOUSEMOTION):
            return self.rect.collidepoint(event.pos)
        if event.type == pg.TEXTINPUT and self.focus is not None:
            key = self.focus
            is_name = isinstance(key, tuple) and key[2] == 'name'
            text = ''.join(c for c in event.text if (c.isprintable() if is_name else (c.isdigit() or c == '.')))
            if text and len(self.draft.get(key)) + len(text) <= (24 if is_name else 12):
                self.draft.set(key, self.draft.get(key) + text)
                self.message = ''
            return True
        if event.type == pg.KEYDOWN:
            if self.focus is not None:
                if event.key == pg.K_BACKSPACE:
                    self.draft.set(self.focus, self.draft.get(self.focus)[:-1])
                elif event.key in (pg.K_TAB, pg.K_RETURN, pg.K_KP_ENTER):
                    order = self.draft.fields()
                    i = order.index(self.focus) if self.focus in order else -1
                    back = event.key == pg.K_TAB and event.mod & pg.KMOD_SHIFT
                    nxt = i - 1 if back else i + 1
                    self.set_focus(order[nxt] if 0 <= nxt < len(order) and event.key == pg.K_TAB else None)
                elif event.key == pg.K_ESCAPE:
                    self.set_focus(None)
                return True
            if event.key == pg.K_ESCAPE:
                if self.dropdown is not None:
                    self.dropdown = None
                else:
                    self.close()
                return True
            if event.key in (pg.K_RETURN, pg.K_KP_ENTER):
                self.apply()
                return True
            return event.key not in (pg.K_SPACE,)      # Space still plays / pauses
        return False

    def click(self, kind, payload):
        d = self.draft
        self.message = ''
        if kind == 'dropdown':
            self.set_focus(None)
            self.dropdown = None if self.dropdown == payload else payload
            return
        self.dropdown = None
        if kind == 'field':
            self.set_focus(payload)
            return
        self.set_focus(None)
        if kind == 'choice':
            group, value = payload
            if group != 'fleet' or value in GUI_FLEET_SIZES:
                d.choice[group] = value
        elif kind == 'kind':
            d.cycle_kind(payload)
        elif kind == 'remove':
            d.remove_phase(payload)
        elif kind == 'add':
            d.add_phase()
        elif kind == 'restore':
            d.restore_default_profile()
        elif kind == 'apply':
            self.apply()
        elif kind == 'cancel':
            self.close()

    # ---- drawing
    def draw(self):
        app = self.app
        th = app.theme
        sw, sh = app.screen.get_size()
        px = app.px
        top = app.bar_height
        w = max(1, min(px(860), sw - px(24)))
        h = max(px(130), sh - top - px(20))
        self.rect = pg.Rect((sw - w) // 2, top + px(10), w, h)
        header, footer = px(46), px(82)
        self.body = pg.Rect(self.rect.x, self.rect.y + header, w, max(1, h - header - footer))
        pg.draw.rect(app.screen, th['PANEL'], self.rect, border_radius=px(8))
        pg.draw.rect(app.screen, th['LINE'], self.rect, 1, border_radius=px(8))
        title = 'Simulation Settings'
        app.text(title, (self.rect.x + px(18), self.rect.y + px(12)), th['INK'], app.bold,
                 width=w - px(36))
        draft = self.draft
        key = (w, app.ui_scale, self.focus, self.dropdown, tuple(draft.choice.items()), tuple(draft.values.items()),
               tuple(tuple(phase.items()) for phase in draft.phases))
        if self._content_key != key:
            height = px(1200 + 65 * len(draft.phases))
            while True:
                surface = pg.Surface((w, height))
                surface.fill(th['PANEL'])
                self.widgets = []
                previous, app._target = app._target, surface
                try:
                    self.content_h = self._content(w)
                finally:
                    app._target = previous
                if self.content_h <= height:
                    break
                height = self.content_h + px(40)
            self._content_surface, self._content_widgets, self._content_key = surface, self.widgets, key
        surface = self._content_surface
        self.scroll = max(0, min(self.scroll, max(0, self.content_h - self.body.height)))
        app.screen.blit(surface, self.body.topleft, pg.Rect(0, self.scroll, w, self.body.height))
        visible = []
        for rect, kind, payload in self._content_widgets:
            r = rect.move(self.body.x, self.body.y - self.scroll)
            clipped = r.clip(self.body)
            if clipped.width and clipped.height:
                visible.append((clipped, kind, payload))
        self.widgets = visible
        if self.content_h > self.body.height:
            frac = self.body.height / self.content_h
            bar_h = min(self.body.height, max(px(24), int(self.body.height * frac)))
            y = self.body.y + int((self.body.height - bar_h) * self.scroll / (self.content_h - self.body.height))
            pg.draw.rect(app.screen, '#6e8496', (self.rect.right - px(7), y, px(4), bar_h), border_radius=2)
        fy = self.body.bottom + px(8)
        pg.draw.line(app.screen, th['LINE'], (self.rect.x, fy - 4), (self.rect.right, fy - 4))
        errors = self.draft.errors()
        msg = self.message or (next(iter(errors.values())) if errors else
                               'Apply & Restart starts a new run with these settings (Enter); Esc cancels.')
        app.text(msg, (self.rect.x + px(18), fy + px(2)), th['WARN'] if (self.message or errors) else th['MUTED'],
                 app.small, width=w - px(36))
        x = self.rect.right - px(18)
        for label, kind in (('Cancel', 'cancel'), ('Apply & Restart', 'apply')):
            bw = app.font.size(label)[0] + px(22)
            x -= bw
            r = pg.Rect(x, fy + px(29), bw, px(34))
            disabled = kind == 'apply' and bool(errors)
            pg.draw.rect(app.screen, th['ON'] if kind == 'apply' and not disabled else th['BG'], r, border_radius=5)
            pg.draw.rect(app.screen, th['LINE'], r, 1, border_radius=5)
            app.text(label, (r.x + px(11), r.centery - app.font.get_height() // 2), th['MUTED'] if disabled else th['INK'])
            self.widgets.append((r, kind, None))
            x -= px(10)

    def _dropdown_list(self, overlay, d):
        """Open fleet dropdown: option rows drawn over the content; inserted first so they win the click."""
        app, th = self.app, self.app.theme
        x, y, w = overlay
        h, pad = app.px(31), app.px(11)
        rows = []
        for i, n in enumerate(GUI_FLEET_SIZES):
            r = pg.Rect(x, y + i * h, w, h)
            on = d.choice['fleet'] == n
            pg.draw.rect(app._target, th['ON'] if on else th['PANEL'], r)
            app.text(f'{n} AGVs', (r.x + pad, r.centery - app.font.get_height() // 2), th['INK'],
                     width=w - 2 * pad)
            rows.append((r, 'choice', ('fleet', n)))
        pg.draw.rect(app._target, th['LINE'], pg.Rect(x, y, w, h * len(GUI_FLEET_SIZES)), 1, border_radius=3)
        self.widgets[:0] = rows

    def _content(self, w):
        app, th, d = self.app, self.app.theme, self.draft
        errors = d.errors()
        px = app.px
        y, lx = px(8), px(18)
        vx = min(px(225), round(w * .35))
        right, height, gap = w - lx, px(34), px(6)

        def label(text):
            app.text(text, (lx, y + px(6)), th['INK'], width=vx - lx - gap)

        def section(text):
            nonlocal y
            y += px(9)
            app.text(text, (lx, y), th['ACCENT'], app.bold, width=right - lx)
            y += app.bold.get_linesize() + px(9)

        def segmented(group, options):
            nonlocal y
            x = vx
            for text, value in options:
                bw = min(right - vx, app.font.size(text)[0] + px(22))
                if x + bw > right and x != vx:
                    x, y = vx, y + height + gap
                r = pg.Rect(x, y, bw, height)
                on = d.choice[group] == value
                pg.draw.rect(app._target, th['ON'] if on else th['BG'], r, border_radius=px(5))
                pg.draw.rect(app._target, th['LINE'], r, 1, border_radius=px(5))
                app.text(text, (r.x + px(11), r.centery - app.font.get_height() // 2), th['INK'], width=bw - px(22))
                self.widgets.append((r, 'choice', (group, value)))
                x += bw + gap
            y += height + gap

        def field(key, hint):
            nonlocal y
            r = pg.Rect(vx, y, min(px(115), max(px(60), (right - vx) // 2)), height)
            self._field(key, r, errors)
            if hint:
                app.text(hint, (r.right + gap, r.centery - app.small.get_height() // 2), th['MUTED'], app.small,
                         width=right - r.right - gap)
            y += height + gap
            if key in errors:
                app.text(errors[key], (vx, y), th['WARN'], app.small, width=right - vx)
                y += app.small.get_linesize() + gap

        section('Factory')
        label('Factory layout')
        app.text(GUI_LAYOUT_LABEL, (vx, y + px(6)), th['INK'], app.bold, width=right - vx)
        y += height + gap
        label('Number of AGVs')
        r = pg.Rect(vx, y, min(px(145), right - vx), height)
        opened = self.dropdown == 'fleet'
        pg.draw.rect(app._target, th['BG'], r, border_radius=px(5))
        pg.draw.rect(app._target, th['ACCENT'] if opened else th['LINE'], r, 1, border_radius=px(5))
        app.text(f'{d.choice["fleet"]} AGVs', (r.x + px(11), r.centery - app.font.get_height() // 2),
                 width=r.width - px(36))
        cx, cy = r.right - px(16), r.centery
        pg.draw.polygon(app._target, th['MUTED'], [(cx - 5, cy - 2), (cx + 5, cy - 2), (cx, cy + 4)])
        self.widgets.append((r, 'dropdown', 'fleet'))
        overlay = (r.x, r.bottom + 2, r.width) if opened else None
        y += height + gap

        section('Algorithms')
        label('Routing algorithm')
        segmented('routing', GUI_ROUTING + (((LABELS[d.cli_planner] + ' (CLI)', d.cli_planner),)
                                            if d.cli_planner else ()))
        label('Task allocation')
        segmented('allocation', GUI_ALLOCATION)

        section('Production')
        label('Production mode')
        segmented('production', GUI_PRODUCTION)
        mode = d.choice['production']
        label('Production duration')
        if mode == 'dynamic':
            total = d.phase_starts()[1]
            app.text(f'{total:g} s ({mmss(total)})' if total is not None else '—', (vx, y + px(6)),
                     th['INK'], app.bold, width=right - vx)
            y += height + gap
            y = self._profile_table(y, w, errors)
        else:
            field('duration', 'Simulated seconds of arrivals')
        if mode == 'periodic':
            label('Arrival interval')
            field('interval', 'Seconds between orders')
        if mode == 'saturated':
            app.text('Warehouse bays restock while the arrival window is open.', (lx, y), th['MUTED'], app.small,
                     width=right - lx)
            y += app.small.get_linesize() + gap

        section('Run')
        label('Random seed')
        field('seed', 'Spawn order and algorithm randomness')
        label('Drain timeout')
        field('drain', 'Seconds after arrivals close · 0 = unlimited')
        app.text('Final Return-to-Home runs automatically after the drain.', (lx, y), th['MUTED'], app.small,
                 width=right - lx)
        if overlay is not None:
            self._dropdown_list(overlay, d)
        return y + app.small.get_linesize() + px(16)

    def _profile_table(self, y, w, errors):
        app, th, d = self.app, self.app.theme, self.draft
        px = app.px
        gap, margin, height = px(6), px(18), px(34)
        app.text('Demand profile', (margin, y), th['INK'], app.bold)
        y += app.bold.get_linesize() + gap
        weights = (.06, .25, .17, .12, .16, .17, .07)
        available = w - 2 * margin - 6 * gap
        widths = [max(1, int(available * part)) for part in weights]
        cols = [margin]
        for col in widths[:-1]:
            cols.append(cols[-1] + col + gap)
        for x, cw, head in zip(cols, widths, ('#', 'Phase', 'Type', 'Start', 'Duration (s)', 'Orders/h', '')):
            app.text(head, (x, y), th['MUTED'], app.small, width=cw)
        y += app.small.get_linesize() + gap
        starts, _ = d.phase_starts()
        colours = {'normal': th['NORMAL'], 'overload': th['OVERLOAD'], 'recovery': th['RECOVERY']}
        for i, ph in enumerate(d.phases):
            r = [pg.Rect(x, y, cw, height) for x, cw in zip(cols, widths)]
            ty = r[0].centery - app.font.get_height() // 2
            app.text(str(i + 1), (cols[0], ty), th['MUTED'], width=widths[0])
            self._field(('phase', i, 'name'), r[1], errors)
            pg.draw.rect(app._target, colours[ph['kind']], r[2], border_radius=px(5))
            app.text(KIND_LABELS[ph['kind']], (r[2].x + gap, ty), th['INK'], width=r[2].width - 2 * gap)
            start = starts[i]
            app.text(mmss(start) if start is not None else '—', (r[3].x, ty), th['MUTED'], width=r[3].width)
            self._field(('phase', i, 'duration'), r[4], errors)
            self._field(('phase', i, 'rate'), r[5], errors)
            if len(d.phases) > 1:
                pg.draw.rect(app._target, th['BG'], r[6], border_radius=px(5))
                pg.draw.rect(app._target, th['LINE'], r[6], 1, border_radius=px(5))
                app.text('×', (r[6].centerx - app.font.size('×')[0] // 2, ty), th['MUTED'])
                self.widgets.append((r[6], 'remove', i))
            y += height + gap
            row_err = [errors[k] for k in (('phase', i, 'name'), ('phase', i, 'duration'), ('phase', i, 'rate'))
                       if k in errors]
            if row_err:
                app.text(row_err[0], (margin, y), th['WARN'], app.small, width=w - 2 * margin)
                y += app.small.get_linesize() + gap
        x = margin
        for caption, kind in (('+ Add phase', 'add'), ('Restore default profile', 'restore')):
            bw = min(w - 2 * margin, app.font.size(caption)[0] + px(22))
            if x + bw > w - margin and x != margin:
                x, y = margin, y + height + gap
            r = pg.Rect(x, y, bw, height)
            pg.draw.rect(app._target, th['BG'], r, border_radius=px(5))
            pg.draw.rect(app._target, th['LINE'], r, 1, border_radius=px(5))
            app.text(caption, (r.x + px(11), r.centery - app.font.get_height() // 2), width=bw - px(22))
            self.widgets.append((r, kind, None))
            x += bw + gap
        y += height + gap
        if 'profile' in errors:
            app.text(errors['profile'], (margin, y), th['WARN'], app.small, width=w - 2 * margin)
        elif not errors:
            prof = d.profile()
            app.text(f'Total {prof.total_s:g} s ({mmss(prof.total_s)}) · {len(prof.phases)} phases · '
                     f'{prof.expected_orders:.1f} expected orders', (margin, y), th['MUTED'], app.small, width=w - 2 * margin)
        return y + app.small.get_linesize() + gap

    def _field(self, key, r, errors):
        app, th = self.app, self.app.theme
        bad, focus = key in errors, self.focus == key
        pg.draw.rect(app._target, th['BG'], r, border_radius=4)
        pg.draw.rect(app._target, th['WARN'] if bad else (th['ACCENT'] if focus else th['LINE']), r,
                     2 if focus or bad else 1, border_radius=4)
        pad = app.px(7)
        app.text(self.draft.get(key) + ('|' if focus else ''), (r.x + pad, r.centery - app.font.get_height() // 2),
                 th['INK'], width=r.width - 2 * pad)
        self.widgets.append((r, 'field', key))
