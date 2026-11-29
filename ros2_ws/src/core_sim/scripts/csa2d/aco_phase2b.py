"""ACO Phase 2B: traffic-aware, space-time, multi-AGV Ant Colony Optimization.

Two coupled colonies (details and formulation: CSA_ACO_PHASE2B_IMPLEMENTATION_REPORT.md):

Level 1 - SpaceTimeColony (route construction for one robot, ACS rule)
  An ant walks the directed graph carrying a CLOCK. The attractiveness of edge e = (u, v) entered at clock t is
      eta_e(t) = 1 / (c_e(t) + h(v)),   c_e(t) = travel_e + rotation + expected_wait + conflict_cost_e(t)
  where conflict_cost comes from the soft reservation table (node zones, head-on / following corridor use, docking
  dwell, stationary robots) of the OTHER robots at the time the ant would be there, and h(v) is the exact static
  travel-time lower bound to the goal. Selection: ACS pseudo-random proportional rule on tau_e^alpha * eta_e^beta;
  ACS local update; global update on the best-so-far route. Pheromone is stored PER GOAL and persists between
  requests, decaying back to tau0 with a time constant (memory of recent traffic, forgotten when it changes).
  Seeds: the time-dependent Dijkstra route is evaluated as an elite candidate (hybrid ACO), so the colony never
  returns a route worse than the deterministic baseline under the same model; the source of every selected route is
  recorded and reported.  Output: the K best DISTINCT candidates.

Level 2 - JointColony (coordination of the interacting group, MMAS)
  Group S = robots whose current routes have predicted conflicts above a trigger (or an active LCR conflict) plus their
  strongest conflict partners (bounded by max_group). Each robot i in S has candidates C_i = {current route} U Level-1
  candidates generated against the robots OUTSIDE S. A joint ant assigns one candidate to every robot in a random
  order; the probability of candidate k for robot i is
      p_ik ~ T_ik^alpha * (1 / (E_ik + sum_{j assigned} P(ik, j)))^beta
  with E_ik = travel + conflict cost vs robots outside S + switch cost (k != current), and P the pairwise space-time
  conflict cost between two timed candidates. The joint objective J = sum_i E_i + sum_{i<j} P_ij couples the robots:
  one robot's choice changes the cost and therefore the probability of every later robot's choice. Pheromone T_ik is
  MMAS-bounded, updated with the iteration-best and best-so-far joint solutions and persists between rounds for the
  same (robot, route) pairs (temporal consistency, fewer oscillations).
  The best joint solution is applied (Simulation.replace_route) only when it improves the current joint plan by more
  than the hysteresis thresholds, at most max_changes_per_round robots per round, each robot at most once per
  change_interval_s.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .coordination import CoordinatedPlanner, _apply_params
from .temporal import INF, pair_cost, td_dijkstra

EPS = 1e-9


@dataclass
class AcoParams:
    # Level 1
    n_ants: int = 8
    iterations: int = 10
    patience: int = 3
    alpha: float = 1.0
    beta: float = 3.0
    q0: float = 0.6
    rho: float = 0.1
    xi: float = 0.1
    candidates: int = 4
    memory_s: float = 120.0             # pheromone decays back to tau0 with this time constant
    seed_td: bool = True                # time-dependent Dijkstra route evaluated as an elite seed
    cand_ttl_s: float = 6.0             # Level-1 candidates reused (re-timed) within this window
    # Level 2
    joint: bool = True
    joint_ants: int = 12
    joint_iterations: int = 15
    joint_patience: int = 5
    joint_alpha: float = 1.0
    joint_beta: float = 2.0
    joint_q0: float = 0.3
    joint_rho: float = 0.2
    tau_min: float = 0.05
    tau_max: float = 1.0
    joint_memory: float = 0.5           # weight of the previous rounds' pheromone for the same (robot, route)


class SpaceTimeColony:
    def __init__(self, planner):
        self.pl = planner
        self.pher = {}                   # goal -> [tau list, tau0, last t]

    def _tau(self, goal, tau0_new, now, m):
        p = self.pl.ap
        entry = self.pher.get(goal)
        if entry is None:
            entry = self.pher[goal] = [[tau0_new] * m, tau0_new, now]
            return entry
        tau, tau0, last = entry
        if now > last:
            f = math.exp(-(now - last) / p.memory_s)
            for i in range(m):
                tau[i] = tau0 + (tau[i] - tau0) * f
            entry[2] = now
        return entry

    def solve(self, agv, timer, table, start, goal, t0, h0, closed, exclude, dwell, rng):
        """K best distinct candidate TimedRoutes for one robot (evaluated with the planner's single objective)."""
        pl, p, tp, sm = self.pl, self.pl.ap, self.pl.tp, self.pl.sm
        g = sm.graph
        n = len(sm.xy)
        if start == goal:
            return [pl.evaluate(timer, table, agv, [start], [], t0, h0, dwell, exclude, 'trivial')], {'iterations': 0}
        usable = _usable(sm, start, goal, closed)
        if not usable[start]:
            return [], {'iterations': 0, 'failure': 'unreachable'}
        lb = sm.lower_bound(goal, timer.v)
        rho_t = timer.rho
        off, adj_e, adj_t = g.offsets, g.adj_edge, g.adj_target
        half = tp.node_half_s
        hm = table.hm
        cache = {}

        def step(u, ein, ei, t):
            key = (ein, ei, int(t * 2.0))
            r = cache.get(key)
            if r is None:
                h_in = sm.heading[ein] if ein >= 0 else h0
                dt, rot = timer.edge_time(h_in, ei)
                m = tp.margin0_s + tp.margin_rate * max(0.0, t - table.now)
                if ein >= 0:
                    c1, ov1 = table.node_cost(u, t - half - m, t + rot + half + m, exclude)
                else:
                    c1 = ov1 = 0.0
                c2, w2 = table.corr_cost(ei, t + rot, t + dt, m, exclude)
                wait = tp.wait_fraction * (ov1 + w2)
                if hm is not None and hm[u] > wait:
                    wait = hm[u]                       # LCR hold memory (aco_2c): expected wait, never summed
                wait = min(tp.max_wait_s, wait)
                r = cache[key] = (dt + wait + c1 + c2, dt + wait)
            return r

        elite = {}
        seeds = []
        if p.seed_td:
            res = td_dijkstra(sm, timer, table, tp, start, goal, t0, h0, closed, exclude, dwell)
            if res is not None and len(set(res[1])) == len(res[1]):
                seeds.append((res[1], res[2], 'td_seed'))
        ref = None
        for nodes, edges, src in seeds:
            tr = pl.evaluate(timer, table, agv, nodes, edges, t0, h0, dwell, exclude, src)
            elite[tr.signature] = tr
            ref = tr.meta['J'] if ref is None else min(ref, tr.meta['J'])
        if ref is None:
            ref = lb[start] * rho_t + 1.0 if math.isfinite(lb[start]) else 100.0
        entry = self._tau(goal, 1.0 / max(ref, EPS), table.now, len(g.edges))
        tau, tau0 = entry[0], entry[1]
        alpha, beta, q0 = p.alpha, p.beta, p.q0
        max_steps = n

        def construct():
            u, ein, t, J = start, -1, t0, 0.0
            visited = {start}
            nodes, edges = [start], []
            for _ in range(max_steps):
                if u == goal:
                    return nodes, edges, J
                cand, score = [], []
                for k in range(off[u], off[u + 1]):
                    ei, v = adj_e[k], adj_t[k]
                    if v < 0 or closed[ei] or not usable[v] or v in visited:
                        continue
                    c, _ = step(u, ein, ei, t)
                    eta = 1.0 / (c + lb[v] * rho_t + EPS)
                    tv = tau[ei] if alpha == 1.0 else tau[ei] ** alpha
                    cand.append(k)
                    score.append(tv * eta ** beta)
                if not cand:
                    return None
                if rng.random() < q0:
                    j = max(range(len(cand)), key=score.__getitem__)
                else:
                    r, acc, j = rng.random() * sum(score), 0.0, len(cand) - 1
                    for idx, sc in enumerate(score):
                        acc += sc
                        if r <= acc:
                            j = idx
                            break
                k = cand[j]
                ei, v = adj_e[k], adj_t[k]
                c, adv = step(u, ein, ei, t)
                tau[ei] = (1.0 - p.xi) * tau[ei] + p.xi * tau0
                J += c
                t += adv
                edges.append(ei)
                nodes.append(v)
                visited.add(v)
                u, ein = v, ei
            return (nodes, edges, J) if u == goal else None

        best_J = min((tr.meta['J'] for tr in elite.values()), default=INF)
        best_edges = min(elite.values(), key=lambda tr: tr.meta['J']).edges if elite else None
        stall = it = 0
        ants_ok = ants_failed = 0
        for it in range(p.iterations):
            improved = False
            for _ in range(p.n_ants):
                res = construct()
                if res is None:
                    ants_failed += 1
                    continue
                ants_ok += 1
                nodes, edges, _ = res
                sig = tuple(nodes)
                if sig in elite:
                    tr = elite[sig]
                else:
                    tr = elite[sig] = pl.evaluate(timer, table, agv, nodes, edges, t0, h0, dwell, exclude, 'ant')
                if tr.meta['J'] < best_J - 1e-9:
                    best_J, best_edges, improved = tr.meta['J'], edges, True
            if best_edges is not None:                           # ACS global update (best-so-far)
                dep = p.rho / max(best_J, EPS)
                for ei in best_edges:
                    tau[ei] = (1.0 - p.rho) * tau[ei] + dep
            stall = 0 if improved else stall + 1
            if stall >= p.patience:
                break
        ranked = sorted(elite.values(), key=lambda tr: (tr.meta['J'], tr.signature))
        return ranked[:p.candidates], {'iterations': it + 1, 'ants_ok': ants_ok, 'ants_failed': ants_failed,
                                       'distinct_routes': len(elite)}


def _usable(sm, start, goal, closed):
    """Nodes from which the goal is reachable over open edges; intermediate service points are excluded."""
    n = len(sm.xy)
    usable = [False] * n
    usable[goal] = True
    stack = [goal]
    while stack:
        v = stack.pop()
        for ei in sm.radj[v]:
            if closed[ei]:
                continue
            u = sm.start[ei]
            if usable[u]:
                continue
            if u != start and sm.service[u]:
                continue
            usable[u] = True
            if u != start:
                stack.append(u)
    return usable


class JointColony:
    def __init__(self, planner):
        self.pl = planner
        self.memory = {}                 # (agv, route signature) -> pheromone carried between rounds

    def solve(self, agents, cands, ext, pair, rng):
        """agents: names; cands[i]: list of TimedRoutes (index 0 = current); ext[i][k]: E_ik; pair(i,k,j,l) cost.
        Returns (choice list, best J, J of the all-current joint plan, iterations)."""
        p = self.pl.ap
        n = len(agents)
        tau = []
        for i, name in enumerate(agents):
            row = []
            for tr in cands[i]:
                prior = self.memory.get((name, tr.signature))
                row.append(p.tau_max if prior is None else
                           max(p.tau_min, min(p.tau_max, p.joint_memory * prior + (1 - p.joint_memory) * p.tau_max)))
            tau.append(row)

        def total(choice):
            J = sum(ext[i][choice[i]] for i in range(n))
            for i in range(n):
                for j in range(i + 1, n):
                    J += pair(i, choice[i], j, choice[j])
            return J

        current = [0] * n
        J_cur = total(current)
        best, best_J = list(current), J_cur
        stall = it = 0
        for it in range(p.joint_iterations):
            it_best, it_J = None, INF
            for _ in range(p.joint_ants):
                order = list(range(n))
                rng.shuffle(order)
                choice = [None] * n
                J = 0.0
                for i in order:
                    scores = []
                    for k in range(len(cands[i])):
                        c = ext[i][k]
                        for j in range(n):
                            if choice[j] is not None:
                                c += pair(i, k, j, choice[j])
                        scores.append((tau[i][k] ** p.joint_alpha) * (1.0 / (c + EPS)) ** p.joint_beta)
                    if rng.random() < p.joint_q0:
                        k = max(range(len(scores)), key=scores.__getitem__)
                    else:
                        r, acc, k = rng.random() * sum(scores), 0.0, len(scores) - 1
                        for idx, sc in enumerate(scores):
                            acc += sc
                            if r <= acc:
                                k = idx
                                break
                    choice[i] = k
                J = total(choice)
                if J < it_J - 1e-9:
                    it_best, it_J = choice, J
            improved = it_J < best_J - 1e-9
            if improved:
                best, best_J = list(it_best), it_J
            # MMAS update: evaporate, deposit on the iteration-best and best-so-far, clamp
            for i in range(n):
                for k in range(len(tau[i])):
                    tau[i][k] = max(p.tau_min, (1 - p.joint_rho) * tau[i][k])
            for sol in (it_best, best):
                if sol is None:
                    continue
                for i in range(n):
                    tau[i][sol[i]] = min(p.tau_max, tau[i][sol[i]] + p.joint_rho * 0.5)
            stall = 0 if improved else stall + 1
            if stall >= p.joint_patience:
                break
        for i, name in enumerate(agents):
            for k, tr in enumerate(cands[i]):
                self.memory[(name, tr.signature)] = tau[i][k]
        if len(self.memory) > 5000:
            self.memory = dict(list(self.memory.items())[-2500:])
        return best, best_J, J_cur, it + 1


class Aco2bPlanner(CoordinatedPlanner):
    name = 'aco_2b'
    algorithm = 'aco_phase2b'

    def __init__(self, seed=0, params=None):
        self.ap = AcoParams()
        super().__init__(seed, params)
        self.colony = SpaceTimeColony(self)
        self.joint = JointColony(self)
        self.cand_cache = {}
        self.l1_stats = {'iterations': 0, 'ants_ok': 0, 'ants_failed': 0, 'calls': 0}
        self.joint_log = []

    def _configure_extra(self, params):
        return _apply_params(self.ap, params)

    def config(self):
        return {**super().config(), 'aco': asdict(self.ap)}

    def _rng(self, *key):
        h = self.seed * 1_000_003
        for x in key:
            h = (h * 31 + (x if isinstance(x, int) else sum(ord(c) * (i + 1) for i, c in enumerate(str(x))))) % (2 ** 61)
        return random.Random(h)

    def _candidates(self, agv, timer, table, start, goal, t0, h0, closed, exclude, dwell, key_t):
        rng = self._rng(agv, start, goal, int(key_t * 20), self.calls, self.stats_c['rounds'])
        cands, info = self.colony.solve(agv, timer, table, start, goal, t0, h0, closed, exclude, dwell, rng)
        self.l1_stats['calls'] += 1
        for k in ('iterations', 'ants_ok', 'ants_failed'):
            self.l1_stats[k] += info.get(k, 0)
        return cands, info

    def _estimate_route(self, timer, table, closed, s, e, t0, agv):
        """ACO Phase 2B as a travel-cost provider: the Level-1 space-time colony's best route (TD seed included, as in
        routing). A SEPARATE colony instance keeps its own pheromone, so estimates never bias the routing colony."""
        if getattr(self, '_est_colony', None) is None:
            self._est_colony = SpaceTimeColony(self)
            self._est_calls = 0
        self._est_calls += 1
        rng = self._rng('estimate', agv or '', s, e, int(t0 * 20), self._est_calls)
        cands, _ = self._est_colony.solve(agv, timer, table, s, e, t0, None, closed, {agv} if agv else set(), 0.0, rng)
        if not cands:
            return None
        best = cands[0]
        return best.meta['J'], best.nodes, best.edges, best.t_arr[-1]

    def _solve(self, req, ctx, timer, table, start, goal, t0, h0, closed, exclude, dwell):
        cands, info = self._candidates(req.agv_id, timer, table, start, goal, t0, h0, closed, exclude, dwell, req.t)
        if not cands:
            return None, {'failure': info.get('failure', 'no ant reached the goal'), **info}
        self.cand_cache[req.agv_id] = (start, goal, req.t, [(c.nodes, c.edges, c.source) for c in cands])
        best = cands[0]
        return best, {'level1_iterations': info.get('iterations'), 'candidates': len(cands),
                      'distinct_routes': info.get('distinct_routes')}

    def _resolve(self, view, timer, table, timed, movers, trigger, cost, record):
        cp, ap, tp, sm = self.cp, self.ap, self.tp, self.sm
        # ---- group: triggered robots and their strongest conflict partners (all re-plannable)
        group = []
        for n in trigger:
            if len(group) >= cp.max_group:
                break
            if n not in group:
                group.append(n)
            partners = sorted(((pair_cost(timed[n], timed[m], sm, tp), m) for m in movers
                               if m != n and m not in group), reverse=True)
            for c, m in partners:
                if c <= 0 or len(group) >= cp.max_group:
                    break
                group.append(m)
        if not ap.joint:
            return self._resolve_independent(view, timer, table, movers, group, record)
        excl = set(group)
        closed = self._closed(view)
        cands, ext = [], []
        for name in group:
            cur = movers[name]
            cur_tr = self.evaluate(timer, table, name, cur['nodes'], cur['edges'], cur['t0'], cur['h0'],
                                   cur['dwell'], excl, 'current')
            lst = [cur_tr]
            seen = {cur_tr.signature}
            cached = self.cand_cache.get(name)
            routes = None
            if (cached is not None and cached[0] == cur['start'] and cached[1] == cur['goal']
                    and view.t - cached[2] <= ap.cand_ttl_s):
                routes = cached[3]
            if routes is None:
                new, _ = self._candidates(name, timer, table, cur['start'], cur['goal'], cur['t0'], cur['h0'],
                                          closed, excl, cur['dwell'], view.t)
                routes = [(c.nodes, c.edges, c.source) for c in new]
                self.cand_cache[name] = (cur['start'], cur['goal'], view.t, routes)
            for nodes, edges, src in routes:
                if tuple(nodes) in seen or any(closed[e] for e in edges):
                    continue
                seen.add(tuple(nodes))
                lst.append(self.evaluate(timer, table, name, nodes, edges, cur['t0'], cur['h0'], cur['dwell'],
                                         excl, src))
            cands.append(lst)
            ext.append([tr.travel + tr.penalty + (cp.switch_cost_s if k else 0.0) for k, tr in enumerate(lst)])
        pc = {}

        def pair(i, k, j, l):
            key = (i, k, j, l) if i < j else (j, l, i, k)
            v = pc.get(key)
            if v is None:
                v = pc[key] = pair_cost(cands[key[0]][key[1]], cands[key[2]][key[3]], sm, tp)
            return v

        rng = self._rng('joint', int(view.t * 20), self.stats_c['rounds'])
        choice, J_best, J_cur, iters = self.joint.solve(group, cands, ext, pair, rng)
        travel_cur = sum(c[0].travel for c in cands)
        gain = J_cur - J_best
        record.update({'group': len(group), 'candidates': sum(len(c) for c in cands), 'J_current': round(J_cur, 2),
                       'J_best': round(J_best, 2), 'joint_iterations': iters, 'pairs_evaluated': len(pc)})
        self.stats_c['joint_solves'] += 1
        self.stats_c['joint_iterations'] += iters
        if gain < max(cp.min_gain_s, cp.min_gain_rel * (J_cur - travel_cur)):
            self.stats_c['no_gain'] += 1
            return 0
        changed = 0
        order = sorted(range(len(group)), key=lambda i: -(ext[i][0] - ext[i][choice[i]]))
        for i in order:
            if choice[i] == 0 or changed >= cp.max_changes_per_round:
                continue
            if self._apply(view, timer, group[i], cands[i][choice[i]], 'aco2b_coordination'):
                changed += 1
        self.stats_c['joint_gain_applied_s'] += gain if changed else 0.0
        return changed

    def _resolve_independent(self, view, timer, table, movers, group, record):
        """Ablation (joint=False): each group member best-responds alone with its Level-1 colony."""
        cp = self.cp
        closed = self._closed(view)
        changed = 0
        for name in group:
            if changed >= cp.max_changes_per_round:
                break
            cur = movers[name]
            ex = {name}
            cur_tr = self.evaluate(timer, table, name, cur['nodes'], cur['edges'], cur['t0'], cur['h0'],
                                   cur['dwell'], ex, 'current')
            new, _ = self._candidates(name, timer, table, cur['start'], cur['goal'], cur['t0'], cur['h0'], closed,
                                      ex, cur['dwell'], view.t)
            if not new or new[0].signature == cur_tr.signature:
                continue
            gain = cur_tr.meta['J'] - new[0].meta['J'] - cp.switch_cost_s
            if gain < max(cp.min_gain_s, cp.min_gain_rel * cur_tr.penalty):
                self.stats_c['no_gain'] += 1
                continue
            if self._apply(view, timer, name, new[0], 'aco2b_independent'):
                table.replace_route(new[0])
                changed += 1
        record['group'] = len(group)
        return changed

    def stats(self):
        out = super().stats()
        out['level1'] = dict(self.l1_stats)
        out['joint_solves'] = self.stats_c['joint_solves']
        return out


class Aco2cPlanner(Aco2bPlanner):
    """ACO Phase 2C (experimental): ACO Phase 2B unchanged (both colonies, parameters, coordination) + the LCR hold
    memory of temporal.HoldMemory in every cost the colonies evaluate. See CSA_ACO_LAYOUT_OPTIMIZATION_REPORT.md."""
    name = 'aco_2c'
    algorithm = 'aco_phase2c'
    DEFAULTS = {'hold_memory': True}
