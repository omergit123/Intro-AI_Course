"""Assignment 2: Stochastic Island Logistics - the controller.

Use of AI tools:
    I used Claude (Anthropic, through Claude Code) to design and write this controller: the planner
    (A* over macro moves of the trucks), the finite-horizon value estimates that decide between
    continuing a round and RESET, the exact dynamic-programming policy for small problems, and the
    legality checks that mirror the rules. I also used it to test the controller with
    ex2_check.py on many seeds. I reviewed the code and the results.

How it works, in short:
    * Every action that leaves choose_next_action is checked first by an exact copy of the legality
      rules (section 2 of the PDF). If a planned action is not legal, or anything goes wrong, the
      controller answers RESET, which is always legal.
    * A deterministic planner (A* over macro moves: "truck t travels to x and loads / unloads /
      rescues there") finds a plan that delivers a set of packages. The cost of an action is the
      expected number of steps it takes plus a penalty for the risk that the truck dies.
    * A plan is turned into a chain of actions with success / death probabilities. From these we get,
      for every number of steps left T, the expected reward of a strategy ("deliver all packages" or
      "deliver this subset, then RESET") and the value V0(T) of starting a round with T steps.
    * During a round the plan is followed step by step. A failed action is simply repeated (nothing
      changed). If a truck dies or a ferry drifts, the controller re-plans and compares continuing
      (with rescues) against RESET, using V0.
    * A small problem (a few hundred thousand states at most) is instead solved exactly: a
      finite-horizon dynamic program over every state that can be reached gives the best action for
      every state and number of steps left. The planner above stays ready as the fallback.
"""
import heapq
import math
import os
import re
import sys
import time
import traceback
from array import array

import numpy as np

id = ["212752125"]

INF = float("inf")
RESET = "RESET"
_DEBUG = bool(os.environ.get("EX2_DEBUG"))      # only for local testing: report swallowed errors
RISK_WEIGHT = 0.7                               # risk weight of a plan = this x the time one try takes
RECOVERABLE = 0.4                               # risk weight once another truck could finish the work
REORDER_START = True                            # fail-fast order for the plans a round starts with
REORDER_REPLAN = True                           # fail-fast order for the plans made during a round
EXACT_ESTIMATE = 400_000                        # exact optimal policy when the problem has at most this many states
EXACT_MAX_STATES = 300_000                      # ... and the search really finds no more than this
EXACT_TABLE_BYTES = 40_000_000                  # memory for its table of best actions (steps left x states)


def _report(what):
    if _DEBUG:
        print(f"[ex2 debug] {what}", file=sys.stderr)
        traceback.print_exc()

_NUMBER = r"(?:0|-?[1-9][0-9]{0,17})"
_ACTION = re.compile(rf"(DRIVE|LOAD|UNLOAD|BOARD|SAIL|DISEMBARK|RESCUE)\{{({_NUMBER}(?:,{_NUMBER})*)\}}")
_ARITY = {"DRIVE": 3, "LOAD": 2, "UNLOAD": 2, "BOARD": 2, "SAIL": 3, "DISEMBARK": 2, "RESCUE": 3}


def _parse(action):
    """'DRIVE{10,1,2}' -> ('DRIVE', (10, 1, 2)); 'RESET' -> ('RESET', ()); anything malformed -> None."""
    if not isinstance(action, str):
        return None
    if action == RESET:
        return RESET, ()
    match = _ACTION.fullmatch(action)
    if match is None:
        return None
    args = tuple(int(x) for x in match[2].split(","))
    if len(args) != _ARITY[match[1]]:
        return None
    return match[1], args


def _thaw(state):
    trucks_t, ferries_t, packages_t, _ = state
    return ({t: [loc, load, alive] for t, loc, load, alive in trucks_t},
            {f: [port, aboard] for f, port, aboard in ferries_t},
            dict(packages_t))


def _freeze(trucks, ferries, packages):
    return (tuple((t, *v) for t, v in sorted(trucks.items())),
            tuple((f, *v) for f, v in sorted(ferries.items())),
            tuple(sorted(packages.items())),
            len(packages))


class Controller:
    """Stochastic Island Logistics controller. See the assignment PDF for the rules."""

    # ------------------------------------------------------------------ set-up

    def __init__(self, game):
        """game: the read-only problem information and the getters of the run."""
        self._t0 = time.monotonic()
        self.game = game
        self._broken = False         # set if the set-up failed: then the controller only answers RESET
        # execution state
        self._plan = None            # list of action strings still to do
        self._plan_states = None     # expected state after each of them succeeds
        self._plan_info = None       # the whole plan: actions, states, probabilities, rewards
        self._targets = None         # package indices the current plan delivers
        self._pos = 0                # index of the next action of the plan
        self._exp_now = None         # the state we expect to see now
        self._issued = False         # the last action returned was self._plan[self._pos]
        self._xact = None            # the exact optimal policy, for a small problem
        try:
            self.H = int(game.horizon)
            budget = 0.5 * self.H + 20.0
            self._soft = self._t0 + 0.60 * budget - 2.0      # planning is cut short after this
            self._hard = self._t0 + 0.85 * budget - 1.0      # after this only the cheapest choices
            self._dist_cache = {}
            self._path_cache = {}
            self._go_cache = {}
            self._plan_cache = {}
            self._costs_id = {}
            self._V0 = np.zeros(self.H + 1)
            self._round_choice = [None] * (self.H + 1)
            self._strategies = []
            self._lam = 10.0
            self._setup_static()
        except Exception:
            _report("the set-up failed")
            self._broken = True
            return
        try:
            self._build_exact(self._t0 + min(0.15 * budget, 20.0))
        except Exception:
            _report("the exact policy failed")
            self._xact = None
        try:
            self._build_strategies()
        except Exception:
            # never let the constructor fail: without strategies the controller still acts legally
            _report("building the strategies failed")
            self._strategies = []
            self._V0 = np.zeros(self.H + 1)
            self._round_choice = [None] * (self.H + 1)

    def _setup_static(self):
        g = self.game
        init = g.initial_state
        self.init = init
        trucks_t, ferries_t, packages_t, _ = init
        self.tids = [t for t, _, _, _ in trucks_t]
        self.fids = [f for f, _, _ in ferries_t]
        self.pids = [p for p, _ in packages_t]
        self.nT, self.nF, self.nP = len(self.tids), len(self.fids), len(self.pids)
        self.ti = {t: i for i, t in enumerate(self.tids)}
        self.fi = {f: j for j, f in enumerate(self.fids)}
        self.pi = {p: k for k, p in enumerate(self.pids)}
        n = self.n = int(g.locations)
        self.nb = [tuple(sorted(int(m) for m in g.neighbors.get(l, ()))) for l in range(n)]
        self.cap = [g.truck_capacity[t] for t in self.tids]
        self.ts = [float(g.truck_success_prob[t]) for t in self.tids]
        self.td = [float(g.truck_death_prob[t]) for t in self.tids]
        self.fports = [tuple(sorted(int(q) for q in g.ferry_ports[f])) for f in self.fids]
        self.fcap = [g.ferry_capacity[f] for f in self.fids]
        self.fp = [float(g.ferry_success_prob[f]) for f in self.fids]
        self.w = [g.package_weight[p] for p in self.pids]
        self.dest = [int(g.package_goal[p]) for p in self.pids]
        self.rmean = []
        for p in self.pids:
            rewards = g.package_rewards[p]
            self.rmean.append(float(sum(rewards)) / len(rewards) if len(rewards) else 0.0)
        self.goal = float(g.goal_reward)
        self.pstart = [loc[1] for _, loc in packages_t]
        # nodes of the path search: locations 0..n-1, then "aboard ferry j docked at port q"
        node = n
        self.anode, self.ainfo = {}, {}
        for j in range(self.nF):
            for q in self.fports[j]:
                self.anode[(j, q)] = node
                self.ainfo[node] = (j, q)
                node += 1
        self.ferries_at = [[] for _ in range(n)]
        for j in range(self.nF):
            for q in self.fports[j]:
                if 0 <= q < n:
                    self.ferries_at[q].append(j)
        # connected components of roads + ferries (packages in different components are planned apart)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a in range(n):
            for b in self.nb[a]:
                parent[find(a)] = find(b)
        for j in range(self.nF):
            ports = [q for q in self.fports[j] if 0 <= q < n]
            for q in ports[1:]:
                parent[find(q)] = find(ports[0])
        self.comp = [find(l) for l in range(n)]
        # hubs: where a package may be handed from one truck to another
        self.hub = [len(self.nb[l]) + (1 if self.ferries_at[l] else 0) >= 3 or bool(self.ferries_at[l])
                    for l in range(n)]
        costs0 = self._costs(0.0)
        dist0 = self._all_pairs(costs0)
        self.drop_hubs = []
        for k in range(self.nP):
            carriers = [i for i in range(self.nT) if self.cap[i] >= self.w[k] and costs0[1][i] < INF]
            hubs = set()
            if carriers:
                s, d = self.pstart[k], self.dest[k]

                def dmin(a, b):
                    return min(dist0[c][a][b] for c in carriers)

                total = dmin(s, d)
                if total < INF:
                    for l in range(n):
                        if self.hub[l] and l != d and dmin(s, l) + dmin(l, d) <= total + 1e-6:
                            hubs.add(l)
            self.drop_hubs.append(frozenset(hubs))

    # ------------------------------------------------------------------ costs and distances

    def _costs(self, lam):
        """Per-truck move cost (DRIVE / BOARD), per-truck op cost (the others), per-ferry sail cost.
        A move costs its expected number of attempts plus lam times -log P(it succeeds before death)."""
        mc, oc = [], []
        for i in range(self.nT):
            s, d = self.ts[i], self.td[i]
            oc.append(1.0 / s if s > 0 else INF)
            ps = (1.0 - d) * s
            if ps <= 0:
                mc.append(INF)
            else:
                q = d + ps
                mc.append(1.0 / q + lam * -math.log(ps / q))
        sc = [1.0 / p if p > 0 else INF for p in self.fp]
        costs = (tuple(mc), tuple(oc), tuple(sc))
        if costs not in self._costs_id:
            self._costs_id[costs] = len(self._costs_id)
        return costs

    def _all_pairs(self, costs):
        """Lower bounds: cheapest standing-to-standing cost for each truck, ignoring where ferries are."""
        cached = self._dist_cache.get(costs)
        if cached is not None:
            return cached
        mc, oc, sc = costs
        n = self.n
        by_kind = {}
        table = []
        for i in range(self.nT):
            kind = (mc[i], oc[i])
            if kind not in by_kind:
                adj = [[] for _ in range(n)]
                if mc[i] < INF:
                    for l in range(n):
                        for m in self.nb[l]:
                            adj[l].append((m, mc[i]))
                    if oc[i] < INF:
                        for j in range(self.nF):
                            if sc[j] < INF:
                                c = mc[i] + sc[j] + oc[i]
                                for a in self.fports[j]:
                                    for b in self.fports[j]:
                                        if a != b:
                                            adj[a].append((b, c))
                rows = []
                for src in range(n):
                    dist = [INF] * n
                    dist[src] = 0.0
                    heap = [(0.0, src)]
                    while heap:
                        d, u = heapq.heappop(heap)
                        if d > dist[u]:
                            continue
                        for v, c in adj[u]:
                            nd = d + c
                            if nd < dist[v]:
                                dist[v] = nd
                                heapq.heappush(heap, (nd, v))
                    rows.append(dist)
                by_kind[kind] = rows
            table.append(by_kind[kind])
        self._dist_cache[costs] = table
        return table

    def _paths(self, i, start, fpos, cnt, costs, cid):
        """Dijkstra for truck i from a path node, with the ferries where they are now."""
        key = (i, start, fpos, cnt, cid)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached
        if len(self._path_cache) > 20000:
            self._path_cache.clear()
            self._go_cache.clear()
        mc, oc, sc = costs
        m_i, o_i = mc[i], oc[i]
        n = self.n
        dist = {start: 0.0}
        prev = {}
        done = set()
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u < n:
                if m_i == INF:
                    continue
                for v in self.nb[u]:
                    nd = d + m_i
                    if nd < dist.get(v, INF):
                        dist[v] = nd
                        prev[v] = (u, ("D", u, v))
                        heapq.heappush(heap, (nd, v))
                for j in self.ferries_at[u]:
                    if sc[j] == INF or o_i == INF:
                        continue
                    if fpos[j] == u:
                        if cnt[j] >= self.fcap[j]:
                            continue
                        nd = d + m_i
                    else:
                        if cnt[j] != 0:
                            continue
                        nd = d + sc[j] + m_i
                    v = self.anode[(j, u)]
                    if nd < dist.get(v, INF):
                        dist[v] = nd
                        prev[v] = (u, ("B", j, u))
                        heapq.heappush(heap, (nd, v))
            else:
                j, q = self.ainfo[u]
                if sc[j] < INF:
                    for q2 in self.fports[j]:
                        if q2 == q:
                            continue
                        v = self.anode[(j, q2)]
                        nd = d + sc[j]
                        if nd < dist.get(v, INF):
                            dist[v] = nd
                            prev[v] = (u, ("S", j, q2))
                            heapq.heappush(heap, (nd, v))
                if o_i < INF:
                    nd = d + o_i
                    if nd < dist.get(q, INF):
                        dist[q] = nd
                        prev[q] = (u, ("E", j, q))
                        heapq.heappush(heap, (nd, q))
        result = (dist, prev)
        self._path_cache[key] = result
        return result

    def _go(self, i, tpos, fpos, cnt, x, costs, cid):
        """Truck i travels to location x (ends standing there). -> (cost, new ferry ports, prims) or None."""
        n = self.n
        tp = tpos[i]
        start = tp if tp < n else self.anode[(tp - n, fpos[tp - n])]
        key = (i, start, fpos, cnt, x, cid)
        cached = self._go_cache.get(key)
        if cached is not None:
            return cached or None
        dist, prev = self._paths(i, start, fpos, cnt, costs, cid)
        if x not in dist or x == start:
            self._go_cache[key] = False
            return None
        acts = []
        v = x
        while v != start:
            u, act = prev[v]
            acts.append(act)
            v = u
        acts.reverse()
        cur = list(fpos)
        prims = []
        for act in acts:
            kind = act[0]
            if kind == "D":
                prims.append(("DRIVE", i, act[1], act[2]))
            elif kind == "B":
                j, l = act[1], act[2]
                if cur[j] != l:
                    prims.append(("SAIL", j, cur[j], l))
                    cur[j] = l
                prims.append(("BOARD", i, j))
            elif kind == "S":
                j, q2 = act[1], act[2]
                prims.append(("SAIL", j, cur[j], q2))
                cur[j] = q2
            else:
                prims.append(("DISEMBARK", i, act[1]))
        result = (dist[x], tuple(cur), tuple(prims))
        self._go_cache[key] = result
        return result

    # ------------------------------------------------------------------ states

    def _internal(self, state):
        """Engine state -> (tpos, fpos, ppos, alive). tpos: location, or n + j aboard ferry j.
        ppos: location, n + i inside truck i, or -1 delivered."""
        trucks_t, ferries_t, packages_t, _ = state
        n = self.n
        tpos, alive = [], []
        for t, loc, _, al in trucks_t:
            tpos.append(loc[1] if loc[0] == "at" else n + self.fi[loc[1]])
            alive.append(bool(al))
        fpos = tuple(port for _, port, _ in ferries_t)
        ppos = [-1] * self.nP
        for p, loc in packages_t:
            k = self.pi[p]
            ppos[k] = loc[1] if loc[0] == "at" else n + self.ti[loc[1]]
        return tuple(tpos), fpos, tuple(ppos), tuple(alive)

    def _is_legal(self, state, action):
        """The legality checks of the engine, one by one (PDF section 2)."""
        parsed = _parse(action)
        if parsed is None:
            return False
        name, args = parsed
        if name == RESET:
            return True
        g = self.game
        trucks, ferries, packages = _thaw(state)

        def acting(t):
            if t not in trucks:
                return None
            loc, _, alive = trucks[t]
            if not alive or loc[0] != "at":
                return None
            return loc[1]

        if name == "DRIVE":
            t, l1, l2 = args
            here = acting(t)
            return here is not None and here == l1 and l2 in g.neighbors.get(l1, ())
        if name == "BOARD":
            t, f = args
            here = acting(t)
            if here is None or f not in ferries:
                return False
            return ferries[f][0] == here and ferries[f][1] < g.ferry_capacity[f]
        if name == "DISEMBARK":
            t, f = args
            if t not in trucks or f not in ferries:
                return False
            return trucks[t][0] == ("on", f) and bool(trucks[t][2])
        if name == "LOAD":
            p, t = args
            here = acting(t)
            if here is None or p not in packages:
                return False
            return packages[p] == ("at", here) and trucks[t][1] + g.package_weight[p] <= g.truck_capacity[t]
        if name == "UNLOAD":
            p, t = args
            here = acting(t)
            if here is None or p not in packages:
                return False
            return packages[p] == ("in", t)
        if name == "RESCUE":
            p, d, t = args
            if d not in trucks or trucks[d][2]:
                return False
            if p not in packages or packages[p] != ("in", d):
                return False
            here = acting(t)
            if here is None or trucks[d][0] != ("at", here):
                return False
            return trucks[t][1] + g.package_weight[p] <= g.truck_capacity[t]
        if name == "SAIL":
            f, l1, l2 = args
            if f not in ferries or ferries[f][0] != l1:
                return False
            return l2 in g.ferry_ports[f] and l2 != l1
        return False

    def _apply_success(self, state, action):
        """The state after `action` succeeds (as the engine builds it), its reward, and whether the
        goal was reached."""
        name, args = _parse(action)
        if name == RESET:
            return self.init, 0.0, False
        trucks, ferries, packages = _thaw(state)
        g = self.game
        reward = 0.0
        if name == "DRIVE":
            t, _, l2 = args
            trucks[t][0] = ("at", l2)
        elif name == "BOARD":
            t, f = args
            trucks[t][0] = ("on", f)
            ferries[f][1] += 1
        elif name == "DISEMBARK":
            t, f = args
            trucks[t][0] = ("at", ferries[f][0])
            ferries[f][1] -= 1
        elif name == "LOAD":
            p, t = args
            packages[p] = ("in", t)
            trucks[t][1] += g.package_weight[p]
        elif name == "UNLOAD":
            p, t = args
            here = trucks[t][0][1]
            trucks[t][1] -= g.package_weight[p]
            if here == g.package_goal[p]:
                del packages[p]
                reward = self.rmean[self.pi[p]]
            else:
                packages[p] = ("at", here)
        elif name == "RESCUE":
            p, d, t = args
            packages[p] = ("in", t)
            trucks[d][1] -= g.package_weight[p]
            trucks[t][1] += g.package_weight[p]
        elif name == "SAIL":
            f, _, l2 = args
            ferries[f][0] = l2
        if not packages:
            return self.init, reward + self.goal, True
        return _freeze(trucks, ferries, packages), reward, False

    def _prim_str(self, prim):
        kind = prim[0]
        if kind == "DRIVE":
            return f"DRIVE{{{int(self.tids[prim[1]])},{int(prim[2])},{int(prim[3])}}}"
        if kind == "SAIL":
            return f"SAIL{{{int(self.fids[prim[1]])},{int(prim[2])},{int(prim[3])}}}"
        if kind == "BOARD":
            return f"BOARD{{{int(self.tids[prim[1]])},{int(self.fids[prim[2]])}}}"
        if kind == "DISEMBARK":
            return f"DISEMBARK{{{int(self.tids[prim[1]])},{int(self.fids[prim[2]])}}}"
        if kind == "LOAD":
            return f"LOAD{{{int(self.pids[prim[2]])},{int(self.tids[prim[1]])}}}"
        if kind == "UNLOAD":
            return f"UNLOAD{{{int(self.pids[prim[2]])},{int(self.tids[prim[1]])}}}"
        if kind == "RESCUE":
            return f"RESCUE{{{int(self.pids[prim[2]])},{int(self.tids[prim[3]])},{int(self.tids[prim[1]])}}}"
        raise ValueError(prim)

    def _prim_probs(self, prim):
        """(success, death) probability of one attempt of the action."""
        kind = prim[0]
        if kind == "SAIL":
            return self.fp[prim[1]], 0.0
        i = prim[1]
        s, d = self.ts[i], self.td[i]
        if kind in ("DRIVE", "BOARD"):
            return (1.0 - d) * s, d
        return s, 0.0

    # ------------------------------------------------------------------ the planner

    def _astar(self, S0, alive, targets, lam, W, node_limit, t_end, routes=False, bound=INF):
        """A* over macro moves. S0 = (tpos, fpos, ppos). Returns (prims, final S, cost) or None.
        routes: use the route estimate instead of the lower bound. bound: only plans cheaper than it.

        The risk of a move is weighted by `lam` while the truck still has to deliver a package that no
        other live truck can carry (its death would end the round), and by RECOVERABLE * lam after that
        (another truck could finish the work). So plans deliver the irreplaceable packages first."""
        n, nT, nP, nF = self.n, self.nT, self.nP, self.nF
        costs_hi = self._costs(lam)
        costs_lo = self._costs(lam * RECOVERABLE)
        cid_hi, cid_lo = self._costs_id[costs_hi], self._costs_id[costs_lo]
        mc, oc, sc = costs_hi
        cap, w, dest = self.cap, self.w, self.dest
        D = D_lo = self._all_pairs(costs_lo)            # lower bounds whatever the risk weight
        D_hi = self._all_pairs(costs_hi)
        tl = sorted(targets)
        tg = [False] * nP
        for k in tl:
            tg[k] = True
        carriers = [[i for i in range(nT) if alive[i] and cap[i] >= w[k] and oc[i] < INF] for k in range(nP)]
        min_oc = [min((oc[i] for i in cs), default=INF) for cs in carriers]
        for k in tl:
            if not carriers[k]:
                return None
        sole = [[k for k in tl if carriers[k] == [i]] for i in range(nT)]
        hcache = {}
        fports, comp = self.fports, self.comp

        def reach(i, tpos, fpos, x, Dt=D_lo):
            tp = tpos[i]
            if tp < n:
                return Dt[i][tp][x]
            j = tp - n
            q = fpos[j]
            best = oc[i] + Dt[i][q][x]
            if sc[j] < INF:
                for q2 in fports[j]:
                    if q2 != q:
                        v = sc[j] + oc[i] + Dt[i][q2][x]
                        if v < best:
                            best = v
            return best

        def heur(tpos, fpos, ppos):
            key = (tpos, fpos, ppos)
            v = hcache.get(key)
            if v is not None:
                return v
            ops = 0.0
            move = {}
            for k in tl:
                pk = ppos[k]
                if pk == -1:
                    continue
                cs = carriers[k]
                if pk >= n:
                    i = pk - n
                    if alive[i]:
                        ops += oc[i]
                        tp = tpos[i]
                        l = tp if tp < n else fpos[tp - n]
                        d_ = reach(i, tpos, fpos, dest[k])
                        for c in cs:
                            v2 = D[c][l][dest[k]]
                            if v2 < d_:
                                d_ = v2
                    else:
                        l = tpos[i]
                        ops += 2 * min_oc[k]
                        d_ = min(reach(c, tpos, fpos, l) for c in cs) + min(D[c][l][dest[k]] for c in cs)
                else:
                    l = pk
                    ops += 2 * min_oc[k]
                    d_ = min(reach(c, tpos, fpos, l) for c in cs) + min(D[c][l][dest[k]] for c in cs)
                if d_ == INF:
                    hcache[key] = INF
                    return INF
                c_ = comp[l]
                if d_ > move.get(c_, 0.0):
                    move[c_] = d_
            v = ops + sum(move.values())
            hcache[key] = v
            return v

        def heur_routes(tpos, fpos, ppos):
            """Not a lower bound, but a close estimate: each truck first drives its load to the
            destinations (nearest first), then every package still waiting is fetched as a trip of its
            own by the truck that does it most cheaply from where it is by then."""
            key = (tpos, fpos, ppos)
            v = hcache.get(key)
            if v is not None:
                return v
            ops = 0.0
            carried = {}
            waiting = []
            for k in tl:
                pk = ppos[k]
                if pk == -1:
                    continue
                if pk >= n and alive[pk - n]:
                    ops += oc[pk - n]
                    carried.setdefault(pk - n, set()).add(dest[k])
                else:
                    ops += 2 * min_oc[k]
                    waiting.append((k, tpos[pk - n] if pk >= n else pk))
            # each truck's moves cost what they will cost in this state (see `sole`)
            tab = [D_hi if any(ppos[k] != -1 for k in sole[c]) else D_lo for c in range(nT)]
            total = 0.0
            end = {}
            for c, dests in carried.items():
                here = None
                Dc = tab[c]
                while dests:
                    if here is None:
                        best_d = min(dests, key=lambda d: reach(c, tpos, fpos, d, Dc))
                        total += reach(c, tpos, fpos, best_d, Dc)
                    else:
                        row = Dc[c][here]
                        best_d = min(dests, key=lambda d: row[d])
                        total += row[best_d]
                    here = best_d
                    dests = dests - {best_d}
                end[c] = here
            for k, x in waiting:
                best, who = INF, None
                for c in carriers[k]:
                    Dc = tab[c]
                    start = Dc[c][end[c]][x] if c in end else reach(c, tpos, fpos, x, Dc)
                    cost = start + Dc[c][x][dest[k]]
                    if cost < best:
                        best, who = cost, c
                if who is None or best == INF:
                    hcache[key] = INF
                    return INF
                total += best
                end[who] = dest[k]
            v = ops + total
            hcache[key] = v
            return v

        if routes:
            heur = heur_routes

        def successors(key):
            tpos, fpos, ppos, pend, last = key
            loads = [0] * nT
            for k in range(nP):
                pk = ppos[k]
                if pk >= n:
                    loads[pk - n] += w[k]
            cnt = [0] * nF
            for i in range(nT):
                if tpos[i] >= n:
                    cnt[tpos[i] - n] += 1
            cnt = tuple(cnt)
            out = []
            for i in (range(nT) if pend < 0 else (pend,)):
                if not alive[i] or oc[i] == INF:
                    continue
                l = tpos[i]
                if l >= n:
                    continue
                room = cap[i] - loads[i]
                lr = last[1] if (last is not None and last[0] == i) else None
                for k in range(nP):
                    pk = ppos[k]
                    if pk == n + i:
                        r = (0, k)
                        if lr is not None and r <= lr:
                            continue
                        if dest[k] == l:
                            npk = -1
                        elif not tg[k]:
                            npk = l
                        elif l in self.drop_hubs[k] and any(c != i for c in carriers[k]):
                            npk = l
                        else:
                            continue
                        out.append((("UNLOAD", i, k), oc[i], tpos, fpos, ppos[:k] + (npk,) + ppos[k + 1:], -1,
                                    (i, r)))
                    elif not tg[k]:
                        continue
                    elif pk == l:
                        if w[k] <= room:
                            r = (1, k)
                            if lr is not None and r <= lr:
                                continue
                            out.append((("LOAD", i, k), oc[i], tpos, fpos, ppos[:k] + (n + i,) + ppos[k + 1:], -1,
                                        (i, r)))
                    elif pk >= n:
                        hd = pk - n
                        if not alive[hd] and tpos[hd] == l and w[k] <= room:
                            r = (2, k)
                            if lr is not None and r <= lr:
                                continue
                            out.append((("RESCUE", i, k, hd), oc[i], tpos, fpos,
                                        ppos[:k] + (n + i,) + ppos[k + 1:], -1, (i, r)))
            if pend < 0:
                for i in range(nT):
                    if not alive[i]:
                        continue
                    tp = tpos[i]
                    aboard = tp >= n
                    if not aboard and mc[i] == INF:
                        continue
                    room = cap[i] - loads[i]
                    xs = set()
                    for k in tl:
                        pk = ppos[k]
                        if pk == -1:
                            continue
                        if pk < n:
                            if w[k] <= room:
                                xs.add(pk)
                        elif pk == n + i:
                            xs.add(dest[k])
                            if any(c != i for c in carriers[k]):
                                xs.update(self.drop_hubs[k])
                        else:
                            hd = pk - n
                            if not alive[hd] and w[k] <= room:
                                xs.add(tpos[hd])
                    if aboard:
                        xs.update(fports[tp - n])
                    else:
                        xs.discard(tp)
                    if any(ppos[k] != -1 for k in sole[i]):
                        costs, cid = costs_hi, cid_hi
                    else:
                        costs, cid = costs_lo, cid_lo
                    for x in xs:
                        res = self._go(i, tpos, fpos, cnt, x, costs, cid)
                        if res is None:
                            continue
                        c, nf, prims = res
                        out.append((("GO", i, x, prims), c, tpos[:i] + (x,) + tpos[i + 1:], nf, ppos,
                                    -1 if aboard else i, None))
            return out

        tpos0, fpos0, ppos0 = S0
        start = (tpos0, fpos0, ppos0, -1, None)
        h0 = heur(tpos0, fpos0, ppos0)
        if h0 == INF or (not routes and h0 >= bound - 1e-9):
            return None
        best_g = {start: 0.0}
        parent = {start: None}
        heap = [(W * h0, h0, 0, 0.0, start)]
        counter = 1
        expanded = 0
        while heap:
            _, h, _, gk, key = heapq.heappop(heap)
            if gk > best_g.get(key, INF) + 1e-12 or gk >= bound - 1e-9:
                continue
            tpos, fpos, ppos = key[0], key[1], key[2]
            if all(ppos[k] == -1 for k in tl):
                macros = []
                while parent[key] is not None:
                    key_prev, macro = parent[key]
                    macros.append(macro)
                    key = key_prev
                macros.reverse()
                return macros, (tpos, fpos, ppos), gk
            expanded += 1
            if expanded > node_limit or ((expanded & 127) == 0 and time.monotonic() > t_end):
                return None
            for macro, cost, ntpos, nfpos, nppos, npend, nlast in successors(key):
                nkey = (ntpos, nfpos, nppos, npend, nlast)
                ng = gk + cost
                if ng < best_g.get(nkey, INF) - 1e-12 and ng < bound - 1e-9:
                    nh = heur(ntpos, nfpos, nppos)
                    if nh == INF or (not routes and ng + nh >= bound - 1e-9):
                        continue
                    best_g[nkey] = ng
                    parent[nkey] = (key, macro)
                    heapq.heappush(heap, (ng + W * nh, nh, counter, ng, nkey))
                    counter += 1
        return None

    def _plan_for(self, state, targets, lam, time_limit=2.0, node_limit=60000, reorder=False):
        """A plan (list of prims) from an engine state that delivers `targets` (package indices).
        Returns a dict with the actions and their probabilities, or None."""
        costs = self._costs(lam)
        cid = self._costs_id[costs]
        key = (state, targets, cid, reorder)
        if key in self._plan_cache:
            return self._plan_cache[key]
        tpos, fpos, ppos, alive = self._internal(state)
        n = self.n
        groups = {}
        for k in targets:
            pk = ppos[k]
            if pk == -1:
                continue
            if pk >= n:
                tp = tpos[pk - n]
                l = tp if tp < n else fpos[tp - n]
            else:
                l = pk
            groups.setdefault(self.comp[l], []).append(k)
        S = (tpos, fpos, ppos)
        macros = []
        t_end = time.monotonic() + time_limit
        result = None
        for _, ks in sorted(groups.items()):
            ks = frozenset(ks)
            # 1. a quick plan guided by the route estimate (found at once almost always)
            best = self._astar(S, alive, ks, lam, 1.0, min(node_limit, 20000),
                               max(t_end, time.monotonic() + 0.3), routes=True)
            # 2. better plans while there is time, each only accepting plans cheaper than the best so far
            for routes, W in ((True, 0.7), (False, 1.0)):
                if time.monotonic() > t_end:
                    break
                found = self._astar(S, alive, ks, lam, W, node_limit, t_end, routes=routes,
                                    bound=best[2] if best is not None else INF)
                if found is not None and (best is None or found[2] < best[2] - 1e-9):
                    best = found
            if best is None:
                break
            macros.extend(best[0])
            S = best[1]
        else:
            result = self._make_plan(state, self._flatten(macros))
            if result is not None and reorder:
                # the same work in another order: the trucks most likely to fail (per step) go first
                for order in self._fail_fast_orders((tpos, fpos, ppos), macros, alive, targets, lam):
                    other = self._make_plan(state, self._flatten(order))
                    if other is not None and self._rate(other) > self._rate(result) + 1e-12:
                        result = other
        if len(self._plan_cache) > 2000:
            self._plan_cache.clear()
        self._plan_cache[key] = result
        return result

    @staticmethod
    def _flatten(macros):
        prims = []
        for macro in macros:
            if macro[0] == "GO":
                prims.extend(macro[3])
            else:
                prims.append(macro)
        return prims

    def _fail_fast_orders(self, S0, macros, alive, targets, lam):
        """Other orders of the same macro moves: the moves of one truck and of one package keep their
        order, and every travel move is routed again for where the ferries are at its turn. The trucks
        are ranked by the risk per step of their work, in full for a truck that must carry a package no
        other live truck can carry (its death would end the round), and lowered otherwise."""
        L = len(macros)
        if L < 3:
            return []
        preds = [[] for _ in range(L)]
        last = {}
        for idx, m in enumerate(macros):
            keys = {("t", m[1])} if m[0] == "GO" else {("t", m[1]), ("p", m[2])}
            for key in keys:
                if key in last:
                    preds[idx].append(last[key])
                last[key] = idx
        sole = set()
        for k in targets:
            carriers = [i for i in range(self.nT) if alive[i] and self.cap[i] >= self.w[k] and self.ts[i] > 0]
            if len(carriers) == 1:
                sole.add(carriers[0])
        hazard = [0.0] * self.nT
        steps = [0.0] * self.nT
        for m in macros:
            for prim in (m[3] if m[0] == "GO" else (m,)):
                p_s, p_d = self._prim_probs(prim)
                q = p_s + p_d
                if q <= 0:
                    continue
                steps[m[1]] += 1.0 / q
                if p_d > 0 and p_s > 0:
                    hazard[m[1]] += -math.log(p_s / q)
        rank = [hazard[i] * (1.0 if i in sole else RECOVERABLE) / steps[i] if steps[i] > 0 else 0.0
                for i in range(self.nT)]
        orders = []
        for key in (lambda i: (i not in sole, -rank[i]), lambda i: (-rank[i],)):
            done = [False] * L
            order = []
            while len(order) < L:
                best = None
                for idx in range(L):
                    if done[idx] or any(not done[p] for p in preds[idx]):
                        continue
                    k_ = (key(macros[idx][1]), idx)
                    if best is None or k_ < best[0]:
                        best = (k_, idx)
                done[best[1]] = True
                order.append(macros[best[1]])
            if order != macros:
                replayed = self._replay(S0, alive, order, lam, targets)
                if replayed is not None and replayed not in orders:
                    orders.append(replayed)
        return orders

    def _replay(self, S0, alive, macros, lam, targets):
        """The macro moves done in this order from S0, each travel move routed for the ferries as they
        are at its turn (with the risk weight the planner gives it). None if a move cannot be done."""
        n = self.n
        costs_hi, costs_lo = self._costs(lam), self._costs(lam * RECOVERABLE)
        cid_hi, cid_lo = self._costs_id[costs_hi], self._costs_id[costs_lo]
        sole = {}
        for k in targets:
            carriers = [i for i in range(self.nT) if alive[i] and self.cap[i] >= self.w[k] and self.ts[i] > 0]
            if len(carriers) == 1:
                sole.setdefault(carriers[0], []).append(k)
        tpos, fpos, ppos = S0
        ppos = list(ppos)
        out = []
        for m in macros:
            i = m[1]
            if m[0] == "GO":
                cnt = [0] * self.nF
                for tp in tpos:
                    if tp >= n:
                        cnt[tp - n] += 1
                hi = any(ppos[k] != -1 for k in sole.get(i, ()))
                res = self._go(i, tpos, fpos, tuple(cnt), m[2], costs_hi if hi else costs_lo,
                               cid_hi if hi else cid_lo)
                if res is None:
                    return None
                _, fpos, prims = res
                tpos = tpos[:i] + (m[2],) + tpos[i + 1:]
                out.append(("GO", i, m[2], prims))
            else:
                k = m[2]
                if m[0] == "UNLOAD":
                    ppos[k] = -1 if self.dest[k] == tpos[i] else tpos[i]
                else:
                    ppos[k] = n + i
                out.append(m)
        return out

    def _make_plan(self, state, prims):
        """The actions of a plan with the state expected after each one. Every action is checked
        against the legality rules in the state it will be done in; a plan that breaks one is dropped."""
        actions, states, ps, pd, rw = [], [], [], [], []
        s = state
        goal_end = False
        for prim in prims:
            a = self._prim_str(prim)
            if not self._is_legal(s, a):
                return None
            p_s, p_d = self._prim_probs(prim)
            s, r, hit = self._apply_success(s, a)
            actions.append(a)
            states.append(s)
            ps.append(p_s)
            pd.append(p_d)
            rw.append(r)
            if hit:
                goal_end = True
                break
        return {"actions": actions, "states": states, "ps": np.array(ps), "pd": np.array(pd),
                "rw": np.array(rw), "goal": goal_end}

    # ------------------------------------------------------------------ values

    @staticmethod
    def _dists(ps, pd, rw, tmax):
        """Distributions over the step tau (0..tmax) at which: a reward is collected (expected value),
        the truck dies (probability), the plan is complete (probability)."""
        G = np.zeros(tmax + 1)
        G[0] = 1.0
        R = np.zeros(tmax + 1)
        Dd = np.zeros(tmax + 1)
        if tmax <= 0:
            return R, Dd, G if len(ps) == 0 else np.zeros(tmax + 1)
        powers = np.arange(tmax)
        for i in range(len(ps)):
            q = ps[i] + pd[i]
            if q <= 0:
                return R, Dd, np.zeros(tmax + 1)
            ker = (1.0 - q) ** powers
            Hm = np.zeros(tmax + 1)
            Hm[1:] = np.convolve(G, ker)[:tmax]
            if pd[i] > 0:
                Dd += pd[i] * Hm
            G = ps[i] * Hm
            if rw[i]:
                R += rw[i] * G
        return R, Dd, G

    def _vrev(self, T, c):
        """Array a of length T+1 with a[tau] = V0[T - tau - c] (0 where that is below 0)."""
        a = np.zeros(T + 1)
        m = T - c
        if m >= 0:
            a[:m + 1] = self._V0[m::-1]
        return a

    def _value(self, plan, start, T):
        """Expected reward with T steps left of following plan[start:], then (goal reset) or RESET,
        a death leading to RESET; V0 values what comes after."""
        if T <= 0:
            return 0.0
        ps, pd, rw = plan["ps"][start:], plan["pd"][start:], plan["rw"][start:]
        R, Dd, G = self._dists(ps, pd, rw, T)
        val = float(R[1:].sum())
        val += float(np.dot(Dd, self._vrev(T, 5)))
        val += float(np.dot(G, self._vrev(T, 0 if plan["goal"] else 5)))
        return val

    @staticmethod
    def _cycle(plan):
        """(expected time, expected reward) of one try of the plan from its start, a death -> RESET."""
        reach, et, er = 1.0, 0.0, 0.0
        for p_s, p_d, r in zip(plan["ps"], plan["pd"], plan["rw"]):
            q = p_s + p_d
            if q <= 0:
                return INF, 0.0
            et += reach / q
            er += reach * (p_s / q) * r
            reach *= p_s / q
        et += 5.0 * (1.0 - reach)
        if not plan["goal"]:
            et += 5.0 * reach
        return et, er

    @staticmethod
    def _rate(plan):
        et, er = Controller._cycle(plan)
        return er / et if 0 < et < INF else 0.0

    def _planned(self, targets, lam, time_limit):
        """A plan from the initial state for `targets`, made once with `lam` and once with the risk
        weight that fits its own length (about the time one try takes); the better rate wins."""
        plan = self._plan_for(self.init, targets, lam, time_limit=time_limit, reorder=REORDER_START)
        if plan is None:
            return None, lam
        et, _ = self._cycle(plan)
        if et < INF:
            lam2 = min(60.0, max(2.0, RISK_WEIGHT * et))
            if abs(lam2 - lam) > 0.2 * lam:
                plan2 = self._plan_for(self.init, targets, lam2, time_limit=time_limit, reorder=REORDER_START)
                if plan2 is not None and self._rate(plan2) > self._rate(plan) + 1e-12:
                    return plan2, lam2
        return plan, lam

    def _build_strategies(self):
        """Plans from the initial state (single packages, all packages, growing subsets) and V0.
        The single packages come first: they are cheap and make sure there is always a strategy."""
        H, nP = self.H, self.nP
        budget = 0.5 * H + 20.0
        budget_end = self._t0 + min(0.3 * budget, 45.0)
        everything = frozenset(range(nP))
        cands = []                      # (targets, plan, lam)
        singles = []
        for k in range(nP):
            if time.monotonic() > budget_end and singles:
                break
            targets = frozenset([k])
            plan, lam = self._planned(targets, 8.0, 0.3)
            if plan is not None:
                singles.append((self._rate(plan), k, plan, lam))
                if targets != everything:
                    cands.append((targets, plan, lam))
        if nP > 1 or not cands:
            lam0 = 8.0
            if singles:
                lam0 = min(60.0, max(2.0, RISK_WEIGHT * 2.0 * min(self._cycle(s[2])[0] for s in singles)))
            left = budget_end - time.monotonic()
            plan, lam = self._planned(everything, lam0, max(0.5, 0.45 * left))
            if plan is not None:
                cands.append((everything, plan, lam))
        singles.sort(key=lambda s: -s[0])
        # grow the best single packages by the package that improves the rate the most
        for rate, k, plan, lam in singles[:2]:
            cur, cur_rate = frozenset([k]), rate
            while len(cur) < nP - 1 and time.monotonic() < budget_end:
                best = None
                for k2 in range(nP):
                    if k2 in cur or time.monotonic() > budget_end:
                        continue
                    trial = cur | {k2}
                    plan2 = self._plan_for(self.init, trial, lam, time_limit=0.3, reorder=REORDER_START)
                    if plan2 is None:
                        continue
                    r2 = self._rate(plan2)
                    if r2 > cur_rate + 1e-9 and (best is None or r2 > best[0]):
                        best = (r2, trial, plan2)
                if best is None:
                    break
                cur_rate, cur = best[0], best[1]
                cands.append((cur, best[2], lam))
        self._strategies = cands
        self._compute_V0()

    def _compute_V0(self):
        H = self.H
        V0 = np.zeros(H + 1)
        choice = [None] * (H + 1)
        info = []
        for idx, (targets, plan, _) in enumerate(self._strategies):
            R, Dd, G = self._dists(plan["ps"], plan["pd"], plan["rw"], H)
            info.append((np.cumsum(R), Dd, G, 0 if plan["goal"] else 5))
        for T in range(1, H + 1):
            best, best_i = 0.0, None
            for idx, (cumR, Dd, G, e) in enumerate(info):
                v = cumR[T]
                # tau = 1..T: Dd[tau] * V0[T - tau - 5] and G[tau] * V0[T - tau - e]
                m = T - 1 - 5
                if m >= 0:
                    v += float(np.dot(Dd[1:m + 2], V0[m::-1]))
                m = T - 1 - e
                if m >= 0:
                    v += float(np.dot(G[1:m + 2], V0[m::-1]))
                if v > best + 1e-12:
                    best, best_i = v, idx
            V0[T] = best
            choice[T] = best_i
        self._V0 = V0
        self._round_choice = choice

    # ------------------------------------------------------------------ the exact policy (small problems)

    def _exact_estimate(self):
        """An upper bound on the number of states the exact policy covers: every truck anywhere, alive or
        not; every package at its start, at a hub, in a truck that can carry it, or delivered."""
        est = 1
        for _ in range(self.nT):
            est *= 2 * (self.n + self.nF)
        hubs = {l for l in range(self.n) if self.hub[l]}
        for k in range(self.nP):
            spots = ({self.pstart[k]} | hubs) - {self.dest[k]}
            est *= len(spots) + sum(1 for i in range(self.nT) if self.cap[i] >= self.w[k]) + 1
        for j in range(self.nF):
            est *= len(self.fports[j])
        return est

    def _build_exact(self, deadline):
        """For a small problem, the optimal policy: a finite-horizon DP over every state that can be reached
        from the initial state, with the rules and probabilities of the PDF (an UNLOAD only at the
        destination or at a hub). Sets self._xact, or leaves it None when the problem is too big or the
        deadline passes. A state is coded as one integer, digit by digit (trucks, packages, ferries)."""
        n, nT, nF, nP = self.n, self.nT, self.nF, self.nP
        if nT == 0 or self._exact_estimate() > EXACT_ESTIMATE:
            return
        TR, PR, DELIV = 2 * (n + nF), n + nT + 1, n + nT
        fports = self.fports
        mult, m = [], 1
        for r in [TR] * nT + [PR] * nP + [len(ps) for ps in fports]:
            mult.append(m)
            m *= r
        layout = {"tm": mult[:nT], "pm": mult[nT:nT + nP], "fm": mult[nT + nP:], "deliv": DELIV,
                  "fidx": [{q: x for x, q in enumerate(ps)} for ps in fports]}
        tm, pm, fm, fidx = layout["tm"], layout["pm"], layout["fm"], layout["fidx"]
        tids, fids, pids = self.tids, self.fids, self.pids
        cap, w, dest, ts, td, fp, fcap = self.cap, self.w, self.dest, self.ts, self.td, self.fp, self.fcap
        nb, hub, rmean, goal, ferries_at = self.nb, self.hub, self.rmean, self.goal, self.ferries_at
        init_code = self._exact_code(self.init, layout)
        index = {init_code: 0}
        order = [init_code]
        names, name_id = [], {}
        pair_state, pair_act = array("i"), array("i")
        tr_pair, tr_next, tr_prob, tr_rew = array("i"), array("i"), array("d"), array("d")
        npairs = 0
        head = 0
        while head < len(order):
            if (head & 1023) == 0 and time.monotonic() > deadline:
                return
            code = order[head]
            s_idx = head
            head += 1
            x = code
            tpos, alive = [0] * nT, [0] * nT
            for i in range(nT):
                x, d = divmod(x, TR)
                tpos[i], alive[i] = d >> 1, d & 1
            ppos = [0] * nP
            for k in range(nP):
                x, ppos[k] = divmod(x, PR)
            fpi = [0] * nF
            for j in range(nF):
                x, fpi[j] = divmod(x, len(fports[j]))
            fport = [fports[j][fpi[j]] for j in range(nF)]
            load, fcnt, left = [0] * nT, [0] * nF, 0
            for k in range(nP):
                pk = ppos[k]
                if pk != DELIV:
                    left += 1
                    if pk >= n:
                        load[pk - n] += w[k]
            for i in range(nT):
                if tpos[i] >= n:
                    fcnt[tpos[i] - n] += 1
            pairs = []          # (action, ((probability, reward, next code), ...)); failure = nothing changes
            for i in range(nT):
                if not alive[i]:
                    continue
                l, s, d, t_ = tpos[i], ts[i], td[i], tids[i]
                if l < n:
                    ok = (1.0 - d) * s
                    for m2 in nb[l]:
                        pairs.append((f"DRIVE{{{t_},{l},{m2}}}",
                                      ((ok, 0.0, code + 2 * (m2 - l) * tm[i]), (d, 0.0, code - tm[i]))))
                    for j in ferries_at[l]:
                        if fport[j] == l and fcnt[j] < fcap[j]:
                            pairs.append((f"BOARD{{{t_},{fids[j]}}}",
                                          ((ok, 0.0, code + 2 * (n + j - l) * tm[i]), (d, 0.0, code - tm[i]))))
                    for k in range(nP):
                        pk = ppos[k]
                        if pk == l:
                            if load[i] + w[k] <= cap[i]:
                                pairs.append((f"LOAD{{{pids[k]},{t_}}}", ((s, 0.0, code + (n + i - l) * pm[k]),)))
                        elif pk == n + i:
                            if l == dest[k]:
                                if left == 1:
                                    out = (s, rmean[k] + goal, init_code)
                                else:
                                    out = (s, rmean[k], code + (DELIV - pk) * pm[k])
                                pairs.append((f"UNLOAD{{{pids[k]},{t_}}}", (out,)))
                            elif hub[l]:
                                pairs.append((f"UNLOAD{{{pids[k]},{t_}}}", ((s, 0.0, code + (l - pk) * pm[k]),)))
                        elif n <= pk < DELIV:
                            dd = pk - n
                            if not alive[dd] and tpos[dd] == l and load[i] + w[k] <= cap[i]:
                                pairs.append((f"RESCUE{{{pids[k]},{tids[dd]},{t_}}}",
                                              ((s, 0.0, code + (n + i - pk) * pm[k]),)))
                else:
                    j = l - n
                    pairs.append((f"DISEMBARK{{{t_},{fids[j]}}}", ((s, 0.0, code + 2 * (fport[j] - l) * tm[i]),)))
            for j in range(nF):
                l1 = fport[j]
                for q in fports[j]:
                    if q == l1:
                        continue
                    outs = [(fp[j], 0.0, code + (fidx[j][q] - fpi[j]) * fm[j])]
                    drift = sorted({l1} | (set(fports[j]) - {q}))
                    for o in drift:
                        outs.append(((1.0 - fp[j]) / len(drift), 0.0, code + (fidx[j][o] - fpi[j]) * fm[j]))
                    pairs.append((f"SAIL{{{fids[j]},{l1},{q}}}", tuple(outs)))
            for name, outs in pairs:
                a = name_id.get(name)
                if a is None:
                    a = name_id[name] = len(names)
                    names.append(name)
                pair_state.append(s_idx)
                pair_act.append(a)
                for prob, rew, nxt in outs:
                    if prob <= 0.0:
                        continue
                    ni = index.get(nxt)
                    if ni is None:
                        ni = index[nxt] = len(order)
                        order.append(nxt)
                    tr_pair.append(npairs)
                    tr_next.append(ni)
                    tr_prob.append(prob)
                    tr_rew.append(rew)
                npairs += 1
            if len(order) > EXACT_MAX_STATES:
                return
        N, P = len(order), npairs
        if P == 0:
            return
        del order
        dtype = np.uint8 if len(names) < 255 else np.uint16
        reset_id = int(np.iinfo(dtype).max)
        K = min(self.H, EXACT_TABLE_BYTES // (N * np.dtype(dtype).itemsize) - 1)
        if K < 1:
            return
        pair_state = np.frombuffer(pair_state, dtype=np.int32).astype(np.int64)
        pair_act = np.frombuffer(pair_act, dtype=np.int32).astype(dtype)
        tr_pair = np.frombuffer(tr_pair, dtype=np.int32).astype(np.int64)
        tr_next = np.frombuffer(tr_next, dtype=np.int32).astype(np.int64)
        tr_prob = np.frombuffer(tr_prob, dtype=np.float64)
        tr_rew = np.frombuffer(tr_rew, dtype=np.float64)
        stay = 1.0 - np.bincount(tr_pair, weights=tr_prob, minlength=P)
        exp_rew = np.bincount(tr_pair, weights=tr_prob * tr_rew, minlength=P)
        with_pairs = np.unique(pair_state)                  # pairs are stored state by state
        starts = np.searchsorted(pair_state, with_pairs)
        table = np.empty((K + 1, N), dtype=dtype)
        table[0] = reset_id
        V = np.zeros(N)
        vinit = [0.0]
        for t in range(1, K + 1):
            if time.monotonic() > deadline:
                return
            q = exp_rew + stay * V[pair_state] + np.bincount(tr_pair, weights=tr_prob * V[tr_next], minlength=P)
            best = np.full(N, -INF)
            best[with_pairs] = np.maximum.reduceat(q, starts)
            reset = vinit[t - 5] if t >= 5 else 0.0          # RESET: back to the start, 5 steps
            top = np.flatnonzero(q >= best[pair_state] - 1e-9)
            st = pair_state[top]
            first = top[np.concatenate(([True], st[1:] != st[:-1]))]
            row = np.full(N, reset_id, dtype=dtype)
            row[pair_state[first]] = pair_act[first]
            row[reset > best + 1e-9] = reset_id
            table[t] = row
            V = np.maximum(best, reset)
            vinit.append(float(V[0]))
        layout.update(index=index, table=table, K=K, names=names, reset=reset_id, value=vinit[K])
        self._xact = layout

    def _exact_code(self, state, layout=None):
        """The integer code of an engine state in the exact policy's table."""
        x = layout if layout is not None else self._xact
        tpos, fpos, ppos, alive = self._internal(state)
        code = 0
        for i in range(self.nT):
            code += (2 * tpos[i] + (1 if alive[i] else 0)) * x["tm"][i]
        for k in range(self.nP):
            code += (ppos[k] if ppos[k] >= 0 else x["deliv"]) * x["pm"][k]
        for j in range(self.nF):
            code += x["fidx"][j][fpos[j]] * x["fm"][j]
        return code

    def _exact_action(self, state, T):
        """The action of the exact policy with T steps left, or None if the state is not in its table."""
        x = self._xact
        s = x["index"].get(self._exact_code(state))
        if s is None or T <= 0:
            return None
        a = int(x["table"][min(T, x["K"]), s])
        return RESET if a == x["reset"] else x["names"][a]

    # ------------------------------------------------------------------ acting

    def choose_next_action(self, state):
        """Return one legal action string, for example "DRIVE{10,1,2}" or "RESET"."""
        if self._broken:
            return RESET
        try:
            action = self._decide(state)
        except Exception:
            _report("choosing an action failed")
            action = None
        try:
            legal = action is not None and self._is_legal(state, action)
        except Exception:
            _report("the legality check failed")
            legal = False
        if not legal:
            if _DEBUG and action is not None:
                print(f"[ex2 debug] refused an illegal action {action!r} in {state}", file=sys.stderr)
            self._plan = None
            self._issued = False
            action = RESET
        return action

    def _steps_left(self):
        try:
            return int(self.game.get_steps_left())
        except Exception:
            return self.H

    def _set_plan(self, plan, targets, state):
        self._plan = plan["actions"]
        self._plan_states = plan["states"]
        self._plan_info = plan
        self._targets = targets
        self._pos = 0
        self._exp_now = state
        self._issued = False

    def _sync(self, state):
        """Follow the plan: a success moves on, a failure keeps the action, anything else drops the plan."""
        if self._plan is None:
            return
        if self._issued:
            self._issued = False
            if state == self._plan_states[self._pos]:
                self._pos += 1
                self._exp_now = state
                return
            if state == self._exp_now:
                return
            self._plan = None
            return
        if state != self._exp_now:
            self._plan = None

    def _decide(self, state):
        T = self._steps_left()
        if self._xact is not None:
            try:
                action = self._exact_action(state, T)
            except Exception:
                _report("the exact policy failed")
                action = None
            if action is not None and self._is_legal(state, action):
                return action
            self._xact = None            # off its table: the planner takes over for the rest of the run
        self._sync(state)
        if self._plan is not None and self._pos >= len(self._plan):
            finished_goal = self._plan_info["goal"]
            self._plan = None
            if not finished_goal and state != self.init:
                return self._after_subset(state, T)
        if self._plan is None:
            if state == self.init:
                action = self._start_round(state, T)
            else:
                action = self._replan(state, T)
            if action is not None:
                return action
        if self._plan is None:
            return RESET
        # with the end of the horizon near, check that going on is still better than RESET
        if time.monotonic() < self._hard and self._check_due(T):
            if self._value(self._plan_info, self._pos, T) + 1e-9 < self._V0[max(0, T - 5)]:
                self._plan = None
                return RESET
        action = self._plan[self._pos]
        if not self._is_legal(state, action):
            self._plan = None
            action = self._replan(state, T)
            if action is not None:
                return action
            if self._plan is None:
                return RESET
            action = self._plan[self._pos]
        self._issued = True
        return action

    def _check_due(self, T):
        remaining = len(self._plan) - self._pos
        return T <= 3 * remaining + 15

    def _start_round(self, state, T):
        choice = self._round_choice[T] if 0 <= T < len(self._round_choice) else None
        if choice is None:
            return RESET
        targets, plan, self._lam = self._strategies[choice]
        self._set_plan(plan, targets, state)
        return None

    def _after_subset(self, state, T):
        """A plan that delivered only some packages is done: RESET, or go on if that is worth more."""
        if time.monotonic() < self._hard:
            best = self._best_continuation(state, T, after_subset=True)
            if best is not None:
                return None
        return RESET

    def _replan(self, state, T):
        """The state is not what the plan expected (a death, a drift, ...): choose again."""
        if time.monotonic() >= self._hard:
            return RESET
        best = self._best_continuation(state, T, after_subset=False)
        if best is None:
            return RESET
        return None

    def _best_continuation(self, state, T, after_subset):
        """Compare RESET with plans that go on from this state; set the best plan, or return None for RESET."""
        reset_value = self._V0[max(0, T - 5)] if T > 5 else 0.0
        tpos, fpos, ppos, alive = self._internal(state)
        present = frozenset(k for k in range(self.nP) if ppos[k] != -1)
        main = []
        if not after_subset and self._targets is not None:
            main.append(frozenset(self._targets) & present)
        if after_subset and len(present) <= 3:
            main.append(present)
        singles = [frozenset([k]) for k in sorted(present)]
        seen = set()
        best_v, best = reset_value, None
        found_main = False
        for group in (main, singles):
            if group is singles and found_main and not (T < 40 or after_subset):
                break           # far from the end, the main plan only competes with RESET
            for targets in group:
                if not targets or targets in seen:
                    continue
                seen.add(targets)
                if time.monotonic() >= self._hard:
                    break
                limit = (0.5 if group is main else 0.15) if time.monotonic() < self._soft else 0.05
                plan = self._plan_for(state, targets, self._lam, time_limit=limit, node_limit=20000,
                                      reorder=REORDER_REPLAN)
                if plan is None or not plan["actions"]:
                    continue
                if group is main:
                    found_main = True
                v = self._value(plan, 0, T)
                if v > best_v + 1e-9:
                    best_v, best = v, (targets, plan)
        if best is None:
            return None
        self._set_plan(best[1], best[0], state)
        return best
