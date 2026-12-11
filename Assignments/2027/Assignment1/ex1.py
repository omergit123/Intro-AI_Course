import heapq

import ex1_check
import search

id = ["212752125"]

# Use of AI tools:
# I used Github-copilot for an initial implementation of "__init__", "successor", "h_astar" and "goal_test" methods.
# I used Gemini for reviewing the code and for suggestions on how to improve.
# I used Claude (Anthropic) to rewrite the state representation, the successor pruning and the heuristic,
# and to test the heuristic for admissibility against brute-force optimal costs on small random problems.
# In addition, I made my own changes to the code.

INF = float("inf")
CACHE_LIMIT = 1500000       # entries per cache; a full cache is emptied, so memory stays bounded


def _ceil_div(a, b):
    return -(-a // b)


def _whole(x):
    """True for a whole number >= 0 (3, 3.0, a numpy int), False for anything else."""
    try:
        return x >= 0 and x == int(x)
    except (TypeError, ValueError, OverflowError):
        return False


def _all_pairs(node_count, edges):
    """Dijkstra from every node. edges: directed (source, target, cost) with cost >= 0."""
    graph = [[] for _ in range(node_count)]
    for source, target, cost in edges:
        graph[source].append((target, cost))
    table = []
    for start in range(node_count):
        dist = [INF] * node_count
        dist[start] = 0
        pending = [(0, start)]
        while pending:
            d, node = heapq.heappop(pending)
            if d > dist[node]:
                continue
            for target, cost in graph[node]:
                nd = d + cost
                if nd < dist[target]:
                    dist[target] = nd
                    heapq.heappush(pending, (nd, target))
        table.append(dist)
    return table


class _State:
    """A search state. `s` is the tuple described in LogisticsProblem. The state is hashed and
    compared by a key: `s` itself, or, when some trucks / ferries / packages are interchangeable, a
    canonical key, so states that differ only by swapping such objects are one state (while `s`
    keeps the real IDs, so the actions generated from it are legal). The key is computed only when
    the search first hashes the state. `parent` is the tuple of the state it was generated from,
    not part of the key: the successor function uses it not to generate that state again."""
    __slots__ = ("s", "parent", "_canon", "_key", "_hash")

    def __init__(self, s, parent, canon):
        self.s = s
        self.parent = parent
        self._canon = canon
        self._key = None

    def key(self):
        if self._key is None:
            self._key = self._canon(self.s) if self._canon else self.s
            self._hash = hash(self._key)
        return self._key

    def __hash__(self):
        if self._key is None:
            self.key()
        return self._hash

    def __eq__(self, other):
        return self.key() == other.key()

    def __repr__(self):
        return repr(self.s)


class LogisticsProblem(search.Problem):
    """This class implements a logistics problem.

    A state (wrapped in _State) is a flat tuple of ints:
      s[i]          truck i:   its location, or n + j while aboard ferry j
      s[T + j]      ferry j:   the port where it is docked
      s[T + F + k]  package k: its location, or n + i while inside truck i
    where n is the number of locations and trucks / ferries / packages are indexed by sorted ID."""

    def __init__(self, initial):
        n = initial["Locations"]
        self.n = n
        trucks = sorted(initial["Trucks"])
        ferries = sorted(initial["Ferries"])
        packages = sorted(initial["Packages"])
        self.truck_ids, self.ferry_ids, self.package_ids = trucks, ferries, packages
        T, F, P = len(trucks), len(ferries), len(packages)
        self.T, self.F, self.P, self.TF = T, F, P, T + F

        self.cap = tuple(initial["Trucks"][t][1] for t in trucks)
        self.ferry_cap = tuple(initial["Ferries"][f][2] for f in ferries)
        self.weight = tuple(initial["Packages"][p][1] for p in packages)
        self.dest = tuple(initial["Packages"][p][2] for p in packages)
        # The heuristic's bounds take weights and capacities to be whole numbers >= 0, as in the PDF
        # (kept as int). For any other numbers h only counts the LOAD / UNLOAD actions still needed,
        # which is admissible whatever the numbers are.
        self.plain = not all(_whole(x) for x in self.cap + self.ferry_cap + self.weight)
        if not self.plain:
            self.cap, self.ferry_cap, self.weight = (tuple(map(int, xs))
                                                     for xs in (self.cap, self.ferry_cap, self.weight))
        served = [set(initial["Ferries"][f][1]) for f in ferries]
        ferry_start = [initial["Ferries"][f][0] for f in ferries]

        # A truck lighter than every package can never load anything, so it never needs to act.
        lightest = min(self.weight, default=0)
        self.active_trucks = tuple(i for i in range(T) if self.cap[i] >= lightest)
        # at least 1, so no bound divides by 0 (a larger divisor only makes a lower bound weaker)
        self.max_cap = max(1, max((self.cap[i] for i in self.active_trucks), default=1))
        # the trucks that can carry package k at all
        self.carriers = tuple(
            tuple(i for i in self.active_trucks if self.cap[i] >= self.weight[k]) for k in range(P))
        self.max_count = 1                      # the most packages one truck can hold at once
        for i in self.active_trucks:
            room, count = self.cap[i], 0
            for w in sorted(self.weight):
                if w > room:
                    break
                room -= w
                count += 1
            self.max_count = max(self.max_count, count)

        neighbors = [set() for _ in range(n)]
        for a, b in initial["Roads"]:
            if a != b:
                neighbors[a].add(b)
                neighbors[b].add(a)
        # for the graphs only: a ferry can also be at its starting port (adding it only lowers bounds)
        ports = [served[j] | {ferry_start[j]} for j in range(F)]

        # ---- Dead locations: repeatedly remove a location that holds nothing (no truck / package
        # start, no goal) and has at most one way in or out. A visit to it is a detour that can be cut
        # from any plan (do its loads / unloads at the neighbor instead), so no optimal plan needs it.
        interesting = {initial["Trucks"][t][0] for t in trucks}
        interesting.update(initial["Packages"][p][0] for p in packages)
        interesting.update(self.dest)
        live = [True] * n
        changed = True
        while changed:
            changed = False
            for x in range(n):
                if not live[x] or x in interesting:
                    continue
                degree = sum(1 for y in neighbors[x] if live[y])
                degree += sum(1 for j in range(F)
                              if x in ports[j] and any(live[q] for q in ports[j] if q != x))
                if degree <= 1:
                    live[x] = False
                    changed = True
        self.adj = tuple(tuple(sorted(y for y in neighbors[x] if live[y])) if live[x] else ()
                         for x in range(n))
        live_ports = [sorted(p for p in ports[j] if live[p]) for j in range(F)]
        self.useful_ferries = tuple(j for j in range(F) if len(live_ports[j]) >= 2)
        self.sail_targets = tuple(
            tuple(sorted(p for p in served[j] if live[p])) if j in self.useful_ferries else ()
            for j in range(F))
        self.boardable = tuple(tuple(j for j in self.useful_ferries if x in ports[j]) for x in range(n))

        # ---- Key locations: road junctions and dead ends, ports, and the places where a truck or a
        # package starts or a package must go. The other locations form chains between key ones.
        # (a) Some optimal plan loads and unloads only at key locations: shift all the loads / unloads
        #     inside one chain together along it; each truck's driving is then a sum of concave
        #     functions of the shift, so an end of the range is no worse, and there one more of them
        #     sits on a key location. Repeat.
        # (b) In such a plan a truck inside a chain only passes through it, and its drives commute
        #     with every other agent's actions, so they can be made consecutive.
        # So: UNLOAD only at key locations, and while a truck is inside a chain, only it drives.
        self.key = tuple(live[x] and (len(self.adj[x]) != 2 or x in interesting
                                      or any(x in live_ports[j] for j in self.useful_ferries))
                         for x in range(n))

        # ---- Parts of the map with no road or ferry between them never interact, so some optimal
        # plan finishes one part before it acts in the next: only the first unfinished part acts.
        part = list(range(n))

        def root(x):
            while part[x] != x:
                part[x] = part[part[x]]
                x = part[x]
            return x

        for a in range(n):
            for b in self.adj[a]:
                part[root(a)] = root(b)
        for j in self.useful_ferries:
            for p in live_ports[j][1:]:
                part[root(p)] = root(live_ports[j][0])
        self.part = tuple(root(x) for x in range(n))
        self.ferry_part = tuple(self.part[live_ports[j][0]] if live_ports[j] else -1 for j in range(F))

        # ---- Ferry trips. Some optimal plan boards trucks onto a ferry right before it sails (a BOARD
        # commutes with every action not on that ferry, and with a DISEMBARK from it, which only frees
        # room) and lets them off right after it arrives (the same way). On a ferry that holds one
        # truck, or that has only two ports, a truck rides exactly one SAIL (riding P->Q->R can be
        # P->R, and riding on a two-port ferry only brings the truck back). So on such a ferry, while
        # any truck is aboard, only that ferry's BOARD / SAIL / DISEMBARK come next.
        self.one_trip = tuple(j in self.useful_ferries and (self.ferry_cap[j] == 1 or len(live_ports[j]) == 2)
                              for j in range(F))
        self.split = len({self.part[initial["Packages"][p][0]] for p in packages}) > 1

        # The heuristic must be admissible in every state, also in states this successor function
        # never creates (e.g. a truck on a dead location), so its graphs use every road and ferry.
        roads = [(a, b) for a in range(n) for b in neighbors[a] if b > a]
        ferry_ports = [sorted(ports[j]) for j in range(F)]
        sailing = tuple(j for j in range(F) if len(ferry_ports[j]) >= 2)
        self.max_ferry_cap = max(1, max((self.ferry_cap[j] for j in sailing), default=1))

        # ---- Symmetry: trucks of the same capacity, ferries with the same ports and capacity, and
        # packages with the same weight and goal are interchangeable.
        def type_ids(signatures):
            ids = {}
            return tuple(ids.setdefault(sig, len(ids)) for sig in signatures)

        self.ttype = type_ids(self.cap)
        self.ftype = type_ids((tuple(sorted(served[j])), self.ferry_cap[j]) for j in range(F))
        self.ptype = type_ids(zip(self.weight, self.dest))
        self.truck_symmetry = len(set(self.ttype)) < T
        self.ferry_symmetry = len(set(self.ftype)) < F
        package_symmetry = len(set(self.ptype)) < P
        if self.truck_symmetry or self.ferry_symmetry:
            canon = self._canon_general
        elif package_symmetry:
            groups = {}
            for k in range(P):
                groups.setdefault(self.ptype[k], []).append(self.TF + k)
            self._package_groups = tuple(tuple(g) for g in groups.values() if len(g) > 1)
            canon = self._canon_packages
        else:
            canon = None
        if canon:
            keys = {}

            def cached_canon(s):
                key = keys.get(s)
                if key is None:
                    if len(keys) >= CACHE_LIMIT:
                        keys.clear()
                    key = keys[s] = canon(s)
                return key

            self._canon = cached_canon
        else:
            self._canon = None

        # ---- Road bridges: road edges whose removal (keeping the ferries) disconnects the map.
        # Every truck crossing of a bridge is a DRIVE on that very road.
        graph = [[] for _ in range(n + F)]     # node n + j stands for ferry j
        edge_list = []
        for a, b in roads:
            graph[a].append((b, len(edge_list)))
            graph[b].append((a, len(edge_list)))
            edge_list.append((a, b))
        for j in sailing:
            for p in ferry_ports[j]:
                graph[p].append((n + j, len(edge_list)))
                graph[n + j].append((p, len(edge_list)))
                edge_list.append(None)
        tin = [-1] * (n + F)
        tout = [0] * (n + F)
        low = [0] * (n + F)
        bridge_children = {}                   # road index -> the DFS child below the bridge
        clock = 0
        for root in range(n + F):
            if tin[root] != -1 or not graph[root]:
                continue
            tin[root] = low[root] = clock
            clock += 1
            stack = [(root, -1, iter(graph[root]))]
            while stack:
                node, parent_edge, it = stack[-1]
                for nxt, edge in it:
                    if edge == parent_edge:
                        continue
                    if tin[nxt] == -1:
                        tin[nxt] = low[nxt] = clock
                        clock += 1
                        stack.append((nxt, edge, iter(graph[nxt])))
                        break
                    low[node] = min(low[node], tin[nxt])
                else:
                    stack.pop()
                    tout[node] = clock
                    if stack:
                        parent = stack[-1][0]
                        low[parent] = min(low[parent], low[node])
                        if low[node] > tin[parent] and edge_list[parent_edge] is not None:
                            bridge_children[parent_edge] = node
        bridge_road = set()
        far_side = [[] for _ in range(n)]      # bridges that have this location on their far side
        for b, (edge, child) in enumerate(sorted(bridge_children.items())):
            bridge_road.add(frozenset(edge_list[edge]))
            for x in range(n):
                if tin[child] <= tin[x] < tout[child]:
                    far_side[x].append(b)
        self.n_bridges = len(bridge_children)
        self.far_side = tuple(tuple(f) for f in far_side)
        self.far_mask = tuple(sum(1 << b for b in f) for f in far_side)
        self._bridge_paths = {}

        # ---- Distance tables on a graph of locations plus "aboard ferry j at port p" nodes.
        aboard = [[-1] * n for _ in range(F)]
        nodes = n
        for j in sailing:
            for p in ferry_ports[j]:
                aboard[j][p] = nodes
                nodes += 1
        self.aboard_node = aboard

        def tables(road_cost, board, sail, disembark):
            edges = []
            for a, b in roads:
                c = road_cost(a, b)
                edges += [(a, b, c), (b, a, c)]
            for j in sailing:
                for p in ferry_ports[j]:
                    edges += [(p, aboard[j][p], board), (aboard[j][p], p, disembark)]
                    edges += [(aboard[j][p], aboard[j][q], sail) for q in ferry_ports[j] if q != p]
            return _all_pairs(nodes, edges)

        def off_bridge(a, b):
            return 0 if frozenset((a, b)) in bridge_road else 1

        self.dist_move = tables(lambda a, b: 1, 1, 3, 1)       # all movement actions
        self.dist_off_bridge = tables(off_bridge, 1, 3, 1)     # all movement except bridge drives
        self.dist_drive = tables(off_bridge, 0, 0, 0)          # non-bridge drives only
        self.dist_ferry = tables(lambda a, b: 0, 1, 3, 1)      # boards, sails, disembarks only

        # ---- Islands (road components) and how many ferry hops separate them. One ferry links all
        # the islands of its ports, so any single SAIL, and any single trip aboard one ferry (BOARD
        # ... DISEMBARK), brings a package at most one hop closer to its goal.
        def components(removed):
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b in roads:
                parent[find(a)] = find(b)
            for j in sailing:
                if j not in removed:
                    for p in ferry_ports[j][1:]:
                        parent[find(p)] = find(ferry_ports[j][0])
            names = {}
            return tuple(names.setdefault(find(x), len(names)) for x in range(n))

        island = components(set(sailing))
        self.island = island
        island_count = max(island, default=-1) + 1
        island_links = [set() for _ in range(island_count)]
        for j in sailing:
            linked = {island[p] for p in ferry_ports[j]}
            for i1 in linked:
                island_links[i1] |= linked - {i1}
        hops = []
        for start in range(island_count):
            dist = [INF] * island_count
            dist[start] = 0
            frontier = [start]
            while frontier:
                nxt = []
                for a in frontier:
                    for b in island_links[a]:
                        if dist[b] == INF:
                            dist[b] = dist[a] + 1
                            nxt.append(b)
                frontier = nxt
            hops.append(dist)
        self.hops = tuple(tuple(hops[island[x]][island[y]] for y in range(n)) for x in range(n))

        # ---- Ferry cuts. For a set G of ferries, the map without G falls into components; any
        # package that must change component crosses on a ferry of G. We use three ways of splitting
        # the ferries into disjoint sets (each ferry alone, ferries with identical ports together, all
        # ferries together); the actions of disjoint sets are different, so their bounds add up.
        by_ports = {}
        for j in sailing:
            by_ports.setdefault(tuple(ferry_ports[j]), []).append(j)
        partitions = {tuple((j,) for j in sailing), tuple(tuple(g) for g in by_ports.values())}
        if sailing:
            partitions.add((sailing,))
        self.ferry_partitions = []
        for partition in sorted(partitions):
            groups = []
            for group in partition:
                comp = components(set(group))
                if all(len({comp[p] for p in ferry_ports[j]}) == 1 for j in group):
                    continue                    # these ferries never cross between components
                groups.append((frozenset(group), group, comp, max(1, max(self.ferry_cap[j] for j in group)),
                               max(comp) + 1))
            if groups:
                self.ferry_partitions.append(tuple(groups))

        self._h_cache = {}
        self._bridge_cache = {}     # bridge bound by (truck locations, package positions)
        self._cut_cache = {}        # ferry-cut bound by islands of trucks / ferries / packages
        start = [initial["Trucks"][t][0] for t in trucks]
        start += ferry_start
        start += [initial["Packages"][p][0] for p in packages]
        search.Problem.__init__(self, _State(tuple(start), None, self._canon))

    # ------------------------------------------------------------------ states

    def _canon_packages(self, s):
        """Only packages are interchangeable: sort the positions inside each group of them."""
        key = list(s)
        for group in self._package_groups:
            for index, value in zip(group, sorted(s[i] for i in group)):
                key[index] = value
        return tuple(key)

    def _canon_general(self, s):
        """A key that is the same exactly for states equal up to swapping interchangeable objects:
        each standing truck by (type, location, types of its cargo), each ferry by (type, port, the
        trucks aboard), each lying package by (type, location)."""
        n, T, TF = self.n, self.T, self.TF
        ptype = self.ptype
        cargo = [[] for _ in range(T)]
        lying = []
        for k in range(self.P):
            v = s[TF + k]
            if v < n:
                lying.append((ptype[k], v))
            else:
                cargo[v - n].append(ptype[k])
        standing = []
        aboard = [[] for _ in range(self.F)]
        for i in range(T):
            c = tuple(sorted(cargo[i]))
            if s[i] < n:
                standing.append((self.ttype[i], s[i], c))
            else:
                aboard[s[i] - n].append((self.ttype[i], c))
        ferries = sorted((self.ftype[j], s[T + j], tuple(sorted(aboard[j]))) for j in range(self.F))
        lying.sort()
        standing.sort()
        return tuple(standing), tuple(ferries), tuple(lying)

    def path_cost(self, c, state1, action, state2):
        """ Do not change this. Returns the cost of reaching state2 from state1 via action,
        given cost c to reach state1: SAIL costs 3, every other action costs 1"""
        return c + (3 if action.startswith("SAIL") else 1)

    # ------------------------------------------------------------------ successor

    def successor(self, state):
        """ Generates the successor states returns [(action, achieved_states, ...)]

        Pruning (none of it removes every optimal plan):
          * a truck standing at the goal of a package it carries: only that UNLOAD is generated
            (any plan can be changed to unload it now and never touch it again, at no extra cost);
          * a package lying at its goal is never loaded again (same argument);
          * dead locations (see __init__) are never entered;
          * UNLOAD only at key locations, and a truck inside a chain only drives on (see __init__);
          * only the first part of the map with undelivered packages acts (see __init__);
          * ferry trips (see __init__): while a truck is aboard a one-truck or two-port ferry, only
            that ferry acts; an empty ferry only sails to a port where a truck stands;
          * trucks that cannot carry any package never act;
          * of several interchangeable trucks / ferries / packages in the same situation, only one acts
            (the other choices lead to the same state up to the symmetry).
        These rules fit together: the plan built in __init__ (a) / (b) can also unload each package
        as soon as its truck reaches its goal, and a truck only reaches a goal (a key location) at
        the end of a chain or by DISEMBARK."""
        s = state.s
        n, T, TF = self.n, self.T, self.TF
        tid, fid, pid = self.truck_ids, self.ferry_ids, self.package_ids
        weight, goal, ptype = self.weight, self.dest, self.ptype
        children = self._children(s, n, T, TF, tid, fid, pid, weight, goal, ptype)
        # Going straight back to the parent state is never useful: the search already expanded it
        # with a smaller cost.
        back, canon = state.parent, self._canon
        return [(action, _State(t, s, canon)) for action, t in children if t != back]

    def _children(self, s, n, T, TF, tid, fid, pid, weight, goal, ptype):
        """The (action, next tuple) pairs of `successor`, before dropping the parent."""
        load = [0] * T
        cargo = [[] for _ in range(T)]
        lying_at = {}
        for k in range(self.P):
            v = s[TF + k]
            if v >= n:
                load[v - n] += weight[k]
                cargo[v - n].append(k)
            elif v != goal[k]:
                lying_at.setdefault(v, []).append(k)

        for i in range(T):
            location = s[i]
            if location < n:
                for k in cargo[i]:
                    if goal[k] == location:
                        index = TF + k
                        return [(f"UNLOAD{{{pid[k]},{tid[i]}}}", s[:index] + (location,) + s[index + 1:])]

        key = self.key
        for i in self.active_trucks:
            location = s[i]
            if location < n and not key[location]:
                truck = tid[i]
                return [(f"DRIVE{{{truck},{location},{target}}}", s[:i] + (target,) + s[i + 1:])
                        for target in self.adj[location]]

        trucks, ferries = self.active_trucks, self.useful_ferries
        if self.split:
            part = self.part
            current = min((part[v if v < n else (s[v - n] if s[v - n] < n else s[T + s[v - n] - n])]
                           for v, g in zip(s[TF:], goal) if v != g), default=-1)
            trucks = [i for i in trucks if part[s[i] if s[i] < n else s[T + s[i] - n]] == current]
            ferries = [j for j in ferries if self.ferry_part[j] == current]

        aboard = [[] for _ in range(self.F)]
        for i in range(T):
            if s[i] >= n:
                aboard[s[i] - n].append(i)
        for j in range(self.F):
            if aboard[j] and self.one_trip[j]:
                port = s[T + j]
                ferry = fid[j]
                result = [(f"DISEMBARK{{{tid[i]},{ferry}}}", s[:i] + (port,) + s[i + 1:]) for i in aboard[j]]
                if len(aboard[j]) < self.ferry_cap[j]:
                    result += [(f"BOARD{{{tid[i]},{ferry}}}", s[:i] + (n + j,) + s[i + 1:])
                               for i in self.active_trucks if s[i] == port]
                index = T + j
                result += [(f"SAIL{{{ferry},{port},{target}}}", s[:index] + (target,) + s[index + 1:])
                           for target in self.sail_targets[j] if target != port]
                return result
        symmetric = self.truck_symmetry or self.ferry_symmetry
        if symmetric:
            truck_sig = [(self.ttype[i], tuple(sorted(ptype[k] for k in cargo[i]))) for i in range(T)]
            ferry_sig = [(self.ftype[j], s[T + j], tuple(sorted(truck_sig[i] for i in aboard[j])))
                         for j in range(self.F)]
            seen_trucks = set()

        result = []
        for i in trucks:
            location = s[i]
            if symmetric:
                sig = (location, truck_sig[i])
                if sig in seen_trucks:
                    continue
                seen_trucks.add(sig)
            truck = tid[i]
            if location >= n:
                j = location - n
                result.append((f"DISEMBARK{{{truck},{fid[j]}}}", s[:i] + (s[T + j],) + s[i + 1:]))
                continue
            head, tail = s[:i], s[i + 1:]
            for target in self.adj[location]:
                result.append((f"DRIVE{{{truck},{location},{target}}}", head + (target,) + tail))
            here = lying_at.get(location)
            if here:
                room = self.cap[i] - load[i]
                done = set()
                for k in here:
                    if weight[k] <= room and ptype[k] not in done:
                        done.add(ptype[k])
                        index = TF + k
                        result.append((f"LOAD{{{pid[k]},{truck}}}", s[:index] + (n + i,) + s[index + 1:]))
            if key[location]:
                done = set()
                for k in cargo[i]:
                    if ptype[k] not in done:
                        done.add(ptype[k])
                        index = TF + k
                        result.append((f"UNLOAD{{{pid[k]},{truck}}}", s[:index] + (location,) + s[index + 1:]))
            done = set()
            for j in self.boardable[location]:
                if s[T + j] == location and len(aboard[j]) < self.ferry_cap[j]:
                    if symmetric:
                        if ferry_sig[j] in done:
                            continue
                        done.add(ferry_sig[j])
                    result.append((f"BOARD{{{truck},{fid[j]}}}", head + (n + j,) + tail))

        # An empty ferry only sails to a port where a truck stands: its next action must be a BOARD
        # there, and the SAIL commutes with every action not on this ferry, so it can wait until then.
        standing = {s[i] for i in self.active_trucks if s[i] < n}
        done = set()
        for j in ferries:
            port = s[T + j]
            if symmetric:
                if ferry_sig[j] in done:
                    continue
                done.add(ferry_sig[j])
            index = T + j
            head, tail = s[:index], s[index + 1:]
            for target in self.sail_targets[j]:
                if target != port and (aboard[j] or target in standing):
                    result.append((f"SAIL{{{fid[j]},{port},{target}}}", head + (target,) + tail))
        return result

    def goal_test(self, state):
        """ given a state, checks if this is the goal state, compares to the created goal state returns True/False"""
        return state.s[self.TF:] == self.dest

    # ------------------------------------------------------------------ heuristic

    def h_astar(self, node):
        """ This is the heuristic. It gets a node (not a state)
        and returns a goal distance estimate.

        Admissible: every plan's cost splits into LOAD/UNLOAD actions, DRIVE actions, and
        BOARD/SAIL/DISEMBARK actions. _heuristic adds a lower bound on each of these disjoint groups
        (or takes one lower bound on all the movement together), so it never exceeds the true cost."""
        s = node.state.s
        value = self._h_cache.get(s)
        if value is None:
            for cache in (self._h_cache, self._bridge_cache, self._cut_cache, self._bridge_paths):
                if len(cache) >= CACHE_LIMIT:
                    cache.clear()
            value = self._h_cache[s] = self._heuristic(s)
        return value

    def _loads(self, count, total, big):
        """Fewest truckloads that can hold `count` packages of total weight `total`, `big` of them
        heavier than half of the largest truck (no two of those fit in one truck)."""
        if count <= 1:
            return count
        return max(_ceil_div(total, self.max_cap), big, _ceil_div(count, self.max_count))

    def _heuristic(self, s):
        """h = (1) LOAD/UNLOAD
             + max( (A) one package's movement,
                    (4) bridge DRIVEs (+ hand-over LOAD/UNLOAD)
                      + max( (B) one package's movement without bridge DRIVEs,
                             (2) other DRIVEs + max((3) hops, (5) cuts, (C) one package's ferry use) ) ).
        The parts that are added count different actions, each part is a lower bound on its actions
        in any plan, and a max of lower bounds is a lower bound, so h is admissible."""
        n, T, TF = self.n, self.T, self.TF
        if self.plain:          # weights / capacities that are not whole numbers >= 0: see __init__
            return sum(2 if v < n and v != g else 1 if v >= n else 0 for v, g in zip(s[TF:], self.dest))
        fpos = s[T:TF]
        location = [0] * T          # where the truck is (the ferry's port while aboard)
        node_of = [0] * T           # its node in the distance tables
        aboard = 0
        for i in range(T):
            p = s[i]
            if p < n:
                location[i] = node_of[i] = p
            else:
                port = fpos[p - n]
                location[i] = port
                node = self.aboard_node[p - n][port]
                node_of[i] = node if node >= 0 else port    # a ferry that never sails: as if off it
                aboard += 1

        move, off_bridge, drive, ferry = (self.dist_move, self.dist_off_bridge,
                                          self.dist_drive, self.dist_ferry)
        weight, goal, hops = self.weight, self.dest, self.hops

        # (1) LOAD/UNLOAD: a package inside a truck needs >= 1 UNLOAD, a lying one LOAD + UNLOAD.
        handling = 0
        # (A), (B), (C), and the one-package part of (2): per-package bounds on movement. The truck that
        # first loads the package must reach it, then the package is carried along some route to its
        # goal. These are different actions, so (distance of the nearest truck able to carry it) +
        # (distance to the goal) is a lower bound, in each of four ways of counting the movement:
        # all of it, all but bridge DRIVEs, only non-bridge DRIVEs, only BOARD / SAIL / DISEMBARK.
        one_move = one_off_bridge = one_drive = one_ferry = 0
        drive_weighted = drive_count = hop_weighted = hop_count = 0
        pending = []                # (weight, location, goal, is lying, ferry of its truck or -1, its truck or -1)
        pending_ids = []
        for k in range(self.P):
            v = s[TF + k]
            g = goal[k]
            w = weight[k]
            if v < n:
                if v == g:
                    continue
                handling += 2
                a_move = a_off = a_drive = a_ferry = INF
                for i in self.carriers[k]:
                    t = node_of[i]
                    if move[t][v] < a_move:
                        a_move = move[t][v]
                    if off_bridge[t][v] < a_off:
                        a_off = off_bridge[t][v]
                    if drive[t][v] < a_drive:
                        a_drive = drive[t][v]
                    if ferry[t][v] < a_ferry:
                        a_ferry = ferry[t][v]
                here = where = v
                pending.append((w, v, g, True, -1, -1))
                pending_ids.append(k)
            else:
                i = v - n
                handling += 1
                a_move = a_off = a_drive = a_ferry = 0
                here = node_of[i]
                where = location[i]
                pending.append((w, where, g, False, s[i] - n if s[i] >= n else -1, i))
                pending_ids.append(k)
            if a_move + move[here][g] > one_move:
                one_move = a_move + move[here][g]
            if a_off + off_bridge[here][g] > one_off_bridge:
                one_off_bridge = a_off + off_bridge[here][g]
            if a_drive + drive[here][g] > one_drive:
                one_drive = a_drive + drive[here][g]
            if a_ferry + ferry[here][g] > one_ferry:
                one_ferry = a_ferry + ferry[here][g]
            d = drive[here][g]
            drive_weighted += w * d
            drive_count += d
            d = hops[where][g]
            hop_weighted += w * d
            hop_count += d
        if not pending:
            return 0
        if one_move == INF:
            return INF              # some package can never be delivered

        # (2) DRIVE on non-bridge roads: one package's route, or all the packages' routes, as one
        # DRIVE carries at most max_cap weight and at most max_count packages.
        drives = max(one_drive, _ceil_div(drive_weighted, self.max_cap), _ceil_div(drive_count, self.max_count))
        bridges = 0
        if self.n_bridges:
            # depends only on where the trucks and the packages are (not on the ferries)
            key = (tuple(location), tuple((p[1], p[5]) for p in pending), tuple(pending_ids))
            bridges = self._bridge_cache.get(key)
            if bridges is None:
                bridges = self._bridge_cache[key] = self._bridge_drives(pending, location)

        # (3) BOARD/SAIL/DISEMBARK, by ferry hops: each trip aboard a ferry ends with a DISEMBARK and,
        # unless the truck is aboard now, starts with a BOARD, and moves at most one truckload one hop;
        # each SAIL moves at most max_ferry_cap truckloads one hop.
        ferries = one_ferry
        if hop_count:
            trips = max(_ceil_div(hop_weighted, self.max_cap), _ceil_div(hop_count, self.max_count))
            sails = max(_ceil_div(hop_weighted, self.max_cap * self.max_ferry_cap),
                        _ceil_div(hop_count, self.max_count * self.max_ferry_cap))
            ferries = max(ferries, max(trips - aboard, 0) + trips + 3 * sails)
        if self.ferry_partitions:
            # depends only on the islands of the trucks, ferries and packages (cut components are
            # unions of islands), on which ferry carries each truck, and on which packages lie
            island = self.island
            key = (tuple(island[x] for x in location), tuple(x - n if x >= n else -1 for x in s[:T]),
                   tuple(island[x] for x in fpos),
                   tuple((island[p[1]], p[3], p[4]) for p in pending), tuple(pending_ids))
            cuts = self._cut_cache.get(key)
            if cuts is None:
                cuts = self._cut_cache[key] = self._ferry_cuts(s, pending, location)
            ferries = max(ferries, cuts)
        # `bridges` may include 2t extra LOAD/UNLOAD (see _bridge_drives); those are not movement,
        # so the sum below still counts disjoint groups of actions.
        return handling + max(one_move, bridges + max(one_off_bridge, drives + ferries))

    def _paths(self, here, goal):
        """The bridges a package crosses toward their far side, and back, going from here to goal."""
        key = (here, goal)
        paths = self._bridge_paths.get(key)
        if paths is None:
            far_here, far_goal = set(self.far_side[here]), set(self.far_side[goal])
            paths = (tuple(b for b in self.far_side[goal] if b not in far_here),
                     tuple(b for b in self.far_side[here] if b not in far_goal))
            self._bridge_paths[key] = paths
        return paths

    def _bridge_drives(self, pending, location):
        """(4) DRIVE on bridges, plus extra LOAD/UNLOAD for handing packages between trucks.
        A bridge splits the map into a near side and a far side. Let `a` be the truck crossings
        toward the far side and `b` back. Then:
          a >= truckloads needed for the packages that must cross toward the far side
               (and >= 1 if a lying package on the far side has no truck there able to carry it),
          b >= the same for the other direction,
          a - b <= trucks now on the near side, b - a <= trucks now on the far side
               (each truck ends on one side).
        Each crossing is a DRIVE on that road, so the smallest a + b, summed over the bridges,
        counts different actions.
        Handing over: a truck now carrying a package that must cross toward the far side either
        crosses itself, or one of its packages is unloaded and loaded again (2 more LOAD/UNLOAD than
        counted in (1)). One crossing is one truck, so with t packages handed over in the whole plan,
        a >= (trucks now carrying such packages) - t on every bridge (the same for b). The result is
        the smallest 2t + (sum of a + b) over t."""
        nb = self.n_bridges
        half = self.max_cap
        count_to = [0] * nb
        total_to = [0] * nb
        big_to = [0] * nb
        count_back = [0] * nb
        total_back = [0] * nb
        big_back = [0] * nb
        carried_to = [0] * nb        # bitmask of trucks carrying packages that cross toward far
        carried_back = [0] * nb
        touched = set()
        far_mask = self.far_mask
        need_far = need_near = 0     # bitmasks: the far / near side needs a truck that is not there
        for w, here, g, is_lying, _, carrier in pending:
            to, back = self._paths(here, g)
            big = 2 * w > half
            for b in to:
                count_to[b] += 1
                total_to[b] += w
                big_to[b] += big
            for b in back:
                count_back[b] += 1
                total_back[b] += w
                big_back[b] += big
            touched.update(to)
            touched.update(back)
            if carrier >= 0:
                bit = 1 << carrier
                for b in to:
                    carried_to[b] |= bit
                for b in back:
                    carried_back[b] |= bit
            if is_lying:
                some = 0
                every = -1
                for i in self.active_trucks:
                    if self.cap[i] >= w:
                        m = far_mask[location[i]]
                        some |= m
                        every &= m
                need_far |= far_mask[here] & ~some
                if every != -1:
                    need_near |= every & ~far_mask[here]
        needs = need_far | need_near
        b = 0
        while needs:
            if needs & 1:
                touched.add(b)
            needs >>= 1
            b += 1

        far_count = [0] * nb
        for i in self.active_trucks:
            for b in self.far_side[location[i]]:
                far_count[b] += 1
        trucks = len(self.active_trucks)
        loads = self._loads
        edges = []                   # (a, b, trucks carrying toward far, back, near trucks, far trucks)
        most = 0
        for b in touched:
            a = loads(count_to[b], total_to[b], big_to[b])
            c = loads(count_back[b], total_back[b], big_back[b])
            bit = 1 << b
            if need_far & bit and a < 1:
                a = 1
            if need_near & bit and c < 1:
                c = 1
            k_to = bin(carried_to[b]).count("1")
            k_back = bin(carried_back[b]).count("1")
            most = max(most, k_to - a, k_back - c)
            far_trucks = far_count[b]
            edges.append((a, c, k_to, k_back, trucks - far_trucks, far_trucks))
        best = INF
        for t in range(max(most, 0) + 1):
            total = 2 * t
            for a, c, k_to, k_back, near_trucks, far_trucks in edges:
                if k_to - t > a:
                    a = k_to - t
                if k_back - t > c:
                    c = k_back - t
                if a - c > near_trucks:
                    c = a - near_trucks
                elif c - a > far_trucks:
                    a = c - far_trucks
                total += a + c
            if total < best:
                best = total
        return best

    def _ferry_cuts(self, s, pending, location):
        """(5) BOARD + SAIL + DISEMBARK by cuts. For a set G of ferries, cut the map into the
        components that remain without G. For a component C:
          into(C) = packages whose goal is in C but are now outside it, out(C) the reverse.
          * Each truckload of into(C) arrives on a G ferry and is followed by a DISEMBARK in C (its
            packages are unloaded in C before the truck leaves C again); +1 if a lying package in C
            has no able truck in C.
          * Each truckload of out(C) leaves C in a truck that loaded it in C. Apart from one trip
            per truck now in C, such a truck arrived in C on a G ferry before loading, so it
            disembarked in C: DISEMBARKs in C >= truckloads of out(C) - trucks now in C.
          * Each truckload of out(C) (not already aboard a G ferry) starts with a BOARD in C.
          * Truck entries / exits of C obey the same balance as on a bridge; each crossing SAIL of a
            G ferry enters one component and carries at most cap(G) trucks; a ferry's crossings
            alternate out of / into C, so its sails out of C <= its sails into C (+1 if it is in C).
        All these actions involve ferries of G, so the bounds of disjoint sets G add up."""
        n, T = self.n, self.T
        active, cap = self.active_trucks, self.cap
        trucks = len(active)
        max_cap, max_count = self.max_cap, self.max_count

        def loads(count, total, big):
            if count <= 1:
                return count
            return max(-(-total // max_cap), big, -(-count // max_count))

        best = 0
        for partition in self.ferry_partitions:
            total = 0
            for members, group, comp, ferry_cap, size in partition:
                trucks_in = [0] * size
                best_cap = [0] * size           # the largest truck in the component
                aboard_group = 0
                for i in active:
                    c = comp[location[i]]
                    trucks_in[c] += 1
                    if cap[i] > best_cap[c]:
                        best_cap[c] = cap[i]
                    if s[i] >= n and s[i] - n in members:
                        aboard_group += 1
                ferries_in = [0] * size
                for j in group:
                    ferries_in[comp[s[T + j]]] += 1
                # per component: count / weight / big of into(C), of out(C), of out(C) not aboard G,
                # and whether a lying package there has no able truck there
                stats = {}
                for w, here, g, is_lying, on_ferry, _ in pending:
                    c_here = comp[here]
                    c_goal = comp[g]
                    if c_here != c_goal:
                        big = 2 * w > max_cap
                        st = stats.get(c_goal)
                        if st is None:
                            st = stats[c_goal] = [0] * 10
                        st[0] += 1
                        st[1] += w
                        st[2] += big
                        st = stats.get(c_here)
                        if st is None:
                            st = stats[c_here] = [0] * 10
                        st[3] += 1
                        st[4] += w
                        st[5] += big
                        if on_ferry not in members:
                            st[6] += 1
                            st[7] += w
                            st[8] += big
                    if is_lying and best_cap[c_here] < w:
                        st = stats.get(c_here)
                        if st is None:
                            st = stats[c_here] = [0] * 10
                        st[9] = 1
                disembarks = boards_out = sails_in = sails_out = 0
                for c, st in stats.items():
                    enter = loads(st[0], st[1], st[2])
                    if st[9] and enter < 1:
                        enter = 1
                    leave = loads(st[3], st[4], st[5])
                    boards_out += loads(st[6], st[7], st[8])
                    here = trucks_in[c]
                    entries = max(enter, leave - here)
                    disembarks += entries
                    exits = max(leave, entries - (trucks - here))
                    docked = ferries_in[c]
                    sails_in += max(-(-entries // ferry_cap), -(-exits // ferry_cap) - docked)
                    sails_out += max(-(-exits // ferry_cap), -(-entries // ferry_cap) - (len(group) - docked))
                boards = max(disembarks - aboard_group, boards_out)
                total += boards + disembarks + 3 * max(sails_in, sails_out)
            if total > best:
                best = total
        return best


def create_logistics_problem(game):
    print("<<create_logistics_problem")
    """ Create a logistics problem, based on the description.
    game - dictionary as described in pdf file"""
    return LogisticsProblem(game)


if __name__ == '__main__':
    ex1_check.main()
