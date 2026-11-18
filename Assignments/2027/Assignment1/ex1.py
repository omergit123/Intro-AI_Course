import math
import heapq

import ex1_check
import search

id = ["No numbers - I'm special!"]

# I used Claude to help develop and check the admissible action-partitioned heuristic.

class _SearchState:
    __slots__ = ("data", "key", "_hash")

    def __init__(self, data, key):
        self.data = data
        self.key = key
        self._hash = hash(key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, _SearchState) and self.key == other.key


def _sail_count_with_reposition(
    pairs,
    package_capacity,
    weight_capacity,
    ferry_indices,
    ferry_capacity,
    components,
    ferry_at,
    truck_locations,
):
    trips = []
    for (source, target), (count, weight) in pairs.items():
        pair_trips = max(
            math.ceil(count / package_capacity),
            math.ceil(weight / weight_capacity),
        )
        trips.extend([(source, target)] * pair_trips)
    if not trips:
        return 0, 0, 0

    incoming = {}
    outgoing = {}
    for source, target in trips:
        outgoing[source] = outgoing.get(source, 0) + 1
        incoming[target] = incoming.get(target, 0) + 1
    zero_cost_links = sum(
        min(count, incoming.get(component, 0))
        for component, count in outgoing.items()
    )
    empty_sails = max(0, len(trips) - len(ferry_indices) - zero_cost_links)
    start_counts = {}
    for ferry_index in ferry_indices:
        component = components[ferry_at[ferry_index]]
        start_counts[component] = start_counts.get(component, 0) + 1
    forced_starts = sum(
        max(
            0,
            count - incoming.get(component, 0) - start_counts.get(component, 0),
        )
        for component, count in outgoing.items()
    )
    trucks_by_component = {}
    for location in truck_locations:
        component = components[location]
        trucks_by_component[component] = (
            trucks_by_component.get(component, 0) + 1
        )
    carrier_repositions = sum(
        math.ceil(
            max(
                0,
                max(0, count - incoming.get(component, 0))
                - trucks_by_component.get(component, 0),
            )
            / ferry_capacity
        )
        for component, count in outgoing.items()
    )

    task_neighbors = {}
    for source, target in trips:
        task_neighbors.setdefault(source, set()).add(target)
        task_neighbors.setdefault(target, set()).add(source)
    task_components = 0
    unrepresented_components = 0
    unseen = set(task_neighbors)
    while unseen:
        task_components += 1
        pending = [unseen.pop()]
        represented = False
        while pending:
            component = pending.pop()
            represented |= start_counts.get(component, 0) > 0
            for neighbor in task_neighbors[component] & unseen:
                unseen.remove(neighbor)
                pending.append(neighbor)
        if not represented:
            unrepresented_components += 1

    empty_sails = max(
        empty_sails,
        forced_starts,
        carrier_repositions,
        unrepresented_components,
    )
    return len(trips) + empty_sails, carrier_repositions, sum(
        max(
            0,
            max(0, count - incoming.get(component, 0))
            - trucks_by_component.get(component, 0),
        )
        for component, count in outgoing.items()
    )


# I used Github-copilot for an initial implementation of "__init__", "successor", "h_astar" and "goal_test" methods. 
# I used Gemini for reviewing the code and for suggestions on how to improve.
# In addition, I made my own changes to the code.

class LogisticsProblem(search.Problem):
    """This class implements a logistics problem"""

    def __init__(self, initial):
        self.game = initial
        self.trucks = tuple(sorted(initial["Trucks"]))
        self.ferries = tuple(sorted(initial["Ferries"]))
        self.packages = tuple(sorted(initial["Packages"]))
        self.ferry_types = tuple(
            (
                frozenset(initial["Ferries"][ferry][1]),
                initial["Ferries"][ferry][2],
            )
            for ferry in self.ferries
        )
        self._ferry_sort_keys = tuple(
            (tuple(sorted(ports)), capacity)
            for ports, capacity in self.ferry_types
        )
        
        self.truck_index = {truck: i for i, truck in enumerate(self.trucks)}
        self.ferry_index = {ferry: i for i, ferry in enumerate(self.ferries)}
        largest_state_value = max(
            initial["Locations"], len(self.trucks), len(self.ferries), 1
        )
        self._state_bits = largest_state_value.bit_length()
        self._state_mask = (1 << self._state_bits) - 1
        self._state_value_count = (
            2 * len(self.trucks)
            + len(self.ferries)
            + 2 * len(self.packages)
        )
        # Precompute values as tuples for maximum Python loop performance
        self.package_weights = tuple(initial["Packages"][p][1] for p in self.packages)
        self.package_goals = tuple(
            initial["Packages"][package][2] for package in self.packages
        )
        package_groups = {}
        for package_index, signature in enumerate(
            zip(self.package_weights, self.package_goals)
        ):
            package_groups.setdefault(signature, []).append(package_index)
        self._identical_package_groups = tuple(
            tuple(group)
            for group in package_groups.values()
            if len(group) > 1
        )
        ferry_groups = {}
        for ferry_index, signature in enumerate(self.ferry_types):
            ferry_groups.setdefault(signature, []).append(ferry_index)
        self._identical_ferry_groups = tuple(
            tuple(group)
            for group in ferry_groups.values()
            if len(group) > 1
        )
        self.truck_capacities = tuple(initial["Trucks"][t][1] for t in self.trucks)
        truck_groups = {}
        for truck_index, capacity in enumerate(self.truck_capacities):
            truck_groups.setdefault(capacity, []).append(truck_index)
        self._identical_truck_groups = tuple(
            tuple(group)
            for group in truck_groups.values()
            if len(group) > 1
        )
        self.num_trucks = max(1, len(self.trucks))
        self.ferry_served_ports = tuple(initial["Ferries"][f][1] for f in self.ferries)
        package_counts_per_truck = []
        for capacity in self.truck_capacities:
            load = count = 0
            for weight in sorted(self.package_weights):
                if load + weight > capacity:
                    break
                load += weight
                count += 1
            package_counts_per_truck.append(count)
        max_packages_per_truck = max([1] + package_counts_per_truck)
        self.max_packages_per_truck = max_packages_per_truck
        total_package_weight = sum(self.package_weights)
        truck_weight_capacities = tuple(
            min(capacity, total_package_weight)
            for capacity in self.truck_capacities
        )
        max_weight_per_truck = max(
            [1] + list(truck_weight_capacities)
        )
        self.max_weight_per_truck = max_weight_per_truck
        self.ferry_packages_per_move = tuple(
            sum(
                sorted(package_counts_per_truck, reverse=True)[
                    :initial["Ferries"][ferry][2]
                ]
            )
            for ferry in self.ferries
        )
        ferry_weight_capacities = tuple(
            sum(
                sorted(truck_weight_capacities, reverse=True)[
                    :initial["Ferries"][ferry][2]
                ]
            )
            for ferry in self.ferries
        )
        self.ferry_weights_per_move = ferry_weight_capacities
        self.max_packages_per_sail = max(
            self.ferry_packages_per_move, default=0
        )
        self.max_weight_per_sail = max(ferry_weight_capacities, default=0)
        self.max_packages_per_move = max(
            [max_packages_per_truck]
            + list(self.ferry_packages_per_move)
        )
        self.max_weight_per_move = max(
            [max_weight_per_truck] + list(ferry_weight_capacities)
        )

        # Collect all valid ports for UNLOAD pruning
        self.all_ports = set(initial.get("Ports", []))
        for ports in self.ferry_served_ports:
            self.all_ports.update(ports)

        roads_dict = {location: [] for location in range(initial["Locations"])}
        for source, target in initial["Roads"]:
            roads_dict[source].append(target)
            roads_dict[target].append(source)
        self.roads = {loc: tuple(sorted(neighbors)) for loc, neighbors in roads_dict.items()}

        location_count = initial["Locations"]
        onboard_nodes = {}
        next_node = location_count
        for ferry_index, ports in enumerate(self.ferry_served_ports):
            for port in sorted(set(ports)):
                onboard_nodes[ferry_index, port] = next_node
                next_node += 1

        transport_graph = [[] for _ in range(next_node)]
        for location, neighbors in self.roads.items():
            for neighbor in neighbors:
                transport_graph[location].append((neighbor, 1))
        for ferry_index, ports in enumerate(self.ferry_served_ports):
            ports = sorted(set(ports))
            for port in ports:
                onboard = onboard_nodes[ferry_index, port]
                transport_graph[port].append((onboard, 1))
                transport_graph[onboard].append((port, 1))
                for destination in ports:
                    if destination != port:
                        transport_graph[onboard].append(
                            (onboard_nodes[ferry_index, destination], 3)
                        )

        self._onboard_nodes = onboard_nodes
        self._transport_distances = []
        for source in range(next_node):
            distances = [float("inf")] * next_node
            distances[source] = 0
            pending = [(0, source)]
            while pending:
                distance, current = heapq.heappop(pending)
                if distance != distances[current]:
                    continue
                for neighbor, cost in transport_graph[current]:
                    candidate = distance + cost
                    if candidate < distances[neighbor]:
                        distances[neighbor] = candidate
                        heapq.heappush(pending, (candidate, neighbor))
            self._transport_distances.append(distances)

        start = self._encode_state(
            (
                tuple(initial["Trucks"][truck][0] for truck in self.trucks),
                (None,) * len(self.trucks),
                tuple(initial["Ferries"][ferry][0] for ferry in self.ferries),
                tuple(initial["Packages"][package][0] for package in self.packages),
                (None,) * len(self.packages),
            )
        )
        self._heuristic_cache = {}

        # ---------------- Exact Truck Distances Matrix (Floyd-Warshall) ----------------
        locations = range(initial["Locations"])
        truck_distances = [[float("inf")] * len(locations) for _ in locations]
        
        for i in locations:
            truck_distances[i][i] = 0
            
        for source, target in initial["Roads"]:
            truck_distances[source][target] = truck_distances[target][source] = 1
            
        for ports in self.ferry_served_ports:
            for source in ports:
                for target in ports:
                    if source != target:
                        # Cost for truck crossing: BOARD(1) + SAIL(3) + DISEMBARK(1) = 5
                        truck_distances[source][target] = min(truck_distances[source][target], 5)
                        
        for k in locations:
            for i in locations:
                for j in locations:
                    if truck_distances[i][k] + truck_distances[k][j] < truck_distances[i][j]:
                        truck_distances[i][j] = truck_distances[i][k] + truck_distances[k][j]
                        
        self.truck_distances = truck_distances
        movement_distances = [[float("inf")] * len(locations) for _ in locations]
        for i in locations:
            movement_distances[i][i] = 0
        for source, target in initial["Roads"]:
            movement_distances[source][target] = movement_distances[target][source] = 1
        for ports in self.ferry_served_ports:
            for source in ports:
                for target in ports:
                    if source != target:
                        movement_distances[source][target] = min(
                            movement_distances[source][target], 3
                        )
        for k in locations:
            for i in locations:
                for j in locations:
                    if (
                        movement_distances[i][k] + movement_distances[k][j]
                        < movement_distances[i][j]
                    ):
                        movement_distances[i][j] = (
                            movement_distances[i][k] + movement_distances[k][j]
                        )
        self.movement_distances = movement_distances
        road_move_distances = [[float("inf")] * len(locations) for _ in locations]
        sail_move_distances = [[float("inf")] * len(locations) for _ in locations]
        for location in locations:
            road_move_distances[location][location] = 0
            sail_move_distances[location][location] = 0
        for source, target in initial["Roads"]:
            road_move_distances[source][target] = 1
            road_move_distances[target][source] = 1
            sail_move_distances[source][target] = 0
            sail_move_distances[target][source] = 0
        for ports in self.ferry_served_ports:
            for source in ports:
                for target in ports:
                    if source != target:
                        road_move_distances[source][target] = min(
                            road_move_distances[source][target], 0
                        )
                        sail_move_distances[source][target] = min(
                            sail_move_distances[source][target], 1
                        )
        def components_without_ferries(excluded_mask):
            graph = [[] for _ in locations]
            for source, target in initial["Roads"]:
                graph[source].append(target)
                graph[target].append(source)
            for ferry_index, ports in enumerate(self.ferry_served_ports):
                if excluded_mask & (1 << ferry_index):
                    continue
                for source in ports:
                    for target in ports:
                        if source != target:
                            graph[source].append(target)
            component = [-1] * len(locations)
            component_id = 0
            for location in locations:
                if component[location] != -1:
                    continue
                component[location] = component_id
                pending = [location]
                while pending:
                    current = pending.pop()
                    for neighbor in graph[current]:
                        if component[neighbor] == -1:
                            component[neighbor] = component_id
                            pending.append(neighbor)
                component_id += 1
            return tuple(component)

        self._locations_without_ferry = [
            components_without_ferries(1 << ferry_index)
            for ferry_index in range(len(self.ferries))
        ]
        identical_ferries = {}
        for ferry_index, ports in enumerate(self.ferry_served_ports):
            key = frozenset(ports)
            identical_ferries[key] = (
                identical_ferries.get(key, 0) | (1 << ferry_index)
            )
        ferry_group_masks = {
            mask
            for mask in identical_ferries.values()
            if mask.bit_count() > 1
        }
        if len(self.ferries) <= 3:
            ferry_group_masks.update(
                mask
                for mask in range(1, 1 << len(self.ferries))
                if mask.bit_count() > 1
            )
        self._locations_without_ferry_groups = tuple(
            (
                mask,
                components_without_ferries(mask),
                tuple(
                    ferry_index
                    for ferry_index in range(len(self.ferries))
                    if mask & (1 << ferry_index)
                ),
            )
            for mask in ferry_group_masks
        )
        for distances in (road_move_distances, sail_move_distances):
            for k in locations:
                for i in locations:
                    for j in locations:
                        distances[i][j] = min(
                            distances[i][j],
                            distances[i][k] + distances[k][j],
                        )
        self.package_road_distances = road_move_distances
        self.package_sail_distances = sail_move_distances

        location_count = initial["Locations"]
        self._ferry_state_nodes = {}
        next_node = location_count
        for ferry_index, ports in enumerate(self.ferry_served_ports):
            for port in sorted(set(ports)):
                self._ferry_state_nodes[ferry_index, port] = next_node
                next_node += 1

        transport_graph = [[] for _ in range(next_node)]
        transport_edges = []

        def add_transport_edge(
            first, second, cost, package_capacity, weight_capacity, is_road=False
        ):
            edge_index = len(transport_edges)
            transport_edges.append(
                (cost, max(1, package_capacity), max(1, weight_capacity), is_road)
            )
            transport_graph[first].append((second, edge_index))
            transport_graph[second].append((first, edge_index))

        movement_components = components_without_ferries(0)
        self._movement_components = movement_components
        package_components = {
            movement_components[initial["Packages"][package][0]]
            for package in self.packages
        }
        self._separate_package_components = len(package_components) > 1
        component_capacities = {}
        for truck_index, truck in enumerate(self.trucks):
            component = movement_components[initial["Trucks"][truck][0]]
            packages, weight = component_capacities.get(component, (0, 0))
            component_capacities[component] = (
                max(packages, package_counts_per_truck[truck_index]),
                max(weight, truck_weight_capacities[truck_index]),
            )

        for source, target in initial["Roads"]:
            package_capacity, weight_capacity = component_capacities.get(
                movement_components[source],
                (self.max_packages_per_truck, max_weight_per_truck),
            )
            add_transport_edge(
                source,
                target,
                1,
                package_capacity,
                weight_capacity,
                True,
            )
        for ferry_index, ports in enumerate(self.ferry_served_ports):
            ferry_nodes = [
                (port, self._ferry_state_nodes[ferry_index, port])
                for port in sorted(set(ports))
            ]
            for port, ferry_node in ferry_nodes:
                add_transport_edge(
                    port,
                    ferry_node,
                    1,
                    self.max_packages_per_truck,
                    max_weight_per_truck,
                )
            for i, (source, source_node) in enumerate(ferry_nodes):
                for target, target_node in ferry_nodes[i + 1:]:
                    add_transport_edge(
                        source_node,
                        target_node,
                        3,
                        self.ferry_packages_per_move[ferry_index],
                        self.ferry_weights_per_move[ferry_index],
                    )

        discovery = [-1] * next_node
        low = [0] * next_node
        bridge_sides = []
        clock = 0

        def find_bridges(node, parent_edge):
            nonlocal clock
            discovery[node] = low[node] = clock
            clock += 1
            subtree = {node}
            for neighbor, edge_index in transport_graph[node]:
                if edge_index == parent_edge:
                    continue
                if discovery[neighbor] == -1:
                    child_subtree = find_bridges(neighbor, edge_index)
                    if low[neighbor] > discovery[node]:
                        bridge_sides.append(
                            (*transport_edges[edge_index], frozenset(child_subtree))
                        )
                    subtree.update(child_subtree)
                    low[node] = min(low[node], low[neighbor])
                else:
                    low[node] = min(low[node], discovery[neighbor])
            return subtree

        for node in range(next_node):
            if discovery[node] == -1:
                find_bridges(node, -1)
        self._transport_bridges = tuple(
            (
                cost,
                capacity,
                weight_capacity,
                is_road,
                sum(1 << node for node in side),
            )
            for cost, capacity, weight_capacity, is_road, side in bridge_sides
        )
        bridge_membership = [0] * next_node
        for bridge_index, (_, _, _, _, side_mask) in enumerate(
            self._transport_bridges
        ):
            bridge_bit = 1 << bridge_index
            while side_mask:
                node_bit = side_mask & -side_mask
                bridge_membership[node_bit.bit_length() - 1] |= bridge_bit
                side_mask ^= node_bit
        self._bridge_crossings = tuple(
            tuple(
                (
                    bridge_membership[source]
                    & ~bridge_membership[target],
                    bridge_membership[target]
                    & ~bridge_membership[source],
                )
                for target in range(location_count)
            )
            for source in range(next_node)
        )
        super().__init__(start)

    def _pack_state_int(self, state):
        truck_at, truck_on, ferry_at, package_at, package_in = state
        values = [
            0 if location is None else location + 1
            for location in truck_at
        ]
        values.extend(
            0 if ferry is None else self.ferry_index[ferry] + 1
            for ferry in truck_on
        )
        values.extend(location + 1 for location in ferry_at)
        values.extend(
            0 if location is None else location + 1
            for location in package_at
        )
        values.extend(
            0 if truck is None else self.truck_index[truck] + 1
            for truck in package_in
        )
        packed = 0
        for index, value in enumerate(values):
            packed |= value << (index * self._state_bits)
        return packed

    def _pack_state(self, state):
        return self._pack_state_int(state)

    def _encode_state(self, state):
        if (
            not self._identical_package_groups
            and not self._identical_ferry_groups
            and not self._identical_truck_groups
        ):
            return self._pack_state(state)

        truck_at, truck_on, ferry_at, package_at, package_in = state
        canonical_truck_at = list(truck_at)
        canonical_truck_on = list(truck_on)
        truck_remapping = {
            truck_index: truck_index for truck_index in range(len(self.trucks))
        }
        cargo_by_truck = [[] for _ in self.trucks]
        for package_index, carrier in enumerate(package_in):
            if carrier is not None:
                cargo_by_truck[self.truck_index[carrier]].append(
                    (
                        self.package_weights[package_index],
                        self.package_goals[package_index],
                    )
                )
        cargo_by_truck = tuple(
            tuple(sorted(cargo)) for cargo in cargo_by_truck
        )

        def truck_signature(truck_index):
            if truck_at[truck_index] is not None:
                travel_state = (0, truck_at[truck_index])
            else:
                ferry_index = self.ferry_index[truck_on[truck_index]]
                travel_state = (
                    1,
                    self._ferry_sort_keys[ferry_index],
                    ferry_at[ferry_index],
                )
            return travel_state, cargo_by_truck[truck_index]

        for group in self._identical_truck_groups:
            ordered_trucks = sorted(group, key=truck_signature)
            for canonical_index, original_index in zip(group, ordered_trucks):
                truck_remapping[original_index] = canonical_index
                canonical_truck_at[canonical_index] = truck_at[original_index]
                canonical_truck_on[canonical_index] = truck_on[original_index]
        canonical_package_in = [
            None
            if carrier is None
            else self.trucks[truck_remapping[self.truck_index[carrier]]]
            for carrier in package_in
        ]

        ferry_remapping = {}
        canonical_ferry_at = list(ferry_at)

        for group in self._identical_ferry_groups:
            ordered_ferries = sorted(
                (
                    ferry_at[ferry_index],
                    tuple(
                        truck_index
                        for truck_index, aboard in enumerate(canonical_truck_on)
                        if aboard == self.ferries[ferry_index]
                    ),
                    ferry_index,
                )
                for ferry_index in group
            )
            for canonical_index, (_, _, original_index) in zip(
                group, ordered_ferries
            ):
                canonical_ferry_at[canonical_index] = ferry_at[original_index]
                original_ferry = self.ferries[original_index]
                canonical_ferry = self.ferries[canonical_index]
                ferry_remapping[original_ferry] = canonical_ferry
        canonical_truck_on = tuple(
            ferry_remapping.get(aboard, aboard)
            for aboard in canonical_truck_on
        )

        canonical_package_at = list(package_at)
        for group in self._identical_package_groups:
            package_positions = sorted(
                (
                    0 if package_at[index] is None else package_at[index] + 1,
                    0
                    if canonical_package_in[index] is None
                    else self.truck_index[canonical_package_in[index]] + 1,
                )
                for index in group
            )
            for package_index, (location, truck) in zip(
                group, package_positions
            ):
                canonical_package_at[package_index] = (
                    None if location == 0 else location - 1
                )
                canonical_package_in[package_index] = (
                    None if truck == 0 else self.trucks[truck - 1]
                )

        canonical_state = (
            tuple(canonical_truck_at),
            canonical_truck_on,
            tuple(canonical_ferry_at),
            tuple(canonical_package_at),
            tuple(canonical_package_in),
        )
        return _SearchState(
            state, self._pack_state_int(canonical_state)
        )

    def _decode_state(self, state):
        if isinstance(state, _SearchState):
            return state.data
        packed = state
        values = (
            (packed >> (index * self._state_bits)) & self._state_mask
            for index in range(self._state_value_count)
        )
        values = iter(values)

        def decode_locations(count, nullable):
            result = []
            for _ in range(count):
                value = next(values)
                result.append(None if nullable and value == 0 else value - 1)
            return tuple(result)

        truck_at = decode_locations(len(self.trucks), True)
        truck_on = tuple(
            None if value == 0 else self.ferries[value - 1]
            for value in (next(values) for _ in self.trucks)
        )
        ferry_at = decode_locations(len(self.ferries), False)
        package_at = decode_locations(len(self.packages), True)
        package_in = tuple(
            None if value == 0 else self.trucks[value - 1]
            for value in (next(values) for _ in self.packages)
        )
        return truck_at, truck_on, ferry_at, package_at, package_in

    def path_cost(self, c, state1, action, state2):
        """ Do not change this. Returns the cost of reaching state2 from state1 via action,
        given cost c to reach state1: SAIL costs 3, every other action costs 1"""
        return c + (3 if action.startswith("SAIL") else 1)

    def successor(self, state):
        truck_at, truck_on, ferry_at, package_at, package_in = self._decode_state(state)

        active_component = None
        if self._separate_package_components:
            for package_index, goal in enumerate(self.package_goals):
                if package_in[package_index] is not None or package_at[package_index] != goal:
                    if package_in[package_index] is None:
                        location = package_at[package_index]
                    else:
                        truck_index = self.truck_index[package_in[package_index]]
                        location = truck_at[truck_index]
                        if location is None:
                            ferry_index = self.ferry_index[truck_on[truck_index]]
                            location = ferry_at[ferry_index]
                    active_component = self._movement_components[location]
                    break

        truck_loaded_weight = [0] * len(self.trucks)
        truck_cargo_signatures = [[] for _ in self.trucks]
        for pkg_idx, truck in enumerate(package_in):
            if truck is not None:
                t_idx = self.truck_index[truck]
                truck_loaded_weight[t_idx] += self.package_weights[pkg_idx]
                truck_cargo_signatures[t_idx].append(
                    (self.package_weights[pkg_idx], self.package_goals[pkg_idx])
                )
        truck_cargo_signatures = tuple(
            tuple(sorted(signature)) for signature in truck_cargo_signatures
        )

        # 1. Truck Actions
        processed_trucks = set()
        for truck_index, truck in enumerate(self.trucks):
            if active_component is not None:
                location = truck_at[truck_index]
                if location is None:
                    ferry_index = self.ferry_index[truck_on[truck_index]]
                    location = ferry_at[ferry_index]
                if self._movement_components[location] != active_component:
                    continue
            truck_signature = (
                truck_at[truck_index],
                truck_on[truck_index],
                self.truck_capacities[truck_index],
                truck_cargo_signatures[truck_index],
            )
            if truck_signature in processed_trucks:
                continue
            processed_trucks.add(truck_signature)
            location = truck_at[truck_index]
            if location is not None:
                # DRIVE
                if any(
                    package_in[package_index] == truck
                    and self.package_goals[package_index] == location
                    for package_index in range(len(self.packages))
                ):
                    allow_drive = False
                else:
                    allow_drive = True
                if allow_drive:
                    carries_package = any(
                        package_in[package_index] == truck
                        for package_index in range(len(self.packages))
                    )
                    useful_targets = []
                    if carries_package:
                        useful_targets.extend(
                            truck_at[other_index]
                            for other_index in range(len(self.trucks))
                            if other_index != truck_index
                            and truck_at[other_index] is not None
                        )
                    for package_index, package_goal in enumerate(self.package_goals):
                        if package_in[package_index] == truck:
                            useful_targets.append(package_goal)
                        elif (
                            package_in[package_index] is None
                            and package_at[package_index] != package_goal
                            and truck_loaded_weight[truck_index]
                            + self.package_weights[package_index]
                            <= self.truck_capacities[truck_index]
                        ):
                            useful_targets.append(package_at[package_index])
                    for target in self.roads[location]:
                        if not any(
                            self.truck_distances[target][task]
                            < self.truck_distances[location][task]
                            for task in useful_targets
                        ):
                            continue
                        next_truck_at = list(truck_at)
                        next_truck_at[truck_index] = target
                        next_state = self._encode_state(
                            (
                                tuple(next_truck_at),
                                truck_on,
                                ferry_at,
                                package_at,
                                package_in,
                            )
                        )
                        yield f"DRIVE{{{truck},{location},{target}}}", next_state

                # LOAD (Pruning: Only load packages NOT at their final goal)
                capacity = self.truck_capacities[truck_index]
                loaded_weight = truck_loaded_weight[truck_index]
                load_signatures = set()
                for package_index, package in enumerate(self.packages):
                    curr_pkg_loc = package_at[package_index]
                    if curr_pkg_loc == location and curr_pkg_loc != self.package_goals[package_index]:
                        weight = self.package_weights[package_index]
                        if loaded_weight + weight <= capacity:
                            signature = (
                                weight,
                                self.package_goals[package_index],
                                curr_pkg_loc,
                            )
                            if signature in load_signatures:
                                continue
                            load_signatures.add(signature)
                            next_package_at = list(package_at)
                            next_package_in = list(package_in)
                            next_package_at[package_index] = None
                            next_package_in[package_index] = truck
                            next_state = self._encode_state(
                                (
                                    truck_at,
                                    truck_on,
                                    ferry_at,
                                    tuple(next_package_at),
                                    tuple(next_package_in),
                                )
                            )
                            yield f"LOAD{{{package},{truck}}}", next_state

                # UNLOAD (Full freedom: Allow unloading anywhere to support optimal relay strategies)
                unload_signatures = set()
                for package_index, package in enumerate(self.packages):
                    if package_in[package_index] == truck:
                        signature = (
                            self.package_weights[package_index],
                            self.package_goals[package_index],
                        )
                        if signature in unload_signatures:
                            continue
                        unload_signatures.add(signature)
                        if (
                            location != self.package_goals[package_index]
                            and not any(
                                other_index != truck_index
                                and truck_at[other_index] == location
                                for other_index in range(len(self.trucks))
                            )
                            and not (self.ferries and location in self.all_ports)
                        ):
                            continue
                        next_package_at = list(package_at)
                        next_package_in = list(package_in)
                        next_package_at[package_index] = location
                        next_package_in[package_index] = None
                        next_state = self._encode_state(
                            (
                                truck_at,
                                truck_on,
                                ferry_at,
                                tuple(next_package_at),
                                tuple(next_package_in),
                            )
                        )
                        yield f"UNLOAD{{{package},{truck}}}", next_state

                # BOARD
                processed_board_ferries = set()
                for ferry_index, ferry in enumerate(self.ferries):
                    if location == ferry_at[ferry_index]:
                        ferry_signature = (
                            self.ferry_types[ferry_index],
                            ferry_at[ferry_index],
                            tuple(
                                index
                                for index, aboard in enumerate(truck_on)
                                if aboard == ferry
                            ),
                        )
                        if ferry_signature in processed_board_ferries:
                            continue
                        processed_board_ferries.add(ferry_signature)
                        if any(
                            package_in[package_index] == truck
                            and self.package_goals[package_index] == location
                            for package_index in range(len(self.packages))
                        ):
                            continue
                        aboard = sum(on == ferry for on in truck_on)
                        if aboard < self.game["Ferries"][ferry][2]:
                            useful_targets = [
                                package_at[package_index]
                                for package_index in range(len(self.packages))
                                if package_in[package_index] is None
                                and package_at[package_index]
                                != self.package_goals[package_index]
                                and truck_loaded_weight[truck_index]
                                    + self.package_weights[package_index]
                                    <= self.truck_capacities[truck_index]
                            ]
                            useful_targets.extend(
                                self.package_goals[package_index]
                                for package_index in range(len(self.packages))
                                if package_in[package_index] == truck
                            )
                            useful_targets.extend(
                                other_location
                                for other_index, other_location in enumerate(truck_at)
                                if other_index != truck_index
                                and other_location is not None
                            )
                            if not any(
                                self.truck_distances[port][task]
                                < self.truck_distances[location][task]
                                for port in self.ferry_served_ports[ferry_index]
                                for task in useful_targets
                            ):
                                continue
                            next_truck_at = list(truck_at)
                            next_truck_on = list(truck_on)
                            next_truck_at[truck_index] = None
                            next_truck_on[truck_index] = ferry
                            next_state = self._encode_state(
                                (
                                    tuple(next_truck_at),
                                    tuple(next_truck_on),
                                    ferry_at,
                                    package_at,
                                    package_in,
                                )
                            )
                            yield f"BOARD{{{truck},{ferry}}}", next_state
            else:
                # DISEMBARK
                ferry = truck_on[truck_index]
                ferry_index = self.ferry_index[ferry]
                location = ferry_at[ferry_index]
                next_truck_at = list(truck_at)
                next_truck_on = list(truck_on)
                next_truck_at[truck_index] = location
                next_truck_on[truck_index] = None
                next_state = self._encode_state(
                    (
                        tuple(next_truck_at),
                        tuple(next_truck_on),
                        ferry_at,
                        package_at,
                        package_in,
                    )
                )
                yield f"DISEMBARK{{{truck},{ferry}}}", next_state

        # 2. Ferry Actions (SAIL) - Full unconstrained generation to guarantee 100% optimality
        processed_sail_ferries = set()
        for ferry_index, ferry in enumerate(self.ferries):
            source = ferry_at[ferry_index]
            if (
                active_component is not None
                and self._movement_components[source] != active_component
            ):
                continue
            passengers = [
                truck_index
                for truck_index, aboard in enumerate(truck_on)
                if aboard == ferry
            ]
            ferry_signature = (
                self.ferry_types[ferry_index],
                source,
                tuple(passengers),
            )
            if ferry_signature in processed_sail_ferries:
                continue
            processed_sail_ferries.add(ferry_signature)
            if any(
                package_in[package_index] is not None
                and self.truck_index[package_in[package_index]] in passengers
                and self.package_goals[package_index] == source
                for package_index in range(len(self.packages))
            ):
                continue
            for target in self.ferry_served_ports[ferry_index]:
                if target != source:
                    if not passengers and target not in truck_at:
                        continue
                    if passengers:
                        useful_targets = {
                            package_at[package_index]
                            for package_index in range(len(self.packages))
                            if package_in[package_index] is None
                            and package_at[package_index]
                            != self.package_goals[package_index]
                            and any(
                            truck_loaded_weight[passenger]
                            + self.package_weights[package_index]
                            <= self.truck_capacities[passenger]
                            for passenger in passengers
                            )
                        }
                        useful_targets.update(
                            self.package_goals[package_index]
                            for package_index in range(len(self.packages))
                            if package_in[package_index] is not None
                            and self.truck_index[package_in[package_index]]
                            in passengers
                        )
                        useful_targets.update(
                            location
                            for truck_index, location in enumerate(truck_at)
                            if truck_index not in passengers and location is not None
                        )
                        if not any(
                            self.truck_distances[target][task]
                            < self.truck_distances[source][task]
                            for task in useful_targets
                        ):
                            continue
                    next_ferry_at = list(ferry_at)
                    next_ferry_at[ferry_index] = target
                    next_state = self._encode_state(
                        (
                            truck_at,
                            truck_on,
                            tuple(next_ferry_at),
                            package_at,
                            package_in,
                        )
                    )
                    yield f"SAIL{{{ferry},{source},{target}}}", next_state
    
    def goal_test(self, state):
        _, _, _, package_at, package_in = self._decode_state(state)
        return package_at == self.package_goals and all(
            truck is None for truck in package_in
        )

    def h_astar(self, node):
        tie_breaker = 0.999 * node.path_cost / (node.path_cost + 1)
        cached = self._heuristic_cache.get(node.state)
        if cached is not None:
            return cached - tie_breaker

        truck_at, truck_on, ferry_at, package_at, package_in = self._decode_state(
            node.state
        )
        
        t_locs = []
        truck_aboard = []
        for t_idx in range(self.num_trucks):
            loc = truck_at[t_idx]
            if loc is not None:
                t_locs.append(loc)
                truck_aboard.append(False)
            else:
                f_idx = self.ferry_index[truck_on[t_idx]]
                t_locs.append(ferry_at[f_idx])
                truck_aboard.append(True)

        def truck_distance_to(t_idx, destination):
            if not truck_aboard[t_idx]:
                source = truck_at[t_idx]
            else:
                ferry_idx = self.ferry_index[truck_on[t_idx]]
                source = self._onboard_nodes[ferry_idx, ferry_at[ferry_idx]]
            return self._transport_distances[source][destination]
                
        handling_actions = 0
        longest_required_travel = 0
        total_delivery_travel = 0
        total_delivery_action_cost = 0
        total_weighted_delivery_cost = 0
        total_package_road_moves = 0
        total_weighted_package_road_moves = 0
        total_package_sail_moves = 0
        total_weighted_package_sail_moves = 0
        ferry_required_package_counts = [0] * len(self.ferries)
        ferry_required_package_weights = [0] * len(self.ferries)
        ferry_required_board_counts = [0] * len(self.ferries)
        ferry_required_board_weights = [0] * len(self.ferries)
        ferry_required_for_pickup = [False] * len(self.ferries)
        ferry_required_board_components = [
            set() for _ in self.ferries
        ]
        ferry_required_goal_components = [
            set() for _ in self.ferries
        ]
        ferry_required_pairs = [{} for _ in self.ferries]
        ferry_group_package_counts = [0] * len(
            self._locations_without_ferry_groups
        )
        ferry_group_package_weights = [0] * len(
            self._locations_without_ferry_groups
        )
        ferry_group_board_counts = [0] * len(
            self._locations_without_ferry_groups
        )
        ferry_group_board_weights = [0] * len(
            self._locations_without_ferry_groups
        )
        ferry_group_required_for_pickup = [False] * len(
            self._locations_without_ferry_groups
        )
        ferry_group_board_components = [
            set() for _ in self._locations_without_ferry_groups
        ]
        ferry_group_goal_components = [
            set() for _ in self._locations_without_ferry_groups
        ]
        ferry_group_pairs = [
            {} for _ in self._locations_without_ferry_groups
        ]
        ferry_group_carriers = [
            set() for _ in self._locations_without_ferry_groups
        ]

        for p_idx, goal in enumerate(self.package_goals):
            p_in = package_in[p_idx]
            if p_in is None:
                p_loc = package_at[p_idx]
                source_location = p_loc
                total_delivery_travel += self.movement_distances[p_loc][goal]
                action_distance = self._transport_distances[p_loc][goal]
            else:
                t_idx = self.truck_index[p_in]
                source_location = t_locs[t_idx]
                total_delivery_travel += self.movement_distances[t_locs[t_idx]][goal]
                action_distance = truck_distance_to(t_idx, goal)
            weight = self.package_weights[p_idx]
            road_moves = self.package_road_distances[source_location][goal]
            sail_moves = self.package_sail_distances[source_location][goal]
            total_package_road_moves += road_moves
            total_weighted_package_road_moves += weight * road_moves
            total_package_sail_moves += sail_moves
            total_weighted_package_sail_moves += weight * sail_moves
            for ferry_index, component in enumerate(
                self._locations_without_ferry
            ):
                if component[source_location] != component[goal]:
                    ferry_required_package_counts[ferry_index] += 1
                    ferry_required_package_weights[ferry_index] += weight
                    ferry_required_goal_components[ferry_index].add(
                        component[goal]
                    )
                    pair = (
                        component[source_location],
                        component[goal],
                    )
                    pair_count, pair_weight = ferry_required_pairs[
                        ferry_index
                    ].get(pair, (0, 0))
                    ferry_required_pairs[ferry_index][pair] = (
                        pair_count + 1,
                        pair_weight + weight,
                    )
                    if not (
                        p_in is not None
                        and truck_on[self.truck_index[p_in]]
                        == self.ferries[ferry_index]
                    ):
                        ferry_required_board_counts[ferry_index] += 1
                        ferry_required_board_weights[ferry_index] += weight
                        ferry_required_board_components[ferry_index].add(
                            component[source_location]
                        )
                if (
                    p_in is None
                    and source_location != goal
                    and not any(
                        component[truck_location]
                        == component[source_location]
                        for truck_location in t_locs
                    )
                ):
                    ferry_required_for_pickup[ferry_index] = True
            for group_index, (_, component, ferry_indices) in enumerate(
                self._locations_without_ferry_groups
            ):
                if component[source_location] != component[goal]:
                    ferry_group_package_counts[group_index] += 1
                    ferry_group_package_weights[group_index] += weight
                    ferry_group_goal_components[group_index].add(
                        component[goal]
                    )
                    pair = (
                        component[source_location],
                        component[goal],
                    )
                    pair_count, pair_weight = ferry_group_pairs[
                        group_index
                    ].get(pair, (0, 0))
                    ferry_group_pairs[group_index][pair] = (
                        pair_count + 1,
                        pair_weight + weight,
                    )
                    if p_in is not None:
                        ferry_group_carriers[group_index].add(p_in)
                    if not (
                        p_in is not None
                        and any(
                            truck_on[self.truck_index[p_in]]
                            == self.ferries[ferry_index]
                            for ferry_index in ferry_indices
                        )
                    ):
                        ferry_group_board_counts[group_index] += 1
                        ferry_group_board_weights[group_index] += weight
                        ferry_group_board_components[group_index].add(
                            component[source_location]
                        )
                if (
                    p_in is None
                    and source_location != goal
                    and not any(
                        component[truck_location]
                        == component[source_location]
                        for truck_location in t_locs
                    )
                ):
                    ferry_group_required_for_pickup[group_index] = True
            total_delivery_action_cost += action_distance
            total_weighted_delivery_cost += weight * action_distance

            if p_in is None:
                p_loc = package_at[p_idx]
                if p_loc != goal:
                    min_d_reach = min(
                        (
                            truck_distance_to(t_idx, p_loc)
                            for t_idx in range(self.num_trucks)
                        ),
                        default=0,
                    )
                    required_travel = (
                        min_d_reach + self._transport_distances[p_loc][goal]
                    )
                    handling_actions += 2
                    longest_required_travel = max(
                        longest_required_travel, required_travel
                    )
            else:
                t_idx = self.truck_index[p_in]
                required_travel = min(
                    (
                        truck_distance_to(other_idx, goal)
                        for other_idx in range(self.num_trucks)
                    ),
                    default=float("inf"),
                )
                handling_actions += 1
                longest_required_travel = max(
                    longest_required_travel, required_travel
                )

        movement_bound = (
            math.ceil(total_delivery_travel / self.max_packages_per_move)
            if math.isfinite(total_delivery_travel)
            else float("inf")
        )
        action_movement_bound = (
            math.ceil(
                total_delivery_action_cost / self.max_packages_per_move
            )
            if math.isfinite(total_delivery_action_cost)
            else float("inf")
        )
        weighted_movement_bound = (
            math.ceil(total_weighted_delivery_cost / self.max_weight_per_move)
            if math.isfinite(total_weighted_delivery_cost)
            else float("inf")
        )
        road_movement_bound = max(
            (
                math.ceil(
                    total_package_road_moves / self.max_packages_per_truck
                )
                if math.isfinite(total_package_road_moves)
                else float("inf")
            ),
            (
                math.ceil(
                    total_weighted_package_road_moves
                    / self.max_weight_per_truck
                )
                if math.isfinite(total_weighted_package_road_moves)
                else float("inf")
            ),
        )
        if total_package_sail_moves:
            if self.max_packages_per_sail == 0 or self.max_weight_per_sail == 0:
                ferry_action_bound = float("inf")
            else:
                ferry_action_bound = 3 * max(
                    math.ceil(
                        total_package_sail_moves / self.max_packages_per_sail
                    ),
                    math.ceil(
                        total_weighted_package_sail_moves
                        / self.max_weight_per_sail
                    ),
                )
        else:
            ferry_action_bound = 0
        ferry_specific_movement_bound = 0
        for ferry_index, package_count in enumerate(ferry_required_package_counts):
            if package_count == 0 and not ferry_required_for_pickup[ferry_index]:
                continue
            package_capacity = self.ferry_packages_per_move[ferry_index]
            weight_capacity = self.ferry_weights_per_move[ferry_index]
            ferry = self.ferries[ferry_index]
            if (
                self.game["Ferries"][ferry][2] == 0
                or (
                    package_count
                    and (package_capacity == 0 or weight_capacity == 0)
                )
            ):
                ferry_specific_movement_bound = float("inf")
                break
            package_sails = (
                max(
                    math.ceil(package_count / package_capacity),
                    math.ceil(
                        ferry_required_package_weights[ferry_index]
                        / weight_capacity
                    ),
                    len(ferry_required_goal_components[ferry_index]),
                    sum(
                        max(
                            math.ceil(pair_count / package_capacity),
                            math.ceil(pair_weight / weight_capacity),
                        )
                        for pair_count, pair_weight in
                        ferry_required_pairs[ferry_index].values()
                    ),
                )
                if package_count
                else 0
            )
            (
                route_sails,
                carrier_repositions,
                carrier_truck_deficit,
            ) = _sail_count_with_reposition(
                ferry_required_pairs[ferry_index],
                package_capacity,
                weight_capacity,
                (ferry_index,),
                self.game["Ferries"][ferry][2],
                self._locations_without_ferry[ferry_index],
                ferry_at,
                t_locs,
            )
            package_sails = max(package_sails, route_sails)
            board_actions = max(
                math.ceil(
                    ferry_required_board_counts[ferry_index]
                    / self.max_packages_per_truck
                ),
                math.ceil(
                    ferry_required_board_weights[ferry_index]
                    / self.max_weight_per_truck
                ),
                len(ferry_required_board_components[ferry_index]),
            )
            disembark_actions = max(
                math.ceil(package_count / self.max_packages_per_truck),
                math.ceil(
                    ferry_required_package_weights[ferry_index]
                    / self.max_weight_per_truck
                ),
                len(ferry_required_goal_components[ferry_index]),
            )
            disembark_actions += carrier_repositions
            if carrier_truck_deficit:
                disembark_actions += (
                    carrier_truck_deficit - carrier_repositions
                )
                if not any(on == ferry for on in truck_on):
                    board_actions += 1
            if ferry_required_for_pickup[ferry_index]:
                if not any(on == ferry for on in truck_on):
                    board_actions = max(board_actions, 1)
                disembark_actions = max(disembark_actions, 1)
                package_sails = max(package_sails, 1)
            ferry_specific_movement_bound += (
                board_actions
                + 3 * max(
                    package_sails,
                    int(ferry_required_for_pickup[ferry_index]),
                )
                + disembark_actions
            )
        ferry_group_movement_bound = 0
        for group_index, (mask, _, ferry_indices) in enumerate(
            self._locations_without_ferry_groups
        ):
            package_count = ferry_group_package_counts[group_index]
            access_required = ferry_group_required_for_pickup[group_index]
            if package_count == 0 and not access_required:
                continue
            package_capacity = max(
                self.ferry_packages_per_move[ferry_index]
                for ferry_index in ferry_indices
            )
            weight_capacity = max(
                self.ferry_weights_per_move[ferry_index]
                for ferry_index in ferry_indices
            )
            if (
                all(
                    self.game["Ferries"][self.ferries[ferry_index]][2] == 0
                    for ferry_index in ferry_indices
                )
                or (
                    package_count
                    and (package_capacity == 0 or weight_capacity == 0)
                )
            ):
                ferry_group_movement_bound = float("inf")
                break
            package_sails = (
                max(
                    math.ceil(package_count / package_capacity),
                    math.ceil(
                        ferry_group_package_weights[group_index]
                        / weight_capacity
                    ),
                    len(ferry_group_goal_components[group_index]),
                    sum(
                        max(
                            math.ceil(pair_count / package_capacity),
                            math.ceil(pair_weight / weight_capacity),
                        )
                        for pair_count, pair_weight in
                        ferry_group_pairs[group_index].values()
                    ),
                )
                if package_count
                else 0
            )
            carrier_repositions = 0
            carrier_truck_deficit = 0
            if all(
                self.ferry_types[ferry_index]
                == self.ferry_types[ferry_indices[0]]
                for ferry_index in ferry_indices
            ):
                (
                    route_sails,
                    carrier_repositions,
                    carrier_truck_deficit,
                ) = _sail_count_with_reposition(
                    ferry_group_pairs[group_index],
                    package_capacity,
                    weight_capacity,
                    ferry_indices,
                    max(
                        self.game["Ferries"][self.ferries[ferry_index]][2]
                        for ferry_index in ferry_indices
                    ),
                    component,
                    ferry_at,
                    t_locs,
                )
                package_sails = max(package_sails, route_sails)
            board_actions = max(
                math.ceil(
                    ferry_group_board_counts[group_index]
                    / self.max_packages_per_truck
                ),
                math.ceil(
                    ferry_group_board_weights[group_index]
                    / self.max_weight_per_truck
                ),
                len(ferry_group_board_components[group_index]),
            )
            disembark_actions = max(
                math.ceil(package_count / self.max_packages_per_truck),
                math.ceil(
                    ferry_group_package_weights[group_index]
                    / self.max_weight_per_truck
                ),
                len(ferry_group_goal_components[group_index]),
            )
            disembark_actions += carrier_truck_deficit
            if carrier_truck_deficit and not any(
                truck_on[self.truck_index[truck]] in
                {self.ferries[ferry_index] for ferry_index in ferry_indices}
                for truck in self.trucks
            ):
                board_actions += 1
            if access_required:
                if not any(
                    truck_on[self.truck_index[truck]] in
                    {self.ferries[ferry_index] for ferry_index in ferry_indices}
                    for truck in self.trucks
                ):
                    board_actions = max(board_actions, 1)
                disembark_actions = max(disembark_actions, 1)
                package_sails = max(package_sails, 1)
            consolidation_actions = 2 * max(
                0,
                len(ferry_group_carriers[group_index]) - package_sails,
            )
            ferry_group_movement_bound = max(
                ferry_group_movement_bound,
                board_actions
                + 3 * package_sails
                + disembark_actions
                + consolidation_actions,
            )
        ferry_action_bound = max(
            ferry_action_bound,
            ferry_specific_movement_bound,
            ferry_group_movement_bound,
        )

        travel_bound = max(
            longest_required_travel,
            movement_bound,
            action_movement_bound,
            weighted_movement_bound,
            road_movement_bound + ferry_action_bound,
        )
        package_sources = []
        for package_index, truck in enumerate(package_in):
            if truck is None:
                package_sources.append(package_at[package_index])
                continue
            truck_index = self.truck_index[truck]
            ferry = truck_on[truck_index]
            if ferry is None:
                package_sources.append(truck_at[truck_index])
            else:
                ferry_index = self.ferry_index[ferry]
                package_sources.append(
                    self._ferry_state_nodes[
                        ferry_index, ferry_at[ferry_index]
                    ]
                )
        # A movement action traverses one graph edge, so disjoint bridge bounds add.
        truck_source_mask = 0
        for truck_index in range(self.num_trucks):
            if truck_at[truck_index] is not None:
                source = truck_at[truck_index]
            else:
                ferry_index = self.ferry_index[truck_on[truck_index]]
                source = self._ferry_state_nodes[
                    ferry_index, ferry_at[ferry_index]
                ]
            truck_source_mask |= 1 << source

        service_locations = set()
        for package_index, goal in enumerate(self.package_goals):
            if package_in[package_index] is None:
                location = package_at[package_index]
                if location != goal:
                    service_locations.update((location, goal))
            else:
                service_locations.add(goal)
        service_location_mask = 0
        for location in service_locations:
            service_location_mask |= 1 << location

        bridge_travel = 0
        road_bridge_travel = 0
        bridge_crossings = [[0, 0] for _ in self._transport_bridges]
        bridge_crossing_weights = [[0, 0] for _ in self._transport_bridges]
        for package_index, source in enumerate(package_sources):
            source_to_outside, outside_to_goal = self._bridge_crossings[source][
                self.package_goals[package_index]
            ]
            for direction, crossing_mask in enumerate(
                (source_to_outside, outside_to_goal)
            ):
                weight = self.package_weights[package_index]
                while crossing_mask:
                    bridge_bit = crossing_mask & -crossing_mask
                    bridge_index = bridge_bit.bit_length() - 1
                    bridge_crossings[bridge_index][direction] += 1
                    bridge_crossing_weights[bridge_index][direction] += weight
                    crossing_mask ^= bridge_bit

        for bridge_index, (
            cost,
            capacity,
            weight_capacity,
            is_road,
            side_mask,
        ) in enumerate(self._transport_bridges):
            crossings = bridge_crossings[bridge_index]
            crossing_weights = bridge_crossing_weights[bridge_index]

            truck_starts_inside = bool(side_mask & truck_source_mask)
            truck_starts_outside = bool(truck_source_mask & ~side_mask)
            needs_service_inside = bool(side_mask & service_location_mask)
            needs_service_outside = bool(service_location_mask & ~side_mask)
            if not truck_starts_inside and needs_service_inside and crossings[1] == 0:
                crossings[1] = 1
            if not truck_starts_outside and needs_service_outside and crossings[0] == 0:
                crossings[0] = 1

            edge_crossings = 0
            for direction in (0, 1):
                count_crossings = (
                    crossings[direction] + capacity - 1
                ) // capacity
                weight_crossings = (
                    crossing_weights[direction] + weight_capacity - 1
                ) // weight_capacity
                edge_crossings += max(count_crossings, weight_crossings)
            bridge_travel += cost * edge_crossings
            if is_road:
                road_bridge_travel += cost * edge_crossings
        travel_bound = max(travel_bound, bridge_travel)
        travel_bound = max(
            travel_bound,
            road_bridge_travel + ferry_action_bound,
        )
        truck_locations = {
            t_locs[t_idx]
            for t_idx in range(self.num_trucks)
            if not truck_aboard[t_idx]
        }
        required_locations = truck_locations | service_locations
        remaining = required_locations - truck_locations
        closest = {
            location: min(
                (
                    truck_distance_to(t_idx, location)
                    for t_idx in range(self.num_trucks)
                ),
                default=float("inf"),
            )
            for location in remaining
        }
        forest_travel = 0
        while closest:
            location = min(closest, key=closest.get)
            distance = closest.pop(location)
            if distance == float("inf"):
                break
            forest_travel += distance
            for other in closest:
                closest[other] = min(
                    closest[other],
                    self._transport_distances[location][other],
                )
        travel_bound = max(travel_bound, forest_travel)

        estimate = handling_actions + travel_bound
        if len(self._heuristic_cache) >= 300000:
            self._heuristic_cache.clear()
        self._heuristic_cache[node.state] = estimate
        return estimate - tie_breaker
    
def create_logistics_problem(game):
    print("<<create_logistics_problem")
    """ Create a logistics problem, based on the description.
    game - dictionary as described in pdf file"""
    return LogisticsProblem(game)


if __name__ == '__main__':
    ex1_check.main()
