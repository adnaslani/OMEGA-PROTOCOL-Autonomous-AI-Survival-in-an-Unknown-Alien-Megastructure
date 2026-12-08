from __future__ import annotations

from dataclasses import dataclass
from copy import copy
from itertools import product
import heapq
from typing import Any


@dataclass(frozen=True)
class JointMissionSearchResult:
    first_moves: dict[str, str]
    expanded_states: int
    generated_joint_actions: int
    feasible_joint_actions: int
    duplicate_states: int
    pruned_states: int
    search_complete: bool
    unique_states: int = 0
    search_space_reduction_pct: float = 0.0
    action_limit_hit: bool = False
    robots_planned: int = 0
    objectives_planned: int = 0


def search_joint_mission(
    *,
    graph: dict[str, list[Any]],
    robots: list[Any],
    objectives: list[Any],
    hostiles: list[Any],
    targets: dict[str, str],
    objective_assignments: dict[str, str],
    chargers: dict[str, float],
    known_rooms: set[str],
    extraction_points: tuple[str, ...] = (),
    blocked_extraction_points: set[str] | None = None,
    future_events: list[dict[str, Any]] | None = None,
    current_turn: int = 0,
    applied_event_ids: set[str] | None = None,
    communication_connected: dict[str, bool] | None = None,
    communication_restore_turns: dict[str, int] | None = None,
    horizon: int = 3,
    beam_width: int = 128,
    state_limit: int = 2_000,
    joint_action_limit: int = 50_000,
) -> JointMissionSearchResult:
    """Run a bounded receding-horizon search over joint production mission states.

    State tracks active robot positions, energy, health, cargo ownership/loads,
    objective completion, visited rooms, hostile positions, and the first joint
    action. Search is bounded so it can run as part of each live turn.
    """
    active = [robot for robot in robots if robot.health > 0]
    if not active:
        return JointMissionSearchResult({}, 0, 0, 0, 0, 0, True)
    if horizon < 1 or beam_width < 1 or state_limit < 1 or joint_action_limit < 1:
        raise ValueError("joint-search limits must be positive")

    robot_ids = tuple(robot.id for robot in active)
    max_energy = tuple(float(robot.max_energy or robot.energy) for robot in active)
    abilities = tuple(robot.capabilities for robot in active)
    objective_ids = tuple(objective.id for objective in objectives)
    objective_index = {objective_id: index for index, objective_id in enumerate(objective_ids)}
    objective_reward = tuple(float(objective.reward) for objective in objectives)
    objective_initial = tuple(
        2 if objective.complete else 1 if objective.collected else 0
        for objective in objectives
    )
    robot_index = {robot.id: index for index, robot in enumerate(active)}
    initial_carriers = tuple(
        robot_index.get(objective.carrier_id, -1) if objective.collected else -1
        for objective in objectives
    )
    initial_loads = [0.0] * len(active)
    for index, objective in enumerate(objectives):
        owner = initial_carriers[index]
        if owner >= 0:
            initial_loads[owner] += float(objective.cargo_weight)
    cargo_capacities = tuple(float(robot.cargo_capacity) for robot in active)
    extraction_points = tuple(
        room for room in extraction_points
        if room not in (blocked_extraction_points or set())
    )
    delivery_targets = tuple(
        objective.delivery_location
        or _nearest_extraction(graph, objective.location, extraction_points)
        for objective in objectives
    )
    forecasts = _forecast_events(
        graph, chargers, extraction_points, future_events or [], current_turn,
        horizon, applied_event_ids or set(), robot_ids,
        communication_connected or {}, communication_restore_turns or {},
    )
    initial_known = frozenset(known_rooms)
    target_by_robot = tuple(targets.get(robot.id) for robot in active)
    objective_by_robot = tuple(objective_assignments.get(robot.id) for robot in active)
    hostile_initial = tuple(hostile.position for hostile in hostiles)
    communication_initial = tuple(
        (communication_connected or {}).get(robot_id, True) for robot_id in robot_ids
    )
    distance_cache: dict[tuple[int, str], dict[str, int]] = {}
    reverse_distance_cache: dict[tuple[int, str], dict[str, int]] = {}
    reverse_graph_cache: dict[int, dict[str, list[str]]] = {}
    energy_distance_cache: dict[tuple[int, str], float] = {}
    active_graph = graph
    active_chargers = chargers
    active_extractions = extraction_points
    active_revealed: set[str] = set()
    active_damage: tuple[float, ...] = tuple(0.0 for _ in active)
    active_depth = 0

    def distances_from(start: str) -> dict[str, int]:
        key = (active_depth, start)
        if key not in distance_cache:
            distance_cache[key] = _bfs(active_graph, start)
        return distance_cache[key]

    def distances_to(target: str) -> dict[str, int]:
        """Return distances to a fixed goal, doing one reverse BFS per goal/depth."""
        key = (active_depth, target)
        if key not in reverse_distance_cache:
            reverse = reverse_graph_cache.get(active_depth)
            if reverse is None:
                reverse = {room: [] for room in active_graph}
                for source, edges in active_graph.items():
                    for edge in edges:
                        if edge.open and edge.known and edge.target in reverse:
                            reverse[edge.target].append(source)
                reverse_graph_cache[active_depth] = reverse
            distances = {target: 0}
            queue = [target]
            for room in queue:
                for predecessor in reverse.get(room, ()):
                    if predecessor not in distances:
                        distances[predecessor] = distances[room] + 1
                        queue.append(predecessor)
            reverse_distance_cache[key] = distances
        return reverse_distance_cache[key]

    def energy_to_charger(start: str) -> float:
        key = (active_depth, start)
        if key not in energy_distance_cache:
            energy_distance_cache[key] = _energy_to_charger(active_graph, start, active_chargers)
        return energy_distance_cache[key]
    # State is positions, energy, health, objective statuses, carriers, cargo
    # loads, known rooms, hostiles, first action, and accumulated utility.
    initial = (
        tuple(robot.position for robot in active),
        tuple(float(robot.energy) for robot in active),
        tuple(float(robot.health) for robot in active),
        objective_initial,
        initial_carriers,
        tuple(initial_loads),
        initial_known,
        communication_initial,
        hostile_initial,
        (),
        0.0,
    )
    beam = [initial]
    best = initial
    expanded = generated = feasible = duplicates = pruned = 0
    complete_search = True
    unique_state_keys: set[tuple[Any, ...]] = set()
    action_limit_hit = False

    def heuristic(state: tuple[Any, ...]) -> float:
        positions, energy, health, statuses, carriers, _loads, _known, _comms, enemy_rooms, _first, utility = state
        value = utility
        for index, objective in enumerate(objectives):
            if statuses[index] == 2:
                continue
            if statuses[index] == 1:
                owner = carriers[index]
                if owner < 0:
                    continue
                destination = (
                    _nearest_extraction(active_graph, positions[owner], active_extractions)
                    if extraction_points else delivery_targets[index]
                )
                robot_i = owner
            else:
                owners = [i for i, assigned in enumerate(objective_by_robot) if assigned == objective.id]
                if not owners:
                    continue
                robot_i = owners[0]
                destination = objective.location
            if not destination:
                continue
            nearest = distances_to(destination).get(positions[robot_i], 10_000)
            value += objective_reward[index] / (1.0 + nearest) * 0.55
        value += 0.015 * len(_known)
        value += 0.008 * sum(health) + 0.002 * sum(energy)
        return value

    for depth in range(horizon):
        active_depth = depth
        forecast = forecasts[depth]
        active_graph = forecast["graph"]
        active_chargers = forecast["chargers"]
        active_extractions = forecast["extractions"]
        active_revealed = forecast["revealed"]
        active_damage = forecast["damage"]
        active_comms = forecast["communication"]
        successors: dict[tuple[Any, ...], tuple[float, tuple[Any, ...]]] = {}
        for state in beam:
            if expanded >= state_limit:
                complete_search = False
                break
            expanded += 1
            positions, energy, health, statuses, carriers, loads, known, _comms, enemy_rooms, first, utility = state
            effective_health = tuple(
                max(0.0, health[index] - active_damage[index])
                for index in range(len(active))
            )
            options_by_robot: list[list[tuple[str, float, float]]] = []
            for i, room in enumerate(positions):
                options = [(room, 0.0, 0.0)]
                if effective_health[i] > 0:
                    goal = target_by_robot[i]
                    for objective_i, objective_id in enumerate(objective_by_robot):
                        if objective_id and carriers[objective_index[objective_id]] == i:
                            goal = (
                                _nearest_extraction(active_graph, room, active_extractions)
                                if extraction_points
                                else delivery_targets[objective_index[objective_id]]
                            )
                            break
                    if goal:
                        for edge in active_graph.get(room, []):
                            if not edge.open or not edge.known or edge.energy > energy[i]:
                                continue
                            if active_chargers and energy[i] - edge.energy < energy_to_charger(edge.target):
                                continue
                            options.append((edge.target, float(edge.energy), float(edge.risk)))
                        goal_distances = distances_to(goal)
                        options.sort(key=lambda pair: (goal_distances.get(pair[0], 10_000), pair[0]))
                    else:
                        options = [(room, 0.0, 0.0)]
                    # Bound the joint branching factor as team size grows.
                    # Small teams retain richer movement choices; larger teams
                    # keep a compact, goal-directed action set.
                    per_robot_limit = 5 if len(active) <= 3 else 3 if len(active) <= 6 else 2
                    options = options[:per_robot_limit]
                options_by_robot.append(options)

            combinations = product(*options_by_robot)
            for joint in combinations:
                if generated >= joint_action_limit:
                    action_limit_hit = True
                    complete_search = False
                    break
                generated += 1
                next_positions = tuple(option[0] for option in joint)
                costs = tuple(option[1] for option in joint)
                risks = tuple(option[2] for option in joint)
                if len(set(next_positions)) != len(next_positions):
                    pruned += 1
                    continue
                if any(
                    next_positions[i] == positions[j]
                    and next_positions[j] == positions[i]
                    and positions[i] != positions[j]
                    for i in range(len(active)) for j in range(i + 1, len(active))
                ):
                    pruned += 1
                    continue
                if any(
                    next_positions[i] in enemy_rooms and next_positions[i] != positions[i]
                    for i in range(len(active))
                ):
                    pruned += 1
                    continue
                feasible += 1
                next_energy = [max(0.0, energy[i] - costs[i]) for i in range(len(active))]
                next_health = list(effective_health)
                next_statuses = list(statuses)
                next_carriers = list(carriers)
                next_loads = list(loads)
                next_known = known | frozenset(next_positions) | frozenset(active_revealed)
                next_utility = utility - sum(costs) * 0.04 - sum(risks) * 0.02
                for i, destination in enumerate(next_positions):
                    if destination in active_chargers:
                        next_energy[i] = min(max_energy[i], next_energy[i] + active_chargers[destination])
                for objective_i, objective in enumerate(objectives):
                    if next_statuses[objective_i] == 2:
                        continue
                    if next_statuses[objective_i] == 1:
                        robot_i = next_carriers[objective_i]
                        goal = (
                            _nearest_extraction(active_graph, positions[robot_i], active_extractions)
                            if extraction_points
                            else delivery_targets[objective_i]
                        )
                        if robot_i < 0 or not goal or next_positions[robot_i] != goal:
                            continue
                        next_statuses[objective_i] = 2
                        next_loads[robot_i] = max(
                            0.0, next_loads[robot_i] - float(objective.cargo_weight)
                        )
                        next_carriers[objective_i] = -1
                        next_utility += objective_reward[objective_i]
                        continue
                    robot_i = next((i for i, assigned in enumerate(objective_by_robot)
                                    if assigned == objective.id), -1)
                    if robot_i < 0 or next_positions[robot_i] != objective.location:
                        continue
                    required = objective.required_ability
                    if required and required not in abilities[robot_i]:
                        continue
                    extraction_target = (
                        _nearest_extraction(active_graph, objective.location, active_extractions)
                        if extraction_points
                        else delivery_targets[objective_i]
                    )
                    if extraction_target and objective.kind == "artifact":
                        if "carry" not in abilities[robot_i]:
                            continue
                        weight = float(objective.cargo_weight)
                        if next_loads[robot_i] + weight > cargo_capacities[robot_i]:
                            continue
                        next_statuses[objective_i] = 1
                        next_carriers[objective_i] = robot_i
                        next_loads[robot_i] += weight
                    else:
                        next_statuses[objective_i] = 2
                        next_utility += objective_reward[objective_i]
                next_enemies = tuple(
                    _hostile_next(active_graph, hostile, next_positions, next_health,
                                  hostiles[i].detection_range if i < len(hostiles) else 3,
                                  distances_from)
                    for i, hostile in enumerate(enemy_rooms)
                )
                for enemy in next_enemies:
                    for i, destination in enumerate(next_positions):
                        if next_health[i] > 0 and destination == enemy:
                            next_health[i] = max(0.0, next_health[i] - 10.0)
                            next_utility -= 0.3
                first_action = first or tuple(
                    (robot_ids[i], next_positions[i]) for i in range(len(active))
                )
                successor = (
                    next_positions, tuple(next_energy), tuple(next_health),
                    tuple(next_statuses), tuple(next_carriers), tuple(next_loads),
                    next_known, active_comms, next_enemies, first_action, next_utility,
                )
                key = successor[:9]
                score = heuristic(successor)
                previous = successors.get(key)
                if previous is not None:
                    duplicates += 1
                    if previous[0] >= score:
                        continue
                successors[key] = (score, successor)
            if action_limit_hit:
                break
        if not successors:
            break
        unique_state_keys.update((depth, key) for key in successors)
        ranked = sorted(successors.values(), key=lambda item: (-item[0], item[1][0], item[1][8]))
        if len(ranked) > beam_width:
            pruned += len(ranked) - beam_width
            ranked = ranked[:beam_width]
            complete_search = False
        beam = [item[1] for item in ranked]
        candidate = beam[0]
        if heuristic(candidate) > heuristic(best):
            best = candidate
        if action_limit_hit:
            break
    reduction_pct = (
        100.0 * (1.0 - len(unique_state_keys) / generated)
        if generated else 0.0
    )
    return JointMissionSearchResult(
        dict(best[9]), expanded, generated, feasible, duplicates, pruned,
        complete_search, len(unique_state_keys), reduction_pct,
        action_limit_hit, len(active), len(objectives),
    )


def _bfs(graph: dict[str, list[Any]], start: str) -> dict[str, int]:
    distances = {start: 0}
    queue = [start]
    for room in queue:
        for edge in graph.get(room, []):
            if not edge.open or not edge.known or edge.target in distances:
                continue
            distances[edge.target] = distances[room] + 1
            queue.append(edge.target)
    return distances


def _energy_to_charger(graph: dict[str, list[Any]], start: str, chargers: dict[str, float]) -> float:
    if start in chargers:
        return 0.0
    distances = {start: 0.0}
    frontier = [(0.0, start)]
    while frontier:
        energy, room = heapq.heappop(frontier)
        if energy != distances[room]:
            continue
        if room in chargers:
            return energy
        for edge in graph.get(room, []):
            if not edge.open or not edge.known:
                continue
            candidate = energy + edge.energy
            if candidate < distances.get(edge.target, float("inf")):
                distances[edge.target] = candidate
                heapq.heappush(frontier, (candidate, edge.target))
    return float("inf")


def _nearest_extraction(
    graph: dict[str, list[Any]], start: str, extraction_points: tuple[str, ...]
) -> str | None:
    goals = set(extraction_points)
    if not goals:
        return None
    distances = {start: 0.0}
    frontier = [(0.0, start)]
    while frontier:
        cost, room = heapq.heappop(frontier)
        if cost != distances.get(room):
            continue
        if room in goals:
            return room
        for edge in graph.get(room, []):
            if not edge.open or not edge.known:
                continue
            candidate = cost + float(edge.energy)
            if candidate < distances.get(edge.target, float("inf")):
                distances[edge.target] = candidate
                heapq.heappush(frontier, (candidate, edge.target))
    return None


def _forecast_events(
    graph: dict[str, list[Any]],
    chargers: dict[str, float],
    extraction_points: tuple[str, ...],
    events: list[dict[str, Any]],
    current_turn: int,
    horizon: int,
    applied_ids: set[str],
    robot_ids: tuple[str, ...],
    communication_connected: dict[str, bool],
    communication_restore_turns: dict[str, int],
) -> list[dict[str, Any]]:
    """Forecast deterministic map/resource events without mutating the world."""
    robot_index = {robot_id: index for index, robot_id in enumerate(robot_ids)}
    active_graph = graph
    active_chargers = dict(chargers)
    active_extractions = set(extraction_points)
    active_communication = dict(communication_connected)
    restore_turns = dict(communication_restore_turns)
    revealed: set[str] = set()
    snapshots = []
    for depth in range(horizon):
        absolute_turn = current_turn + depth
        for robot_id, restore_turn in list(restore_turns.items()):
            if restore_turn <= absolute_turn:
                active_communication[robot_id] = True
                del restore_turns[robot_id]
        damage = [0.0] * len(robot_ids)
        due = [] if depth == 0 else [
            event for index, event in enumerate(events)
            if event.get("turn") == current_turn + depth
            and event.get("id", f"event-{index + 1}") not in applied_ids
        ]
        for event in due:
            event_type = event.get("type")
            if event_type == "damage_robot":
                index = robot_index.get(event.get("robot_id"))
                if index is not None:
                    damage[index] += float(event.get("damage", 0.0))
            elif event_type == "communication_loss":
                duration = int(event.get("duration", 1))
                for robot_id in event.get("robot_ids", []):
                    if robot_id in active_communication:
                        active_communication[robot_id] = False
                        restore_turns[robot_id] = absolute_turn + duration
            elif event_type == "communication_restore":
                for robot_id in event.get("robot_ids", []):
                    if robot_id in active_communication:
                        active_communication[robot_id] = True
                        restore_turns.pop(robot_id, None)
            elif event_type == "reactor_shutdown":
                active_chargers = dict(active_chargers)
                active_chargers.pop(event.get("room"), None)
            elif event_type == "block_extraction":
                active_extractions.discard(event.get("room"))
            elif event_type in {"close_edge", "open_edge", "corridor_collapse", "hazard_appearance", "reveal_room"}:
                edge_changes: dict[str, list[Any]] = {}

                def edit(source: str, edge_index: int, update: Any) -> None:
                    edges = edge_changes.setdefault(source, list(active_graph.get(source, [])))
                    edge = copy(edges[edge_index])
                    update(edge)
                    edges[edge_index] = edge

                if event_type == "reveal_room":
                    room = event.get("room")
                    if room in active_graph:
                        revealed.add(room)
                        for source, edges in active_graph.items():
                            for index, edge in enumerate(edges):
                                if source == room or edge.target == room:
                                    edit(source, index, lambda item: setattr(item, "known", True))
                elif event_type == "hazard_appearance":
                    room = event.get("room")
                    risk = float(event.get("risk", 0.0))
                    if room in active_graph and risk > 0:
                        for source, edges in active_graph.items():
                            for index, edge in enumerate(edges):
                                if source == room or edge.target == room:
                                    edit(source, index, lambda item, amount=risk: setattr(item, "risk", item.risk + amount))
                else:
                    source_room, target_room = event.get("source"), event.get("target")
                    for source, edges in active_graph.items():
                        for index, edge in enumerate(edges):
                            if {source, edge.target} != {source_room, target_room}:
                                continue
                            if event_type == "open_edge" and not edge.collapsed:
                                edit(source, index, lambda item: setattr(item, "open", True))
                            elif event_type in {"close_edge", "corridor_collapse"}:
                                def close(item: Any, collapse: bool = event_type == "corridor_collapse") -> None:
                                    item.open = False
                                    item.collapsed = item.collapsed or collapse
                                edit(source, index, close)
                if edge_changes:
                    active_graph = dict(active_graph)
                    active_graph.update(edge_changes)
        snapshots.append({
            "graph": active_graph,
            "chargers": active_chargers,
            "extractions": tuple(sorted(active_extractions)),
            "revealed": frozenset(revealed),
            "damage": tuple(damage),
            "communication": tuple(active_communication.get(robot_id, True) for robot_id in robot_ids),
        })
    return snapshots


def _hostile_next(graph: dict[str, list[Any]], hostile: str, robots: tuple[str, ...], health: list[float], detection_range: int, distances_from: Any) -> str:
    distances = distances_from(hostile)
    targets = sorted((distances.get(room, 10_000), room) for i, room in enumerate(robots) if health[i] > 0)
    if not targets or targets[0][0] > detection_range:
        return hostile
    target = targets[0][1]
    candidates = [edge.target for edge in graph.get(hostile, []) if edge.open and edge.known]
    if not candidates:
        return hostile
    target_distances = distances_from(target)
    return min(candidates, key=lambda room: (target_distances.get(room, 10_000), room))
