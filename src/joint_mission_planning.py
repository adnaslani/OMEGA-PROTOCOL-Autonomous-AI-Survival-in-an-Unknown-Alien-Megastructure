from __future__ import annotations

from dataclasses import dataclass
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
    horizon: int = 3,
    beam_width: int = 128,
    state_limit: int = 2_000,
) -> JointMissionSearchResult:
    """Run a bounded receding-horizon search over joint production mission states.

    State tracks every active robot's position, energy, and health; objective
    completion/collection; map knowledge; hostile positions; and the first
    joint action. Search is beam-bounded so it can run as part of each live turn.
    """
    active = [robot for robot in robots if robot.health > 0]
    if not active:
        return JointMissionSearchResult({}, 0, 0, 0, 0, 0, True)
    if horizon < 1 or beam_width < 1 or state_limit < 1:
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
    initial_known = frozenset(known_rooms)
    target_by_robot = tuple(targets.get(robot.id) for robot in active)
    objective_by_robot = tuple(objective_assignments.get(robot.id) for robot in active)
    hostile_initial = tuple(hostile.position for hostile in hostiles)
    distance_cache: dict[str, dict[str, int]] = {}
    energy_distance_cache: dict[str, float] = {}

    def distances_from(start: str) -> dict[str, int]:
        if start not in distance_cache:
            distance_cache[start] = _bfs(graph, start)
        return distance_cache[start]

    def energy_to_charger(start: str) -> float:
        if start not in energy_distance_cache:
            energy_distance_cache[start] = _energy_to_charger(graph, start, chargers)
        return energy_distance_cache[start]
    # A beam item is (priority, deterministic tie-break key, state).
    # state = positions, energy, health, objective-statuses, known rooms,
    # hostile positions, first joint action, accumulated utility.
    initial = (
        tuple(robot.position for robot in active),
        tuple(float(robot.energy) for robot in active),
        tuple(float(robot.health) for robot in active),
        objective_initial,
        initial_known,
        hostile_initial,
        (),
        0.0,
    )
    beam = [initial]
    best = initial
    expanded = generated = feasible = duplicates = pruned = 0
    complete_search = True

    def heuristic(state: tuple[Any, ...]) -> float:
        positions, energy, health, statuses, _known, enemy_rooms, _first, utility = state
        value = utility
        for robot_i, objective_id in enumerate(objective_by_robot):
            if objective_id not in objective_index:
                continue
            index = objective_index[objective_id]
            objective = objectives[index]
            if statuses[index] == 2:
                continue
            destination = objective.delivery_location if statuses[index] == 1 else objective.location
            if not destination:
                continue
            nearest = distances_from(positions[robot_i]).get(destination, 10_000)
            value += objective_reward[index] / (1.0 + nearest) * 0.55
        value += 0.015 * len(state[4])
        value += 0.008 * sum(health) + 0.002 * sum(energy)
        return value

    for depth in range(horizon):
        successors: dict[tuple[Any, ...], tuple[float, tuple[Any, ...]]] = {}
        for state in beam:
            if expanded >= state_limit:
                complete_search = False
                break
            expanded += 1
            positions, energy, health, statuses, known, enemy_rooms, first, utility = state
            options_by_robot: list[list[tuple[str, float]]] = []
            for i, room in enumerate(positions):
                options = [(room, 0.0)]
                if health[i] > 0:
                    goal = target_by_robot[i]
                    if goal:
                        for edge in graph.get(room, []):
                            if not edge.open or not edge.known or edge.energy > energy[i]:
                                continue
                            if chargers and energy[i] - edge.energy < energy_to_charger(edge.target):
                                continue
                            options.append((edge.target, float(edge.energy)))
                        options.sort(key=lambda pair: (distances_from(pair[0]).get(goal, 10_000), pair[0]))
                    else:
                        options = [(room, 0.0)]
                    options = options[:5]
                options_by_robot.append(options)

            combinations = product(*options_by_robot)
            for joint in combinations:
                generated += 1
                next_positions = tuple(option[0] for option in joint)
                costs = tuple(option[1] for option in joint)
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
                next_health = list(health)
                next_statuses = list(statuses)
                next_known = known | frozenset(next_positions)
                next_utility = utility - sum(costs) * 0.04
                for i, destination in enumerate(next_positions):
                    if destination in chargers:
                        next_energy[i] = min(max_energy[i], next_energy[i] + chargers[destination])
                for objective_i, objective in enumerate(objectives):
                    if next_statuses[objective_i] == 2:
                        continue
                    goal = objective.delivery_location if next_statuses[objective_i] == 1 else objective.location
                    for robot_i, destination in enumerate(next_positions):
                        if objective_by_robot[robot_i] != objective.id:
                            continue
                        if destination != goal:
                            continue
                        required = "carry" if next_statuses[objective_i] == 1 else objective.required_ability
                        if required and required not in abilities[robot_i]:
                            continue
                        if next_statuses[objective_i] == 0 and objective.delivery_location:
                            next_statuses[objective_i] = 1
                            next_utility += objective_reward[objective_i] * 0.12
                        else:
                            next_statuses[objective_i] = 2
                            next_utility += objective_reward[objective_i]
                        break
                next_enemies = tuple(
                    _hostile_next(graph, hostile, next_positions, next_health,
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
                    tuple(next_statuses), next_known, next_enemies, first_action,
                    next_utility,
                )
                key = successor[:6]
                score = heuristic(successor)
                previous = successors.get(key)
                if previous is not None:
                    duplicates += 1
                    if previous[0] >= score:
                        continue
                successors[key] = (score, successor)
        if not successors:
            break
        ranked = sorted(successors.values(), key=lambda item: (-item[0], item[1][0], item[1][5]))
        if len(ranked) > beam_width:
            pruned += len(ranked) - beam_width
            ranked = ranked[:beam_width]
            complete_search = False
        beam = [item[1] for item in ranked]
        candidate = beam[0]
        if heuristic(candidate) > heuristic(best):
            best = candidate
    return JointMissionSearchResult(
        dict(best[6]), expanded, generated, feasible, duplicates, pruned, complete_search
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
