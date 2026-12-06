from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from collections import deque
from typing import Any


@dataclass(frozen=True)
class MissionSearchResult:
    complete: bool
    turns: int
    expanded_states: int
    generated_joint_actions: int
    feasible_joint_actions: int
    duplicate_states: int
    unique_states: int
    search_complete: bool

    @property
    def search_space_reduction_pct(self) -> float:
        if not self.generated_joint_actions:
            return 0.0
        return 100 * (1 - self.unique_states / self.generated_joint_actions)


def bounded_mission_search(
    scenario: dict[str, Any], *, horizon: int = 8, state_limit: int = 100_000
) -> MissionSearchResult:
    """Explore a bounded joint mission state space with feasibility pruning.

    State combines all robot positions, integer energy/health, completed-task
    bits, visited-room bits, and hostile positions. Joint actions that violate
    energy, vertex, edge-swap, or immediate-threat constraints are pruned, and
    duplicate states reached at equal or later depth are discarded.
    """
    if horizon < 1 or state_limit < 1:
        raise ValueError("horizon and state_limit must be positive")
    graph = scenario["graph"]
    rooms = tuple(graph)
    room_index = {room: index for index, room in enumerate(rooms)}
    robots = scenario["robots"]
    objectives = scenario.get("objectives", [])
    hostiles = scenario.get("hostiles", [])
    stations = set(scenario.get("charging_rooms", []))
    objective_count = len(objectives)
    all_complete = (1 << objective_count) - 1
    adjacency = {
        room: tuple(
            (edge["target"], int(edge.get("energy", 1)))
            for edge in graph[room]
            if edge.get("open", True)
        )
        for room in rooms
    }
    abilities = [set(robot.get("abilities", [])) for robot in robots]
    max_energy = tuple(int(robot.get("max_energy", robot["energy"])) for robot in robots)

    def distances_from(start: str) -> dict[str, int]:
        distances = {start: 0}
        queue = deque([start])
        while queue:
            room = queue.popleft()
            for neighbor, _ in adjacency[room]:
                if neighbor not in distances:
                    distances[neighbor] = distances[room] + 1
                    queue.append(neighbor)
        return distances

    def pursue_next(
        hostile_room: str, robot_positions: tuple[str, ...], health: tuple[int, ...],
        detection_range: int,
    ) -> str:
        distances = distances_from(hostile_room)
        targets = [(distances.get(room, 10**9), robots[i]["id"], room)
                   for i, room in enumerate(robot_positions) if health[i] > 0]
        if not targets:
            return hostile_room
        if min(target[0] for target in targets) > detection_range:
            return hostile_room
        target = min(targets)[2]
        if target == hostile_room:
            return hostile_room
        for neighbor, _ in adjacency[hostile_room]:
            route_distance = distances_from(neighbor).get(target, 10**9)
            if route_distance < distances[target]:
                return neighbor
        return hostile_room

    initial_positions = tuple(robot["position"] for robot in robots)
    initial_visited = sum(1 << room_index[room] for room in initial_positions)
    initial = (
        initial_positions,
        tuple(int(robot["energy"]) for robot in robots),
        tuple(int(robot.get("health", 100)) for robot in robots),
        0,
        initial_visited,
        tuple(hostile["position"] for hostile in hostiles),
    )
    frontier = {initial}
    seen_depth = {initial: 0}
    generated = feasible = duplicates = expanded = 0
    turns = 0
    complete = all_complete == 0
    limit_reached = False

    for turn in range(1, horizon + 1):
        next_frontier = set()
        for state in frontier:
            if expanded >= state_limit:
                limit_reached = True
                break
            positions, energy, health, completed, visited, hostile_positions = state
            if completed == all_complete:
                complete, turns = True, turn - 1
                break
            expanded += 1
            choices = []
            for index, room in enumerate(positions):
                options = [(room, 0)]
                if health[index] > 0:
                    options.extend(adjacency[room])
                choices.append(options)
            combinations = list(product(*choices))
            generated += len(combinations)
            predicted_danger = set(hostile_positions)
            for hostile_index, hostile_room in enumerate(hostile_positions):
                predicted_danger.add(pursue_next(
                    hostile_room, positions, health,
                    int(hostiles[hostile_index].get("detection_range", 3)),
                ))

            for joint in combinations:
                destinations = tuple(option[0] for option in joint)
                costs = tuple(option[1] for option in joint)
                if any(costs[i] > energy[i] for i in range(len(robots))):
                    continue
                if len(set(destinations)) != len(destinations):
                    continue
                if any(
                    destinations[i] == positions[j] and destinations[j] == positions[i]
                    and positions[i] != positions[j]
                    for i in range(len(robots)) for j in range(i + 1, len(robots))
                ):
                    continue
                if any(
                    destinations[i] in predicted_danger and destinations[i] != positions[i]
                    for i in range(len(robots))
                ):
                    continue
                feasible += 1
                next_energy = [energy[i] - costs[i] for i in range(len(robots))]
                for i, destination in enumerate(destinations):
                    if destination in stations:
                        next_energy[i] = min(max_energy[i], next_energy[i] + 2)
                next_health = list(health)
                next_hostiles = tuple(
                    pursue_next(hostile_room, destinations, tuple(next_health),
                                int(hostiles[index].get("detection_range", 3)))
                    for index, hostile_room in enumerate(hostile_positions)
                )
                for hostile_room in next_hostiles:
                    for i, destination in enumerate(destinations):
                        if next_health[i] > 0 and destination == hostile_room:
                            next_health[i] = max(0, next_health[i] - 1)
                next_completed = completed
                for objective_index, objective in enumerate(objectives):
                    if next_completed & (1 << objective_index):
                        continue
                    for robot_index, destination in enumerate(destinations):
                        required = objective.get("required_ability")
                        if destination == objective["location"] and (
                            not required or required in abilities[robot_index]
                        ):
                            next_completed |= 1 << objective_index
                            break
                next_visited = visited
                for destination in destinations:
                    next_visited |= 1 << room_index[destination]
                successor = (
                    destinations, tuple(next_energy), tuple(next_health),
                    next_completed, next_visited, next_hostiles,
                )
                previous = seen_depth.get(successor)
                if previous is not None and previous <= turn:
                    duplicates += 1
                    continue
                seen_depth[successor] = turn
                next_frontier.add(successor)
        if complete or expanded >= state_limit:
            if expanded >= state_limit and not complete:
                limit_reached = True
            break
        if any(state[3] == all_complete for state in next_frontier):
            complete, turns = True, turn
            break
        frontier = next_frontier
        turns = turn
        if not frontier:
            break

    return MissionSearchResult(
        complete, turns, expanded, generated, feasible, duplicates,
        max(0, len(seen_depth) - 1), not limit_reached,
    )
