from __future__ import annotations

"""Small, dependency-free OMEGA PROTOCOL simulation starter."""

from dataclasses import dataclass, field
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from src.navigation import SearchResult, dijkstra_tree, heuristic_scale, search
from src.task_allocation import greedy_assignment, maximum_weight_assignment


@dataclass
class Edge:
    target: str
    cost: float = 1.0
    energy: float = 1.0
    risk: float = 0.0
    known: bool = True
    open: bool = True


@dataclass
class Robot:
    id: str
    role: str
    position: str
    energy: float
    abilities: list[str] = field(default_factory=list)


@dataclass
class Objective:
    id: str
    kind: str
    location: str
    reward: float
    required_ability: str | None = None
    complete: bool = False


class World:
    def __init__(self, data: dict[str, Any]):
        self.graph: dict[str, list[Edge]] = {
            room: [Edge(**edge) for edge in edges]
            for room, edges in data["graph"].items()
        }
        self.coordinates: dict[str, tuple[float, float]] = {
            room: tuple(point) for room, point in data.get("coordinates", {}).items()
        }
        self.robots = [Robot(**robot) for robot in data["robots"]]
        self.objectives = [Objective(**obj) for obj in data["objectives"]]
        self.turn = 0
        self.score = 0.0
        self.discovered = set(data.get("initially_known", self.graph.keys()))
        self.search_metrics = {"expanded_nodes": 0, "frontier_pushes": 0, "calls": 0}
        self.coordination_metrics = {
            "blocked_moves": 0,
            "rerouted_moves": 0,
            "prevented_conflicts": 0,
            "yield_moves": 0,
        }
        self.assignment_metrics = {
            "strategy": "optimal",
            "candidate_pairs": 0,
            "total_utility": 0.0,
            "assigned_robots": 0,
        }
        self._heuristic_scale_cache: dict[float, float] = {}

    def find_path(
        self,
        start: str,
        goal: str,
        *,
        algorithm: str = "dijkstra",
        risk_weight: float = 2.0,
        forbidden_nodes: set[str] | None = None,
        forbidden_edges: set[tuple[str, str]] | None = None,
    ) -> SearchResult:
        scale = None
        if algorithm.lower() == "astar":
            scale = self._heuristic_scale_cache.get(risk_weight)
            if scale is None:
                scale = heuristic_scale(self.graph, self.coordinates, risk_weight)
                self._heuristic_scale_cache[risk_weight] = scale
        result = search(
            self.graph,
            start,
            goal,
            algorithm=algorithm,
            risk_weight=risk_weight,
            coordinates=self.coordinates,
            precomputed_heuristic_scale=scale,
            forbidden_nodes=forbidden_nodes,
            forbidden_edges=forbidden_edges,
        )
        self.search_metrics["expanded_nodes"] += result.expanded_nodes
        self.search_metrics["frontier_pushes"] += result.frontier_pushes
        self.search_metrics["calls"] += 1
        return result

    def invalidate_navigation_cache(self) -> None:
        """Clear heuristic preprocessing after changing map links or edge costs."""
        self._heuristic_scale_cache.clear()

    def path(self, start: str, goal: str, risk_weight: float = 2.0) -> list[str] | None:
        """Compatibility helper returning the default optimal route."""
        return self.find_path(start, goal, risk_weight=risk_weight).path

    def assign(
        self,
        *,
        strategy: str = "optimal",
        energy_weight: float = 0.5,
        route_cost_weight: float = 0.25,
    ) -> dict[str, Objective]:
        """Assign unique objectives by maximum total reward-adjusted utility."""
        normalized_strategy = strategy.lower()
        if normalized_strategy not in {"optimal", "greedy"}:
            raise ValueError("strategy must be 'optimal' or 'greedy'")
        if (
            not math.isfinite(energy_weight)
            or not math.isfinite(route_cost_weight)
            or energy_weight < 0
            or route_cost_weight < 0
        ):
            raise ValueError("assignment penalty weights must be finite and non-negative")
        objectives = [objective for objective in self.objectives if not objective.complete]
        trees = {}
        utilities = {}
        for robot in self.robots:
            tree = trees.get(robot.position)
            if tree is None:
                tree = dijkstra_tree(self.graph, robot.position)
                trees[robot.position] = tree
                self.search_metrics["expanded_nodes"] += tree.expanded_nodes
                self.search_metrics["frontier_pushes"] += tree.frontier_pushes
                self.search_metrics["calls"] += 1
            for objective in objectives:
                if objective.required_ability and objective.required_ability not in robot.abilities:
                    continue
                route = tree.path_to(objective.location)
                if route is None:
                    continue
                travel_energy = sum(
                    self.edge(source, target).energy
                    for source, target in zip(route, route[1:])
                )
                if travel_energy > robot.energy:
                    continue
                route_cost = tree.distances[objective.location]
                utilities[(robot.id, objective.id)] = (
                    objective.reward
                    - energy_weight * travel_energy
                    - route_cost_weight * route_cost
                )

        robot_ids = [robot.id for robot in self.robots]
        objective_ids = [objective.id for objective in objectives]
        if normalized_strategy == "optimal":
            result = maximum_weight_assignment(robot_ids, objective_ids, utilities)
        elif normalized_strategy == "greedy":
            result = greedy_assignment(robot_ids, objective_ids, utilities)
        objective_by_id = {objective.id: objective for objective in objectives}
        self.assignment_metrics = {
            "strategy": normalized_strategy,
            "candidate_pairs": len(utilities),
            "total_utility": result.total_utility,
            "assigned_robots": result.matched_robots,
        }
        return {
            robot_id: objective_by_id[objective_id]
            for robot_id, objective_id in result.assignments.items()
        }

    def edge(self, source: str, target: str) -> Edge:
        return next(edge for edge in self.graph[source] if edge.target == target)

    def step(self) -> list[str]:
        """Plan one collision-free simultaneous movement step for all assigned robots."""
        self.turn += 1
        log = []
        assignments = self.assign()
        candidates = []

        for robot in self.robots:
            objective = assignments.get(robot.id)
            if not objective:
                continue
            if robot.position == objective.location:
                objective.complete = True
                self.score += objective.reward
                log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
                continue
            baseline = self.find_path(robot.position, objective.location).path
            if not baseline or len(baseline) < 2:
                continue
            baseline_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(baseline, baseline[1:])
            )
            priority = objective.reward / max(baseline_energy, 1.0)
            candidates.append(( -priority, robot.id, robot, objective, baseline))

        candidates.sort(key=lambda item: (item[0], item[1]))
        occupancy = Counter(robot.position for robot in self.robots)
        reserved_destinations: set[str] = set()
        reserved_edges: set[tuple[str, str]] = set()
        active_routes = [baseline for _, _, _, _, baseline in candidates]
        route_rooms = {room for route in active_routes for room in route[1:]}
        mission_destinations = {objective.location for objective in assignments.values()}
        moving_robot_ids = {robot.id for _, _, robot, _, _ in candidates}

        # Robots with no active assignment step aside when they occupy another
        # robot's planned route. This prevents completed objectives from
        # permanently blocking narrow passages.
        for robot in sorted(self.robots, key=lambda item: item.id):
            if robot.id in moving_robot_ids or robot.position not in route_rooms:
                continue
            alternatives = []
            for edge in self.graph.get(robot.position, []):
                if not edge.open or not edge.known:
                    continue
                edge_key = tuple(sorted((robot.position, edge.target)))
                if occupancy[edge.target] or edge.target in route_rooms:
                    continue
                if edge.target in mission_destinations or edge.target in reserved_destinations:
                    continue
                if edge_key in reserved_edges or robot.energy < edge.energy:
                    continue
                alternatives.append((edge.cost + edge.risk, edge.energy, edge.target, edge))
            if not alternatives:
                continue
            _, _, _, edge = min(alternatives, key=lambda item: item[:3])
            previous_position = robot.position
            occupancy[previous_position] -= 1
            if occupancy[previous_position] <= 0:
                del occupancy[previous_position]
            occupancy[edge.target] += 1
            robot.position = edge.target
            robot.energy -= edge.energy
            reserved_destinations.add(edge.target)
            reserved_edges.add(tuple(sorted((previous_position, edge.target))))
            self.coordination_metrics["yield_moves"] += 1
            self.discovered.add(edge.target)
            log.append(f"{robot.id}: yielded passage to {edge.target} (-{edge.energy:g} energy)")

        for _, _, robot, objective, baseline in candidates:
            occupied_by_others = {
                room
                for room, count in occupancy.items()
                if room != robot.position or count > 1
            }
            forbidden_nodes = occupied_by_others | reserved_destinations
            intended_edge = tuple(sorted((robot.position, baseline[1])))
            baseline_conflict = (
                baseline[1] in forbidden_nodes or intended_edge in reserved_edges
            )
            if baseline_conflict:
                self.coordination_metrics["prevented_conflicts"] += 1
            route = self.find_path(
                robot.position,
                objective.location,
                forbidden_nodes=forbidden_nodes,
                forbidden_edges=reserved_edges,
            ).path

            if not route or len(route) < 2:
                self.coordination_metrics["blocked_moves"] += 1
                if baseline_conflict:
                    log.append(f"{robot.id}: waiting to avoid a movement conflict")
                else:
                    log.append(f"{robot.id}: no conflict-free route this turn")
                continue

            route_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(route, route[1:])
            )
            if route_energy > robot.energy:
                self.coordination_metrics["blocked_moves"] += 1
                log.append(f"{robot.id}: insufficient energy for the conflict-free route")
                continue

            edge = self.edge(route[0], route[1])
            if len(baseline) > 1 and route[1] != baseline[1]:
                self.coordination_metrics["rerouted_moves"] += 1
                log.append(f"{robot.id}: rerouted around traffic")

            previous_position = robot.position
            reserved_destinations.add(edge.target)
            reserved_edges.add(tuple(sorted((previous_position, edge.target))))
            occupancy[previous_position] -= 1
            if occupancy[previous_position] <= 0:
                del occupancy[previous_position]
            occupancy[edge.target] += 1
            robot.position = edge.target
            robot.energy -= edge.energy
            self.discovered.add(robot.position)
            log.append(f"{robot.id} -> {robot.position} (-{edge.energy:g} energy)")

            if robot.position == objective.location:
                objective.complete = True
                self.score += objective.reward
                log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
        return log

    def summary(self) -> str:
        done = sum(objective.complete for objective in self.objectives)
        return (
            f"Turn: {self.turn} | score: {self.score:g} | "
            f"objectives: {done}/{len(self.objectives)}\n"
            + "\n".join(
                f"  {robot.id} ({robot.role}) @ {robot.position}, energy {robot.energy:g}"
                for robot in self.robots
            )
        )


def load_world(filename: str | Path) -> World:
    with open(filename, encoding="utf-8") as file:
        return World(json.load(file))
