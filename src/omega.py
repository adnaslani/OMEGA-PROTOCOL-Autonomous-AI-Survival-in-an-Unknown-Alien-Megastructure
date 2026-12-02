from __future__ import annotations

"""Small, dependency-free OMEGA PROTOCOL simulation starter."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from src.navigation import SearchResult, heuristic_scale, search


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
        self._heuristic_scale_cache: dict[float, float] = {}

    def find_path(
        self,
        start: str,
        goal: str,
        *,
        algorithm: str = "dijkstra",
        risk_weight: float = 2.0,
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

    def assign(self) -> dict[str, Objective]:
        """Greedy task assignment: best reward-to-route-energy per capable robot."""
        assignments: dict[str, Objective] = {}
        available = [objective for objective in self.objectives if not objective.complete]
        for robot in self.robots:
            choices: list[tuple[float, Objective]] = []
            for objective in available:
                if objective.required_ability and objective.required_ability not in robot.abilities:
                    continue
                result = self.find_path(robot.position, objective.location)
                if result.path is None:
                    continue
                travel_energy = sum(
                    self.edge(source, target).energy
                    for source, target in zip(result.path, result.path[1:])
                )
                if travel_energy > robot.energy:
                    continue
                choices.append((objective.reward / max(travel_energy, 1.0), objective))
            if choices:
                _, chosen = max(choices, key=lambda item: (item[0], item[1].reward))
                assignments[robot.id] = chosen
                available.remove(chosen)
        return assignments

    def edge(self, source: str, target: str) -> Edge:
        return next(edge for edge in self.graph[source] if edge.target == target)

    def step(self) -> list[str]:
        """Move each robot one link toward its assigned objective and collect on arrival."""
        self.turn += 1
        log = []
        assignments = self.assign()
        for robot in self.robots:
            objective = assignments.get(robot.id)
            if not objective:
                continue
            route = self.find_path(robot.position, objective.location).path
            if not route or len(route) < 2:
                continue
            edge = self.edge(route[0], route[1])
            if robot.energy < edge.energy:
                log.append(f"{robot.id}: not enough energy to move")
                continue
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
