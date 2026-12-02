from __future__ import annotations

"""Small, dependency-free OMEGA PROTOCOL simulation starter."""

from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
from typing import Any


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
        self.robots = [Robot(**robot) for robot in data["robots"]]
        self.objectives = [Objective(**obj) for obj in data["objectives"]]
        self.turn = 0
        self.score = 0.0
        self.discovered = set(data.get("initially_known", self.graph.keys()))

    def path(self, start: str, goal: str, risk_weight: float = 2.0) -> list[str] | None:
        """Dijkstra route over known, open links; risk is part of traversal cost."""
        frontier = [(0.0, start)]
        previous: dict[str, str | None] = {start: None}
        distance = {start: 0.0}
        while frontier:
            current_cost, room = heapq.heappop(frontier)
            if current_cost != distance[room]:
                continue
            if room == goal:
                break
            for edge in self.graph.get(room, []):
                if not edge.open or not edge.known:
                    continue
                new_cost = current_cost + edge.cost + risk_weight * edge.risk
                if new_cost < distance.get(edge.target, float("inf")):
                    distance[edge.target] = new_cost
                    previous[edge.target] = room
                    heapq.heappush(frontier, (new_cost, edge.target))
        if goal not in previous:
            return None
        result, room = [], goal
        while room is not None:
            result.append(room)
            room = previous[room]
        return list(reversed(result))

    def assign(self) -> dict[str, Objective]:
        """Greedy task assignment: best reward-to-route-cost per capable robot."""
        assignments: dict[str, Objective] = {}
        available = [o for o in self.objectives if not o.complete]
        for robot in self.robots:
            choices = []
            for objective in available:
                if objective.required_ability and objective.required_ability not in robot.abilities:
                    continue
                route = self.path(robot.position, objective.location)
                if route is None:
                    continue
                travel = sum(self.edge(a, b).energy for a, b in zip(route, route[1:]))
                if travel > robot.energy:
                    continue
                choices.append((objective.reward / max(travel, 1.0), objective))
            if choices:
                _, chosen = max(choices, key=lambda item: (item[0], item[1].reward))
                assignments[robot.id] = chosen
                available.remove(chosen)
        return assignments

    def edge(self, source: str, target: str) -> Edge:
        return next(e for e in self.graph[source] if e.target == target)

    def step(self) -> list[str]:
        """Move each robot one link toward its assigned objective and collect on arrival."""
        self.turn += 1
        log = []
        assignments = self.assign()
        for robot in self.robots:
            objective = assignments.get(robot.id)
            if not objective:
                continue
            route = self.path(robot.position, objective.location)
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
        done = sum(o.complete for o in self.objectives)
        return (f"Turn: {self.turn} | score: {self.score:g} | objectives: {done}/{len(self.objectives)}\n" +
                "\n".join(f"  {r.id} ({r.role}) @ {r.position}, energy {r.energy:g}" for r in self.robots))


def load_world(filename: str | Path) -> World:
    with open(filename, encoding="utf-8") as file:
        return World(json.load(file))


