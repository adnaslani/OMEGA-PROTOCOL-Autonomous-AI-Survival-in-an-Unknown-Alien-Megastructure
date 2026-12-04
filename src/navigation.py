from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Protocol


class TraversableEdge(Protocol):
    target: str
    cost: float
    risk: float
    known: bool
    open: bool


@dataclass(frozen=True)
class SearchResult:
    algorithm: str
    path: list[str] | None
    total_cost: float
    expanded_nodes: int
    frontier_pushes: int


@dataclass(frozen=True)
class ShortestPathTree:
    start: str
    distances: dict[str, float]
    predecessors: dict[str, str | None]
    expanded_nodes: int
    frontier_pushes: int

    def path_to(self, goal: str) -> list[str] | None:
        if goal not in self.distances:
            return None
        path = []
        current: str | None = goal
        while current is not None:
            path.append(current)
            current = self.predecessors[current]
        path.reverse()
        return path


def dijkstra_tree(
    graph, start: str, *, risk_weight: float = 2.0, forbidden_nodes: set[str] | None = None
) -> ShortestPathTree:
    """Compute optimal routes from one source to every reachable room in one search."""
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    distances = {start: 0.0}
    predecessors: dict[str, str | None] = {start: None}
    sequence = itertools.count()
    frontier = [(0.0, next(sequence), start)]
    blocked_nodes = forbidden_nodes or set()
    expanded = 0
    pushes = 1
    while frontier:
        current_cost, _, room = heapq.heappop(frontier)
        if current_cost > distances.get(room, math.inf):
            continue
        expanded += 1
        for edge in graph.get(room, []):
            if not edge.open or not edge.known or edge.target in blocked_nodes:
                continue
            candidate = current_cost + _edge_cost(edge, risk_weight)
            if candidate < distances.get(edge.target, math.inf):
                distances[edge.target] = candidate
                predecessors[edge.target] = room
                heapq.heappush(frontier, (candidate, next(sequence), edge.target))
                pushes += 1
    return ShortestPathTree(start, distances, predecessors, expanded, pushes)


def _edge_cost(edge: TraversableEdge, risk_weight: float) -> float:
    value = edge.cost + risk_weight * edge.risk
    if not math.isfinite(value) or value < 0:
        raise ValueError("Effective edge costs must be finite and non-negative.")
    return value


def heuristic_scale(graph, coordinates, risk_weight: float) -> float:
    """Compute an admissible Manhattan-distance scale, or zero if coordinates are incomplete."""
    if not coordinates:
        return 0.0
    ratio = math.inf
    has_edge = False
    for source, edges in graph.items():
        for edge in edges:
            if not edge.open or not edge.known:
                continue
            has_edge = True
            if source not in coordinates or edge.target not in coordinates:
                return 0.0
            length = sum(abs(a - b) for a, b in zip(coordinates[source], coordinates[edge.target]))
            effective_cost = _edge_cost(edge, risk_weight)
            if length > 0:
                ratio = min(ratio, effective_cost / length)
    if not has_edge or not math.isfinite(ratio):
        return 0.0
    return max(0.0, ratio)


def search(
    graph,
    start: str,
    goal: str,
    *,
    algorithm: str = "astar",
    risk_weight: float = 2.0,
    coordinates=None,
    precomputed_heuristic_scale: float | None = None,
    forbidden_nodes: set[str] | None = None,
    forbidden_edges: set[tuple[str, str]] | None = None,
) -> SearchResult:
    """Find a minimum effective-cost route using Dijkstra or admissible A*.

    Effective edge cost is edge.cost + risk_weight * edge.risk. A* uses
    Manhattan distance scaled by the smallest traversable cost-to-distance
    ratio. Incomplete coordinates safely reduce the heuristic to zero.
    """
    algorithm = algorithm.lower()
    if algorithm not in {"astar", "dijkstra"}:
        raise ValueError("algorithm must be 'astar' or 'dijkstra'")
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    if start == goal:
        return SearchResult(algorithm, [start], 0.0, 0, 1)

    scale = 0.0
    if algorithm == "astar":
        scale = (
            precomputed_heuristic_scale
            if precomputed_heuristic_scale is not None
            else heuristic_scale(graph, coordinates, risk_weight)
        )
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("precomputed heuristic scale must be finite and non-negative")
    blocked_nodes = forbidden_nodes or set()
    blocked_edges = forbidden_edges or set()

    def heuristic(node: str) -> float:
        if scale == 0.0 or coordinates is None or node not in coordinates or goal not in coordinates:
            return 0.0
        distance = sum(abs(a - b) for a, b in zip(coordinates[node], coordinates[goal]))
        return scale * distance

    distances = {start: 0.0}
    predecessor = {start: None}
    sequence = itertools.count()
    start_h = heuristic(start)
    frontier = [(start_h, start_h, next(sequence), 0.0, start)]
    expanded = 0
    pushes = 1

    while frontier:
        _, _, _, known_cost, node = heapq.heappop(frontier)
        if known_cost > distances.get(node, math.inf):
            continue
        expanded += 1
        if node == goal:
            route = []
            current = goal
            while current is not None:
                route.append(current)
                current = predecessor[current]
            route.reverse()
            return SearchResult(algorithm, route, known_cost, expanded, pushes)

        for edge in graph.get(node, []):
            if not edge.open or not edge.known:
                continue
            if edge.target in blocked_nodes:
                continue
            edge_key = tuple(sorted((node, edge.target)))
            if edge_key in blocked_edges:
                continue
            candidate = known_cost + _edge_cost(edge, risk_weight)
            if candidate < distances.get(edge.target, math.inf):
                distances[edge.target] = candidate
                predecessor[edge.target] = node
                estimate = heuristic(edge.target)
                heapq.heappush(
                    frontier,
                    (candidate + estimate, estimate, next(sequence), candidate, edge.target),
                )
                pushes += 1

    return SearchResult(algorithm, None, math.inf, expanded, pushes)
