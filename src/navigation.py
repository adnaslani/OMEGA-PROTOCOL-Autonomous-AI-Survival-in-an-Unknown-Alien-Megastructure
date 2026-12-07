from __future__ import annotations

from dataclasses import dataclass
from collections import deque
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
    """Find a route using BFS, DFS, Dijkstra, or admissible A*.

    BFS minimizes hops, DFS returns the first route in depth-first order, and
    Dijkstra/A* minimize edge.cost + risk_weight * edge.risk. A* uses Manhattan
    distance scaled by the smallest traversable cost-to-distance ratio.
    """
    algorithm = algorithm.lower()
    if algorithm not in {"bfs", "dfs", "astar", "dijkstra"}:
        raise ValueError("algorithm must be 'bfs', 'dfs', 'dijkstra', or 'astar'")
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    if start == goal:
        return SearchResult(algorithm, [start], 0.0, 0, 1)

    blocked_nodes = forbidden_nodes or set()
    blocked_edges = forbidden_edges or set()

    if algorithm in {"bfs", "dfs"}:
        expanded = 0
        pushes = 1
        if algorithm == "bfs":
            predecessor: dict[str, str | None] = {start: None}
            frontier = deque([start])
            while frontier:
                node = frontier.popleft()
                expanded += 1
                if node == goal:
                    break
                for edge in graph.get(node, []):
                    if not edge.open or not edge.known or edge.target in blocked_nodes:
                        continue
                    if tuple(sorted((node, edge.target))) in blocked_edges:
                        continue
                    if edge.target in predecessor:
                        continue
                    predecessor[edge.target] = node
                    frontier.append(edge.target)
                    pushes += 1
        else:
            predecessor = {}
            frontier = [(start, None)]
            visited: set[str] = set()
            while frontier:
                node, parent = frontier.pop()
                if node in visited:
                    continue
                visited.add(node)
                predecessor[node] = parent
                expanded += 1
                if node == goal:
                    break
                neighbors = []
                for edge in graph.get(node, []):
                    if not edge.open or not edge.known or edge.target in blocked_nodes:
                        continue
                    if tuple(sorted((node, edge.target))) in blocked_edges:
                        continue
                    if edge.target not in visited:
                        neighbors.append(edge.target)
                # Reverse the push order so the first listed neighbor is explored first.
                for neighbor in reversed(neighbors):
                    frontier.append((neighbor, node))
                    pushes += 1
        if goal not in predecessor:
            return SearchResult(algorithm, None, math.inf, expanded, pushes)
        route = _reconstruct_path(predecessor, goal)
        return SearchResult(
            algorithm, route, _path_cost(graph, route, risk_weight), expanded, pushes
        )

    scale = 0.0
    if algorithm == "astar":
        scale = (
            precomputed_heuristic_scale
            if precomputed_heuristic_scale is not None
            else heuristic_scale(graph, coordinates, risk_weight)
        )
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("precomputed heuristic scale must be finite and non-negative")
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


def _reconstruct_path(predecessors: dict[str, str | None], goal: str) -> list[str]:
    route = []
    current: str | None = goal
    while current is not None:
        route.append(current)
        current = predecessors[current]
    route.reverse()
    return route


def _path_cost(graph, route: list[str], risk_weight: float) -> float:
    total = 0.0
    for source, target in zip(route, route[1:]):
        costs = [
            _edge_cost(edge, risk_weight)
            for edge in graph.get(source, [])
            if edge.target == target and edge.open and edge.known
        ]
        if not costs:
            return math.inf
        total += min(costs)
    return total


class LifelongPlanningAStar:
    """Incremental shortest-path planner for repeated edge updates.

    This is the LPA* consistency-based algorithm with a zero heuristic (the
    Dijkstra-equivalent admissible heuristic). Call update_graph with changed
    source rooms after mutating edge availability or cost, then query again.
    Previous g/rhs values are retained so unaffected portions are reused.
    """

    def __init__(
        self, graph, start: str, goal: str, *, risk_weight: float = 2.0,
        coordinates=None,
    ):
        if not math.isfinite(risk_weight) or risk_weight < 0:
            raise ValueError("risk_weight must be finite and non-negative")
        self.graph = graph
        self.start = start
        self.goal = goal
        self.risk_weight = risk_weight
        self.coordinates = coordinates
        self._heuristic_scale = heuristic_scale(graph, coordinates, risk_weight)
        self.g: dict[str, float] = {}
        self.rhs: dict[str, float] = {start: 0.0}
        self._incoming: dict[str, dict[str, float]] = {room: {} for room in graph}
        self._outgoing: dict[str, dict[str, float]] = {}
        self._queue: list[tuple[float, float, int, str]] = []
        self._queued: dict[str, tuple[float, float, int]] = {}
        self._sequence = itertools.count()
        self._build_adjacency()
        self._update_vertex(start)

    def _edge_weights(self, room: str) -> dict[str, float]:
        weights: dict[str, float] = {}
        for edge in self.graph.get(room, []):
            if not edge.open or not edge.known:
                continue
            weight = _edge_cost(edge, self.risk_weight)
            weights[edge.target] = min(weights.get(edge.target, math.inf), weight)
        return weights

    def _build_adjacency(self) -> None:
        self._incoming = {room: {} for room in self.graph}
        self._outgoing = {}
        for source in self.graph:
            weights = self._edge_weights(source)
            self._outgoing[source] = weights
            for target, weight in weights.items():
                self._incoming.setdefault(target, {})[source] = weight

    def _value(self, values: dict[str, float], room: str) -> float:
        return values.get(room, math.inf)

    def _key(self, room: str) -> tuple[float, float]:
        value = min(self._value(self.g, room), self._value(self.rhs, room))
        heuristic = 0.0
        if (
            self._heuristic_scale
            and self.coordinates is not None
            and room in self.coordinates
            and self.goal in self.coordinates
        ):
            heuristic = self._heuristic_scale * sum(
                abs(a - b)
                for a, b in zip(self.coordinates[room], self.coordinates[self.goal])
            )
        return value + heuristic, value

    def _update_vertex(self, room: str) -> None:
        if room != self.start:
            self.rhs[room] = min(
                (
                    self._value(self.g, predecessor) + weight
                    for predecessor, weight in self._incoming.get(room, {}).items()
                ),
                default=math.inf,
            )
        self._queued.pop(room, None)
        if self._value(self.g, room) != self._value(self.rhs, room):
            first, second = self._key(room)
            sequence = next(self._sequence)
            self._queued[room] = (first, second, sequence)
            heapq.heappush(self._queue, (first, second, sequence, room))

    def _pop_valid(self):
        while self._queue:
            first, second, sequence, room = heapq.heappop(self._queue)
            if self._queued.get(room) == (first, second, sequence):
                del self._queued[room]
                return first, second, room
        return None

    def _peek_valid_key(self) -> tuple[float, float]:
        while self._queue:
            first, second, sequence, room = self._queue[0]
            if self._queued.get(room) == (first, second, sequence):
                return first, second
            heapq.heappop(self._queue)
        return math.inf, math.inf

    def update_graph(self, graph, changed_sources: set[str]) -> None:
        """Apply changed outgoing edges while retaining unaffected search state."""
        self.graph = graph
        affected = set(changed_sources)
        cheaper_connection = False
        for source in changed_sources:
            old_weights = self._outgoing.get(source, {}).copy()
            for target in old_weights:
                affected.add(target)
                self._incoming.get(target, {}).pop(source, None)
            new_weights = self._edge_weights(source)
            self._outgoing[source] = new_weights
            for target, weight in new_weights.items():
                affected.add(target)
                if weight < old_weights.get(target, math.inf):
                    cheaper_connection = True
                self._incoming.setdefault(target, {})[source] = weight
        if cheaper_connection and self._heuristic_scale:
            # The old lower bound may overestimate after a new or cheaper edge.
            # A zero heuristic is always admissible, so fall back safely.
            self._heuristic_scale = 0.0
            affected.update(self.graph)
        for room in affected:
            self._update_vertex(room)

    def shortest_path(self) -> SearchResult:
        expanded = pushes = 0
        if self.start == self.goal:
            return SearchResult("lpa*", [self.start], 0.0, 0, 0)
        while (
            self._peek_valid_key() < self._key(self.goal)
            or self._value(self.rhs, self.goal) != self._value(self.g, self.goal)
        ):
            popped = self._pop_valid()
            if popped is None:
                break
            _, _, room = popped
            expanded += 1
            if self._value(self.g, room) > self._value(self.rhs, room):
                self.g[room] = self._value(self.rhs, room)
                for successor in self._outgoing.get(room, {}):
                    self._update_vertex(successor)
                    pushes += 1
            else:
                self.g[room] = math.inf
                self._update_vertex(room)
                pushes += 1
                for successor in self._outgoing.get(room, {}):
                    self._update_vertex(successor)
                    pushes += 1
        if not math.isfinite(self._value(self.g, self.goal)):
            return SearchResult("lpa*", None, math.inf, expanded, pushes)
        route = [self.goal]
        visited = {self.goal}
        current = self.goal
        while current != self.start:
            choices = [
                (self._value(self.g, predecessor) + weight, predecessor)
                for predecessor, weight in self._incoming.get(current, {}).items()
                if self._value(self.g, predecessor) + weight == self._value(self.g, current)
                and predecessor not in visited
            ]
            if not choices:
                return SearchResult("lpa*", None, math.inf, expanded, pushes)
            _, current = min(choices)
            visited.add(current)
            route.append(current)
        route.reverse()
        return SearchResult("lpa*", route, self._value(self.g, self.goal), expanded, pushes)
