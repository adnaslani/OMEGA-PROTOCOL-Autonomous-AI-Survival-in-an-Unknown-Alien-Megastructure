from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Protocol


class EdgeLike(Protocol):
    target: str
    known: bool
    open: bool


Constraint = tuple[str, str, int, str, str]


@dataclass(frozen=True)
class MultiAgentResult:
    solver: str
    status: str
    paths: dict[str, list[str]] | None
    arrivals: dict[str, int]
    sum_of_costs: int | None
    makespan: int | None
    high_level_nodes: int
    low_level_searches: int
    low_level_states_expanded: int
    conflicts_detected: int


@dataclass(frozen=True)
class _Conflict:
    kind: str
    first_agent: str
    second_agent: str
    time: int
    node: str | None = None
    first_move: tuple[str, str] | None = None
    second_move: tuple[str, str] | None = None


def _neighbors(graph: dict[str, list[EdgeLike]], room: str) -> list[str]:
    return sorted(
        edge.target for edge in graph.get(room, [])
        if edge.open and edge.known
    )


def _low_level_plan(
    graph: dict[str, list[EdgeLike]],
    start: str,
    goal: str,
    agent: str,
    constraints: frozenset[Constraint],
    horizon: int,
) -> tuple[list[str] | None, int | None, int]:
    blocked_vertices: dict[int, set[str]] = {}
    blocked_edges: dict[int, set[tuple[str, str]]] = {}
    for kind, constrained_agent, time, first, second in constraints:
        if constrained_agent != agent:
            continue
        if kind == "vertex":
            blocked_vertices.setdefault(time, set()).add(first)
        else:
            blocked_edges.setdefault(time, set()).add((first, second))

    if start in blocked_vertices.get(0, set()):
        return None, None, 0

    root = (start, 0)
    queue = deque([root])
    parent: dict[tuple[str, int], tuple[str, int] | None] = {root: None}
    expanded = 0

    while queue:
        room, time = queue.popleft()
        expanded += 1

        if room == goal and all(
            goal not in blocked_vertices.get(future_time, set())
            for future_time in range(time, horizon + 1)
        ):
            states = []
            state: tuple[str, int] | None = (room, time)
            while state is not None:
                states.append(state)
                state = parent[state]
            states.reverse()
            path = [state_room for state_room, _ in states]
            arrival_time = time
            path.extend([goal] * (horizon + 1 - len(path)))
            return path, arrival_time, expanded

        if time >= horizon:
            continue

        next_time = time + 1
        moves = [room, *_neighbors(graph, room)]
        for next_room in moves:
            if next_room in blocked_vertices.get(next_time, set()):
                continue
            if next_room != room and (room, next_room) in blocked_edges.get(next_time, set()):
                continue
            next_state = (next_room, next_time)
            if next_state in parent:
                continue
            parent[next_state] = (room, time)
            queue.append(next_state)

    return None, None, expanded


def _first_conflict(paths: dict[str, list[str]], horizon: int) -> _Conflict | None:
    agents = sorted(paths)
    for time in range(horizon + 1):
        for index, first in enumerate(agents):
            for second in agents[index + 1:]:
                if paths[first][time] == paths[second][time]:
                    return _Conflict(
                        "vertex", first, second, time, node=paths[first][time]
                    )
        if time == 0:
            continue
        for index, first in enumerate(agents):
            for second in agents[index + 1:]:
                first_move = (paths[first][time - 1], paths[first][time])
                second_move = (paths[second][time - 1], paths[second][time])
                if (
                    first_move[0] != first_move[1]
                    and second_move[0] != second_move[1]
                    and first_move == second_move[::-1]
                ):
                    return _Conflict(
                        "edge", first, second, time,
                        first_move=first_move, second_move=second_move,
                    )
    return None


def _conflict_constraints(conflict: _Conflict) -> tuple[Constraint, Constraint]:
    if conflict.kind == "vertex":
        assert conflict.node is not None
        return (
            ("vertex", conflict.first_agent, conflict.time, conflict.node, ""),
            ("vertex", conflict.second_agent, conflict.time, conflict.node, ""),
        )
    assert conflict.first_move is not None and conflict.second_move is not None
    return (
        ("edge", conflict.first_agent, conflict.time, *conflict.first_move),
        ("edge", conflict.second_agent, conflict.time, *conflict.second_move),
    )


def conflict_based_search(
    graph: dict[str, list[EdgeLike]],
    starts: dict[str, str],
    goals: dict[str, str],
    *,
    max_time: int = 32,
    max_high_level_nodes: int = 10_000,
) -> MultiAgentResult:
    """Optimal sum-of-arrival-times CBS within a fixed time horizon and node budget."""
    if set(starts) != set(goals):
        raise ValueError("starts and goals must contain the same agent IDs")
    if max_time < 0 or max_high_level_nodes < 1:
        raise ValueError("max_time must be non-negative and high-level limit positive")
    agents = sorted(starts)
    if len(set(starts.values())) != len(starts):
        return MultiAgentResult(
            "cbs", "invalid_initial_collision", None, {}, None, None, 0, 0, 0, 0
        )
    for agent in agents:
        if starts[agent] not in graph or goals[agent] not in graph:
            raise ValueError(f"Unknown start or goal room for agent {agent!r}")

    empty_constraints: frozenset[Constraint] = frozenset()
    root_paths: dict[str, list[str]] = {}
    root_arrivals: dict[str, int] = {}
    low_level_searches = 0
    low_level_states = 0
    for agent in agents:
        planned_path, planned_arrival, expanded = _low_level_plan(
            graph, starts[agent], goals[agent], agent, empty_constraints, max_time
        )
        low_level_searches += 1
        low_level_states += expanded
        if planned_path is None or planned_arrival is None:
            return MultiAgentResult(
                "cbs", "no_solution_within_horizon", None, {}, None, None,
                0, low_level_searches, low_level_states, 0,
            )
        root_paths[agent] = planned_path
        root_arrivals[agent] = planned_arrival

    sequence = itertools.count()
    root_cost = sum(root_arrivals.values())
    frontier = [(root_cost, max(root_arrivals.values(), default=0), next(sequence), empty_constraints, root_paths, root_arrivals)]
    visited = {empty_constraints}
    high_level_nodes = 0
    conflicts_detected = 0

    while frontier and high_level_nodes < max_high_level_nodes:
        _, _, _, constraints, paths, arrivals = heapq.heappop(frontier)
        high_level_nodes += 1
        conflict = _first_conflict(paths, max_time)
        if conflict is None:
            return MultiAgentResult(
                "cbs", "solved", paths, arrivals, sum(arrivals.values()),
                max(arrivals.values(), default=0), high_level_nodes,
                low_level_searches, low_level_states, conflicts_detected,
            )
        conflicts_detected += 1

        for new_constraint in _conflict_constraints(conflict):
            child_constraints = constraints | {new_constraint}
            if child_constraints in visited:
                continue
            visited.add(child_constraints)
            agent = new_constraint[1]
            new_path, arrival, expanded = _low_level_plan(
                graph, starts[agent], goals[agent], agent,
                child_constraints, max_time,
            )
            low_level_searches += 1
            low_level_states += expanded
            if new_path is None or arrival is None:
                continue
            child_paths = dict(paths)
            child_arrivals = dict(arrivals)
            child_paths[agent] = new_path
            child_arrivals[agent] = arrival
            heapq.heappush(
                frontier,
                (
                    sum(child_arrivals.values()),
                    max(child_arrivals.values(), default=0),
                    next(sequence),
                    child_constraints,
                    child_paths,
                    child_arrivals,
                ),
            )

    status = "high_level_limit" if frontier else "no_solution_within_horizon"
    return MultiAgentResult(
        "cbs", status, None, {}, None, None, high_level_nodes,
        low_level_searches, low_level_states, conflicts_detected,
    )


def prioritized_planning(
    graph: dict[str, list[EdgeLike]],
    starts: dict[str, str],
    goals: dict[str, str],
    *,
    max_time: int = 32,
    priority_order: list[str] | None = None,
) -> MultiAgentResult:
    """Fixed-priority space-time baseline; later agents avoid earlier reservations."""
    if set(starts) != set(goals):
        raise ValueError("starts and goals must contain the same agent IDs")
    if max_time < 0:
        raise ValueError("max_time must be non-negative")
    if len(set(starts.values())) != len(starts):
        return MultiAgentResult(
            "prioritized", "invalid_initial_collision", None, {}, None, None, 0, 0, 0, 0
        )
    agents = list(priority_order or sorted(starts))
    if set(agents) != set(starts) or len(agents) != len(starts):
        raise ValueError("priority_order must list each agent exactly once")

    paths: dict[str, list[str]] = {}
    arrivals: dict[str, int] = {}
    low_level_states = 0
    for agent in agents:
        constraints: set[Constraint] = set()
        for other, other_path in paths.items():
            for time, room in enumerate(other_path):
                constraints.add(("vertex", agent, time, room, ""))
                if time > 0 and other_path[time - 1] != room:
                    # If the already-planned robot uses u -> v, forbid v -> u.
                    constraints.add(
                        ("edge", agent, time, room, other_path[time - 1])
                    )
        path, arrival, expanded = _low_level_plan(
            graph, starts[agent], goals[agent], agent,
            frozenset(constraints), max_time,
        )
        low_level_states += expanded
        if path is None or arrival is None:
            return MultiAgentResult(
                "prioritized", "priority_order_failed", None, {}, None, None,
                0, len(paths) + 1, low_level_states, 0,
            )
        paths[agent], arrivals[agent] = path, arrival

    return MultiAgentResult(
        "prioritized", "solved", paths, arrivals, sum(arrivals.values()),
        max(arrivals.values(), default=0), 0, len(agents),
        low_level_states, 0,
    )
