from __future__ import annotations

from collections import deque
from functools import lru_cache
from typing import Any


def minimax_hostile_response(
    graph: dict[str, list[Any]],
    hostile_room: str,
    robot_room: str,
    *,
    depth: int = 3,
    attack_range: int = 0,
    branch_limit: int = 8,
) -> tuple[str, set[str], int]:
    """Return a hostile move and a minimax response envelope.

    The robot is the maximizing player (keeps distance); the hostile is the
    minimizing player (closes distance). Both may wait. Utility uses a bounded
    graph distance, so the small lookahead does not run full-map searches per
    leaf. The envelope contains the hostile's best replies to every possible
    immediate robot move, suitable for conservative route avoidance.
    """
    if (
        type(depth) is not int or depth < 1
        or type(attack_range) is not int or attack_range < 0
        or type(branch_limit) is not int or branch_limit < 1
    ):
        raise ValueError("depth and branch_limit must be positive; attack_range must be non-negative")

    def moves(room: str) -> tuple[str, ...]:
        return tuple(sorted({room} | {
            (edge.target if hasattr(edge, "target") else edge.get("target"))
            for edge in graph.get(room, [])
            if (getattr(edge, "open", True) if hasattr(edge, "target") else edge.get("open", True))
        }))

    distance_limit = max(2, depth * 2 + attack_range + 1)

    @lru_cache(maxsize=None)
    def distance(first: str, second: str) -> int:
        if first == second:
            return 0
        queue = deque([(first, 0)])
        visited = {first}
        while queue:
            room, steps = queue.popleft()
            if steps >= distance_limit:
                continue
            for neighbor in moves(room):
                if neighbor == second:
                    return steps + 1
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, steps + 1))
        return distance_limit + 1

    def ordered_moves(room: str, opponent: str, *, maximize_distance: bool) -> tuple[str, ...]:
        candidates = moves(room)
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -distance(candidate, opponent) if maximize_distance else distance(candidate, opponent),
                candidate,
            ),
        )
        return tuple(ranked[:branch_limit])

    expanded = 0

    @lru_cache(maxsize=None)
    def value(robot: str, hostile: str, remaining: int) -> int:
        nonlocal expanded
        expanded += 1
        if remaining == 0:
            return distance(robot, hostile)
        return max(
            min(
                value(robot_next, hostile_next, remaining - 1)
                for hostile_next in ordered_moves(hostile, robot_next, maximize_distance=False)
            )
            for robot_next in ordered_moves(robot, hostile, maximize_distance=True)
        )

    robot_moves = ordered_moves(robot_room, hostile_room, maximize_distance=True)
    hostile_moves = ordered_moves(hostile_room, robot_room, maximize_distance=False)
    scored = {
        hostile_next: max(
            value(robot_next, hostile_next, depth - 1)
            for robot_next in robot_moves
        )
        for hostile_next in hostile_moves
    }
    best_score = min(scored.values())
    best_moves = sorted(room for room, score in scored.items() if score == best_score)

    # Against each possible robot first move, include every tied optimal
    # hostile reply; route planning then avoids the union of these responses.
    response_rooms: set[str] = set()
    for robot_next in robot_moves:
        response_scores = {
            hostile_next: value(robot_next, hostile_next, depth - 1)
            for hostile_next in hostile_moves
        }
        best_response = min(response_scores.values())
        response_rooms.update(
            room for room, score in response_scores.items() if score == best_response
        )
    return best_moves[0], response_rooms, expanded
