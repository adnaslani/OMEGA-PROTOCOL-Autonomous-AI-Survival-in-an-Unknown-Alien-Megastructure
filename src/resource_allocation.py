from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


@dataclass(frozen=True)
class EquipmentAllocation:
    assignments: dict[str, list[str]]
    total_value: float
    total_weight: int
    method: str


def _validate(robots, capacities, items, utilities) -> None:
    if len(set(robots)) != len(robots):
        raise ValueError("robot IDs must be unique")
    if any(robot not in capacities for robot in robots):
        raise ValueError("every robot must have an equipment capacity")
    if any(not isinstance(capacities[robot], int) or capacities[robot] < 0 for robot in robots):
        raise ValueError("equipment capacities must be non-negative integers")
    item_ids = [item.get("id") for item in items]
    if any(not isinstance(item_id, str) or not item_id for item_id in item_ids):
        raise ValueError("equipment IDs must be non-empty strings")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("equipment IDs must be unique")
    for item in items:
        weight = item.get("weight")
        if not isinstance(weight, int) or weight <= 0:
            raise ValueError("equipment weights must be positive integers")
    for (robot, item_id), value in utilities.items():
        if robot not in robots or item_id not in item_ids:
            raise ValueError(f"utility refers to unknown robot or equipment: {(robot, item_id)!r}")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("equipment utility values must be finite")


def dynamic_programming_allocation(
    robots: Sequence[str],
    capacities: Mapping[str, int],
    items: Sequence[dict],
    utilities: Mapping[tuple[str, str], float],
) -> EquipmentAllocation:
    """Assign unique equipment to robot capacities with exact sparse DP.

    State is the used-capacity vector for all robots. Each item is either left
    unused or assigned once, so duplicate equipment assignment is impossible.
    """
    robots = list(robots)
    items = list(items)
    _validate(robots, capacities, items, utilities)
    initial_usage = (0,) * len(robots)
    states: dict[tuple[int, ...], tuple[float, tuple[tuple[str, str], ...]]] = {
        initial_usage: (0.0, ())
    }
    for item in items:
        weight = item["weight"]
        item_id = item["id"]
        updated = dict(states)
        for usage, (value, picks) in states.items():
            for index, robot in enumerate(robots):
                utility = utilities.get((robot, item_id), 0.0)
                if utility <= 0 or usage[index] + weight > capacities[robot]:
                    continue
                next_usage = usage[:index] + (usage[index] + weight,) + usage[index + 1:]
                next_picks = picks + ((robot, item_id),)
                candidate_value = value + utility
                current = updated.get(next_usage)
                if (
                    current is None
                    or candidate_value > current[0] + 1e-12
                    or (
                        abs(candidate_value - current[0]) <= 1e-12
                        and next_picks < current[1]
                    )
                ):
                    updated[next_usage] = (candidate_value, next_picks)
        states = updated

    best_value, best_picks = max(
        states.values(), key=lambda state: (state[0], tuple(reversed(state[1])))
    )
    assignments = {robot: [] for robot in robots}
    item_by_id = {item["id"]: item for item in items}
    for robot, item_id in best_picks:
        assignments[robot].append(item_id)
    total_weight = sum(item_by_id[item_id]["weight"] for _, item_id in best_picks)
    return EquipmentAllocation(assignments, best_value, total_weight, "dynamic_programming")


def greedy_allocation(
    robots: Sequence[str],
    capacities: Mapping[str, int],
    items: Sequence[dict],
    utilities: Mapping[tuple[str, str], float],
) -> EquipmentAllocation:
    """Deterministic value-per-weight baseline for equipment allocation."""
    robots = list(robots)
    items = list(items)
    _validate(robots, capacities, items, utilities)
    item_by_id = {item["id"]: item for item in items}
    candidates = [
        (value / item_by_id[item_id]["weight"], value, robot, item_id)
        for (robot, item_id), value in utilities.items()
        if value > 0
    ]
    candidates.sort(key=lambda row: (-row[0], -row[1], row[2], row[3]))
    assignments = {robot: [] for robot in robots}
    used = {robot: 0 for robot in robots}
    chosen = set()
    total_value = 0.0
    total_weight = 0
    for _, value, robot, item_id in candidates:
        weight = item_by_id[item_id]["weight"]
        if item_id in chosen or used[robot] + weight > capacities[robot]:
            continue
        chosen.add(item_id)
        assignments[robot].append(item_id)
        used[robot] += weight
        total_weight += weight
        total_value += value
    return EquipmentAllocation(assignments, total_value, total_weight, "greedy")
