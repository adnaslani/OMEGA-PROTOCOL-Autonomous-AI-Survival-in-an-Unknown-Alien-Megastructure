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
    states_evaluated: int = 0
    states_pruned: int = 0
    search_complete: bool = True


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
    states_evaluated = 0
    states_pruned = 0
    for item in items:
        weight = item["weight"]
        item_id = item["id"]
        updated = dict(states)
        states_evaluated += len(states)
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
                    if current is not None:
                        states_pruned += 1
                    updated[next_usage] = (candidate_value, next_picks)
                elif current is not None:
                    states_pruned += 1
        states = updated

    best_value, best_picks = max(
        states.values(), key=lambda state: (state[0], tuple(reversed(state[1])))
    )
    assignments = {robot: [] for robot in robots}
    item_by_id = {item["id"]: item for item in items}
    for robot, item_id in best_picks:
        assignments[robot].append(item_id)
    total_weight = sum(item_by_id[item_id]["weight"] for _, item_id in best_picks)
    return EquipmentAllocation(
        assignments, best_value, total_weight, "dynamic_programming",
        states_evaluated, states_pruned, True,
    )


def branch_and_bound_allocation(
    robots: Sequence[str],
    capacities: Mapping[str, int],
    items: Sequence[dict],
    utilities: Mapping[tuple[str, str], float],
    *,
    node_limit: int = 100_000,
) -> EquipmentAllocation:
    """Find an exact unique-item loadout with a bounded branch-and-bound search.

    The admissible bound adds the best possible value of every remaining item,
    ignoring capacity conflicts. Duplicate (item index, used-capacity) states
    are pruned when an equal or better value has already reached them.
    """
    robots = list(robots)
    items = list(items)
    _validate(robots, capacities, items, utilities)
    if not isinstance(node_limit, int) or isinstance(node_limit, bool) or node_limit < 1:
        raise ValueError("node_limit must be a positive integer")

    original_order = {item["id"]: index for index, item in enumerate(items)}
    best_utility = {
        item["id"]: max(
            (utilities.get((robot, item["id"]), 0.0) for robot in robots),
            default=0.0,
        )
        for item in items
    }
    ordered_items = sorted(
        items,
        key=lambda item: (-best_utility[item["id"]], item["weight"], item["id"]),
    )
    suffix_upper_bound = [0.0] * (len(ordered_items) + 1)
    for index in range(len(ordered_items) - 1, -1, -1):
        suffix_upper_bound[index] = (
            suffix_upper_bound[index + 1]
            + max(0.0, best_utility[ordered_items[index]["id"]])
        )

    best_value = 0.0
    best_picks: tuple[tuple[str, str], ...] = ()
    visited: dict[tuple[int, tuple[int, ...]], tuple[float, tuple[tuple[str, str], ...]]] = {}
    nodes = 0
    pruned = 0
    search_complete = True

    def visit(index: int, usage: tuple[int, ...], value: float,
              picks: tuple[tuple[str, str], ...]) -> None:
        nonlocal best_value, best_picks, nodes, pruned, search_complete
        if nodes >= node_limit:
            search_complete = False
            return
        nodes += 1
        if value + suffix_upper_bound[index] <= best_value + 1e-12:
            pruned += 1
            return
        state_key = (index, usage)
        prior = visited.get(state_key)
        if prior is not None and prior[0] >= value - 1e-12:
            pruned += 1
            return
        visited[state_key] = (value, picks)
        if index == len(ordered_items):
            ordered_picks = tuple(sorted(picks))
            if value > best_value + 1e-12 or (
                abs(value - best_value) <= 1e-12 and ordered_picks < best_picks
            ):
                best_value = value
                best_picks = ordered_picks
            return

        item_id = ordered_items[index]["id"]
        weight = ordered_items[index]["weight"]
        choices = []
        for robot_index, robot in enumerate(robots):
            utility = utilities.get((robot, item_id), 0.0)
            if utility > 0 and usage[robot_index] + weight <= capacities[robot]:
                choices.append((utility, robot, robot_index))
        choices.sort(key=lambda choice: (-choice[0], choice[1]))
        for utility, robot, robot_index in choices:
            next_usage = usage[:robot_index] + (usage[robot_index] + weight,) + usage[robot_index + 1:]
            visit(index + 1, next_usage, value + utility, picks + ((robot, item_id),))
            if not search_complete:
                return
        visit(index + 1, usage, value, picks)

    visit(0, (0,) * len(robots), 0.0, ())
    assignments = {robot: [] for robot in robots}
    items_by_id = {item["id"]: item for item in items}
    for robot, item_id in sorted(best_picks, key=lambda pick: (pick[0], original_order[pick[1]])):
        assignments[robot].append(item_id)
    total_weight = sum(items_by_id[item_id]["weight"] for _, item_id in best_picks)
    return EquipmentAllocation(
        assignments, best_value, total_weight, "branch_and_bound",
        nodes, pruned, search_complete,
    )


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
