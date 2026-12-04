from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


@dataclass(frozen=True)
class AssignmentResult:
    assignments: dict[str, str]
    total_utility: float
    matched_robots: int


def _validate_inputs(robot_ids, objective_ids, utilities):
    if len(set(robot_ids)) != len(robot_ids):
        raise ValueError("robot IDs must be unique")
    if len(set(objective_ids)) != len(objective_ids):
        raise ValueError("objective IDs must be unique")
    robot_set = set(robot_ids)
    objective_set = set(objective_ids)
    for pair, utility in utilities.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("utility keys must be (robot_id, objective_id) pairs")
        robot_id, objective_id = pair
        if robot_id not in robot_set or objective_id not in objective_set:
            raise ValueError(f"utility refers to an unknown robot or objective: {pair!r}")
        if not isinstance(utility, (int, float)) or not math.isfinite(utility):
            raise ValueError(f"utility for {pair!r} must be finite")


def greedy_assignment(
    robot_ids: Sequence[str],
    objective_ids: Sequence[str],
    utilities: Mapping[tuple[str, str], float],
) -> AssignmentResult:
    """Deterministic row-order greedy baseline; each objective is assigned once."""
    _validate_inputs(robot_ids, objective_ids, utilities)
    available = set(objective_ids)
    assignments = {}
    total = 0.0
    for robot in robot_ids:
        choices = [
            (utilities[(robot, objective)], -index, objective)
            for index, objective in enumerate(objective_ids)
            if objective in available and (robot, objective) in utilities
            and utilities[(robot, objective)] > 0
        ]
        if not choices:
            continue
        utility, _, objective = max(choices)
        assignments[robot] = objective
        available.remove(objective)
        total += utility
    return AssignmentResult(assignments, total, len(assignments))


def maximum_weight_assignment(
    robot_ids: Sequence[str],
    objective_ids: Sequence[str],
    utilities: Mapping[tuple[str, str], float],
) -> AssignmentResult:
    """Maximum-weight one-to-one assignment using the rectangular Hungarian method.

    Each robot also receives a private zero-utility dummy option, allowing it
    to remain idle when no feasible positive-utility task is available.
    """
    _validate_inputs(robot_ids, objective_ids, utilities)
    robot_ids = list(robot_ids)
    objective_ids = list(objective_ids)
    robot_count = len(robot_ids)
    if not robot_count:
        return AssignmentResult({}, 0.0, 0)

    max_utility = max((max(0.0, value) for value in utilities.values()), default=0.0)
    forbidden_cost = (max_utility + 1.0) * (robot_count + 1)
    column_count = len(objective_ids) + robot_count
    costs = []
    for robot in robot_ids:
        row = []
        for objective in objective_ids:
            utility = utilities.get((robot, objective))
            if utility is None:
                row.append(forbidden_cost)
            else:
                row.append(-max(0.0, utility))
        row.extend([0.0] * robot_count)
        costs.append(row)

    # Hungarian potentials and matching. Rows <= columns because of idle dummies.
    u = [0.0] * (robot_count + 1)
    v = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    predecessor_column = [0] * (column_count + 1)

    for row_index in range(1, robot_count + 1):
        matched_row[0] = row_index
        column0 = 0
        min_reduced_cost = [math.inf] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[column0] = True
            active_row = matched_row[column0]
            delta = math.inf
            next_column = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                reduced = costs[active_row - 1][column - 1] - u[active_row] - v[column]
                if reduced < min_reduced_cost[column]:
                    min_reduced_cost[column] = reduced
                    predecessor_column[column] = column0
                if min_reduced_cost[column] < delta:
                    delta = min_reduced_cost[column]
                    next_column = column
            for column in range(column_count + 1):
                if used[column]:
                    u[matched_row[column]] += delta
                    v[column] -= delta
                else:
                    min_reduced_cost[column] -= delta
            column0 = next_column
            if matched_row[column0] == 0:
                break
        while True:
            previous_column = predecessor_column[column0]
            matched_row[column0] = matched_row[previous_column]
            column0 = previous_column
            if column0 == 0:
                break

    assignments = {}
    total = 0.0
    for column in range(1, len(objective_ids) + 1):
        row = matched_row[column]
        if row == 0:
            continue
        robot = robot_ids[row - 1]
        objective = objective_ids[column - 1]
        utility = utilities.get((robot, objective))
        if utility is not None and utility > 0:
            assignments[robot] = objective
            total += utility
    return AssignmentResult(assignments, total, len(assignments))
