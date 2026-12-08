from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class IrreversibleActionEvaluation:
    action_id: str
    feasible: bool
    recommended: bool
    immediate_utility: float
    baseline_mission_utility: float
    projected_mission_utility: float
    net_utility: float
    reason: str


@dataclass(frozen=True)
class IrreversiblePlan:
    action_ids: tuple[str, ...]
    robot_ids: tuple[str, ...]
    net_utility: float
    evaluated_states: int
    complete: bool
    generated_states: int = 0
    dominated_states: int = 0


def plan_irreversible_sequence(
    world: Any,
    action_groups: list[list[dict[str, Any]]],
    *,
    executable_action_ids: set[str],
    horizon: int = 3,
    state_limit: int = 5000,
    energy_weight: float = 0.5,
    route_cost_weight: float = 0.25,
    allow_first_action_travel: bool = False,
    eligible_robot_ids: set[str] | None = None,
) -> IrreversiblePlan:
    """Search short sequences of mutually exclusive permanent actions.

    By default, the first action must be executable from the current room.
    Production callers may allow travel to the action room; that route and its
    energy cost are included in evaluation. Later actions may also require
    travel. Search is bounded and replans after each execution.
    """
    if horizon < 1 or state_limit < 1:
        raise ValueError("horizon and state_limit must be positive")
    if not math.isfinite(energy_weight) or energy_weight < 0:
        raise ValueError("energy_weight must be finite and non-negative")
    if not math.isfinite(route_cost_weight) or route_cost_weight < 0:
        raise ValueError("route_cost_weight must be finite and non-negative")

    baseline = deepcopy(world)
    baseline.assign(strategy="optimal")
    baseline_utility = baseline.assignment_metrics["total_utility"]
    best_value = 0.0
    best_actions: tuple[str, ...] = ()
    best_robots: tuple[str, ...] = ()
    evaluated = 0
    generated = 0
    dominated = 0
    stopped = False
    best_utility_by_state: dict[tuple[Any, ...], float] = {}

    def state_key(current: Any, group_index: int, depth: int) -> tuple[Any, ...]:
        return (
            group_index,
            depth,
            tuple(sorted((room, edge.target, edge.known, edge.open)
                         for room, edges in current.graph.items() for edge in edges)),
            tuple(sorted((robot.id, robot.position, round(robot.energy, 6),
                          round(robot.health, 6), tuple(sorted(robot.capabilities)),
                          tuple(sorted(robot.cargo_items)), robot.equipment_capacity,
                          robot.destroyed, robot.permanently_lost, robot.extracted)
                         for robot in current.robots)),
            tuple(sorted((obj.id, obj.complete, obj.collected, obj.carrier_id,
                          obj.delivery_location)
                         for obj in current.objectives)),
            tuple(sorted((hostile.id, hostile.position, hostile.patrol_index)
                         for hostile in current.hostiles)),
            tuple(sorted(current.discovered)),
        )

    def visit(
        current: Any,
        group_index: int,
        depth: int,
        accumulated: float,
        action_ids: tuple[str, ...],
        robot_ids: tuple[str, ...],
    ) -> None:
        nonlocal best_value, best_actions, best_robots, evaluated, generated, dominated, stopped
        if evaluated >= state_limit:
            stopped = True
            return
        generated += 1
        key = state_key(current, group_index, depth)
        previous_utility = best_utility_by_state.get(key)
        if previous_utility is not None and previous_utility >= accumulated - 1e-12:
            dominated += 1
            return
        best_utility_by_state[key] = accumulated
        evaluated += 1
        current.assign(strategy="optimal")
        terminal = accumulated + current.assignment_metrics["total_utility"] - baseline_utility
        if action_ids and terminal > best_value:
            best_value, best_actions, best_robots = terminal, action_ids, robot_ids
        if depth >= horizon or group_index >= len(action_groups) or stopped:
            return

        # Skipping a group is an explicit choice, allowing later actions alone.
        visit(current, group_index + 1, depth, accumulated, action_ids, robot_ids)
        if stopped:
            return
        for action in sorted(action_groups[group_index], key=lambda item: item["id"]):
            if (
                not action_ids
                and not allow_first_action_travel
                and action["id"] not in executable_action_ids
            ):
                continue
            for robot in current.robots:
                if eligible_robot_ids is not None and robot.id not in eligible_robot_ids:
                    continue
                if action.get("robot_id") and action["robot_id"] != robot.id:
                    continue
                required = action.get("required_ability")
                if robot.health <= 0 or (required and required not in robot.capabilities):
                    continue
                route = current.find_path(robot.position, action["room"])
                if route.path is None:
                    continue
                travel_energy = sum(
                    current.edge(source, target).energy
                    for source, target in zip(route.path, route.path[1:])
                )
                action_energy = action.get("energy_cost", 0.0)
                total_energy = travel_energy + action_energy
                if total_energy > robot.energy:
                    continue
                child = deepcopy(current)
                child_robot = next(item for item in child.robots if item.id == robot.id)
                child_robot.position = action["room"]
                child_robot.energy -= total_energy
                child.energy_consumed += total_energy
                _apply_edge_effects(child, action)
                child.invalidate_navigation_cache()
                immediate = (
                    float(action.get("reward", 0.0))
                    - energy_weight * total_energy
                    - route_cost_weight * route.total_cost
                )
                visit(
                    child,
                    group_index + 1,
                    depth + 1,
                    accumulated + immediate,
                    action_ids + (action["id"],),
                    robot_ids + (robot.id,),
                )
                if stopped:
                    return

    visit(deepcopy(world), 0, 0, 0.0, (), ())
    return IrreversiblePlan(
        best_actions, best_robots, best_value, evaluated, not stopped,
        generated, dominated,
    )


def evaluate_irreversible_action(
    world: Any,
    action: dict[str, Any],
    robot_id: str,
    *,
    energy_weight: float = 0.5,
    route_cost_weight: float = 0.25,
) -> IrreversibleActionEvaluation:
    """Estimate an irreversible action's immediate and remaining-mission utility.

    The action schema uses ``room``, optional ``required_ability``, ``reward``,
    ``energy_cost``, ``open_edges``, and ``close_edges``. Edge changes are
    applied only to cloned worlds. The original simulation is never mutated.
    """
    if not isinstance(action, dict):
        raise ValueError("action must be an object")
    action_id = action.get("id")
    room = action.get("room")
    if not isinstance(action_id, str) or not action_id:
        raise ValueError("action id must be a non-empty string")
    if room not in world.graph:
        raise ValueError(f"action {action_id!r} references an unknown room")
    if (
        not math.isfinite(energy_weight)
        or not math.isfinite(route_cost_weight)
        or energy_weight < 0
        or route_cost_weight < 0
    ):
        raise ValueError("utility weights must be finite and non-negative")

    reward = action.get("reward", 0.0)
    energy_cost = action.get("energy_cost", 0.0)
    if not isinstance(reward, (int, float)) or not math.isfinite(reward):
        raise ValueError("action reward must be finite")
    if (
        not isinstance(energy_cost, (int, float))
        or not math.isfinite(energy_cost)
        or energy_cost < 0
    ):
        raise ValueError("action energy_cost must be finite and non-negative")
    required_ability = action.get("required_ability")
    if required_ability is not None and not isinstance(required_ability, str):
        raise ValueError("action required_ability must be a string")

    robot = next((item for item in world.robots if item.id == robot_id), None)
    if robot is None:
        raise ValueError(f"unknown robot {robot_id!r}")
    if action.get("robot_id") and action["robot_id"] != robot_id:
        return _infeasible(action_id, f"action is assigned to robot {action['robot_id']!r}")
    if robot.health <= 0:
        return _infeasible(action_id, "robot is disabled")
    if required_ability and required_ability not in robot.capabilities:
        return _infeasible(action_id, f"robot lacks required ability {required_ability!r}")

    route_world = deepcopy(world)
    route = route_world.find_path(robot.position, room)
    if route.path is None:
        return _infeasible(action_id, "action room is not reachable on the currently known map")
    route_energy = sum(
        route_world.edge(source, target).energy
        for source, target in zip(route.path, route.path[1:])
    )
    required_energy = route_energy + float(energy_cost)
    if required_energy > robot.energy:
        return _infeasible(action_id, "robot lacks energy to reach and execute the action")

    baseline_world = deepcopy(world)
    baseline_world.assign(strategy="optimal")
    baseline_utility = baseline_world.assignment_metrics["total_utility"]

    projected_world = deepcopy(world)
    projected_robot = next(item for item in projected_world.robots if item.id == robot_id)
    projected_robot.position = room
    projected_robot.energy -= required_energy
    projected_world.energy_consumed += required_energy
    _apply_edge_effects(projected_world, action)
    projected_world.invalidate_navigation_cache()
    if projected_world.charging_stations:
        energy_to_charger = projected_world._energy_routes_to_chargers()[0]
        return_energy = energy_to_charger.get(room, math.inf)
        if projected_robot.energy < return_energy:
            return _infeasible(
                action_id,
                "action would leave the robot without enough energy to reach a charging station",
            )
    projected_world.assign(strategy="optimal")
    projected_utility = projected_world.assignment_metrics["total_utility"]

    immediate_utility = (
        float(reward)
        - energy_weight * required_energy
        - route_cost_weight * route.total_cost
    )
    net_utility = immediate_utility + projected_utility - baseline_utility
    recommended = net_utility > 0
    reason = (
        "positive estimated total mission value"
        if recommended
        else "the projected future mission cost exceeds the action's immediate value"
    )
    return IrreversibleActionEvaluation(
        action_id=action_id,
        feasible=True,
        recommended=recommended,
        immediate_utility=immediate_utility,
        baseline_mission_utility=baseline_utility,
        projected_mission_utility=projected_utility,
        net_utility=net_utility,
        reason=reason,
    )


def apply_recommended_irreversible_action(
    world: Any,
    action: dict[str, Any],
    robot_id: str,
    evaluation: IrreversibleActionEvaluation | None = None,
) -> IrreversibleActionEvaluation:
    """Execute a recommended action when its robot has reached the action room."""
    robot = next((item for item in world.robots if item.id == robot_id), None)
    if robot is None:
        raise ValueError(f"unknown robot {robot_id!r}")
    if robot.position != action.get("room"):
        raise ValueError("robot must be at the irreversible action room before execution")
    if evaluation is None:
        evaluation = evaluate_irreversible_action(world, action, robot_id)
    if not evaluation.feasible or not evaluation.recommended:
        return evaluation

    energy_cost = float(action.get("energy_cost", 0.0))
    robot.energy -= energy_cost
    world.energy_consumed += energy_cost
    world.mission_rewards += float(action.get("reward", 0.0))
    _apply_edge_effects(world, action)
    world.invalidate_navigation_cache()
    return evaluation


def _apply_edge_effects(world: Any, action: dict[str, Any]) -> None:
    for field, should_open in (("open_edges", True), ("close_edges", False)):
        edge_pairs = action.get(field, [])
        if not isinstance(edge_pairs, list):
            raise ValueError(f"action {field} must be a list of room pairs")
        for pair in edge_pairs:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or pair[0] not in world.graph
                or pair[1] not in world.graph
                or pair[0] == pair[1]
            ):
                raise ValueError(f"action {field} contains an invalid room pair")
            matching = [
                edge
                for source, edges in world.graph.items()
                for edge in edges
                if (source, edge.target) in {(pair[0], pair[1]), (pair[1], pair[0])}
            ]
            if not matching:
                raise ValueError(
                    f"action {action.get('id')!r} references a connection that does not exist"
                )
            for edge in matching:
                if should_open and getattr(edge, "collapsed", False):
                    raise ValueError(
                        f"action {action.get('id')!r} cannot reopen a collapsed corridor"
                    )
                edge.known = True
                edge.open = should_open


def _infeasible(action_id: str, reason: str) -> IrreversibleActionEvaluation:
    return IrreversibleActionEvaluation(
        action_id=action_id,
        feasible=False,
        recommended=False,
        immediate_utility=0.0,
        baseline_mission_utility=0.0,
        projected_mission_utility=0.0,
        net_utility=-math.inf,
        reason=reason,
    )
