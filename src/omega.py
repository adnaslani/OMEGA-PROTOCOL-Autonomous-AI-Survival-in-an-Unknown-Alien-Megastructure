from __future__ import annotations

"""Small, dependency-free OMEGA PROTOCOL simulation starter."""

from dataclasses import dataclass, field
from collections import Counter
from collections import deque
import json
import math
from pathlib import Path
from typing import Any

from src.navigation import SearchResult, dijkstra_tree, heuristic_scale, search
from src.task_allocation import greedy_assignment, maximum_weight_assignment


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
    health: float = 100.0


@dataclass
class Hostile:
    id: str
    position: str
    patrol: list[str] = field(default_factory=list)
    detection_range: int = 3
    attack_range: int = 0
    damage: float = 10.0
    patrol_index: int = 0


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
        initially_known_edges = data.get("initially_known_edges")
        if initially_known_edges is not None:
            known_pairs = {frozenset(pair) for pair in initially_known_edges}
            for source, edges in self.graph.items():
                for edge in edges:
                    edge.known = edge.known and frozenset((source, edge.target)) in known_pairs
        self.coordinates: dict[str, tuple[float, float]] = {
            room: tuple(point) for room, point in data.get("coordinates", {}).items()
        }
        self.robots = [Robot(**robot) for robot in data["robots"]]
        self.hostiles = [Hostile(**hostile) for hostile in data.get("hostiles", [])]
        self.objectives = [Objective(**obj) for obj in data["objectives"]]
        self.turn = 0
        self.score = 0.0
        robot_starts = {robot.position for robot in self.robots}
        visible_endpoints = {
            endpoint
            for source, edges in self.graph.items()
            for edge in edges
            if edge.known
            for endpoint in (source, edge.target)
        }
        self.discovered = (
            set(data.get("initially_known", robot_starts))
            | robot_starts
            | visible_endpoints
        )
        self.scan_energy = float(data.get("scan_energy", 1.0))
        self.energy_consumed = 0.0
        self.dynamic_events = sorted(data.get("events", []), key=lambda event: event["turn"])
        self._applied_event_ids: set[str] = set()
        self._last_planned_routes: dict[str, list[str]] = {}
        self.event_metrics = {"applied": 0, "routes_invalidated": 0}
        self.exploration_metrics = {"scans": 0, "rooms_revealed": 0}
        self.hostile_metrics = {"patrol_moves": 0, "pursuit_moves": 0, "attacks": 0, "robot_losses": 0}
        self.search_metrics = {"expanded_nodes": 0, "frontier_pushes": 0, "calls": 0}
        self.coordination_metrics = {
            "blocked_moves": 0,
            "rerouted_moves": 0,
            "prevented_conflicts": 0,
            "yield_moves": 0,
        }
        self.assignment_metrics = {
            "strategy": "optimal",
            "candidate_pairs": 0,
            "total_utility": 0.0,
            "assigned_robots": 0,
        }
        self._heuristic_scale_cache: dict[float, float] = {}

    @staticmethod
    def _edge_key(first: str, second: str) -> frozenset[str]:
        return frozenset((first, second))

    def scan(self, robot_id: str) -> list[str]:
        """Reveal unknown connections and adjacent rooms from one robot's room."""
        robot = next(robot for robot in self.robots if robot.id == robot_id)
        if "scan" not in robot.abilities:
            return []
        unknown_edges = [edge for edge in self.graph.get(robot.position, []) if not edge.known]
        if not unknown_edges:
            return []
        if robot.energy < self.scan_energy:
            return [f"{robot.id}: not enough energy to scan"]

        robot.energy -= self.scan_energy
        self.energy_consumed += self.scan_energy
        self.exploration_metrics["scans"] += 1
        messages = []
        for edge in unknown_edges:
            edge.known = True
            newly_discovered = edge.target not in self.discovered
            self.discovered.add(edge.target)
            reverse = next(
                (candidate for candidate in self.graph.get(edge.target, [])
                 if candidate.target == robot.position),
                None,
            )
            if reverse is not None:
                reverse.known = True
            if newly_discovered:
                self.exploration_metrics["rooms_revealed"] += 1
                messages.append(f"{robot.id}: discovered room {edge.target} from {robot.position}")
            else:
                messages.append(f"{robot.id}: mapped connection {robot.position}-{edge.target}")
        return messages

    def _frontier_target(self, robot: Robot) -> tuple[str, int] | None:
        """Choose the reachable known room with the most unknown exits per travel cost."""
        tree = dijkstra_tree(self.graph, robot.position)
        self.search_metrics["expanded_nodes"] += tree.expanded_nodes
        self.search_metrics["frontier_pushes"] += tree.frontier_pushes
        self.search_metrics["calls"] += 1
        candidates = []
        for room in sorted(self.discovered):
            unknown_count = sum(not edge.known for edge in self.graph.get(room, []))
            if unknown_count == 0:
                continue
            route = tree.path_to(room)
            if route is None:
                continue
            route_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(route, route[1:])
            )
            if route_energy + self.scan_energy > robot.energy:
                continue
            route_cost = tree.distances[room]
            value = unknown_count / max(1.0, route_cost + route_energy)
            candidates.append((value, unknown_count, -route_cost, room))
        if not candidates:
            return None
        _, unknown_count, _, room = max(candidates)
        return room, unknown_count

    def _apply_dynamic_events(self) -> list[str]:
        messages = []
        for index, event in enumerate(self.dynamic_events):
            event_id = event.get("id", f"event-{index + 1}")
            if event_id in self._applied_event_ids or event["turn"] > self.turn:
                continue
            event_type = event["type"]
            if event_type not in {"close_edge", "open_edge"}:
                raise ValueError(f"Unsupported dynamic event type: {event_type}")
            source, target = event["source"], event["target"]
            matching_edges = []
            for room, edges in self.graph.items():
                for edge in edges:
                    if self._edge_key(room, edge.target) == self._edge_key(source, target):
                        matching_edges.append((room, edge))
            if not matching_edges:
                raise ValueError(f"Dynamic event {event_id!r} refers to an unknown connection")

            should_open = event_type == "open_edge"
            changed = False
            for _, edge in matching_edges:
                if edge.open != should_open:
                    edge.open = should_open
                    changed = True
            invalidated = 0
            if changed:
                edge_key = self._edge_key(source, target)
                invalidated = sum(
                    any(self._edge_key(left, right) == edge_key
                        for left, right in zip(route, route[1:]))
                    for route in self._last_planned_routes.values()
                )
                self.event_metrics["routes_invalidated"] += invalidated
                self.invalidate_navigation_cache()
            self.event_metrics["applied"] += 1
            self._applied_event_ids.add(event_id)
            state = "opened" if should_open else "closed"
            messages.append(
                f"EVENT {event_id}: connection {source}-{target} {state}; "
                f"{invalidated} planned route(s) affected"
            )
        return messages

    def _true_path(self, start: str, goal: str) -> list[str] | None:
        """Find a shortest path over the hostile machines' full map knowledge."""
        queue = deque([start])
        predecessor: dict[str, str | None] = {start: None}
        while queue:
            room = queue.popleft()
            if room == goal:
                route = []
                while room is not None:
                    route.append(room)
                    room = predecessor[room]
                return list(reversed(route))
            for edge in self.graph.get(room, []):
                if edge.open and edge.target not in predecessor:
                    predecessor[edge.target] = room
                    queue.append(edge.target)
        return None

    def _room_distance(self, start: str, goal: str) -> int | None:
        route = self._true_path(start, goal)
        return len(route) - 1 if route else None

    def _hostile_moves(self) -> tuple[dict[str, str], set[str]]:
        moves: dict[str, str] = {}
        pursuit_rooms: set[str] = set()
        for hostile in self.hostiles:
            targets = []
            for robot in self.robots:
                if robot.health <= 0:
                    continue
                distance = self._room_distance(hostile.position, robot.position)
                if distance is not None and distance <= hostile.detection_range:
                    targets.append((distance, robot.id, robot.position))
            target_room = min(targets)[2] if targets else None
            if target_room is not None:
                route = self._true_path(hostile.position, target_room)
                if route and len(route) > 1:
                    moves[hostile.id] = route[1]
                    pursuit_rooms.add(route[1])
                else:
                    moves[hostile.id] = hostile.position
            elif hostile.patrol:
                patrol_index = hostile.patrol_index
                if hostile.position == hostile.patrol[patrol_index % len(hostile.patrol)]:
                    patrol_index = (patrol_index + 1) % len(hostile.patrol)
                waypoint = hostile.patrol[patrol_index % len(hostile.patrol)]
                route = self._true_path(hostile.position, waypoint)
                moves[hostile.id] = route[1] if route and len(route) > 1 else hostile.position
            else:
                moves[hostile.id] = hostile.position
        return moves, pursuit_rooms

    def find_path(
        self,
        start: str,
        goal: str,
        *,
        algorithm: str = "dijkstra",
        risk_weight: float = 2.0,
        forbidden_nodes: set[str] | None = None,
        forbidden_edges: set[tuple[str, str]] | None = None,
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
            forbidden_nodes=forbidden_nodes,
            forbidden_edges=forbidden_edges,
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

    def assign(
        self,
        *,
        strategy: str = "optimal",
        energy_weight: float = 0.5,
        route_cost_weight: float = 0.25,
    ) -> dict[str, Objective]:
        """Assign unique objectives by maximum total reward-adjusted utility."""
        normalized_strategy = strategy.lower()
        if normalized_strategy not in {"optimal", "greedy"}:
            raise ValueError("strategy must be 'optimal' or 'greedy'")
        if (
            not math.isfinite(energy_weight)
            or not math.isfinite(route_cost_weight)
            or energy_weight < 0
            or route_cost_weight < 0
        ):
            raise ValueError("assignment penalty weights must be finite and non-negative")
        objectives = [objective for objective in self.objectives if not objective.complete]
        hostile_next_rooms = self._hostile_moves()[1]
        hostile_rooms = {hostile.position for hostile in self.hostiles} | hostile_next_rooms
        trees = {}
        utilities = {}
        active_robots = [robot for robot in self.robots if robot.health > 0]
        for robot in active_robots:
            tree = trees.get(robot.position)
            if tree is None:
                tree = dijkstra_tree(self.graph, robot.position, forbidden_nodes=hostile_rooms)
                trees[robot.position] = tree
                self.search_metrics["expanded_nodes"] += tree.expanded_nodes
                self.search_metrics["frontier_pushes"] += tree.frontier_pushes
                self.search_metrics["calls"] += 1
            for objective in objectives:
                if objective.required_ability and objective.required_ability not in robot.abilities:
                    continue
                route = tree.path_to(objective.location)
                if route is None:
                    continue
                travel_energy = sum(
                    self.edge(source, target).energy
                    for source, target in zip(route, route[1:])
                )
                if travel_energy > robot.energy:
                    continue
                route_cost = tree.distances[objective.location]
                utilities[(robot.id, objective.id)] = (
                    objective.reward
                    - energy_weight * travel_energy
                    - route_cost_weight * route_cost
                )

        robot_ids = [robot.id for robot in active_robots]
        objective_ids = [objective.id for objective in objectives]
        if normalized_strategy == "optimal":
            result = maximum_weight_assignment(robot_ids, objective_ids, utilities)
        elif normalized_strategy == "greedy":
            result = greedy_assignment(robot_ids, objective_ids, utilities)
        objective_by_id = {objective.id: objective for objective in objectives}
        self.assignment_metrics = {
            "strategy": normalized_strategy,
            "candidate_pairs": len(utilities),
            "total_utility": result.total_utility,
            "assigned_robots": result.matched_robots,
        }
        return {
            robot_id: objective_by_id[objective_id]
            for robot_id, objective_id in result.assignments.items()
        }

    def edge(self, source: str, target: str) -> Edge:
        return next(edge for edge in self.graph[source] if edge.target == target)

    def step(self) -> list[str]:
        """Apply events, explore reachable frontiers, and plan safe robot moves."""
        self.turn += 1
        log = self._apply_dynamic_events()
        hostile_moves, hostile_next_rooms = self._hostile_moves()
        pursuing_ids = {
            hostile.id for hostile in self.hostiles
            if any(
                robot.health > 0
                and (distance := self._room_distance(hostile.position, robot.position)) is not None
                and distance <= hostile.detection_range
                for robot in self.robots
            )
        }
        hostile_rooms = {hostile.position for hostile in self.hostiles} | hostile_next_rooms
        assignments = self.assign()
        candidates = []

        for robot in self.robots:
            if robot.health <= 0:
                continue
            objective = assignments.get(robot.id)
            if objective and robot.position == objective.location:
                objective.complete = True
                self.score += objective.reward
                log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
                objective = None
                if "scan" in robot.abilities:
                    log.extend(self.scan(robot.id))

            target_room = objective.location if objective else None
            task_kind = "mission"
            priority_reward = objective.reward if objective else 0.0
            if objective is None and "scan" in robot.abilities:
                scan_messages = self.scan(robot.id)
                log.extend(scan_messages)
                frontier = self._frontier_target(robot)
                if frontier is not None:
                    target_room, information_gain = frontier
                    task_kind = "exploration"
                    priority_reward = 0.25 * information_gain
            if target_room is None or target_room == robot.position:
                continue

            baseline = self.find_path(robot.position, target_room, forbidden_nodes=hostile_rooms).path
            if not baseline or len(baseline) < 2:
                continue
            baseline_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(baseline, baseline[1:])
            )
            priority = priority_reward / max(baseline_energy, 1.0)
            candidates.append(
                (-priority, robot.id, robot, objective, target_room, baseline, task_kind)
            )

        candidates.sort(key=lambda item: (item[0], item[1]))
        occupancy = Counter(robot.position for robot in self.robots if robot.health > 0)
        reserved_destinations: set[str] = set()
        reserved_edges: set[tuple[str, str]] = set()
        active_routes = [baseline for _, _, _, _, _, baseline, _ in candidates]
        route_rooms = {room for route in active_routes for room in route[1:]}
        mission_destinations = {target for _, _, _, _, target, _, _ in candidates}
        moving_robot_ids = {robot.id for _, _, robot, _, _, _, _ in candidates}
        self._last_planned_routes = {
            robot.id: baseline
            for _, _, robot, _, _, baseline, _ in candidates
        }

        # Robots with no active assignment step aside when they occupy another
        # robot's planned route. This prevents completed objectives from
        # permanently blocking narrow passages.
        for robot in sorted(self.robots, key=lambda item: item.id):
            if robot.health <= 0:
                continue
            if robot.id in moving_robot_ids or robot.position not in route_rooms:
                continue
            alternatives = []
            for edge in self.graph.get(robot.position, []):
                if not edge.open or not edge.known:
                    continue
                edge_key = tuple(sorted((robot.position, edge.target)))
                if occupancy[edge.target] or edge.target in route_rooms:
                    continue
                if edge.target in mission_destinations or edge.target in reserved_destinations:
                    continue
                if edge_key in reserved_edges or robot.energy < edge.energy:
                    continue
                alternatives.append((edge.cost + edge.risk, edge.energy, edge.target, edge))
            if not alternatives:
                continue
            _, _, _, edge = min(alternatives, key=lambda item: item[:3])
            previous_position = robot.position
            occupancy[previous_position] -= 1
            if occupancy[previous_position] <= 0:
                del occupancy[previous_position]
            occupancy[edge.target] += 1
            robot.position = edge.target
            robot.energy -= edge.energy
            self.energy_consumed += edge.energy
            reserved_destinations.add(edge.target)
            reserved_edges.add(tuple(sorted((previous_position, edge.target))))
            self.coordination_metrics["yield_moves"] += 1
            self.discovered.add(edge.target)
            log.append(f"{robot.id}: yielded passage to {edge.target} (-{edge.energy:g} energy)")

        for _, _, robot, objective, target_room, baseline, task_kind in candidates:
            occupied_by_others = {
                room
                for room, count in occupancy.items()
                if room != robot.position or count > 1
            }
            forbidden_nodes = occupied_by_others | reserved_destinations | hostile_rooms
            intended_edge = tuple(sorted((robot.position, baseline[1])))
            baseline_conflict = (
                baseline[1] in forbidden_nodes or intended_edge in reserved_edges
            )
            if baseline_conflict:
                self.coordination_metrics["prevented_conflicts"] += 1
            route = self.find_path(
                robot.position,
                target_room,
                forbidden_nodes=forbidden_nodes,
                forbidden_edges=reserved_edges,
            ).path

            if not route or len(route) < 2:
                self.coordination_metrics["blocked_moves"] += 1
                if baseline_conflict:
                    log.append(f"{robot.id}: waiting to avoid a movement conflict")
                else:
                    log.append(f"{robot.id}: no conflict-free route this turn")
                continue

            route_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(route, route[1:])
            )
            if route_energy > robot.energy:
                self.coordination_metrics["blocked_moves"] += 1
                log.append(f"{robot.id}: insufficient energy for the conflict-free route")
                continue

            edge = self.edge(route[0], route[1])
            if len(baseline) > 1 and route[1] != baseline[1]:
                self.coordination_metrics["rerouted_moves"] += 1
                log.append(f"{robot.id}: rerouted around traffic")

            previous_position = robot.position
            reserved_destinations.add(edge.target)
            reserved_edges.add(tuple(sorted((previous_position, edge.target))))
            occupancy[previous_position] -= 1
            if occupancy[previous_position] <= 0:
                del occupancy[previous_position]
            occupancy[edge.target] += 1
            robot.position = edge.target
            robot.energy -= edge.energy
            self.energy_consumed += edge.energy
            self.discovered.add(robot.position)
            log.append(f"{robot.id} -> {robot.position} (-{edge.energy:g} energy)")

            if objective is not None and robot.position == objective.location:
                objective.complete = True
                self.score += objective.reward
                log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
            elif task_kind == "exploration":
                log.append(f"{robot.id}: moved toward unexplored frontier {target_room}")

        occupied_hostile_rooms = {hostile.position for hostile in self.hostiles}
        for hostile in self.hostiles:
            next_room = hostile_moves.get(hostile.id, hostile.position)
            if next_room == hostile.position or next_room not in occupied_hostile_rooms:
                if next_room != hostile.position:
                    hostile.position = next_room
                    pursuing = hostile.id in pursuing_ids
                    metric = "pursuit_moves" if pursuing else "patrol_moves"
                    self.hostile_metrics[metric] += 1
                    if not pursuing and hostile.patrol:
                        if next_room == hostile.patrol[hostile.patrol_index % len(hostile.patrol)]:
                            hostile.patrol_index = (hostile.patrol_index + 1) % len(hostile.patrol)
                    log.append(f"HOSTILE {hostile.id} moved to {next_room}")
        for hostile in self.hostiles:
            for robot in self.robots:
                if robot.health <= 0:
                    continue
                distance = self._room_distance(hostile.position, robot.position)
                if distance is not None and distance <= hostile.attack_range:
                    robot.health = max(0.0, robot.health - hostile.damage)
                    self.hostile_metrics["attacks"] += 1
                    log.append(f"HOSTILE {hostile.id} hit {robot.id} (-{hostile.damage:g} health)")
                    if robot.health == 0:
                        self.hostile_metrics["robot_losses"] += 1
                        log.append(f"{robot.id} was disabled")
        return log

    def summary(self) -> str:
        done = sum(objective.complete for objective in self.objectives)
        return (
            f"Turn: {self.turn} | score: {self.score:g} | "
            f"objectives: {done}/{len(self.objectives)}\n"
            + "\n".join(
                f"  {robot.id} ({robot.role}) @ {robot.position}, energy {robot.energy:g}, health {robot.health:g}"
                for robot in self.robots
            )
        )


def load_world(filename: str | Path) -> World:
    with open(filename, encoding="utf-8") as file:
        return World(json.load(file))
