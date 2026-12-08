from __future__ import annotations

"""Small, dependency-free OMEGA PROTOCOL simulation starter."""

from dataclasses import dataclass, field
from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
from time import perf_counter_ns
from typing import Any, Sequence

from src.decision_planning import (
    apply_recommended_irreversible_action,
    evaluate_irreversible_action,
    IrreversibleActionEvaluation,
    plan_irreversible_sequence,
)
from src.adversarial_planning import minimax_hostile_response
from src.joint_mission_planning import search_joint_mission
from src.multi_agent import conflict_based_search
from src.navigation import (
    LifelongPlanningAStar,
    SearchResult,
    dijkstra_tree,
    heuristic_scale,
    search,
)
from src.resource_allocation import (
    branch_and_bound_allocation,
    dynamic_programming_allocation,
    greedy_allocation,
)
from src.task_allocation import greedy_assignment, maximum_weight_assignment


@dataclass
class Edge:
    target: str
    cost: float = 1.0
    energy: float = 1.0
    risk: float = 0.0
    known: bool = True
    open: bool = True
    collapsed: bool = False


@dataclass
class Robot:
    id: str
    role: str
    position: str
    energy: float
    abilities: list[str] = field(default_factory=list)
    health: float = 100.0
    max_energy: float | None = None
    cargo_capacity: float = math.inf
    cargo_items: list[str] = field(default_factory=list)
    equipment_capacity: int = 0
    equipment: list[str] = field(default_factory=list)
    equipment_abilities: list[str] = field(default_factory=list)
    max_health: float | None = None
    destroyed: bool = False
    extracted: bool = False
    sensor_range: int = 1
    movement_speed: int = 1
    reliability: float = 1.0
    permanently_lost: bool = False

    def __post_init__(self) -> None:
        if self.max_energy is None:
            self.max_energy = self.energy
        if self.max_health is None:
            self.max_health = max(100.0, self.health)

    @property
    def capabilities(self) -> set[str]:
        return set(self.abilities) | set(self.equipment_abilities)

    @property
    def status(self) -> str:
        if self.permanently_lost:
            return "lost"
        if self.destroyed:
            return "destroyed"
        if self.health <= 0:
            return "disabled"
        if self.extracted:
            return "extracted"
        if self.health < self.max_health:
            return "damaged"
        return "active"


@dataclass
class Hostile:
    id: str
    position: str
    patrol: list[str] = field(default_factory=list)
    detection_range: int = 3
    attack_range: int = 0
    damage: float = 10.0
    patrol_index: int = 0
    strategy: str = "pursuit"
    pursuit_probability: float = 0.7
    learning_rate: float = 0.5
    observed_approaches: int = 0
    observed_retreats: int = 0


@dataclass
class Objective:
    id: str
    kind: str
    location: str
    reward: float
    required_ability: str | None = None
    complete: bool = False
    cargo_weight: float = 1.0
    collected: bool = False
    carrier_id: str | None = None
    delivery_location: str | None = None
    urgency: float = 0.0
    deadline: int | None = None


@dataclass
class MissionResource:
    id: str
    kind: str
    room: str
    amount: float = 0.0
    item: dict[str, Any] | None = None
    value: float | None = None
    collected: bool = False
    known: bool = False


class _KnowledgeEdge:
    """Read-only edge proxy whose known flag comes from one robot's map."""

    __slots__ = ("_edge", "known")

    def __init__(self, edge: Edge, known: bool):
        self._edge = edge
        self.known = known

    def __getattr__(self, name: str) -> Any:
        return getattr(self._edge, name)


class _RobotMapView:
    """Lazy graph view that hides links absent from a disconnected robot's map."""

    def __init__(self, graph: dict[str, list[Edge]], known_edges: set[tuple[str, str]]):
        self._graph = graph
        self._known_edges = known_edges
        self._cache: dict[str, list[_KnowledgeEdge]] = {}

    def get(self, room: str, default=None):
        if room not in self._graph:
            return default
        if room not in self._cache:
            self._cache[room] = [
                _KnowledgeEdge(edge, (room, edge.target) in self._known_edges)
                for edge in self._graph[room]
            ]
        return self._cache[room]


class World:
    def __init__(
        self,
        data: dict[str, Any],
        *,
        assignment_strategy: str = "optimal",
        exploration_strategy: str = "information_gain",
        joint_search_enabled: bool = True,
        coordination_strategy: str = "cbs",
    ):
        if assignment_strategy not in {"optimal", "greedy"}:
            raise ValueError("assignment_strategy must be 'optimal' or 'greedy'")
        if exploration_strategy not in {"information_gain", "nearest"}:
            raise ValueError("exploration_strategy must be 'information_gain' or 'nearest'")
        if not isinstance(joint_search_enabled, bool):
            raise ValueError("joint_search_enabled must be a boolean")
        if coordination_strategy not in {"cbs", "prioritized"}:
            raise ValueError("coordination_strategy must be 'cbs' or 'prioritized'")
        self.assignment_strategy = assignment_strategy
        self.exploration_strategy = exploration_strategy
        self.joint_search_enabled = joint_search_enabled
        self.coordination_strategy = coordination_strategy
        if not isinstance(data, dict) or not isinstance(data.get("graph"), dict):
            raise ValueError("scenario must contain a graph object")
        self.random_seed = data.get("seed", 0)
        if not isinstance(self.random_seed, int) or isinstance(self.random_seed, bool):
            raise ValueError("scenario seed must be an integer")
        for room, edges in data["graph"].items():
            if not isinstance(room, str) or not room:
                raise ValueError("room names must be non-empty strings")
            if not isinstance(edges, list):
                raise ValueError(f"connections for room {room!r} must be a list")
            for edge in edges:
                if not isinstance(edge, dict):
                    raise ValueError(f"connections for room {room!r} must be objects")
                if edge.get("target") not in data["graph"]:
                    raise ValueError(f"connection from {room!r} points to an unknown room")
                for field_name in ("cost", "energy", "risk"):
                    value = edge.get(field_name, {"cost": 1.0, "energy": 1.0, "risk": 0.0}[field_name])
                    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"edge {field_name} must be finite and non-negative")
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
        for room, point in self.coordinates.items():
            if room not in self.graph or len(point) != 2 or any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in point
            ):
                raise ValueError(f"coordinates for {room!r} must be a finite 2D point")
        self.robots = [Robot(**robot) for robot in data["robots"]]
        self.hostiles = [Hostile(**hostile) for hostile in data.get("hostiles", [])]
        self.objectives = [Objective(**obj) for obj in data["objectives"]]
        self.equipment_pool = deepcopy(data.get("equipment_pool", []))
        if not isinstance(self.equipment_pool, list) or any(
            not isinstance(item, dict) for item in self.equipment_pool
        ):
            raise ValueError("equipment_pool must be a list of objects")
        equipment_ids = set()
        for item in self.equipment_pool:
            if not isinstance(item.get("id"), str) or not item["id"]:
                raise ValueError("equipment item IDs must be non-empty strings")
            if item["id"] in equipment_ids:
                raise ValueError(f"equipment item ID {item['id']!r} must be unique")
            equipment_ids.add(item["id"])
            grants = item.get("grants", [])
            if not isinstance(grants, list) or any(
                not isinstance(ability, str) or not ability for ability in grants
            ):
                raise ValueError("equipment grants must be a list of ability names")
        raw_resources = data.get("resources", [])
        if not isinstance(raw_resources, list) or any(
            not isinstance(resource, dict) for resource in raw_resources
        ):
            raise ValueError("resources must be a list of objects")
        self.resources: list[MissionResource] = []
        resource_ids: set[str] = set()
        for raw_resource in raw_resources:
            resource_id = raw_resource.get("id")
            kind = raw_resource.get("kind")
            room = raw_resource.get("room")
            if not isinstance(resource_id, str) or not resource_id:
                raise ValueError("resource IDs must be non-empty strings")
            if resource_id in resource_ids:
                raise ValueError(f"resource ID {resource_id!r} must be unique")
            resource_ids.add(resource_id)
            if kind not in {"energy", "equipment"}:
                raise ValueError(
                    f"resource {resource_id!r} kind must be 'energy' or 'equipment'"
                )
            if room not in self.graph:
                raise ValueError(f"resource {resource_id!r} references an unknown room")
            raw_value = raw_resource.get("value")
            known = raw_resource.get("known", False)
            if not isinstance(known, bool):
                raise ValueError(f"resource {resource_id!r} known must be a boolean")
            if raw_value is not None and (
                not isinstance(raw_value, (int, float))
                or isinstance(raw_value, bool)
                or not math.isfinite(raw_value)
                or raw_value < 0
            ):
                raise ValueError(f"resource {resource_id!r} value must be finite and non-negative")
            if kind == "energy":
                amount = raw_resource.get("amount")
                if (
                    not isinstance(amount, (int, float))
                    or isinstance(amount, bool)
                    or not math.isfinite(amount)
                    or amount <= 0
                ):
                    raise ValueError(f"energy resource {resource_id!r} amount must be finite and positive")
                resource = MissionResource(
                    resource_id, kind, room, amount=float(amount),
                    value=float(raw_value) if raw_value is not None else None,
                    known=known,
                )
            else:
                item = raw_resource.get("item")
                if not isinstance(item, dict):
                    raise ValueError(f"equipment resource {resource_id!r} must define an item")
                item_id = item.get("id")
                weight = item.get("weight")
                grants = item.get("grants", [])
                if not isinstance(item_id, str) or not item_id:
                    raise ValueError(f"equipment resource {resource_id!r} item ID must be non-empty")
                if item_id in equipment_ids:
                    raise ValueError(f"equipment item ID {item_id!r} must be unique")
                equipment_ids.add(item_id)
                if not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0:
                    raise ValueError(f"equipment resource {resource_id!r} weight must be a positive integer")
                if not isinstance(grants, list) or any(
                    not isinstance(ability, str) or not ability for ability in grants
                ):
                    raise ValueError(f"equipment resource {resource_id!r} grants must be a list of ability names")
                if "value" in item and (
                    not isinstance(item["value"], (int, float))
                    or isinstance(item["value"], bool)
                    or not math.isfinite(item["value"])
                    or item["value"] < 0
                ):
                    raise ValueError(f"equipment resource {resource_id!r} item value must be finite and non-negative")
                resource = MissionResource(
                    resource_id, kind, room, item=deepcopy(item),
                    value=float(raw_value) if raw_value is not None else None,
                    known=known,
                )
            self.resources.append(resource)
        raw_actions = data.get("irreversible_actions", [])
        if not isinstance(raw_actions, list) or any(not isinstance(action, dict) for action in raw_actions):
            raise ValueError("irreversible_actions must be a list of objects")
        self.irreversible_actions = deepcopy(raw_actions)
        action_ids = [action.get("id") for action in self.irreversible_actions]
        if any(not isinstance(identifier, str) or not identifier for identifier in action_ids):
            raise ValueError("irreversible action IDs must be non-empty strings")
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("irreversible action IDs must be unique")
        for action in self.irreversible_actions:
            if action.get("room") not in self.graph:
                raise ValueError(f"irreversible action {action['id']!r} references an unknown room")
            action.setdefault("choice_group", action["id"])
            if not isinstance(action["choice_group"], str) or not action["choice_group"]:
                raise ValueError("irreversible action choice_group must be a non-empty string")
        self._resolved_irreversible_groups: set[str] = set()
        self._pending_irreversible_action: tuple[str, str] | None = None
        self.irreversible_metrics = {
            "evaluated": 0, "executed": 0, "declined": 0,
            "search_states": 0, "search_limit_hits": 0, "planned_actions": 0,
            "generated_states": 0, "dominated_states": 0,
        }
        self.objective_diagnostics: dict[str, dict[str, str]] = {}
        self.extraction_points = list(data.get("extraction_points", []))
        self.extraction_metrics = {
            "required": bool(self.extraction_points),
            "robots_extracted": 0,
            "unreachable_robot_turns": 0,
        }
        self._reported_extraction_failures: set[str] = set()
        self.charging_stations = {
            station["room"]: float(station.get("rate", 4.0))
            for station in data.get("charging_stations", [])
        }
        for collection_name, collection in (
            ("robot", self.robots), ("hostile", self.hostiles), ("objective", self.objectives)
        ):
            identifiers = [item.id for item in collection]
            if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
                raise ValueError(f"{collection_name} IDs must be non-empty strings")
            if len(set(identifiers)) != len(identifiers):
                raise ValueError(f"{collection_name} IDs must be unique")
        room_names = set(self.graph)
        if any(room not in room_names for room in self.extraction_points):
            raise ValueError("extraction points must reference known rooms")
        if len(set(self.extraction_points)) != len(self.extraction_points):
            raise ValueError("extraction points must be unique")
        for robot in self.robots:
            if robot.position not in room_names:
                raise ValueError(f"robot {robot.id!r} starts in an unknown room")
            if not math.isfinite(robot.energy) or robot.energy < 0:
                raise ValueError(f"robot {robot.id!r} energy must be finite and non-negative")
            if not math.isfinite(robot.health) or robot.health < 0:
                raise ValueError(f"robot {robot.id!r} health must be finite and non-negative")
            if not isinstance(robot.destroyed, bool):
                raise ValueError(f"robot {robot.id!r} destroyed must be a boolean")
            if robot.destroyed and robot.health != 0:
                raise ValueError(f"destroyed robot {robot.id!r} must have zero health")
            if not isinstance(robot.permanently_lost, bool):
                raise ValueError(f"robot {robot.id!r} permanently_lost must be a boolean")
            if robot.permanently_lost and (not robot.destroyed or robot.health != 0):
                raise ValueError(
                    f"permanently lost robot {robot.id!r} must be destroyed with zero health"
                )
            if (
                not isinstance(robot.sensor_range, int)
                or isinstance(robot.sensor_range, bool)
                or robot.sensor_range < 1
            ):
                raise ValueError(f"robot {robot.id!r} sensor_range must be a positive integer")
            if (
                not isinstance(robot.movement_speed, int)
                or isinstance(robot.movement_speed, bool)
                or robot.movement_speed < 1
            ):
                raise ValueError(f"robot {robot.id!r} movement_speed must be a positive integer")
            if (
                not isinstance(robot.reliability, (int, float))
                or isinstance(robot.reliability, bool)
                or not math.isfinite(robot.reliability)
                or not 0 <= robot.reliability <= 1
            ):
                raise ValueError(f"robot {robot.id!r} reliability must be between 0 and 1")
            if (
                not math.isfinite(robot.max_health)
                or robot.max_health <= 0
                or robot.health > robot.max_health
            ):
                raise ValueError(f"robot {robot.id!r} max_health must be finite, positive, and at least current health")
            if (
                robot.max_energy is None
                or not math.isfinite(robot.max_energy)
                or robot.max_energy < robot.energy
            ):
                raise ValueError(f"robot {robot.id!r} max_energy must be finite and at least its current energy")
            if math.isnan(robot.cargo_capacity) or robot.cargo_capacity < 0:
                raise ValueError(f"robot {robot.id!r} cargo_capacity must be non-negative")
            if not isinstance(robot.equipment_capacity, int) or robot.equipment_capacity < 0:
                raise ValueError(f"robot {robot.id!r} equipment_capacity must be a non-negative integer")
        for hostile in self.hostiles:
            if hostile.position not in room_names or any(room not in room_names for room in hostile.patrol):
                raise ValueError(f"hostile {hostile.id!r} references an unknown room")
            if hostile.strategy not in {"pursuit", "minimax", "probabilistic"}:
                raise ValueError(
                    f"hostile {hostile.id!r} strategy must be 'pursuit', 'minimax', or 'probabilistic'"
                )
            if (
                not math.isfinite(hostile.pursuit_probability)
                or not 0 <= hostile.pursuit_probability <= 1
            ):
                raise ValueError(
                    f"hostile {hostile.id!r} pursuit_probability must be between 0 and 1"
                )
            if (
                not math.isfinite(hostile.learning_rate)
                or not 0 <= hostile.learning_rate <= 1
                or not isinstance(hostile.observed_approaches, int)
                or not isinstance(hostile.observed_retreats, int)
                or hostile.observed_approaches < 0
                or hostile.observed_retreats < 0
            ):
                raise ValueError(f"hostile {hostile.id!r} learning fields are invalid")
            if (
                not isinstance(hostile.detection_range, int)
                or not isinstance(hostile.attack_range, int)
                or hostile.detection_range < 0
                or hostile.attack_range < 0
            ):
                raise ValueError(f"hostile {hostile.id!r} ranges must be non-negative")
            if not math.isfinite(hostile.damage) or hostile.damage < 0:
                raise ValueError(f"hostile {hostile.id!r} damage must be finite and non-negative")
        for objective in self.objectives:
            if objective.location not in room_names:
                raise ValueError(f"objective {objective.id!r} is in an unknown room")
            if not math.isfinite(objective.reward):
                raise ValueError(f"objective {objective.id!r} reward must be finite")
            if (
                not math.isfinite(objective.urgency)
                or not 0 <= objective.urgency <= 1
            ):
                raise ValueError(f"objective {objective.id!r} urgency must be between 0 and 1")
            if objective.deadline is not None and (
                not isinstance(objective.deadline, int) or objective.deadline < 1
            ):
                raise ValueError(f"objective {objective.id!r} deadline must be a positive turn number")
            if not math.isfinite(objective.cargo_weight) or objective.cargo_weight <= 0:
                raise ValueError(f"objective {objective.id!r} cargo_weight must be finite and positive")
            if objective.collected and objective.carrier_id not in {robot.id for robot in self.robots}:
                raise ValueError(f"collected objective {objective.id!r} must identify its carrier")
            if objective.delivery_location is not None and objective.delivery_location not in room_names:
                raise ValueError(f"objective {objective.id!r} has an unknown delivery room")
            if objective.collected:
                carrier = next(robot for robot in self.robots if robot.id == objective.carrier_id)
                if objective.id not in carrier.cargo_items:
                    carrier.cargo_items.append(objective.id)
        for robot in self.robots:
            if self._carried_weight(robot.id) > robot.cargo_capacity:
                raise ValueError(f"robot {robot.id!r} starts above its cargo capacity")
        for room, rate in self.charging_stations.items():
            if room not in room_names:
                raise ValueError(f"charging station references unknown room {room!r}")
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("charging station rate must be finite and positive")
        self.turn = 0
        self.mission_rewards = 0.0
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
        initially_known_links = {
            (source, edge.target)
            for source, edges in self.graph.items()
            for edge in edges
            if edge.known
        }
        self.robot_discovered: dict[str, set[str]] = {
            robot.id: set(self.discovered) for robot in self.robots
        }
        self.robot_known_edges: dict[str, set[tuple[str, str]]] = {
            robot.id: set(initially_known_links) for robot in self.robots
        }
        for resource in self.resources:
            resource.known = resource.known or resource.room in self.discovered
        initially_known_resources = {
            resource.id for resource in self.resources if resource.known
        }
        self.robot_known_resources: dict[str, set[str]] = {
            robot.id: set(initially_known_resources) for robot in self.robots
        }
        self._initial_discovered = set(self.discovered)
        raw_scoring_weights = data.get("scoring", {})
        if not isinstance(raw_scoring_weights, dict):
            raise ValueError("scoring must be an object of non-negative weights")
        self.scoring_weights = {
            "mission_reward_multiplier": 1.0,
            "exploration_per_room": 0.25,
            "survival_per_robot": 10.0,
            "energy_per_unit": 0.1,
            "robot_loss": 25.0,
            "mission_failure": 10.0,
            "search_state_per_1000": 0.1,
            **raw_scoring_weights,
        }
        allowed_score_weights = {
            "mission_reward_multiplier",
            "exploration_per_room", "survival_per_robot", "energy_per_unit",
            "robot_loss", "mission_failure", "search_state_per_1000",
        }
        if set(self.scoring_weights) != allowed_score_weights or any(
            not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0
            for weight in self.scoring_weights.values()
        ):
            raise ValueError("scoring weights must contain valid non-negative values for every scoring category")
        self.repair_energy = float(data.get("repair_energy", 1.0))
        self.repair_amount = float(data.get("repair_amount", 25.0))
        self.rescue_energy = float(data.get("rescue_energy", 3.0))
        if not math.isfinite(self.repair_energy) or self.repair_energy < 0:
            raise ValueError("repair_energy must be finite and non-negative")
        if not math.isfinite(self.repair_amount) or self.repair_amount <= 0:
            raise ValueError("repair_amount must be finite and positive")
        if not math.isfinite(self.rescue_energy) or self.rescue_energy <= 0:
            raise ValueError("rescue_energy must be finite and positive")
        self.recovery_metrics = {
            "repairs": 0, "robots_recovered": 0, "wrecks_recovered": 0,
            "robots_permanently_lost": sum(robot.permanently_lost for robot in self.robots),
            "health_restored": 0.0,
        }
        self.scan_energy = float(data.get("scan_energy", 1.0))
        if not math.isfinite(self.scan_energy) or self.scan_energy < 0:
            raise ValueError("scan_energy must be finite and non-negative")
        self.energy_consumed = 0.0
        self.energy_recharged = 0.0
        self.energy_recovered = 0.0
        self.recharge_metrics = {"turns": 0, "energy": 0.0}
        self.resource_metrics = {
            "discovered": 0,
            "energy_pickups": 0,
            "energy_gained": 0.0,
            "equipment_recovered": 0,
            "equipment_reallocations": 0,
            "recovery_task_assignments": 0,
        }
        self.dynamic_events = sorted(data.get("events", []), key=lambda event: event["turn"])
        self._applied_event_ids: set[str] = set()
        self.blocked_extraction_points: set[str] = set()
        self.room_hazards: dict[str, float] = {}
        self.reactor_shutdown_rooms: set[str] = set()
        self._last_planned_routes: dict[str, list[str]] = {}
        self.communication_connected = {robot.id: True for robot in self.robots}
        self._cached_objective_ids: dict[str, str | None] = {
            robot.id: None for robot in self.robots
        }
        self._communication_restore_turns: dict[str, int] = {}
        self._reconnected_robot_ids: set[str] = set()
        self.communication_metrics = {
            "outage_events": 0,
            "offline_robot_turns": 0,
            "local_task_turns": 0,
            "local_route_plans": 0,
            "local_safety_waits": 0,
            "local_no_route_turns": 0,
            "reconnections": 0,
            "assignment_reconciliations": 0,
            "map_reconciliations": 0,
            "rooms_shared_after_outage": 0,
            "links_shared_after_outage": 0,
        }
        self.reliability_metrics = {"actions": 0, "failures": 0}
        self._reliability_attempts: dict[tuple[int, str, str], int] = {}
        self.event_metrics = {
            "applied": 0,
            "routes_invalidated": 0,
            "robots_damaged": 0,
            "damage_received": 0.0,
            "corridors_collapsed": 0,
            "hazards_added": 0,
            "reactors_shutdown": 0,
            "extraction_points_blocked": 0,
            "rooms_revealed": 0,
        }
        self.exploration_metrics = {"scans": 0, "rooms_revealed": 0}
        self.hostile_metrics = {
            "patrol_moves": 0,
            "pursuit_moves": 0,
            "predictions": 0,
            "two_step_threat_rooms": 0,
            "minimax_states": 0,
            "probabilistic_decisions": 0,
            "probabilistic_pursuits": 0,
            "probabilistic_patrols": 0,
            "learned_observations": 0,
            "learned_approaches": 0,
            "learned_retreats": 0,
            "encounters": 0,
            "attacks": 0,
            "robot_losses": 0,
            "robots_destroyed": 0,
        }
        self.search_metrics = {"expanded_nodes": 0, "frontier_pushes": 0, "calls": 0}
        self.joint_state_metrics = {
            "calls": 0,
            "expanded_states": 0,
            "generated_joint_actions": 0,
            "feasible_joint_actions": 0,
            "duplicate_states": 0,
            "pruned_states": 0,
            "raw_joint_actions": 0,
            "unique_states": 0,
            "search_space_reduction_pct": 0.0,
            "action_limit_hits": 0,
            "robots_planned": 0,
            "objectives_planned": 0,
            "robot_limit_fallbacks": 0,
            "bounded_turns": 0,
            "large_map_fallbacks": 0,
        }
        self.planning_metrics = {
            "assignment_ms": 0.0,
            "navigation_ms": 0.0,
            "exploration_ms": 0.0,
            "hostile_prediction_ms": 0.0,
            "energy_route_ms": 0.0,
            "irreversible_evaluation_ms": 0.0,
            "joint_state_ms": 0.0,
            "cbs_ms": 0.0,
            "turns": 0,
        }
        self.coordination_metrics = {
            "blocked_moves": 0,
            "rerouted_moves": 0,
            "prevented_conflicts": 0,
            "actual_collisions": 0,
            "yield_moves": 0,
            "cbs_calls": 0,
            "cbs_solved": 0,
            "cbs_fallbacks": 0,
            "prioritized_calls": 0,
            "cbs_high_level_nodes": 0,
            "cbs_low_level_states": 0,
            "cbs_conflicts_detected": 0,
        }
        self.assignment_metrics = {
            "strategy": "optimal",
            "candidate_pairs": 0,
            "possible_pairs": 0,
            "candidate_pruning_pct": 0.0,
            "total_utility": 0.0,
            "assigned_robots": 0,
        }
        self._reported_objective_diagnostics: dict[str, dict[str, str]] = {}
        self._heuristic_scale_cache: dict[float, float] = {}
        self._lpa_planners: dict[tuple[str, str, float], LifelongPlanningAStar] = {}
        self.equipment_metrics = {
            "strategy": "dynamic_programming",
            "assigned_items": 0,
            "total_value": 0.0,
            "total_weight": 0,
            "states_evaluated": 0,
            "states_pruned": 0,
            "search_complete": True,
        }
        if self.equipment_pool:
            self.allocate_equipment(strategy="dynamic_programming")

    @staticmethod
    def _edge_key(first: str, second: str) -> frozenset[str]:
        return frozenset((first, second))

    def _robot_graph(self, robot: Robot):
        if self.communication_connected[robot.id]:
            return self.graph
        return _RobotMapView(self.graph, self.robot_known_edges[robot.id])

    def _share_global_map(self) -> None:
        known_edges = {
            (source, edge.target)
            for source, edges in self.graph.items()
            for edge in edges
            if edge.known
        }
        for robot_id, connected in self.communication_connected.items():
            if connected:
                self.robot_discovered[robot_id].update(self.discovered)
                self.robot_known_edges[robot_id].update(known_edges)
                self.robot_known_resources[robot_id].update(
                    resource.id for resource in self.resources if resource.known
                )

    def _record_room_discovered(self, robot_id: str, room: str) -> bool:
        """Record a room locally and publish it only while its robot is online."""
        self.robot_discovered[robot_id].add(room)
        if not self.communication_connected[robot_id]:
            return False
        is_new = room not in self.discovered
        if is_new:
            self.discovered.add(room)
            self.exploration_metrics["rooms_revealed"] += 1
            self._share_global_map()
        return is_new

    def _reconcile_robot_map(self, robot_id: str, log: list[str]) -> None:
        local_rooms = self.robot_discovered[robot_id]
        new_rooms = local_rooms - self.discovered
        known_global = {
            (source, edge.target)
            for source, edges in self.graph.items()
            for edge in edges
            if edge.known
        }
        new_links = self.robot_known_edges[robot_id] - known_global
        self.discovered.update(local_rooms)
        for source, target in self.robot_known_edges[robot_id]:
            edge = next(
                (item for item in self.graph.get(source, []) if item.target == target),
                None,
            )
            if edge is not None:
                edge.known = True
        for resource in self.resources:
            if resource.id in self.robot_known_resources[robot_id]:
                resource.known = True
        shared_links = len({frozenset(edge) for edge in new_links})
        self.exploration_metrics["rooms_revealed"] += len(new_rooms)
        for room in sorted(local_rooms):
            self._reveal_resources_in_room(room, log, robot_id)
        self.communication_metrics["map_reconciliations"] += 1
        self.communication_metrics["rooms_shared_after_outage"] += len(new_rooms)
        self.communication_metrics["links_shared_after_outage"] += shared_links
        log.append(
            f"COMMS {robot_id}: merged local map (+{len(new_rooms)} rooms, "
            f"+{shared_links} links)"
        )
        self._share_global_map()

    def _action_succeeds(self, robot: Robot, action: str) -> bool:
        """Use a stable seeded draw so reliability tests and runs are repeatable."""
        self.reliability_metrics["actions"] += 1
        if robot.reliability >= 1.0:
            return True
        key = (self.turn, robot.id, action)
        attempt = self._reliability_attempts.get(key, 0)
        self._reliability_attempts[key] = attempt + 1
        payload = f"{self.random_seed}:{self.turn}:{robot.id}:{action}:{attempt}".encode()
        sample = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
        if sample < robot.reliability:
            return True
        self.reliability_metrics["failures"] += 1
        return False

    def _reveal_resources_in_room(self, room: str, log: list[str], robot_id: str) -> None:
        for resource in self.resources:
            known_to_robot = resource.id in self.robot_known_resources[robot_id]
            if resource.room == room and not known_to_robot:
                self.robot_known_resources[robot_id].add(resource.id)
                self.resource_metrics["discovered"] += 1
                if self.communication_connected[robot_id]:
                    resource.known = True
                    for teammate_id, connected in self.communication_connected.items():
                        if connected:
                            self.robot_known_resources[teammate_id].add(resource.id)
                    log.append(f"{robot_id}: discovered {resource.kind} cache {resource.id} at {room}")
                else:
                    log.append(
                        f"{robot_id}: locally discovered {resource.kind} cache "
                        f"{resource.id} at {room} (map not shared during outage)"
                    )

    def _collect_resources_at_room(self, robot: Robot, log: list[str]) -> None:
        """Collect known resources at a robot's location and reallocate recovered gear."""
        if robot.health <= 0:
            return
        self._reveal_resources_in_room(robot.position, log, robot.id)
        for resource in sorted(self.resources, key=lambda item: item.id):
            if (
                resource.collected
                or resource.id not in self.robot_known_resources[robot.id]
                or resource.room != robot.position
            ):
                continue
            if resource.kind == "energy":
                gained = min(resource.amount, max(0.0, robot.max_energy - robot.energy))
                if gained <= 1e-9:
                    continue
                robot.energy += gained
                resource.amount = max(0.0, resource.amount - gained)
                resource.collected = resource.amount <= 1e-9
                self.energy_recovered += gained
                self.resource_metrics["energy_pickups"] += 1
                self.resource_metrics["energy_gained"] += gained
                log.append(
                    f"RESOURCE {resource.id}: {robot.id} recovered +{gained:g} energy "
                    f"({robot.energy:g}/{robot.max_energy:g})"
                )
                if not resource.collected:
                    log.append(
                        f"RESOURCE {resource.id}: {resource.amount:g} energy remains at {robot.position}"
                    )
                continue

            item = resource.item
            if item is None:
                continue
            weight = float(item["weight"])
            if self._carried_weight(robot.id) + weight > robot.cargo_capacity:
                log.append(
                    f"RESOURCE {resource.id}: {robot.id} cannot carry equipment "
                    f"{item['id']} (cargo capacity exceeded)"
                )
                continue
            recovered_item = deepcopy(item)
            if "value" not in recovered_item and resource.value is not None:
                recovered_item["value"] = resource.value
            self.equipment_pool.append(recovered_item)
            resource.collected = True
            self.resource_metrics["equipment_recovered"] += 1
            log.append(
                f"RESOURCE {resource.id}: {robot.id} recovered equipment {item['id']}"
            )
            previous_loadouts = {
                teammate.id: tuple(teammate.equipment) for teammate in self.robots
            }
            strategy = self.equipment_metrics.get("strategy", "dynamic_programming")
            self.allocate_equipment(strategy=strategy)
            if any(
                previous_loadouts[teammate.id] != tuple(teammate.equipment)
                for teammate in self.robots
            ):
                self.resource_metrics["equipment_reallocations"] += 1
            recipient = next(
                (teammate.id for teammate in self.robots if item["id"] in teammate.equipment),
                None,
            )
            if recipient is not None:
                log.append(
                    f"RESOURCE {item['id']}: loadout allocated to {recipient}; "
                    "new abilities affect assignment next turn"
                )
            else:
                log.append(
                    f"RESOURCE {item['id']}: recovered but not equipped "
                    "(no useful capacity or mission need)"
                )

    def _resource_recovery_target(
        self,
        robot: Robot,
        hostile_rooms: set[str],
        energy_to_charger: dict[str, float],
        reserved_resources: set[str],
    ) -> tuple[str, float, MissionResource] | None:
        """Choose a feasible known cache by useful value per travel energy."""
        choices = []
        for resource in self.resources:
            known_to_robot = (
                resource.id in self.robot_known_resources[robot.id]
                if not self.communication_connected[robot.id]
                else resource.known
            )
            if (
                not known_to_robot
                or resource.collected
                or resource.id in reserved_resources
            ):
                continue
            path = self.find_path(
                robot.position, resource.room, forbidden_nodes=hostile_rooms,
                robot_id=robot.id,
            ).path
            if not path or len(path) < 2:
                continue
            route_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(path, path[1:])
            )
            if route_energy > robot.energy:
                continue
            energy_at_arrival = robot.energy - route_energy
            if resource.kind == "energy":
                expected_gain = min(
                    resource.amount, max(0.0, robot.max_energy - energy_at_arrival)
                )
                if expected_gain <= 1e-9:
                    continue
                default_value = expected_gain
                energy_after_pickup = min(robot.max_energy, energy_at_arrival + resource.amount)
            else:
                item = resource.item
                if item is None:
                    continue
                weight = float(item["weight"])
                if (
                    self._carried_weight(robot.id) + weight > robot.cargo_capacity
                    or not any(teammate.equipment_capacity >= weight for teammate in self.robots)
                    or any(existing["id"] == item["id"] for existing in self.equipment_pool)
                ):
                    continue
                grants = set(item.get("grants", []))
                unsupplied_objectives = [
                    objective for objective in self.objectives
                    if not objective.complete
                    and objective.required_ability in grants
                    and not any(
                        teammate.health > 0
                        and objective.required_ability in teammate.capabilities
                        for teammate in self.robots
                    )
                ]
                if resource.value is not None:
                    default_value = resource.value
                elif "value" in item:
                    default_value = float(item["value"])
                else:
                    default_value = sum(max(0.0, obj.reward) for obj in unsupplied_objectives)
                if default_value <= 0:
                    continue
                energy_after_pickup = energy_at_arrival
            if (self.charging_stations or self.extraction_points) and energy_after_pickup < energy_to_charger.get(
                resource.room, math.inf
            ):
                continue
            value = resource.value if resource.value is not None else default_value
            if value <= 0:
                continue
            priority = value / max(1.0, route_energy)
            choices.append((-priority, resource.id, resource.room, resource))
        if not choices:
            return None
        priority, _, room, resource = min(choices)
        return room, -priority, resource

    def allocate_equipment(
        self, *, strategy: str = "dynamic_programming", node_limit: int = 100_000
    ) -> None:
        """Choose a unique equipment loadout under each robot's weight limit."""
        normalized_strategy = strategy.lower()
        if normalized_strategy not in {"dynamic_programming", "branch_and_bound", "greedy"}:
            raise ValueError(
                "equipment strategy must be 'dynamic_programming', "
                "'branch_and_bound', or 'greedy'"
            )
        if not self.equipment_pool:
            self.equipment_metrics = {
                "strategy": normalized_strategy,
                "assigned_items": 0,
                "total_value": 0.0,
                "total_weight": 0,
                "states_evaluated": 0,
                "states_pruned": 0,
                "search_complete": True,
            }
            return

        robots = [robot.id for robot in self.robots]
        capacities = {robot.id: robot.equipment_capacity for robot in self.robots}
        utilities = {}
        for robot in self.robots:
            pool_grants_already_installed = {
                ability
                for item in self.equipment_pool
                if item["id"] in robot.equipment
                for ability in item.get("grants", [])
            }
            already_available = robot.capabilities - pool_grants_already_installed
            for item in self.equipment_pool:
                missing_abilities = set(item.get("grants", [])) - already_available
                if not missing_abilities:
                    continue
                if "value" in item:
                    value = float(item["value"])
                else:
                    value = sum(
                        max(0.0, objective.reward)
                        for objective in self.objectives
                        if not objective.complete
                        and objective.required_ability in missing_abilities
                    )
                if value > 0:
                    utilities[(robot.id, item["id"])] = value

        if normalized_strategy == "dynamic_programming":
            result = dynamic_programming_allocation(
                robots, capacities, self.equipment_pool, utilities
            )
        elif normalized_strategy == "branch_and_bound":
            result = branch_and_bound_allocation(
                robots, capacities, self.equipment_pool, utilities,
                node_limit=node_limit,
            )
        else:
            result = greedy_allocation(robots, capacities, self.equipment_pool, utilities)
        items_by_id = {item["id"]: item for item in self.equipment_pool}
        for robot in self.robots:
            robot.equipment = list(result.assignments[robot.id])
            robot.equipment_abilities = sorted({
                ability
                for item_id in robot.equipment
                for ability in items_by_id[item_id].get("grants", [])
            })
        self.equipment_metrics = {
            "strategy": normalized_strategy,
            "assigned_items": sum(len(items) for items in result.assignments.values()),
            "total_value": result.total_value,
            "total_weight": result.total_weight,
            "states_evaluated": result.states_evaluated,
            "states_pruned": result.states_pruned,
            "search_complete": result.search_complete,
        }

    def scan(self, robot_id: str) -> list[str]:
        """Reveal map information inside this robot's graph-hop sensor radius."""
        robot = next(robot for robot in self.robots if robot.id == robot_id)
        if "scan" not in robot.capabilities:
            return []
        known_edges = self.robot_known_edges[robot_id]
        distances = {robot.position: 0}
        frontier = deque([robot.position])
        while frontier:
            room = frontier.popleft()
            if distances[room] >= robot.sensor_range:
                continue
            for edge in self.graph.get(room, []):
                if not edge.open:
                    continue
                if edge.target not in distances:
                    distances[edge.target] = distances[room] + 1
                    frontier.append(edge.target)
        visible_sources = {
            room for room, distance in distances.items()
            if distance < robot.sensor_range
        }
        unknown_edges = [
            (source, edge)
            for source in visible_sources
            for edge in self.graph.get(source, [])
            if (source, edge.target) not in known_edges
        ]
        if not unknown_edges:
            return []
        if robot.energy < self.scan_energy:
            return [f"{robot.id}: not enough energy to scan"]
        if self.charging_stations or self.extraction_points:
            hostile_next_rooms = self._hostile_moves()[1]
            danger_rooms = {hostile.position for hostile in self.hostiles} | hostile_next_rooms
            energy_to_charger = self._energy_routes_to_chargers(danger_rooms)[0]
            return_reserve = energy_to_charger.get(robot.position, math.inf)
            if robot.energy - self.scan_energy < return_reserve:
                reason = (
                    "return-to-charge energy"
                    if self.charging_stations
                    else "safe-return energy"
                )
                return [f"{robot.id}: scan skipped to preserve {reason}"]

        if not self._action_succeeds(robot, "scan"):
            return [f"{robot.id}: scan failed (reliability {robot.reliability:.0%})"]

        robot.energy -= self.scan_energy
        self.energy_consumed += self.scan_energy
        self.exploration_metrics["scans"] += 1
        messages = []
        for source, edge in unknown_edges:
            known_edges.add((source, edge.target))
            if self.communication_connected[robot_id]:
                edge.known = True
            newly_discovered = edge.target not in self.robot_discovered[robot_id]
            self.robot_discovered[robot_id].add(edge.target)
            if self.communication_connected[robot_id]:
                newly_discovered_globally = edge.target not in self.discovered
                self.discovered.add(edge.target)
            else:
                newly_discovered_globally = False
            reverse = next(
                (candidate for candidate in self.graph.get(edge.target, [])
                 if candidate.target == source),
                None,
            )
            if reverse is not None:
                known_edges.add((edge.target, source))
                if self.communication_connected[robot_id]:
                    reverse.known = True
            if newly_discovered_globally:
                self.exploration_metrics["rooms_revealed"] += 1
            if newly_discovered:
                if self.communication_connected[robot_id]:
                    messages.append(f"{robot.id}: discovered room {edge.target} from {source}")
                else:
                    messages.append(
                        f"{robot.id}: locally discovered room {edge.target} from {source} "
                        "(map not shared during outage)"
                    )
            else:
                messages.append(f"{robot.id}: mapped connection {source}-{edge.target}")
            self._reveal_resources_in_room(edge.target, messages, robot.id)
        if self.communication_connected[robot_id]:
            self._share_global_map()
            self.invalidate_navigation_cache(
                changed_sources={source for source, _ in unknown_edges}
                | {edge.target for _, edge in unknown_edges}
            )
        return messages

    def _frontier_target(
        self,
        robot: Robot,
        forbidden_rooms: set[str] | None = None,
        energy_to_charger: dict[str, float] | None = None,
    ) -> tuple[str, int] | None:
        """Choose the reachable known room with the most unknown exits per travel cost."""
        started = perf_counter_ns()
        robot_graph = self._robot_graph(robot)
        tree = dijkstra_tree(robot_graph, robot.position, forbidden_nodes=forbidden_rooms)
        self.search_metrics["expanded_nodes"] += tree.expanded_nodes
        self.search_metrics["frontier_pushes"] += tree.frontier_pushes
        self.search_metrics["calls"] += 1
        if energy_to_charger is None:
            energy_to_charger = self._energy_routes_to_chargers(forbidden_rooms)[0]
        candidates = []
        known_rooms = (
            self.robot_discovered[robot.id]
            if not self.communication_connected[robot.id]
            else self.discovered
        )
        known_edges = self.robot_known_edges[robot.id]
        for room in sorted(known_rooms):
            unknown_count = sum(
                (room, edge.target) not in known_edges
                for edge in self.graph.get(room, [])
            )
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
            return_energy = energy_to_charger.get(
                room, math.inf if (self.charging_stations or self.extraction_points) else 0.0
            )
            if (
                route_energy + self.scan_energy > robot.energy
                or ((self.charging_stations or self.extraction_points)
                    and route_energy + self.scan_energy + return_energy > robot.energy)
            ):
                continue
            route_cost = tree.distances[room]
            value = unknown_count / max(1.0, route_cost + route_energy)
            candidates.append((value, unknown_count, -route_cost, room))
        if not candidates:
            self.planning_metrics["exploration_ms"] += (
                perf_counter_ns() - started
            ) / 1_000_000
            return None
        if self.exploration_strategy == "nearest":
            _, unknown_count, _, room = min(
                candidates, key=lambda item: (-item[2], -item[1], item[3])
            )
        else:
            _, unknown_count, _, room = max(candidates)
        self.planning_metrics["exploration_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000
        return room, unknown_count

    def _apply_dynamic_events(self) -> list[str]:
        messages = []
        for robot_id, restore_turn in list(self._communication_restore_turns.items()):
            if self.turn >= restore_turn:
                self.communication_connected[robot_id] = True
                del self._communication_restore_turns[robot_id]
                self._reconnected_robot_ids.add(robot_id)
                self.communication_metrics["reconnections"] += 1
                messages.append(f"COMMS restored for {robot_id}; reconciling mission assignment")
        for index, event in enumerate(self.dynamic_events):
            event_id = event.get("id", f"event-{index + 1}")
            if event_id in self._applied_event_ids or event["turn"] > self.turn:
                continue
            event_type = event["type"]
            if event_type == "destroy_robot":
                robot_id = event.get("robot_id")
                robot = next((item for item in self.robots if item.id == robot_id), None)
                permanent = event.get("permanent", False)
                if robot is None:
                    raise ValueError(
                        f"Dynamic event {event_id!r} refers to an unknown robot"
                    )
                if not isinstance(permanent, bool):
                    raise ValueError(
                        f"Dynamic event {event_id!r} permanent must be a boolean"
                    )
                if not robot.destroyed:
                    robot.health = 0.0
                    robot.destroyed = True
                    self.hostile_metrics["robots_destroyed"] += 1
                if permanent and not robot.permanently_lost:
                    robot.permanently_lost = True
                    self.recovery_metrics["robots_permanently_lost"] += 1
                    messages.append(f"EVENT {event_id}: {robot.id} is permanently lost and cannot be rescued")
                elif robot.permanently_lost:
                    messages.append(f"EVENT {event_id}: {robot.id} is already permanently lost")
                elif robot.destroyed:
                    messages.append(
                        f"EVENT {event_id}: {robot.id} was destroyed; its wreck may be rescued"
                    )
                self.event_metrics["applied"] += 1
                self._applied_event_ids.add(event_id)
                continue
            if event_type == "damage_robot":
                robot_id = event.get("robot_id")
                robot = next((item for item in self.robots if item.id == robot_id), None)
                damage = event.get("damage")
                if robot is None:
                    raise ValueError(
                        f"Dynamic event {event_id!r} refers to an unknown robot"
                    )
                if not isinstance(damage, (int, float)) or not math.isfinite(damage) or damage <= 0:
                    raise ValueError(
                        f"Dynamic event {event_id!r} damage must be finite and positive"
                    )
                health_before = robot.health
                robot.health = max(0.0, robot.health - damage)
                actual_damage = health_before - robot.health
                if actual_damage > 0:
                    self.event_metrics["robots_damaged"] += 1
                    self.event_metrics["damage_received"] += actual_damage
                    if health_before > 0 and robot.health == 0:
                        self.hostile_metrics["robot_losses"] += 1
                self.event_metrics["applied"] += 1
                self._applied_event_ids.add(event_id)
                messages.append(
                    f"EVENT {event_id}: {robot.id} took {actual_damage:g} damage "
                    f"({robot.health:g}/{robot.max_health:g} health)"
                )
                continue
            if event_type in {"communication_loss", "communication_restore"}:
                robot_ids = event.get("robot_ids")
                if (
                    not isinstance(robot_ids, list)
                    or not robot_ids
                    or any(not isinstance(robot_id, str) for robot_id in robot_ids)
                    or len(set(robot_ids)) != len(robot_ids)
                ):
                    raise ValueError(
                        f"Dynamic event {event_id!r} must list unique robot_ids"
                    )
                unknown_robots = set(robot_ids) - set(self.communication_connected)
                if unknown_robots:
                    raise ValueError(
                        f"Dynamic event {event_id!r} refers to unknown robots: "
                        f"{', '.join(sorted(unknown_robots))}"
                    )
                if event_type == "communication_loss":
                    duration = event.get("duration")
                    if not isinstance(duration, int) or isinstance(duration, bool) or duration < 1:
                        raise ValueError(
                            f"Dynamic event {event_id!r} duration must be a positive integer"
                        )
                    if self.turn == 1 and any(
                        self._cached_objective_ids[robot_id] is None
                        for robot_id in robot_ids
                    ):
                        # A mission begins with a synchronized assignment; a
                        # blackout at turn 1 interrupts that already-issued task.
                        initial_assignments = self.assign(strategy=self.assignment_strategy)
                        for connected_id, objective in initial_assignments.items():
                            if self.communication_connected[connected_id]:
                                self._cached_objective_ids[connected_id] = objective.id
                    restore_turn = self.turn + duration
                    for robot_id in robot_ids:
                        self.communication_connected[robot_id] = False
                        self._communication_restore_turns[robot_id] = max(
                            restore_turn,
                            self._communication_restore_turns.get(robot_id, restore_turn),
                        )
                    self.communication_metrics["outage_events"] += 1
                    messages.append(
                        f"EVENT {event_id}: command link lost for "
                        f"{', '.join(robot_ids)} ({duration} turn(s))"
                    )
                else:
                    for robot_id in robot_ids:
                        if not self.communication_connected[robot_id]:
                            self.communication_connected[robot_id] = True
                            self._communication_restore_turns.pop(robot_id, None)
                            self._reconnected_robot_ids.add(robot_id)
                            self.communication_metrics["reconnections"] += 1
                    messages.append(
                        f"EVENT {event_id}: command link restored for "
                        f"{', '.join(robot_ids)}"
                    )
                self.event_metrics["applied"] += 1
                self._applied_event_ids.add(event_id)
                continue
            if event_type in {"hazard_appearance", "reveal_room", "reactor_shutdown", "block_extraction"}:
                room = event.get("room")
                if room not in self.graph:
                    raise ValueError(f"Dynamic event {event_id!r} references an unknown room")
                if event_type == "hazard_appearance":
                    risk = event.get("risk")
                    if not isinstance(risk, (int, float)) or not math.isfinite(risk) or risk <= 0:
                        raise ValueError(f"Dynamic event {event_id!r} risk must be finite and positive")
                    self.room_hazards[room] = self.room_hazards.get(room, 0.0) + float(risk)
                    changed_sources = {room}
                    for source, edges in self.graph.items():
                        for edge in edges:
                            if source == room or edge.target == room:
                                edge.risk += float(risk)
                                changed_sources.add(source)
                    self.invalidate_navigation_cache(changed_sources=changed_sources)
                    self.event_metrics["hazards_added"] += 1
                    affected = sum(room in route for route in self._last_planned_routes.values())
                    self.event_metrics["routes_invalidated"] += affected
                    messages.append(
                        f"EVENT {event_id}: hazard appeared in {room} (risk +{risk:g}); "
                        f"{affected} planned route(s) affected"
                    )
                elif event_type == "reveal_room":
                    changed_sources = {room}
                    newly_revealed = room not in self.discovered
                    self.discovered.add(room)
                    for source, edges in self.graph.items():
                        for edge in edges:
                            if source == room or edge.target == room:
                                edge.known = True
                                changed_sources.add(source)
                    self.invalidate_navigation_cache(changed_sources=changed_sources)
                    self._share_global_map()
                    self.event_metrics["rooms_revealed"] += int(newly_revealed)
                    messages.append(f"EVENT {event_id}: room {room} and adjacent links revealed")
                elif event_type == "reactor_shutdown":
                    self.reactor_shutdown_rooms.add(room)
                    station_disabled = self.charging_stations.pop(room, None) is not None
                    self.event_metrics["reactors_shutdown"] += 1
                    messages.append(
                        f"EVENT {event_id}: reactor at {room} shut down; "
                        f"charging station {'disabled' if station_disabled else 'not present'}"
                    )
                else:
                    if room not in self.extraction_points:
                        raise ValueError(
                            f"Dynamic event {event_id!r} room is not an extraction point"
                        )
                    self.blocked_extraction_points.add(room)
                    self.event_metrics["extraction_points_blocked"] += 1
                    affected = 0
                    for objective in self.objectives:
                        if (
                            objective.complete
                            or not self._is_transport_artifact(objective)
                            or objective.delivery_location != room
                        ):
                            continue
                        carrier = next(
                            (robot for robot in self.robots if robot.id == objective.carrier_id),
                            None,
                        )
                        replacement = self._best_extraction_route(
                            carrier.position if carrier else objective.location
                        )
                        objective.delivery_location = replacement[0] if replacement else None
                        affected += 1
                    self.event_metrics["routes_invalidated"] += affected
                    messages.append(
                        f"EVENT {event_id}: extraction point {room} blocked; "
                        f"{affected} delivery route(s) affected"
                    )
                self.event_metrics["applied"] += 1
                self._applied_event_ids.add(event_id)
                continue
            if event_type == "hostile_behavior_change":
                hostile_id = event.get("hostile_id")
                hostile = next((item for item in self.hostiles if item.id == hostile_id), None)
                if hostile is None:
                    raise ValueError(f"Dynamic event {event_id!r} refers to an unknown hostile")
                strategy = event.get("strategy", hostile.strategy)
                if strategy not in {"pursuit", "minimax", "probabilistic"}:
                    raise ValueError(f"Dynamic event {event_id!r} has an unsupported hostile strategy")
                probability = event.get("pursuit_probability", hostile.pursuit_probability)
                if not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError(f"Dynamic event {event_id!r} pursuit_probability must be between 0 and 1")
                hostile.strategy = strategy
                hostile.pursuit_probability = float(probability)
                self.event_metrics["applied"] += 1
                self._applied_event_ids.add(event_id)
                messages.append(
                    f"EVENT {event_id}: {hostile.id} behavior changed to {strategy} "
                    f"(base pursuit chance {probability:.0%})"
                )
                continue
            if event_type not in {"close_edge", "open_edge", "corridor_collapse"}:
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
            if should_open and any(edge.collapsed for _, edge in matching_edges):
                raise ValueError(f"Dynamic event {event_id!r} cannot reopen a collapsed corridor")
            changed = False
            for _, edge in matching_edges:
                if event_type == "corridor_collapse" and not edge.collapsed:
                    edge.collapsed = True
                    changed = True
                if edge.open != should_open:
                    edge.open = should_open if event_type != "corridor_collapse" else False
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
                self.invalidate_navigation_cache(changed_sources={source, target})
            self.event_metrics["applied"] += 1
            self._applied_event_ids.add(event_id)
            state = "opened" if should_open else "collapsed" if event_type == "corridor_collapse" else "closed"
            if event_type == "corridor_collapse":
                self.event_metrics["corridors_collapsed"] += 1
            messages.append(
                f"EVENT {event_id}: connection {source}-{target} {state}; "
                f"{invalidated} planned route(s) affected"
            )
        for robot_id in tuple(self._reconnected_robot_ids):
            if self.communication_connected[robot_id]:
                self._reconcile_robot_map(robot_id, messages)
        return messages

    def _true_search(self, start: str) -> tuple[dict[str, int], dict[str, str | None]]:
        """Build shortest-hop paths over the hostile machines' complete map."""
        queue = deque([start])
        predecessor: dict[str, str | None] = {start: None}
        distance = {start: 0}
        while queue:
            room = queue.popleft()
            for edge in self.graph.get(room, []):
                if edge.open and edge.target not in predecessor:
                    predecessor[edge.target] = room
                    distance[edge.target] = distance[room] + 1
                    queue.append(edge.target)
        return distance, predecessor

    @staticmethod
    def _reconstruct_true_path(goal: str, predecessor: dict[str, str | None]) -> list[str] | None:
        if goal not in predecessor:
            return None
        route = []
        room: str | None = goal
        while room is not None:
            route.append(room)
            room = predecessor[room]
        return list(reversed(route))

    def _energy_routes_to_chargers(
        self,
        forbidden_rooms: set[str] | None = None,
        *,
        known_edges: set[tuple[str, str]] | None = None,
    ) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
        """Return minimum known-path energy, next hop, and charger for each room."""
        started = perf_counter_ns()
        blocked = forbidden_rooms or set()
        reverse_graph: dict[str, list[tuple[str, float]]] = {room: [] for room in self.graph}
        for source, edges in self.graph.items():
            if source in blocked:
                continue
            for edge in edges:
                if (
                    edge.open
                    and (edge.known if known_edges is None else (source, edge.target) in known_edges)
                    and edge.target not in blocked
                ):
                    reverse_graph[edge.target].append((source, edge.energy))

        distances: dict[str, float] = {}
        next_hop: dict[str, str] = {}
        charger_for: dict[str, str] = {}
        frontier = []
        return_rooms = (
            set(self.charging_stations)
            if self.charging_stations
            else set(self.extraction_points) - self.blocked_extraction_points
        )
        for room in sorted(return_rooms):
            if room in blocked:
                continue
            distances[room] = 0.0
            next_hop[room] = room
            charger_for[room] = room
            heapq.heappush(frontier, (0.0, room, room))

        while frontier:
            distance, room, charger = heapq.heappop(frontier)
            if distance > distances.get(room, math.inf):
                continue
            if charger != charger_for.get(room):
                continue
            for previous, edge_energy in reverse_graph[room]:
                candidate = distance + edge_energy
                current = distances.get(previous, math.inf)
                if candidate < current:
                    distances[previous] = candidate
                    next_hop[previous] = room
                    charger_for[previous] = charger
                    heapq.heappush(frontier, (candidate, previous, charger))
        self.planning_metrics["energy_route_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000
        return distances, next_hop, charger_for

    def _minimum_energy_path(self, start: str, goal: str) -> float:
        """Return minimum energy over currently known, open connections."""
        distances = {start: 0.0}
        frontier = [(0.0, start)]
        while frontier:
            energy, room = heapq.heappop(frontier)
            if energy > distances.get(room, math.inf):
                continue
            if room == goal:
                return energy
            for edge in self.graph.get(room, []):
                if not edge.open or not edge.known:
                    continue
                candidate = energy + edge.energy
                if candidate < distances.get(edge.target, math.inf):
                    distances[edge.target] = candidate
                    heapq.heappush(frontier, (candidate, edge.target))
        return math.inf

    def _is_transport_artifact(self, objective: Objective) -> bool:
        return objective.kind == "artifact" and bool(self.extraction_points)

    def _carried_weight(self, robot_id: str) -> float:
        return sum(
            objective.cargo_weight
            for objective in self.objectives
            if objective.collected and objective.carrier_id == robot_id
        )

    def _objective_target(self, objective: Objective) -> str | None:
        if self._is_transport_artifact(objective) and objective.collected:
            carrier = next(
                (robot for robot in self.robots if robot.id == objective.carrier_id),
                None,
            )
            if (
                objective.delivery_location in self.blocked_extraction_points
                or objective.delivery_location not in self.extraction_points
            ):
                route = self._best_extraction_route(
                    carrier.position if carrier else objective.location
                )
                objective.delivery_location = route[0] if route else None
            return objective.delivery_location
        return objective.location

    def _collect_artifact(
        self,
        objective: Objective,
        robot: Robot,
        log: list[str],
        forbidden_rooms: set[str] | None = None,
    ) -> None:
        route = self._best_extraction_route(objective.location, forbidden_rooms)
        if route is None:
            log.append(f"OBJECTIVE {objective.id} waiting: no known route to extraction")
            return
        objective.collected = True
        objective.carrier_id = robot.id
        objective.delivery_location = route[0]
        robot.cargo_items.append(objective.id)
        log.append(
            f"{robot.id}: picked up {objective.id} ({objective.cargo_weight:g} cargo weight); "
            f"deliver to {objective.delivery_location}"
        )

    def _deliver_artifact(self, objective: Objective, robot: Robot, log: list[str]) -> None:
        objective.complete = True
        objective.collected = False
        objective.carrier_id = None
        if objective.id in robot.cargo_items:
            robot.cargo_items.remove(objective.id)
        self.mission_rewards += objective.reward
        log.append(f"{robot.id}: delivered {objective.id} at {robot.position}")
        log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")

    def _best_extraction_route(
        self, start: str, forbidden_rooms: set[str] | None = None
    ) -> tuple[str, float, float] | None:
        tree = dijkstra_tree(self.graph, start, forbidden_nodes=forbidden_rooms)
        self.search_metrics["expanded_nodes"] += tree.expanded_nodes
        self.search_metrics["frontier_pushes"] += tree.frontier_pushes
        self.search_metrics["calls"] += 1
        options = []
        for room in self.extraction_points:
            if room in self.blocked_extraction_points:
                continue
            route = tree.path_to(room)
            if route is None:
                continue
            energy = sum(self.edge(source, target).energy for source, target in zip(route, route[1:]))
            options.append((energy, tree.distances[room], room))
        if not options:
            return None
        energy, route_cost, room = min(options)
        return room, energy, route_cost

    def _robot_extraction_target(
        self, robot: Robot, forbidden_rooms: set[str] | None = None
    ) -> str | None:
        """Choose a reachable, unblocked extraction using this robot's map."""
        options = []
        for room in self.extraction_points:
            if room in self.blocked_extraction_points:
                continue
            route = self.find_path(
                robot.position,
                room,
                forbidden_nodes=forbidden_rooms,
                robot_id=robot.id,
            )
            if not route.path:
                continue
            energy = sum(
                self.edge(source, target).energy
                for source, target in zip(route.path, route.path[1:])
            )
            options.append((energy, route.total_cost, room))
        return min(options)[2] if options else None

    def _rescue_target(
        self,
        repairer: Robot,
        forbidden_rooms: set[str] | None = None,
        reserved_wreck_ids: set[str] | None = None,
    ) -> Robot | None:
        """Choose a reachable destroyed teammate the repairer can still rescue."""
        if (
            repairer.health <= 0 or repairer.destroyed or repairer.extracted
            or "repair" not in repairer.capabilities
            or repairer.energy < self.rescue_energy
        ):
            return None
        reserved_wreck_ids = reserved_wreck_ids or set()
        options = []
        for wreck in self.robots:
            if (
                wreck.id == repairer.id or not wreck.destroyed
                or wreck.permanently_lost or wreck.extracted
                or wreck.id in reserved_wreck_ids
            ):
                continue
            route = self.find_path(
                repairer.position, wreck.position,
                forbidden_nodes=forbidden_rooms, robot_id=repairer.id,
            )
            if not route.path:
                continue
            route_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(route.path, route.path[1:])
            )
            if route_energy + self.rescue_energy > repairer.energy:
                continue
            options.append((route.total_cost, route_energy, wreck.id, wreck))
        return min(options, key=lambda item: item[:3])[3] if options else None

    def _mark_extracted_robots(self, log: list[str]) -> None:
        available = set(self.extraction_points) - self.blocked_extraction_points
        for robot in self.robots:
            # A reachable wreck keeps a capable repairer on the mission until
            # it has been rescued or the remaining team must leave it behind.
            if self._rescue_target(robot) is not None:
                continue
            if (
                robot.health > 0
                and not robot.destroyed
                and not robot.extracted
                and robot.position in available
            ):
                robot.extracted = True
                self.extraction_metrics["robots_extracted"] += 1
                log.append(f"EXTRACTION {robot.id}: evacuated at {robot.position}")

    def _finalize_unrescued_wrecks(self, log: list[str]) -> None:
        """Count salvageable wrecks as permanent losses once the team departs."""
        if not self.mission_objectives_resolved:
            return
        if any(
            self._rescue_target(robot) is not None
            for robot in self.robots
            if robot.health > 0 and not robot.destroyed and not robot.extracted
        ):
            return
        survivors = [
            robot for robot in self.robots
            if robot.health > 0 and not robot.destroyed
        ]
        if self.extraction_points and any(not robot.extracted for robot in survivors):
            return
        for robot in self.robots:
            if robot.destroyed and not robot.permanently_lost:
                robot.permanently_lost = True
                self.recovery_metrics["robots_permanently_lost"] += 1
                log.append(
                    f"RECOVERY {robot.id}: team departed without its wreck; robot is permanently lost"
                )

    @property
    def mission_objectives_resolved(self) -> bool:
        return all(
            objective.complete
            or self.objective_diagnostics.get(objective.id, {}).get("status") == "impossible"
            for objective in self.objectives
        )

    @property
    def mission_finished(self) -> bool:
        if not self.mission_objectives_resolved:
            return False
        if any(robot.destroyed and not robot.permanently_lost for robot in self.robots):
            return False
        if not self.extraction_points:
            return True
        return all(
            robot.extracted
            for robot in self.robots
            if robot.health > 0 and not robot.destroyed
        )

    @property
    def mission_success(self) -> bool:
        if not all(objective.complete for objective in self.objectives):
            return False
        if any(robot.destroyed and not robot.permanently_lost for robot in self.robots):
            return False
        if not self.extraction_points:
            return True
        survivors = [
            robot for robot in self.robots
            if robot.health > 0 and not robot.destroyed
        ]
        return bool(survivors) and all(robot.extracted for robot in survivors)

    def _probabilistic_hostile_roll(self, hostile: Hostile) -> float:
        """Return a stable per-hostile, per-turn sample for reproducible missions."""
        payload = f"{self.random_seed}:{self.turn}:{hostile.id}".encode("utf-8")
        stable_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return random.Random(stable_seed).random()

    @staticmethod
    def _learned_pursuit_probability(hostile: Hostile) -> float:
        observations = hostile.observed_approaches + hostile.observed_retreats
        approach_rate = (1 + hostile.observed_approaches) / (2 + observations)
        adjustment = hostile.learning_rate * (2 * approach_rate - 1)
        return min(1.0, max(0.0, hostile.pursuit_probability + adjustment))

    def _observe_hostile_learning(
        self,
        previous_robot_rooms: dict[str, str],
        previous_hostile_rooms: dict[str, str],
        log: list[str],
    ) -> None:
        for hostile in self.hostiles:
            origin = previous_hostile_rooms.get(hostile.id, hostile.position)
            distances, _ = self._true_search(origin)
            learned_before = hostile.observed_approaches + hostile.observed_retreats
            for robot in self.robots:
                previous_room = previous_robot_rooms.get(robot.id)
                if robot.health <= 0 or robot.destroyed or robot.extracted or previous_room is None or previous_room == robot.position:
                    continue
                old_distance = distances.get(previous_room)
                new_distance = distances.get(robot.position)
                if old_distance is None or new_distance is None or old_distance == new_distance:
                    continue
                if min(old_distance, new_distance) > hostile.detection_range:
                    continue
                if new_distance < old_distance:
                    hostile.observed_approaches += 1
                    self.hostile_metrics["learned_approaches"] += 1
                else:
                    hostile.observed_retreats += 1
                    self.hostile_metrics["learned_retreats"] += 1
                self.hostile_metrics["learned_observations"] += 1
            learned_after = hostile.observed_approaches + hostile.observed_retreats
            if learned_after > learned_before:
                approach_rate = (1 + hostile.observed_approaches) / (2 + learned_after)
                probability = self._learned_pursuit_probability(hostile)
                log.append(
                    f"HOSTILE {hostile.id} learned from {learned_after} robot movement(s): "
                    f"approach rate {approach_rate:.0%}, pursuit chance {probability:.0%}"
                )

    def _patrol_step(
        self,
        hostile: Hostile,
        position: str,
        predecessors: dict[str, str | None],
    ) -> tuple[str, int, str | None]:
        if not hostile.patrol:
            return position, hostile.patrol_index, None
        patrol_index = hostile.patrol_index
        if position == hostile.patrol[patrol_index % len(hostile.patrol)]:
            patrol_index = (patrol_index + 1) % len(hostile.patrol)
        waypoint = hostile.patrol[patrol_index % len(hostile.patrol)]
        route = self._reconstruct_true_path(waypoint, predecessors)
        return (route[1] if route and len(route) > 1 else position), patrol_index, waypoint

    def _hostile_moves(
        self,
    ) -> tuple[dict[str, str], set[str], set[str], dict[str, int], set[str], dict[str, str]]:
        started = perf_counter_ns()
        moves: dict[str, str] = {}
        pursuing_ids: set[str] = set()
        next_patrol_indices: dict[str, int] = {}
        second_step_rooms: set[str] = set()
        intent_targets: dict[str, str] = {}
        possible_next_moves: dict[str, set[str]] = {}
        probabilistic_choices: dict[str, str] = {}
        for hostile in self.hostiles:
            distances, predecessors = self._true_search(hostile.position)
            targets = []
            for robot in self.robots:
                if robot.health <= 0 or robot.destroyed or robot.extracted:
                    continue
                distance = distances.get(robot.position)
                if distance is not None and distance <= hostile.detection_range:
                    targets.append((distance, robot.id, robot.position))
            target_room = min(targets)[2] if targets else None
            if target_room is not None:
                if hostile.strategy == "minimax":
                    intent_targets[hostile.id] = target_room
                    selected, _responses, states = minimax_hostile_response(
                        self.graph, hostile.position, target_room, depth=2,
                        attack_range=hostile.attack_range,
                    )
                    moves[hostile.id] = selected
                    possible_next_moves[hostile.id] = {selected}
                    self.hostile_metrics["minimax_states"] += states
                    pursuing_ids.add(hostile.id)
                elif hostile.strategy == "probabilistic":
                    pursuit_probability = self._learned_pursuit_probability(hostile)
                    pursuit_route = self._reconstruct_true_path(target_room, predecessors)
                    pursuit_move = (
                        pursuit_route[1]
                        if pursuit_route and len(pursuit_route) > 1
                        else hostile.position
                    )
                    patrol_move, patrol_index, waypoint = self._patrol_step(
                        hostile, hostile.position, predecessors
                    )
                    possible_next_moves[hostile.id] = {pursuit_move, patrol_move}
                    if self._probabilistic_hostile_roll(hostile) < pursuit_probability:
                        moves[hostile.id] = pursuit_move
                        intent_targets[hostile.id] = target_room
                        pursuing_ids.add(hostile.id)
                        probabilistic_choices[hostile.id] = "pursuit"
                    else:
                        moves[hostile.id] = patrol_move
                        if waypoint is not None:
                            intent_targets[hostile.id] = waypoint
                            next_patrol_indices[hostile.id] = patrol_index
                        probabilistic_choices[hostile.id] = "patrol"
                else:
                    intent_targets[hostile.id] = target_room
                    route = self._reconstruct_true_path(target_room, predecessors)
                    if route and len(route) > 1:
                        moves[hostile.id] = route[1]
                        pursuing_ids.add(hostile.id)
                    else:
                        moves[hostile.id] = hostile.position
                    possible_next_moves[hostile.id] = {moves[hostile.id]}
            elif hostile.patrol:
                next_move, patrol_index, waypoint = self._patrol_step(
                    hostile, hostile.position, predecessors
                )
                moves[hostile.id] = next_move
                possible_next_moves[hostile.id] = {next_move}
                if waypoint is not None:
                    intent_targets[hostile.id] = waypoint
                    next_patrol_indices[hostile.id] = patrol_index
            else:
                moves[hostile.id] = hostile.position
                possible_next_moves[hostile.id] = {hostile.position}
        # Plan routes against the hostile's two-turn reachability envelope. The
        # probabilistic strategy protects against either first-step behavior.
        for hostile in self.hostiles:
            next_position = moves[hostile.id]
            if hostile.id in probabilistic_choices:
                for possible_position in possible_next_moves[hostile.id]:
                    second_step_rooms.add(possible_position)
                    second_step_rooms.update(
                        edge.target for edge in self.graph.get(possible_position, [])
                        if edge.open
                    )
                continue
            if next_position == hostile.position:
                continue
            second_rooms = {
                edge.target for edge in self.graph.get(next_position, [])
                if edge.open
            }
            target = intent_targets.get(hostile.id)
            if target is not None:
                if hostile.strategy == "minimax":
                    projected, _, states = minimax_hostile_response(
                        self.graph, next_position, target, depth=1,
                        attack_range=hostile.attack_range,
                    )
                    second_rooms = {projected}
                    self.hostile_metrics["minimax_states"] += states
                else:
                    _, predecessors = self._true_search(next_position)
                    route = self._reconstruct_true_path(target, predecessors)
                    if route and len(route) > 1:
                        second_rooms = {route[1]}
            second_step_rooms.update(second_rooms)
        self.planning_metrics["hostile_prediction_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000
        possible_rooms = {
            room for destinations in possible_next_moves.values() for room in destinations
        }
        return (
            moves,
            possible_rooms | second_step_rooms,
            pursuing_ids,
            next_patrol_indices,
            second_step_rooms,
            probabilistic_choices,
        )

    def find_path(
        self,
        start: str,
        goal: str,
        *,
        algorithm: str = "dijkstra",
        risk_weight: float = 2.0,
        forbidden_nodes: set[str] | None = None,
        forbidden_edges: set[tuple[str, str]] | None = None,
        robot_id: str | None = None,
    ) -> SearchResult:
        robot = next((item for item in self.robots if item.id == robot_id), None)
        private_map = robot is not None and not self.communication_connected[robot_id]
        graph = self._robot_graph(robot) if private_map else self.graph
        if private_map and algorithm.lower() == "lpa*":
            algorithm = "dijkstra"
        scale = None
        if algorithm.lower() == "astar":
            scale = self._heuristic_scale_cache.get(risk_weight)
            if scale is None:
                scale = heuristic_scale(graph, self.coordinates, risk_weight)
                self._heuristic_scale_cache[risk_weight] = scale
        started = perf_counter_ns()
        if algorithm.lower() == "lpa*":
            if forbidden_nodes or forbidden_edges:
                raise ValueError("lpa* does not support per-query forbidden nodes or edges")
            key = (start, goal, risk_weight)
            planner = self._lpa_planners.get(key)
            if planner is None:
                planner = LifelongPlanningAStar(
                    graph, start, goal, risk_weight=risk_weight,
                    coordinates=self.coordinates,
                )
                self._lpa_planners[key] = planner
            result = planner.shortest_path()
        else:
            result = search(
                graph,
                start,
                goal,
                algorithm=algorithm,
                risk_weight=risk_weight,
                coordinates=self.coordinates,
                precomputed_heuristic_scale=scale,
                forbidden_nodes=forbidden_nodes,
                forbidden_edges=forbidden_edges,
            )
        self.planning_metrics["navigation_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000
        self.search_metrics["expanded_nodes"] += result.expanded_nodes
        self.search_metrics["frontier_pushes"] += result.frontier_pushes
        self.search_metrics["calls"] += 1
        return result

    def invalidate_navigation_cache(self, *, changed_sources: set[str] | None = None) -> None:
        """Invalidate heuristic preprocessing and update cached incremental searches."""
        self._heuristic_scale_cache.clear()
        changed = set(self.graph) if changed_sources is None else changed_sources
        for planner in self._lpa_planners.values():
            planner.update_graph(self.graph, changed)

    def path(self, start: str, goal: str, risk_weight: float = 2.0) -> list[str] | None:
        """Compatibility helper returning the default optimal route."""
        return self.find_path(start, goal, risk_weight=risk_weight).path

    def assign(
        self,
        *,
        strategy: str = "optimal",
        energy_weight: float = 0.5,
        route_cost_weight: float = 0.25,
        urgency_weight: float = 5.0,
        deadline_weight: float = 5.0,
        _hostile_rooms: set[str] | None = None,
        _energy_to_charger: dict[str, float] | None = None,
    ) -> dict[str, Objective]:
        """Assign unique objectives by maximum total reward-adjusted utility."""
        started = perf_counter_ns()
        normalized_strategy = strategy.lower()
        if normalized_strategy not in {"optimal", "greedy"}:
            raise ValueError("strategy must be 'optimal' or 'greedy'")
        if (
            not math.isfinite(energy_weight)
            or not math.isfinite(route_cost_weight)
            or not math.isfinite(urgency_weight)
            or not math.isfinite(deadline_weight)
            or energy_weight < 0
            or route_cost_weight < 0
            or urgency_weight < 0
            or deadline_weight < 0
        ):
            raise ValueError("assignment penalty weights must be finite and non-negative")
        all_objectives = [objective for objective in self.objectives if not objective.complete]
        offline_reserved_ids = {
            objective_id
            for robot_id, objective_id in self._cached_objective_ids.items()
            if (
                not self.communication_connected[robot_id]
                and next(robot for robot in self.robots if robot.id == robot_id).health > 0
                and objective_id is not None
            )
            and any(
                objective.id == objective_id and not objective.complete
                for objective in self.objectives
            )
        }
        objectives = [
            objective for objective in all_objectives
            if objective.id not in offline_reserved_ids
        ]
        if _hostile_rooms is None:
            hostile_next_rooms = self._hostile_moves()[1]
            _hostile_rooms = {hostile.position for hostile in self.hostiles} | hostile_next_rooms
        if _energy_to_charger is None:
            _energy_to_charger = self._energy_routes_to_chargers(_hostile_rooms)[0]
        trees = {}
        targeted_assignment_search = len(self.graph) > 5000 and len(objectives) <= 4
        targeted_route_cache: dict[tuple[str, str], SearchResult] = {}
        tree_route_metrics: dict[str, dict[str, tuple[float, int]]] = {}

        def route_energy_and_hops(tree: Any, start: str, goal: str) -> tuple[float, int] | None:
            metrics = tree_route_metrics.setdefault(start, {start: (0.0, 0)})
            if goal not in tree.distances:
                return None
            chain = []
            current = goal
            while current not in metrics:
                parent = tree.predecessors.get(current)
                if parent is None:
                    return None
                chain.append((parent, current))
                current = parent
            energy, hops = metrics[current]
            for parent, child in reversed(chain):
                edge_energy = next(
                    (edge.energy for edge in self.graph.get(parent, [])
                     if edge.target == child and edge.open and edge.known),
                    math.inf,
                )
                energy += edge_energy
                hops += 1
                metrics[child] = (energy, hops)
            return metrics[goal]

        utilities = {}
        active_robots = [
            robot for robot in self.robots
            if robot.health > 0 and self.communication_connected[robot.id]
        ]
        compatible_robots: dict[str, list[Robot]] = defaultdict(list)
        rejection_reasons: dict[str, list[str]] = defaultdict(list)
        extraction_routes = {
            objective.id: self._best_extraction_route(objective.location, _hostile_rooms)
            for objective in objectives
            if self._is_transport_artifact(objective) and not objective.collected
        }
        for robot in active_robots:
            carrying_artifact = any(
                objective.collected and objective.carrier_id == robot.id
                for objective in self.objectives
            )
            tree = trees.get(robot.position)
            if tree is None and not targeted_assignment_search:
                tree = dijkstra_tree(self.graph, robot.position, forbidden_nodes=_hostile_rooms)
                trees[robot.position] = tree
                self.search_metrics["expanded_nodes"] += tree.expanded_nodes
                self.search_metrics["frontier_pushes"] += tree.frontier_pushes
                self.search_metrics["calls"] += 1
            for objective in objectives:
                transport_artifact = self._is_transport_artifact(objective)
                if objective.collected and objective.carrier_id != robot.id:
                    continue
                if objective.required_ability and objective.required_ability not in robot.capabilities:
                    continue
                if transport_artifact and "carry" not in robot.capabilities:
                    continue
                compatible_robots[objective.id].append(robot)
                if carrying_artifact and not objective.collected:
                    rejection_reasons[objective.id].append(
                        f"{robot.id} must deliver its current artifact before taking another task"
                    )
                    continue
                if transport_artifact and not objective.collected:
                    extraction_route = extraction_routes[objective.id]
                    if extraction_route is None:
                        rejection_reasons[objective.id].append(
                            "no currently known safe route from the artifact to extraction"
                        )
                        continue
                    extraction_location, delivery_energy, delivery_cost = extraction_route
                    if objective.cargo_weight > robot.cargo_capacity:
                        rejection_reasons[objective.id].append(
                            f"{robot.id} maximum cargo capacity is below the artifact weight"
                        )
                        continue
                    if self._carried_weight(robot.id) + objective.cargo_weight > robot.cargo_capacity:
                        rejection_reasons[objective.id].append(
                            f"{robot.id} must deliver current cargo before taking this artifact"
                        )
                        continue
                    target_room = objective.location
                    return_room = extraction_location
                elif transport_artifact:
                    if objective.delivery_location is None:
                        rejection_reasons[objective.id].append(
                            "collected artifact has no selected extraction point"
                        )
                        continue
                    target_room = objective.delivery_location
                    return_room = target_room
                    delivery_energy = 0.0
                    delivery_cost = 0.0
                else:
                    target_room = objective.location
                    return_room = target_room
                    delivery_energy = 0.0
                    delivery_cost = 0.0

                if tree is not None:
                    route_cost = tree.distances.get(target_room, math.inf)
                    route_metrics = route_energy_and_hops(tree, robot.position, target_room)
                    route_hops = route_metrics[1] if route_metrics is not None else None
                    approach_energy = route_metrics[0] if route_metrics is not None else math.inf
                else:
                    route_key = (robot.position, target_room)
                    route_result = targeted_route_cache.get(route_key)
                    if route_result is None:
                        route_result = self.find_path(
                            robot.position,
                            target_room,
                            forbidden_nodes=_hostile_rooms,
                        )
                        targeted_route_cache[route_key] = route_result
                    route = route_result.path
                    route_cost = route_result.total_cost
                    route_hops = len(route) - 1 if route is not None else None
                    approach_energy = (
                        sum(
                            self.edge(source, target).energy
                            for source, target in zip(route, route[1:])
                        )
                        if route is not None else math.inf
                    )
                if route_hops is None:
                    rejection_reasons[objective.id].append("no currently known safe route")
                    continue
                return_energy = _energy_to_charger.get(
                    return_room,
                    math.inf if (self.charging_stations or self.extraction_points) else 0.0,
                )
                if (self.charging_stations or self.extraction_points) and not math.isfinite(return_energy):
                    rejection_reasons[objective.id].append(
                        f"{robot.id} has no known return route to a charging station or extraction point"
                    )
                    continue
                mission_energy = approach_energy + delivery_energy
                required_energy = mission_energy + return_energy
                if required_energy > robot.energy:
                    if (self.charging_stations or self.extraction_points) and required_energy > robot.max_energy:
                        rejection_reasons[objective.id].append(
                            f"round trip needs {required_energy:g} energy; "
                            f"{robot.id} capacity is {robot.max_energy:g}"
                        )
                    elif self.charging_stations or self.extraction_points:
                        rejection_reasons[objective.id].append(
                            f"{robot.id} needs {required_energy:g} energy for the objective and safe return; "
                            f"current charge is {robot.energy:g}"
                        )
                    else:
                        rejection_reasons[objective.id].append(
                            f"{robot.id} needs {required_energy:g} energy; "
                            f"current charge is {robot.energy:g} and no charging station is configured"
                        )
                    continue
                route_cost += delivery_cost
                deadline_bonus = 0.0
                if objective.deadline is not None:
                    estimated_turns = max(
                        1, math.ceil(route_hops / robot.movement_speed)
                    )
                    if transport_artifact and not objective.collected:
                        # Approximate delivery turns from the already-computed
                        # delivery cost without another graph search per pair.
                        estimated_turns += math.ceil(delivery_cost)
                    slack = objective.deadline - self.turn - estimated_turns
                    deadline_bonus = deadline_weight / (1 + max(0, slack))
                utilities[(robot.id, objective.id)] = (
                    objective.reward
                    - energy_weight * required_energy
                    - route_cost_weight * route_cost
                    + urgency_weight * objective.urgency
                    + deadline_bonus
                )

        forced_assignments = {
            objective.carrier_id: objective
            for objective in objectives
            if objective.collected
            and objective.carrier_id is not None
            and (objective.carrier_id, objective.id) in utilities
        }
        forced_objective_ids = {objective.id for objective in forced_assignments.values()}
        robot_ids = [robot.id for robot in active_robots if robot.id not in forced_assignments]
        objective_ids = [objective.id for objective in objectives if objective.id not in forced_objective_ids]
        matching_utilities = {
            pair: utility for pair, utility in utilities.items()
            if pair[0] in robot_ids and pair[1] in objective_ids
        }
        if normalized_strategy == "optimal":
            result = maximum_weight_assignment(robot_ids, objective_ids, matching_utilities)
        elif normalized_strategy == "greedy":
            result = greedy_assignment(robot_ids, objective_ids, matching_utilities)
        objective_by_id = {objective.id: objective for objective in objectives}
        self.assignment_metrics = {
            "strategy": normalized_strategy,
            "candidate_pairs": len(utilities),
            "possible_pairs": len(active_robots) * len(objectives),
            "candidate_pruning_pct": (
                100.0 * (1 - len(utilities) / (len(active_robots) * len(objectives)))
                if active_robots and objectives else 0.0
            ),
            "total_utility": result.total_utility + sum(
                utilities[(robot_id, objective.id)]
                for robot_id, objective in forced_assignments.items()
            ),
            "assigned_robots": result.matched_robots + len(forced_assignments),
        }
        assignments = dict(forced_assignments)
        assignments.update({
            robot_id: objective_by_id[objective_id]
            for robot_id, objective_id in result.assignments.items()
        })
        assigned_objective_ids = {objective.id for objective in assignments.values()}
        self.objective_diagnostics = {}
        for robot_id, objective in assignments.items():
            self.objective_diagnostics[objective.id] = {
                "status": "assigned",
                "reason": f"assigned to {robot_id}",
            }
        map_complete = all(edge.known for edges in self.graph.values() for edge in edges)
        future_open_event = any(
            event.get("type") == "open_edge"
            and event.get("id", f"event-{index + 1}") not in self._applied_event_ids
            for index, event in enumerate(self.dynamic_events)
        )
        for objective in objectives:
            if objective.id in assigned_objective_ids:
                continue
            compatible = compatible_robots[objective.id]
            if not compatible:
                recoverable_equipment = any(
                    resource.kind == "equipment"
                    and not resource.collected
                    and objective.required_ability in set(resource.item.get("grants", []))
                    and any(
                        robot.health > 0
                        and robot.cargo_capacity >= float(resource.item.get("weight", math.inf))
                        for robot in self.robots
                    )
                    and any(
                        robot.health > 0
                        and robot.equipment_capacity >= int(resource.item.get("weight", math.inf))
                        for robot in self.robots
                    )
                    for resource in self.resources
                    if resource.item is not None
                )
                if recoverable_equipment:
                    self.objective_diagnostics[objective.id] = {
                        "status": "waiting",
                        "reason": "a recoverable equipment cache may provide the required ability",
                    }
                    continue
                disconnected_compatible = [
                    robot for robot in self.robots
                    if robot.health > 0
                    and not self.communication_connected[robot.id]
                    and (not objective.required_ability
                         or objective.required_ability in robot.capabilities)
                    and (not self._is_transport_artifact(objective)
                         or "carry" in robot.capabilities)
                ]
                if disconnected_compatible:
                    self.objective_diagnostics[objective.id] = {
                        "status": "waiting",
                        "reason": "a capable robot is temporarily disconnected",
                    }
                    continue
                self.objective_diagnostics[objective.id] = {
                    "status": "impossible",
                    "reason": "no active robot has the required ability",
                }
                continue
            if any(pair[1] == objective.id for pair in utilities):
                self.objective_diagnostics[objective.id] = {
                    "status": "not_selected",
                    "reason": "feasible, but left unassigned by the utility optimizer",
                }
                continue

            reasons = rejection_reasons[objective.id]
            reason = reasons[0] if reasons else "no feasible robot-objective pair was found"
            permanent = bool(reasons) and all(
                "maximum cargo capacity is below" in item for item in reasons
            )
            if permanent:
                reason = "no active carrier has enough cargo capacity for this artifact"
            elif map_complete and not future_open_event and not self.hostiles:
                if reasons and all("no currently known safe route" in item for item in reasons):
                    permanent = True
                    reason = "no route exists in the fully known map"
                elif not self.charging_stations and not self.extraction_points and reasons and all(
                    "current charge is" in item for item in reasons
                ):
                    permanent = True
                    reason = "available robot energy is insufficient and no charger is configured"
                elif self.charging_stations and all(
                    robot.position in self.charging_stations
                    and robot.energy >= robot.max_energy
                    for robot in compatible
                ):
                    return_energy = self._energy_routes_to_chargers()[0].get(
                        objective.location, math.inf
                    )
                    best_station_round_trip = min(
                        (
                            self._minimum_energy_path(station, objective.location) + return_energy
                            for station in self.charging_stations
                        ),
                        default=math.inf,
                    )
                    if all(robot.max_energy < best_station_round_trip for robot in compatible):
                        permanent = True
                        reason = (
                            f"minimum estimated station round trip is {best_station_round_trip:g} "
                            "energy, above every capable robot's battery capacity"
                        )

            self.objective_diagnostics[objective.id] = {
                "status": "impossible" if permanent else "waiting",
                "reason": reason,
            }
        for objective_id in offline_reserved_ids:
            self.objective_diagnostics[objective_id] = {
                "status": "reserved_during_outage",
                "reason": "reserved for its disconnected robot's last synchronized task",
            }
        self.planning_metrics["assignment_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000
        return assignments

    def edge(self, source: str, target: str) -> Edge:
        return next(edge for edge in self.graph[source] if edge.target == target)

    def _path_energy(self, path: Sequence[str]) -> float | None:
        """Return movement energy for a route, treating CBS waits as free."""
        total = 0.0
        for source, target in zip(path, path[1:]):
            if source == target:
                continue
            edge = next(
                (edge for edge in self.graph.get(source, ())
                 if edge.target == target and edge.open),
                None,
            )
            if edge is None:
                return None
            total += edge.energy
        return total

    def _consider_irreversible_actions(self, log: list[str]) -> None:
        started = perf_counter_ns()
        if self.extraction_points and self.mission_objectives_resolved:
            self.planning_metrics["irreversible_evaluation_ms"] += (
                perf_counter_ns() - started
            ) / 1_000_000
            return
        pending_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for action in self.irreversible_actions:
            group = action["choice_group"]
            if group not in self._resolved_irreversible_groups:
                pending_groups[group].append(action)

        if pending_groups:
            pending_action = None
            pending_robot = None
            if self._pending_irreversible_action is not None:
                action_id, robot_id = self._pending_irreversible_action
                pending_action = next(
                    (action for actions in pending_groups.values() for action in actions
                     if action["id"] == action_id),
                    None,
                )
                pending_robot = next((robot for robot in self.robots if robot.id == robot_id), None)
                if pending_action is None or pending_robot is None or pending_robot.health <= 0:
                    self._pending_irreversible_action = None
                    pending_action = pending_robot = None

            if (
                pending_action is not None
                and pending_robot is not None
                and not self.communication_connected[pending_robot.id]
            ):
                log.append(
                    f"COMMS {pending_robot.id}: retaining cached permanent decision "
                    f"{pending_action['id']} until reconnection"
                )
                self.planning_metrics["irreversible_evaluation_ms"] += (
                    perf_counter_ns() - started
                ) / 1_000_000
                return

            if pending_action is None:
                plan = plan_irreversible_sequence(
                    self,
                    list(pending_groups.values()),
                    executable_action_ids={
                        action["id"] for actions in pending_groups.values() for action in actions
                    },
                    horizon=5,
                    state_limit=10_000,
                    allow_first_action_travel=True,
                    eligible_robot_ids={
                        robot.id for robot in self.robots
                        if self.communication_connected[robot.id] and robot.health > 0
                    },
                )
                self.irreversible_metrics["evaluated"] += plan.evaluated_states
                self.irreversible_metrics["search_states"] += plan.evaluated_states
                self.irreversible_metrics["search_limit_hits"] += int(not plan.complete)
                self.irreversible_metrics["generated_states"] += plan.generated_states
                self.irreversible_metrics["dominated_states"] += plan.dominated_states
                self.irreversible_metrics["planned_actions"] = max(
                    self.irreversible_metrics["planned_actions"], len(plan.action_ids)
                )
                if plan.action_ids and plan.net_utility > 0:
                    action_id, robot_id = plan.action_ids[0], plan.robot_ids[0]
                    pending_action = next(
                        action for actions in pending_groups.values() for action in actions
                        if action["id"] == action_id
                    )
                    pending_robot = next(robot for robot in self.robots if robot.id == robot_id)
                    self._pending_irreversible_action = (action_id, robot_id)

            if pending_action is not None and pending_robot is not None:
                projected = evaluate_irreversible_action(
                    self, pending_action, pending_robot.id
                )
                if not projected.feasible or not projected.recommended:
                    self._pending_irreversible_action = None
                    self.irreversible_metrics["declined"] += 1
                    log.append(
                        f"DECISION {pending_action['id']}: cancelled before execution; "
                        f"{projected.reason}"
                    )
                elif pending_robot.position != pending_action["room"]:
                    log.append(
                        f"DECISION {pending_action['id']}: {pending_robot.id} assigned to "
                        f"reach room {pending_action['room']} before execution"
                    )
                else:
                    group = pending_action["choice_group"]
                    apply_recommended_irreversible_action(
                        self, pending_action, pending_robot.id, projected
                    )
                    self._resolved_irreversible_groups.add(group)
                    self._pending_irreversible_action = None
                    self.irreversible_metrics["executed"] += 1
                    log.append(
                        f"DECISION {pending_action['id']}: executed at {pending_action['room']} "
                        f"(net {projected.net_utility:+.2f})"
                    )
        self.planning_metrics["irreversible_evaluation_ms"] += (
            perf_counter_ns() - started
        ) / 1_000_000

    def step(self) -> list[str]:
        """Apply events, explore reachable frontiers, and plan safe robot moves."""
        self.turn += 1
        log = self._apply_dynamic_events()
        if self.extraction_points and self.mission_objectives_resolved:
            self._mark_extracted_robots(log)
        for robot in sorted(self.robots, key=lambda item: item.id):
            if robot.extracted:
                continue
            self._collect_resources_at_room(robot, log)
        offline_robots = [
            robot for robot in self.robots
            if robot.health > 0 and not robot.extracted and not self.communication_connected[robot.id]
        ]
        self.communication_metrics["offline_robot_turns"] += len(offline_robots)
        self._repair_damaged_robots(log)
        self._consider_irreversible_actions(log)
        (
            hostile_moves, hostile_next_rooms, pursuing_ids, patrol_indices,
            second_step_rooms, probabilistic_choices,
        ) = self._hostile_moves()
        self.hostile_metrics["predictions"] += len(hostile_moves)
        self.hostile_metrics["two_step_threat_rooms"] += len(second_step_rooms)
        hostile_rooms = {hostile.position for hostile in self.hostiles} | hostile_next_rooms
        energy_to_charger, energy_next_hop, _ = self._energy_routes_to_chargers(hostile_rooms)
        assignments = self.assign(
            strategy=self.assignment_strategy,
            _hostile_rooms=hostile_rooms,
            _energy_to_charger=energy_to_charger,
        )
        extraction_phase = bool(self.extraction_points) and self.mission_objectives_resolved
        if extraction_phase:
            self._mark_extracted_robots(log)
        for robot_id in tuple(self._reconnected_robot_ids):
            if not self.communication_connected[robot_id]:
                continue
            previous_objective = self._cached_objective_ids.get(robot_id)
            new_objective = assignments.get(robot_id)
            new_objective_id = new_objective.id if new_objective else None
            self.communication_metrics["assignment_reconciliations"] += 1
            if previous_objective != new_objective_id:
                log.append(
                    f"COMMS {robot_id}: reconciled cached task "
                    f"{previous_objective or 'none'} -> {new_objective_id or 'none'}"
                )
            self._reconnected_robot_ids.remove(robot_id)
        for robot in self.robots:
            if self.communication_connected[robot.id]:
                objective = assignments.get(robot.id)
                self._cached_objective_ids[robot.id] = objective.id if objective else None
        objective_by_id = {objective.id: objective for objective in self.objectives}
        for robot in offline_robots:
            cached_id = self._cached_objective_ids[robot.id]
            objective = objective_by_id.get(cached_id)
            if not extraction_phase and objective is not None and not objective.complete:
                assignments[robot.id] = objective
                self.communication_metrics["local_task_turns"] += 1
                self.objective_diagnostics[objective.id] = {
                    "status": "assigned_offline",
                    "reason": f"{robot.id} continues its last synchronized task locally",
                }
                log.append(
                    f"COMMS {robot.id}: offline, continuing cached task {objective.id}"
                )
        for objective_id, diagnostic in self.objective_diagnostics.items():
            if (
                diagnostic["status"] not in {"assigned", "assigned_offline"}
                and self._reported_objective_diagnostics.get(objective_id) != diagnostic
            ):
                log.append(
                    f"OBJECTIVE {objective_id} {diagnostic['status']}: {diagnostic['reason']}"
                )
        self._reported_objective_diagnostics = dict(self.objective_diagnostics)
        candidates = []
        reserved_resources: set[str] = set()
        reserved_wreck_ids: set[str] = set()

        for robot in self.robots:
            if robot.health <= 0 or robot.destroyed or robot.extracted:
                continue
            robot_energy_to_charger = energy_to_charger
            robot_energy_next_hop = energy_next_hop
            is_offline = not self.communication_connected[robot.id]
            robot_hostile_rooms = hostile_rooms if not is_offline else set()
            rescue_target = self._rescue_target(
                robot, robot_hostile_rooms, reserved_wreck_ids
            )
            if rescue_target is not None:
                reserved_wreck_ids.add(rescue_target.id)
            if is_offline:
                (
                    robot_energy_to_charger,
                    robot_energy_next_hop,
                    _,
                ) = self._energy_routes_to_chargers(
                    hostile_rooms,
                    known_edges=self.robot_known_edges[robot.id],
                )
            if rescue_target is not None:
                objective = None
                decision_action = None
                task_kind = "rescue"
                target_room = rescue_target.position
                priority_reward = max(
                    100.0,
                    max((item.reward for item in self.objectives if not item.complete), default=0.0) + 1.0,
                )
                log.append(
                    f"{robot.id}: assigned to rescue destroyed teammate {rescue_target.id}"
                )
            elif extraction_phase:
                objective = None
                decision_action = None
                task_kind = "extraction"
                priority_reward = 1.0
                available_extractions = set(self.extraction_points) - self.blocked_extraction_points
                if robot.position in available_extractions:
                    robot.extracted = True
                    self.extraction_metrics["robots_extracted"] += 1
                    log.append(f"EXTRACTION {robot.id}: evacuated at {robot.position}")
                    continue
                if robot.position in self.charging_stations and robot.energy < robot.max_energy:
                    charged = min(
                        self.charging_stations[robot.position],
                        robot.max_energy - robot.energy,
                    )
                    robot.energy += charged
                    self.energy_recharged += charged
                    self.recharge_metrics["turns"] += 1
                    self.recharge_metrics["energy"] += charged
                    log.append(
                        f"{robot.id}: recharged {charged:g} energy before extraction "
                        f"({robot.energy:g}/{robot.max_energy:g})"
                    )
                    continue
                target_room = self._robot_extraction_target(robot, robot_hostile_rooms)
                if target_room is None:
                    self.extraction_metrics["unreachable_robot_turns"] += 1
                    if robot.id not in self._reported_extraction_failures:
                        log.append(
                            f"EXTRACTION {robot.id}: no known safe route to an open extraction point"
                        )
                        self._reported_extraction_failures.add(robot.id)
                    continue
            else:
                objective = assignments.get(robot.id)
                decision_action = None
                if self._pending_irreversible_action is not None:
                    action_id, decision_robot_id = self._pending_irreversible_action
                    if robot.id == decision_robot_id:
                        decision_action = next(
                            (action for action in self.irreversible_actions
                             if action["id"] == action_id),
                            None,
                        )
                if decision_action is not None and robot.position != decision_action["room"]:
                    objective = None
                    target_room = decision_action["room"]
                else:
                    target_room = self._objective_target(objective) if objective else None
                if objective and robot.position == target_room:
                    if self._is_transport_artifact(objective):
                        if objective.collected:
                            self._deliver_artifact(objective, robot, log)
                        else:
                            self._collect_artifact(objective, robot, log, hostile_rooms)
                        continue
                    objective.complete = True
                    self.mission_rewards += objective.reward
                    log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
                    objective = None
                    if "scan" in robot.capabilities:
                        log.extend(self.scan(robot.id))

                if decision_action is not None and robot.position != decision_action["room"]:
                    target_room = decision_action["room"]
                else:
                    target_room = self._objective_target(objective) if objective else None
                task_kind = "mission"
                priority_reward = objective.reward if objective else 0.0
                if decision_action is not None and robot.position != decision_action["room"]:
                    task_kind = "irreversible_decision"
                    priority_reward = max(1.0, float(decision_action.get("reward", 0.0)))
            if not extraction_phase and objective is None and decision_action is None:
                if robot.position in self.charging_stations and robot.energy < robot.max_energy:
                    charged = min(
                        self.charging_stations[robot.position],
                        robot.max_energy - robot.energy,
                    )
                    robot.energy += charged
                    self.energy_recharged += charged
                    self.recharge_metrics["turns"] += 1
                    self.recharge_metrics["energy"] += charged
                    log.append(
                        f"{robot.id}: recharged {charged:g} energy at {robot.position} "
                        f"({robot.energy:g}/{robot.max_energy:g})"
                    )
                    continue

                frontier = None
                if "scan" in robot.capabilities:
                    log.extend(self.scan(robot.id))
                    frontier = self._frontier_target(
                        robot, robot_hostile_rooms, robot_energy_to_charger
                    )

                resource_task = self._resource_recovery_target(
                    robot,
                    robot_hostile_rooms,
                    robot_energy_to_charger,
                    reserved_resources if not is_offline else set(),
                )
                if resource_task is not None:
                    target_room, priority_reward, resource = resource_task
                    if not is_offline:
                        reserved_resources.add(resource.id)
                    task_kind = "resource_recovery"
                    self.resource_metrics["recovery_task_assignments"] += 1
                    log.append(
                        f"{robot.id}: assigned to recover {resource.kind} cache {resource.id}"
                    )
                else:
                    return_energy = robot_energy_to_charger.get(robot.position, math.inf)
                    needs_recharge = (
                        bool(self.charging_stations)
                        and robot.energy < robot.max_energy
                        and (frontier is None or robot.energy <= return_energy + self.scan_energy)
                    )
                    if (
                        needs_recharge
                        and return_energy <= robot.energy
                        and robot.position in robot_energy_next_hop
                        and robot_energy_next_hop[robot.position] != robot.position
                    ):
                        target_room = robot_energy_next_hop[robot.position]
                        task_kind = "recharge"
                        priority_reward = math.inf
                    elif frontier is not None:
                        target_room, information_gain = frontier
                        task_kind = "exploration"
                        priority_reward = 0.25 * information_gain
            if target_room is None or target_room == robot.position:
                continue

            baseline = self.find_path(
                robot.position, target_room, forbidden_nodes=robot_hostile_rooms,
                robot_id=robot.id,
            ).path
            if not baseline or len(baseline) < 2:
                if is_offline:
                    self.communication_metrics["local_no_route_turns"] += 1
                    log.append(
                        f"COMMS {robot.id}: no route to its cached task in the local map"
                    )
                continue
            baseline_energy = sum(
                self.edge(source, target).energy
                for source, target in zip(baseline, baseline[1:])
            )
            if extraction_phase and baseline_energy > robot.energy:
                charger_hop = robot_energy_next_hop.get(robot.position)
                charger_energy = robot_energy_to_charger.get(robot.position, math.inf)
                if charger_hop is None or charger_hop == robot.position or charger_energy > robot.energy:
                    self.extraction_metrics["unreachable_robot_turns"] += 1
                    if robot.id not in self._reported_extraction_failures:
                        log.append(
                            f"EXTRACTION {robot.id}: insufficient energy to reach extraction or a charger"
                        )
                        self._reported_extraction_failures.add(robot.id)
                    continue
                target_room = charger_hop
                task_kind = "extraction_recharge"
                baseline = self.find_path(
                    robot.position, target_room,
                    forbidden_nodes=robot_hostile_rooms,
                    robot_id=robot.id,
                ).path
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

        candidates.sort(key=lambda item: (
            not self.communication_connected[item[2].id],
            item[1] if not self.communication_connected[item[2].id] else item[0],
        ))
        joint_first_moves: dict[str, str] = {}
        joint_eligible_candidates = [
            candidate for candidate in candidates
            if candidate[6] not in {
                "resource_recovery", "extraction", "extraction_recharge", "rescue"
            }
            and candidate[2].movement_speed == 1
            and self.communication_connected[candidate[2].id]
        ]
        joint_candidates = joint_eligible_candidates[:4]
        self.joint_state_metrics["robot_limit_fallbacks"] += max(
            0, len(joint_eligible_candidates) - len(joint_candidates)
        )
        if joint_candidates and self.joint_search_enabled:
            started = perf_counter_ns()
            joint_robot_ids = {candidate[2].id for candidate in joint_candidates}
            joint_objective_ids = {
                candidate[3].id for candidate in joint_candidates
                if candidate[3] is not None
            }
            joint_objectives = [
                objective for objective in self.objectives
                if objective.id in joint_objective_ids
                or (objective.collected and objective.carrier_id in joint_robot_ids)
            ]
            joint_result = search_joint_mission(
                graph=self.graph,
                robots=[candidate[2] for candidate in joint_candidates],
                objectives=joint_objectives,
                hostiles=self.hostiles,
                targets={robot.id: target for _, _, robot, _, target, _, _ in joint_candidates},
                objective_assignments={
                    robot.id: objective.id
                    for _, _, robot, objective, _, _, _ in joint_candidates
                    if objective is not None
                },
                chargers=self.charging_stations,
                known_rooms=self.discovered,
                extraction_points=tuple(self.extraction_points),
                blocked_extraction_points=self.blocked_extraction_points,
                future_events=self.dynamic_events,
                current_turn=self.turn,
                applied_event_ids=self._applied_event_ids,
                communication_connected=self.communication_connected,
                communication_restore_turns=self._communication_restore_turns,
                horizon=5,
                beam_width=64,
                state_limit=512,
                joint_action_limit=50_000,
            )
            self.planning_metrics["joint_state_ms"] += (perf_counter_ns() - started) / 1_000_000
            self.joint_state_metrics["calls"] += 1
            for metric in (
                "expanded_states", "generated_joint_actions", "feasible_joint_actions",
                "duplicate_states", "pruned_states", "raw_joint_actions", "unique_states",
                "action_limit_hits", "robots_planned",
                "objectives_planned",
            ):
                source_metric = {
                    "raw_joint_actions": "generated_joint_actions",
                    "robots_planned": "robots_planned",
                    "action_limit_hits": "action_limit_hit",
                    "objectives_planned": "objectives_planned",
                }.get(metric, metric)
                value = getattr(joint_result, source_metric)
                self.joint_state_metrics[metric] += int(value) if isinstance(value, bool) else value
            total_raw = self.joint_state_metrics["raw_joint_actions"]
            total_unique = self.joint_state_metrics["unique_states"]
            self.joint_state_metrics["search_space_reduction_pct"] = (
                100.0 * (1.0 - total_unique / total_raw) if total_raw else 0.0
            )
            if not joint_result.search_complete:
                self.joint_state_metrics["bounded_turns"] += 1
            joint_first_moves = joint_result.first_moves
        cbs_paths: dict[str, list[str]] = {}
        cbs_arrivals: dict[str, int] = {}
        connected_candidates = [
            candidate for candidate in candidates
            if self.communication_connected[candidate[2].id]
        ]
        if len(connected_candidates) >= 2:
            if self.coordination_strategy == "prioritized":
                self.coordination_metrics["prioritized_calls"] += 1
            elif (
                len(connected_candidates) > 8
                or len(self.graph) > 2_000
                or any(
                    robot.movement_speed > 1
                    for _, _, robot, _, _, _, _ in connected_candidates
                )
            ):
                self.coordination_metrics["cbs_fallbacks"] += 1
            else:
                safe_graph = {
                    room: [edge for edge in edges if edge.target not in hostile_rooms]
                    for room, edges in self.graph.items()
                }
                starts = {robot.id: robot.position for _, _, robot, _, _, _, _ in connected_candidates}
                goals = {robot.id: target for _, _, robot, _, target, _, _ in connected_candidates}
                cbs_horizon = min(
                    32,
                    max(8, max(len(baseline) - 1 for _, _, _, _, _, baseline, _ in connected_candidates) + len(connected_candidates)),
                )
                started = perf_counter_ns()
                cbs_result = conflict_based_search(
                    safe_graph,
                    starts,
                    goals,
                    max_time=cbs_horizon,
                    max_high_level_nodes=500,
                )
                self.planning_metrics["cbs_ms"] += (perf_counter_ns() - started) / 1_000_000
                self.coordination_metrics["cbs_calls"] += 1
                self.coordination_metrics["cbs_high_level_nodes"] += cbs_result.high_level_nodes
                self.coordination_metrics["cbs_low_level_states"] += cbs_result.low_level_states_expanded
                self.coordination_metrics["cbs_conflicts_detected"] += cbs_result.conflicts_detected
                valid_energy_plan = cbs_result.status == "solved"
                if valid_energy_plan:
                    for _, _, robot, _, target, _, task_kind in connected_candidates:
                        full_path = cbs_result.paths[robot.id][:cbs_result.arrivals[robot.id] + 1]
                        path_energy = self._path_energy(full_path)
                        if path_energy is None:
                            valid_energy_plan = False
                            break
                        return_reserve = (
                            0.0 if task_kind == "extraction" else
                            energy_to_charger.get(
                                target,
                                math.inf if (self.charging_stations or self.extraction_points) else 0.0,
                            )
                        )
                        if path_energy + return_reserve > robot.energy:
                            valid_energy_plan = False
                            break
                if valid_energy_plan:
                    cbs_paths = {
                        robot_id: path[:cbs_result.arrivals[robot_id] + 1]
                        for robot_id, path in cbs_result.paths.items()
                    }
                    cbs_arrivals = dict(cbs_result.arrivals)
                    self.coordination_metrics["cbs_solved"] += 1
                else:
                    self.coordination_metrics["cbs_fallbacks"] += 1
        occupancy = Counter(
            robot.position for robot in self.robots
            if robot.health > 0 and not robot.destroyed and not robot.extracted
        )
        reserved_destinations: set[str] = set()
        reserved_edges: set[tuple[str, str]] = set()
        active_routes = [
            cbs_paths.get(robot.id, baseline)
            for _, _, robot, _, _, baseline, _ in connected_candidates
        ]
        route_rooms = {room for route in active_routes for room in route[1:]}
        mission_destinations = {
            target for _, _, _, _, target, _, _ in connected_candidates
        }
        moving_robot_ids = {robot.id for _, _, robot, _, _, _, _ in candidates}
        robot_rooms_before_move = {robot.id: robot.position for robot in self.robots}
        hostile_rooms_before_move = {hostile.id: hostile.position for hostile in self.hostiles}
        self._last_planned_routes = {
            robot.id: baseline
            for _, _, robot, _, _, baseline, _ in candidates
        }

        # Robots with no active assignment step aside when they occupy another
        # robot's planned route. This prevents completed objectives from
        # permanently blocking narrow passages.
        for robot in sorted(self.robots, key=lambda item: item.id):
            if robot.health <= 0 or robot.destroyed or robot.extracted:
                continue
            if not self.communication_connected[robot.id]:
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
                if edge.target in hostile_rooms:
                    continue
                if edge.target in mission_destinations or edge.target in reserved_destinations:
                    continue
                if edge_key in reserved_edges or robot.energy < edge.energy:
                    continue
                if (self.charging_stations or self.extraction_points) and task_kind != "extraction" and (
                    robot.energy - edge.energy
                    < energy_to_charger.get(edge.target, math.inf)
                ):
                    continue
                alternatives.append((edge.cost + edge.risk, edge.energy, edge.target, edge))
            if not alternatives:
                continue
            _, _, _, edge = min(alternatives, key=lambda item: item[:3])
            previous_position = robot.position
            occupancy[previous_position] -= 1
            if occupancy[previous_position] <= 0:
                del occupancy[previous_position]
            if occupancy[edge.target] > 0:
                self.coordination_metrics["actual_collisions"] += 1
            occupancy[edge.target] += 1
            robot.position = edge.target
            robot.energy -= edge.energy
            self.energy_consumed += edge.energy
            reserved_destinations.add(edge.target)
            reserved_edges.add(tuple(sorted((previous_position, edge.target))))
            self.coordination_metrics["yield_moves"] += 1
            self._record_room_discovered(robot.id, edge.target)
            log.append(f"{robot.id}: yielded passage to {edge.target} (-{edge.energy:g} energy)")

        for _, _, robot, objective, target_room, baseline, task_kind in candidates:
            is_offline = not self.communication_connected[robot.id]
            cbs_path = cbs_paths.get(robot.id)
            planned_joint_move = (
                None if is_offline or cbs_path else joint_first_moves.get(robot.id)
            )
            if planned_joint_move == robot.position:
                planned_joint_move = None
            occupied_by_others = {
                room
                for room, count in occupancy.items()
                if room != robot.position or count > 1
            }
            forbidden_nodes = occupied_by_others | reserved_destinations | hostile_rooms
            intended_edge = tuple(sorted((robot.position, baseline[1])))
            baseline_conflict = not is_offline and (
                baseline[1] in forbidden_nodes or intended_edge in reserved_edges
            )
            if baseline_conflict:
                self.coordination_metrics["prevented_conflicts"] += 1
            if not is_offline and cbs_path is not None and len(cbs_path) > 1 and cbs_path[1] == robot.position:
                log.append(f"{robot.id}: CBS scheduled a safe wait")
                continue
            cbs_step_safe = not is_offline and (
                cbs_path is not None
                and len(cbs_path) > 1
                and cbs_path[1] not in forbidden_nodes
                and tuple(sorted((robot.position, cbs_path[1]))) not in reserved_edges
                and not any(
                    cbs_path[1] == other.position and other.id != robot.id
                    for other in self.robots
                    if other.health > 0 and not other.destroyed and not other.extracted
                )
            )
            if is_offline:
                # This is the robot's own local plan. The simulator will enforce
                # immediate physical safety, but will not reroute it around teammates.
                route = baseline
                self.communication_metrics["local_route_plans"] += 1
            else:
                route = (
                    cbs_path
                    if cbs_step_safe
                    else self.find_path(
                        robot.position,
                        target_room,
                        forbidden_nodes=forbidden_nodes,
                        forbidden_edges=reserved_edges,
                        robot_id=robot.id,
                    ).path
                )

            if (
                baseline_conflict
                and
                planned_joint_move is not None
                and route and len(route) > 1
                and route[1] != planned_joint_move
            ):
                continuation = self.find_path(
                    planned_joint_move,
                    target_room,
                    forbidden_nodes=forbidden_nodes - {planned_joint_move},
                    forbidden_edges=reserved_edges,
                    robot_id=robot.id,
                ).path
                if continuation:
                    route = [robot.position, *continuation]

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
            action_energy_reserve = (
                float(decision_action.get("energy_cost", 0.0))
                if task_kind == "irreversible_decision" and decision_action is not None
                else 0.0
            )
            if route_energy + action_energy_reserve > robot.energy:
                self.coordination_metrics["blocked_moves"] += 1
                log.append(f"{robot.id}: insufficient energy to reach and execute the planned action")
                continue

            if len(baseline) > 1 and route[1] != baseline[1]:
                self.coordination_metrics["rerouted_moves"] += 1
                log.append(f"{robot.id}: rerouted around traffic")
            if not self._action_succeeds(robot, "move"):
                log.append(
                    f"{robot.id}: movement failed (reliability {robot.reliability:.0%})"
                )
                continue

            movement_energy_to_charger = energy_to_charger
            if not self.communication_connected[robot.id]:
                movement_energy_to_charger = self._energy_routes_to_chargers(
                    hostile_rooms,
                    known_edges=self.robot_known_edges[robot.id],
                )[0]
            moves_this_turn = 0
            route_steps = zip(route[:robot.movement_speed], route[1:robot.movement_speed + 1])
            for source, destination in route_steps:
                if source != robot.position:
                    break
                edge = self.edge(source, destination)
                edge_key = tuple(sorted((source, destination)))
                if not edge.open or (
                    not self.communication_connected[robot.id]
                    and (source, destination) not in self.robot_known_edges[robot.id]
                ):
                    log.append(f"{robot.id}: local route is blocked at {source}-{destination}")
                    break
                if (
                    (not is_offline and destination in hostile_rooms)
                    or occupancy[destination] > 0
                    or destination in reserved_destinations
                    or edge_key in reserved_edges
                ):
                    if is_offline:
                        self.communication_metrics["local_safety_waits"] += 1
                        log.append(
                            f"COMMS {robot.id}: local safety wait at {destination}; "
                            "another robot occupies or just used that space"
                        )
                    else:
                        log.append(f"{robot.id}: stopped before conflict at {destination}")
                    break
                if robot.energy < edge.energy:
                    log.append(f"{robot.id}: stopped; insufficient energy for {source}-{destination}")
                    break
                if (self.charging_stations or self.extraction_points) and task_kind != "extraction" and (
                    robot.energy - edge.energy
                    < movement_energy_to_charger.get(destination, math.inf)
                    + action_energy_reserve
                ):
                    log.append(f"{robot.id}: stopped to preserve its return-to-charge reserve")
                    break

                occupancy[source] -= 1
                if occupancy[source] <= 0:
                    del occupancy[source]
                occupancy[destination] += 1
                robot.position = destination
                robot.energy -= edge.energy
                self.energy_consumed += edge.energy
                reserved_destinations.add(destination)
                reserved_edges.add(edge_key)
                self._record_room_discovered(robot.id, destination)
                self._reveal_resources_in_room(destination, log, robot.id)
                self._collect_resources_at_room(robot, log)
                moves_this_turn += 1
                log.append(f"{robot.id} -> {destination} (-{edge.energy:g} energy)")

                reached_objective = False
                if objective is not None and self._is_transport_artifact(objective):
                    if not objective.collected and robot.position == objective.location:
                        self._collect_artifact(objective, robot, log, hostile_rooms)
                        reached_objective = True
                    elif objective.collected and robot.position == objective.delivery_location:
                        self._deliver_artifact(objective, robot, log)
                        reached_objective = True
                elif objective is not None and robot.position == objective.location:
                    objective.complete = True
                    self.mission_rewards += objective.reward
                    log.append(f"OBJECTIVE {objective.id} completed (+{objective.reward:g})")
                    reached_objective = True
                    if "scan" in robot.capabilities:
                        log.extend(self.scan(robot.id))

                if reached_objective or robot.position == target_room:
                    if task_kind == "exploration":
                        log.append(f"{robot.id}: reached unexplored frontier {target_room}")
                    elif task_kind == "recharge":
                        log.append(f"{robot.id}: returning to recharge at {target_room}")
                    elif task_kind == "resource_recovery":
                        log.append(f"{robot.id}: reached resource cache {target_room}")
                    elif task_kind == "rescue":
                        log.append(f"{robot.id}: reached the wreck at {target_room}")
                    break

            if moves_this_turn == 0:
                self.coordination_metrics["blocked_moves"] += 1
                if not any(event.startswith(f"{robot.id}:") for event in log[-2:]):
                    log.append(f"{robot.id}: unable to make a safe move this turn")

        if extraction_phase:
            self._mark_extracted_robots(log)
        self._finalize_unrescued_wrecks(log)
        occupied_hostile_rooms = {hostile.position for hostile in self.hostiles}
        self._observe_hostile_learning(robot_rooms_before_move, hostile_rooms_before_move, log)
        if any(
            hostile.strategy in {"minimax", "probabilistic"}
            for hostile in self.hostiles
        ):
            # Re-evaluate reactive behavior against the positions robots reached.
            (
                hostile_moves, _, pursuing_ids, patrol_indices, _,
                probabilistic_choices,
            ) = self._hostile_moves()
        for hostile in self.hostiles:
            choice = probabilistic_choices.get(hostile.id)
            if choice is not None:
                metric = "probabilistic_pursuits" if choice == "pursuit" else "probabilistic_patrols"
                self.hostile_metrics[metric] += 1
                self.hostile_metrics["probabilistic_decisions"] += 1
                log.append(
                    f"HOSTILE {hostile.id} sampled {choice} "
                    f"(learned pursuit probability "
                    f"{self._learned_pursuit_probability(hostile):.0%})"
                )
            next_room = hostile_moves.get(hostile.id, hostile.position)
            if next_room == hostile.position or next_room not in occupied_hostile_rooms:
                if next_room != hostile.position:
                    hostile.position = next_room
                    pursuing = hostile.id in pursuing_ids
                    metric = "pursuit_moves" if pursuing else "patrol_moves"
                    self.hostile_metrics[metric] += 1
                    log.append(f"HOSTILE {hostile.id} moved to {next_room}")
                if hostile.id not in pursuing_ids and hostile.patrol:
                    hostile.patrol_index = patrol_indices.get(hostile.id, hostile.patrol_index)
        for hostile in self.hostiles:
            distances, _ = self._true_search(hostile.position)
            for robot in self.robots:
                if robot.health <= 0 or robot.destroyed or robot.extracted:
                    continue
                distance = distances.get(robot.position)
                if distance is not None and distance <= hostile.detection_range:
                    self.hostile_metrics["encounters"] += 1
                if distance is not None and distance <= hostile.attack_range:
                    robot.health = max(0.0, robot.health - hostile.damage)
                    self.hostile_metrics["attacks"] += 1
                    log.append(f"HOSTILE {hostile.id} hit {robot.id} (-{hostile.damage:g} health)")
                    if robot.health == 0:
                        self.hostile_metrics["robot_losses"] += 1
                        log.append(f"{robot.id} was disabled (recoverable by a repair unit)")
        self.planning_metrics["turns"] += 1
        return log

    def summary(self) -> str:
        done = sum(objective.complete for objective in self.objectives)
        return (
            f"Turn: {self.turn} | score: {self.score:g} | "
            f"objectives: {done}/{len(self.objectives)}\n"
            + "\n".join(
                f"  {robot.id} ({robot.role}) @ {robot.position}, energy {robot.energy:g}, "
                f"state {robot.status}, health {robot.health:g}, "
                f"cargo [{', '.join(robot.cargo_items) or 'empty'}]"
                for robot in self.robots
            )
        )

    def _repair_damaged_robots(self, log: list[str]) -> None:
        """Repair a co-located unit or recover a salvageable destroyed robot."""
        repairers = sorted(
            (
                robot for robot in self.robots
            if robot.health > 0 and not robot.destroyed and not robot.extracted
            and "repair" in robot.capabilities
            ),
            key=lambda robot: robot.id,
        )
        already_repaired: set[str] = set()
        for repairer in repairers:
            targets = [
                robot for robot in self.robots
                if robot.id not in already_repaired
                and not robot.permanently_lost
                and not robot.extracted
                and robot.position == repairer.position
                and (robot.destroyed or robot.health < robot.max_health)
                and (
                    self.rescue_energy <= repairer.energy
                    if robot.destroyed else self.repair_energy <= repairer.energy
                )
            ]
            if not targets:
                continue
            target = min(targets, key=lambda robot: (robot.health / robot.max_health, robot.id))
            was_destroyed = target.destroyed
            repair_cost = self.rescue_energy if was_destroyed else self.repair_energy
            if repairer.energy < repair_cost:
                continue
            was_disabled = target.health <= 0
            restored = min(self.repair_amount, target.max_health - target.health)
            target.health += restored
            if was_destroyed:
                target.destroyed = False
            repairer.energy -= repair_cost
            self.energy_consumed += repair_cost
            already_repaired.add(target.id)
            self.recovery_metrics["repairs"] += 1
            self.recovery_metrics["health_restored"] += restored
            if was_disabled:
                self.recovery_metrics["robots_recovered"] += 1
            if was_destroyed:
                self.recovery_metrics["wrecks_recovered"] += 1
            log.append(
                f"{repairer.id}: {'rescued and repaired wreck' if was_destroyed else 'repaired'} "
                f"{target.id} (+{restored:g} health, -{repair_cost:g} energy)"
            )

    @property
    def score_breakdown(self) -> dict[str, float]:
        """Return the explicit project score components for the current mission state."""
        alive = sum(robot.health > 0 for robot in self.robots)
        total = len(self.robots)
        completed = sum(objective.complete for objective in self.objectives)
        failed = len(self.objectives) - completed
        search_states = (
            self.search_metrics["expanded_nodes"]
            + self.hostile_metrics["minimax_states"]
            + self.irreversible_metrics["search_states"]
        )
        weights = self.scoring_weights
        return {
            "mission_rewards": self.mission_rewards,
            "exploration_rewards": max(
                0, len(self.discovered - self._initial_discovered)
            ) * weights["exploration_per_room"],
            "survival_rewards": (
                weights["survival_per_robot"] * alive / total if total else 0.0
            ),
            "energy_penalties": self.energy_consumed * weights["energy_per_unit"],
            "robot_loss_penalties": sum(
                robot.health <= 0 for robot in self.robots
            ) * weights["robot_loss"],
            "mission_failure_penalties": failed * weights["mission_failure"],
            "computational_cost_penalties": (
                search_states / 1000 * weights["search_state_per_1000"]
            ),
        }

    @property
    def score(self) -> float:
        breakdown = self.score_breakdown
        return (
            self.scoring_weights["mission_reward_multiplier"] * breakdown["mission_rewards"]
            + breakdown["exploration_rewards"]
            + breakdown["survival_rewards"]
            - breakdown["energy_penalties"]
            - breakdown["robot_loss_penalties"]
            - breakdown["mission_failure_penalties"]
            - breakdown["computational_cost_penalties"]
        )

    @property
    def average_replanning_time_ms(self) -> float:
        planning_phases = (
            "assignment_ms",
            "navigation_ms",
            "exploration_ms",
            "hostile_prediction_ms",
            "energy_route_ms",
            "irreversible_evaluation_ms",
            "joint_state_ms",
        )
        total_ms = sum(self.planning_metrics[phase] for phase in planning_phases)
        turns = self.planning_metrics["turns"]
        return total_ms / turns if turns else 0.0


def load_world(filename: str | Path) -> World:
    with open(filename, encoding="utf-8") as file:
        return World(json.load(file))
