from __future__ import annotations

import hashlib
import random
from time import perf_counter_ns

from src.adversarial_planning import minimax_hostile_response


class HostilePlanningMixin:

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
                        self.graph, hostile.position, target_room, depth=hostile.minimax_depth,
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

    @staticmethod

    def _learned_pursuit_probability(hostile: Hostile) -> float:
        """Blend the configured prior with a smoothed Beta-style observation rate."""
        observations = hostile.observed_approaches + hostile.observed_retreats
        prior = hostile.pursuit_probability
        posterior = (2.0 * prior + hostile.observed_approaches) / (2.0 + observations)
        estimate = prior + hostile.learning_rate * (posterior - prior)
        return min(1.0, max(0.0, estimate))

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
                approach_rate = (
                    2.0 * hostile.pursuit_probability + hostile.observed_approaches
                ) / (2.0 + learned_after)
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

    def _probabilistic_hostile_roll(self, hostile: Hostile) -> float:
        """Return a stable per-hostile, per-turn sample for reproducible missions."""
        payload = f"{self.random_seed}:{self.turn}:{hostile.id}".encode("utf-8")
        stable_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        return random.Random(stable_seed).random()
