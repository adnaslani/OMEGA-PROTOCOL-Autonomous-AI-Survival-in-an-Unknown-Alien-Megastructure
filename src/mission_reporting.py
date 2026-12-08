from __future__ import annotations


class MissionReportingMixin:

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
