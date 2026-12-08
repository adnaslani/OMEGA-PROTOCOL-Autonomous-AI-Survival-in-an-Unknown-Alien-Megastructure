from __future__ import annotations


class MissionRecoveryMixin:

    @property

    def mission_objectives_resolved(self) -> bool:
        return all(
            objective.complete
            or self.objective_diagnostics.get(objective.id, {}).get("status") == "impossible"
            for objective in self.objectives
        )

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
