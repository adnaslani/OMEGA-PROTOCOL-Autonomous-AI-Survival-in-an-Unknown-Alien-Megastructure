from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.console import print_facts, print_section, print_table, print_title
from src.omega import load_world


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run an OMEGA PROTOCOL simulation scenario.")
    parser.add_argument(
        "scenario",
        nargs="?",
        default="data/scenario.json",
        help="scenario JSON file (default: data/scenario.json)",
    )
    parser.add_argument(
        "--max-turns", type=int, default=30,
        help="maximum simulation turns (default: 30)",
    )
    args = parser.parse_args(argv)
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    scenario_path = Path(args.scenario)
    if not scenario_path.is_absolute():
        scenario_path = Path(__file__).parent / scenario_path

    world = load_world(scenario_path)
    print_title("Mission simulation", f"Scenario: {scenario_path.name}")
    print_section("Starting team")
    print_table(
        ["Robot", "Role", "Room", "Energy", "Sensor", "Speed", "Reliability", "Capabilities", "Equipment"],
        [
            (
                robot.id,
                robot.role,
                robot.position,
                f"{robot.energy:g}",
                f"{robot.sensor_range} hops",
                f"{robot.movement_speed} links/turn",
                f"{robot.reliability:.0%}",
                ", ".join(sorted(robot.capabilities)) or "none",
                ", ".join(robot.equipment) or "none",
            )
            for robot in world.robots
        ],
    )
    for _ in range(args.max_turns):
        events = world.step()
        if events:
            print_section(f"Turn {world.turn}")
            for event in events:
                print(f"  - {event}")
        if world.mission_finished:
            break

    completed = sum(objective.complete for objective in world.objectives)
    print_section("Mission result")
    print_facts([
        ("Outcome", "Complete" if world.mission_success else "Incomplete"),
        ("Objectives", f"{completed} of {len(world.objectives)} completed"),
        ("Robots extracted", (
            f"{sum(robot.extracted for robot in world.robots)} of "
            f"{sum(robot.health > 0 and not robot.destroyed for robot in world.robots)} survivors"
            if world.extraction_points else "not required (scenario has no extraction point)"
        )),
        ("Final score", f"{world.score:g} points"),
        ("Mission time", f"{world.turn} turns"),
        ("Map explored", f"{len(world.discovered)} of {len(world.graph)} rooms ({len(world.discovered) / len(world.graph):.0%})"),
        ("Artifacts delivered", str(sum(
            objective.kind == "artifact" and objective.complete
            for objective in world.objectives
        ))),
    ])

    print_section("Robot status")
    print_table(
        ["Robot", "Room", "State", "Energy", "Health", "Cargo"],
        [
            (
                robot.id,
                robot.position,
                robot.status,
                f"{robot.energy:g}",
                f"{robot.health:g}",
                ", ".join(robot.cargo_items) or "none",
            )
            for robot in world.robots
        ],
    )
    unresolved = [objective for objective in world.objectives if not objective.complete]
    if unresolved:
        print_section("Objectives still open")
        for objective in unresolved:
            diagnostic = world.objective_diagnostics.get(
                objective.id,
                {"status": "waiting", "reason": "no assignment diagnosis available"},
            )
            print(f"  - {objective.id}: {diagnostic['status']} — {diagnostic['reason']}")
    print_section("Performance summary")
    score = world.score_breakdown
    print_facts([
        ("Energy used", f"{world.energy_consumed:g}"),
        ("Energy recharged", f"{world.energy_recharged:g}"),
        ("Mission resources", f"{world.resource_metrics['discovered']} discovered; {world.resource_metrics['energy_pickups']} energy caches collected (+{world.resource_metrics['energy_gained']:g} energy); {world.resource_metrics['equipment_recovered']} equipment items recovered; {world.resource_metrics['equipment_reallocations']} loadout changes"),
        ("Extraction", (
            f"{world.extraction_metrics['robots_extracted']} robots evacuated; "
            f"{world.extraction_metrics['unreachable_robot_turns']} blocked extraction robot-turns"
            if world.extraction_metrics["required"] else "not required by this scenario"
        )),
        ("Scans", f"{world.exploration_metrics['scans']} ({world.exploration_metrics['rooms_revealed']} new rooms found)"),
        ("Dynamic changes", f"{world.event_metrics['applied']} applied; {world.event_metrics['routes_invalidated']} routes updated; {world.event_metrics['robots_damaged']} robots damaged; {world.event_metrics['corridors_collapsed']} corridors collapsed; {world.event_metrics['hazards_added']} hazards; {world.event_metrics['reactors_shutdown']} reactors shut down; {world.event_metrics['extraction_points_blocked']} extraction points blocked"),
        ("Communications", f"{world.communication_metrics['outage_events']} outages; {world.communication_metrics['offline_robot_turns']} robot-turns offline; {world.communication_metrics['local_route_plans']} local routes; {world.communication_metrics['local_safety_waits']} local safety waits; {world.communication_metrics['reconnections']} reconnects; {world.communication_metrics['assignment_reconciliations']} assignments reconciled"),
        ("Private map sync", f"{world.communication_metrics['map_reconciliations']} maps merged; {world.communication_metrics['rooms_shared_after_outage']} rooms and {world.communication_metrics['links_shared_after_outage']} links recovered"),
        ("Reliability", f"{world.reliability_metrics['failures']} failed of {world.reliability_metrics['actions']} move/scan actions"),
        ("Permanent decisions", f"{world.irreversible_metrics['executed']} executed; {world.irreversible_metrics['declined']} declined"),
        ("Decision search", f"{world.irreversible_metrics['search_states']} states expanded; {world.irreversible_metrics['dominated_states']} dominated states pruned"),
        ("Joint mission search", f"{world.joint_state_metrics['expanded_states']} states; {world.joint_state_metrics['raw_joint_actions']} raw actions; {world.joint_state_metrics['unique_states']} unique successors; {world.joint_state_metrics['search_space_reduction_pct']:.1f}% bounded-search reduction; {world.joint_state_metrics['bounded_turns']} bounded turns; {world.joint_state_metrics['action_limit_hits']} action caps; {world.joint_state_metrics['robots_planned']} robot-turn plans; {world.joint_state_metrics['objectives_planned']} objective-turn plans; {world.joint_state_metrics['robot_limit_fallbacks']} robot-turns handled by route planner"),
        ("Equipment assigned", f"{world.equipment_metrics['assigned_items']} items ({world.equipment_metrics['total_weight']} weight; value {world.equipment_metrics['total_value']:g})"),
        ("Equipment search", f"{world.equipment_metrics['strategy']}; {world.equipment_metrics['states_evaluated']} states/nodes; {world.equipment_metrics['states_pruned']} pruned; {'complete' if world.equipment_metrics['search_complete'] else 'node limit'}"),
        ("Hostile predictions", str(world.hostile_metrics["predictions"])),
        ("Two-step threat rooms", str(world.hostile_metrics["two_step_threat_rooms"])),
        ("Minimax states", str(world.hostile_metrics["minimax_states"])),
        ("Probabilistic hostile choices", f"{world.hostile_metrics['probabilistic_decisions']} total ({world.hostile_metrics['probabilistic_pursuits']} pursuit; {world.hostile_metrics['probabilistic_patrols']} patrol)"),
        ("Hostile movement learning", f"{world.hostile_metrics['learned_observations']} observations ({world.hostile_metrics['learned_approaches']} approaches; {world.hostile_metrics['learned_retreats']} retreats)"),
        ("Hostile encounters", str(world.hostile_metrics["encounters"])),
        ("Hostile attacks", str(world.hostile_metrics["attacks"])),
        ("Disable events", str(world.hostile_metrics["robot_losses"])),
        ("Destruction events", str(world.hostile_metrics["robots_destroyed"])),
        ("Repairs / robots recovered", f"{world.recovery_metrics['repairs']} / {world.recovery_metrics['robots_recovered']}"),
        ("Wrecks rescued / permanently lost", f"{world.recovery_metrics['wrecks_recovered']} / {world.recovery_metrics['robots_permanently_lost']}"),
        ("Score: mission rewards", f"+{score['mission_rewards']:.2f}"),
        ("Score: exploration", f"+{score['exploration_rewards']:.2f}"),
        ("Score: survival", f"+{score['survival_rewards']:.2f}"),
        ("Score: energy penalty", f"-{score['energy_penalties']:.2f}"),
        ("Score: robot loss penalty", f"-{score['robot_loss_penalties']:.2f}"),
        ("Score: mission failures", f"-{score['mission_failure_penalties']:.2f}"),
        ("Score: computation", f"-{score['computational_cost_penalties']:.2f}"),
        ("Blocked moves", str(world.coordination_metrics["blocked_moves"])),
        ("Conflicts avoided", str(world.coordination_metrics["prevented_conflicts"])),
        ("Live CBS coordination", f"{world.coordination_metrics['cbs_solved']} solved / {world.coordination_metrics['cbs_calls']} calls; {world.coordination_metrics['cbs_fallbacks']} fallbacks; {world.coordination_metrics['cbs_high_level_nodes']} high-level nodes"),
        ("Actual collisions", str(world.coordination_metrics["actual_collisions"])),
        ("Average replanning", f"{world.average_replanning_time_ms:.3f} ms per turn"),
        ("Routes searched", f"{world.search_metrics['calls']} ({world.search_metrics['expanded_nodes']} rooms checked)"),
    ])


if __name__ == "__main__":
    main()
