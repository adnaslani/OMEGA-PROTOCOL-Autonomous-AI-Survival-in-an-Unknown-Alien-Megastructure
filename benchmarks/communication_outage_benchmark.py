from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_section, print_table, print_title
from src.omega import World


def run_case(template: dict, outage_turns: int, max_turns: int) -> dict:
    scenario = json.loads(json.dumps(template))
    scenario["events"] = [] if outage_turns == 0 else [{
        "id": f"benchmark-outage-{outage_turns}",
        "turn": 1,
        "type": "communication_loss",
        "robot_ids": [robot["id"] for robot in scenario["robots"]],
        "duration": outage_turns,
    }]
    world = World(scenario)
    for _ in range(max_turns):
        world.step()
        if world.mission_finished:
            break
    completed = sum(objective.complete for objective in world.objectives)
    return {
        "measurement_scope": "production_controller_command_link_outage",
        "outage_turns": outage_turns,
        "mission_complete": int(world.mission_success),
        "extracted_robots": sum(robot.extracted for robot in world.robots),
        "surviving_robots": sum(robot.health > 0 and not robot.destroyed for robot in world.robots),
        "objectives_completed": completed,
        "objective_count": len(world.objectives),
        "mission_turns": world.turn,
        "score": round(world.score, 4),
        "energy_consumed": round(world.energy_consumed, 4),
        "offline_robot_turns": world.communication_metrics["offline_robot_turns"],
        "local_task_turns": world.communication_metrics["local_task_turns"],
        "local_route_plans": world.communication_metrics["local_route_plans"],
        "local_safety_waits": world.communication_metrics["local_safety_waits"],
        "local_no_route_turns": world.communication_metrics["local_no_route_turns"],
        "blocked_moves": world.coordination_metrics["blocked_moves"],
        "prevented_conflicts": world.coordination_metrics["prevented_conflicts"],
        "actual_collisions": world.coordination_metrics["actual_collisions"],
        "cbs_calls": world.coordination_metrics["cbs_calls"],
        "cbs_solved": world.coordination_metrics["cbs_solved"],
        "reconnections": world.communication_metrics["reconnections"],
        "assignment_reconciliations": world.communication_metrics["assignment_reconciliations"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the production simulator with and without a command-link outage."
    )
    parser.add_argument("--durations", nargs="+", type=int, default=[0, 1, 2, 4],
                        help="blackout turns to test; zero is the no-outage baseline")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--output", type=Path,
                        default=Path("benchmarks/results/communication_outage.csv"))
    args = parser.parse_args()
    if any(duration < 0 for duration in args.durations) or args.max_turns < 1:
        parser.error("outage durations must be non-negative and max turns must be positive")

    template_path = ROOT / "data" / "decentralized_outage_scenario.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    rows = [run_case(template, duration, args.max_turns) for duration in args.durations]
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Decentralized outage benchmark", "Local robot plans; blackout duration varies")
    print_section("Results")
    print_table(
        ["Outage", "Complete", "Goals", "Turns", "Energy", "Local plans", "Local waits", "Blocked", "Collisions", "CBS solved", "Reconciled"],
        [("none" if row["outage_turns"] == 0 else f"{row['outage_turns']} turns",
          "yes" if row["mission_complete"] else "no",
          f"{row['objectives_completed']}/{row['objective_count']}",
          row["mission_turns"], row["energy_consumed"], row["local_route_plans"],
          row["local_safety_waits"], row["blocked_moves"], row["actual_collisions"],
          row["cbs_solved"], row["assignment_reconciliations"])
         for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")
    print("Scope: production World; offline robots follow cached tasks and private routes, wait on local safety checks, then reconcile maps and assignments after reconnection.")


if __name__ == "__main__":
    main()
