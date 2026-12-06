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
        "robot_ids": ["R1"],
        "duration": outage_turns,
    }]
    world = World(scenario)
    for _ in range(max_turns):
        world.step()
        if all(objective.complete for objective in world.objectives):
            break
    completed = sum(objective.complete for objective in world.objectives)
    return {
        "measurement_scope": "production_controller_command_link_outage",
        "outage_turns": outage_turns,
        "mission_complete": int(completed == len(world.objectives)),
        "objectives_completed": completed,
        "objective_count": len(world.objectives),
        "mission_turns": world.turn,
        "score": round(world.score, 4),
        "energy_consumed": round(world.energy_consumed, 4),
        "offline_robot_turns": world.communication_metrics["offline_robot_turns"],
        "local_task_turns": world.communication_metrics["local_task_turns"],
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

    template_path = ROOT / "data" / "communication_outage_scenario.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    rows = [run_case(template, duration, args.max_turns) for duration in args.durations]
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Communication outage benchmark", "Same production mission; blackout duration varies")
    print_section("Results")
    print_table(
        ["Outage", "Complete", "Goals", "Turns", "Energy", "Offline robot-turns", "Local-task turns", "Reconciled"],
        [("none" if row["outage_turns"] == 0 else f"{row['outage_turns']} turns",
          "yes" if row["mission_complete"] else "no",
          f"{row['objectives_completed']}/{row['objective_count']}",
          row["mission_turns"], row["energy_consumed"], row["offline_robot_turns"],
          row["local_task_turns"], row["assignment_reconciliations"])
         for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")
    print("Scope: production World simulation; command dispatch is interrupted, while map sharing and safe movement coordination remain centralized.")


if __name__ == "__main__":
    main()
