from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_section, print_table, print_title
from src.mission_state_search import bounded_mission_search


def scenario() -> dict:
    rooms = ["A", "B", "C", "D", "E", "F"]
    graph = {room: [] for room in rooms}
    for index, room in enumerate(rooms):
        next_room = rooms[(index + 1) % len(rooms)]
        graph[room].append({"target": next_room, "energy": 1})
        graph[next_room].append({"target": room, "energy": 1})
    return {
        "graph": graph,
        "robots": [
            {"id": "R1", "position": "A", "energy": 4, "max_energy": 4,
             "health": 3, "abilities": ["repair"]},
            {"id": "R2", "position": "D", "energy": 4, "max_energy": 4,
             "health": 3, "abilities": ["scan"]},
        ],
        "objectives": [
            {"id": "O1", "location": "C", "required_ability": "repair"},
            {"id": "O2", "location": "E", "required_ability": "scan"},
        ],
        "hostiles": [{"id": "H1", "position": "F", "detection_range": 0}],
        "charging_rooms": ["A", "D"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure pruning over combined robot, resource, objective, map-visit, and hostile states."
    )
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--state-limit", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/mission_state_search.csv"))
    args = parser.parse_args()
    if args.state_limit < 1 or any(horizon < 1 for horizon in args.horizons):
        parser.error("state limit and every horizon must be positive")
    rows = []
    for horizon in args.horizons:
        result = bounded_mission_search(scenario(), horizon=horizon, state_limit=args.state_limit)
        rows.append({
            "measurement_scope": "bounded_toy_joint_state_model",
            "horizon": horizon,
            "mission_complete": int(result.complete),
            "turns": result.turns,
            "expanded_joint_states": result.expanded_states,
            "generated_joint_actions": result.generated_joint_actions,
            "feasible_joint_actions": result.feasible_joint_actions,
            "duplicate_states_pruned": result.duplicate_states,
            "unique_states": result.unique_states,
            "search_complete": int(result.search_complete),
            "search_space_reduction_pct": round(result.search_space_reduction_pct, 2),
        })
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_title(
        "Joint-state search demonstration",
        "Bounded toy model; not the production simulator's full state space",
    )
    print_section("Results")
    print_table(
        ["Horizon", "Mission done", "Search complete", "Turns", "Expanded states", "Raw actions", "Feasible", "Duplicates pruned", "Reduction"],
        [(row["horizon"], "yes" if row["mission_complete"] else "no",
          "yes" if row["search_complete"] else "no", row["turns"],
          row["expanded_joint_states"], row["generated_joint_actions"],
          row["feasible_joint_actions"], row["duplicate_states_pruned"],
          f"{row['search_space_reduction_pct']:.1f}%") for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")
    print("Scope: bounded toy joint-state model. Results do not measure production-system search-space reduction.")


if __name__ == "__main__":
    main()
