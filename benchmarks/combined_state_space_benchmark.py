from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_section, print_table, print_title
from src.decision_planning import plan_irreversible_sequence
from src.omega import World


def measure(groups_count: int, horizon: int) -> dict:
    world = World({
        "initially_known_edges": [["A", "B"], ["B", "C"]],
        "graph": {
            "A": [{"target": "B"}],
            "B": [{"target": "A"}, {"target": "C", "open": False}],
            "C": [{"target": "B", "open": False}],
        },
        "robots": [{"id": "R1", "role": "Engineer", "position": "A", "energy": 10,
                    "abilities": ["hack", "repair"]}],
        "objectives": [{"id": "O1", "kind": "repair", "location": "C", "reward": 20,
                        "required_ability": "repair"}],
    })
    groups = [[{
        "id": f"OPEN_BC_{index:02d}", "room": "A", "required_ability": "hack",
        "open_edges": [["B", "C"]], "energy_cost": 0,
    }] for index in range(groups_count)]
    plan = plan_irreversible_sequence(
        world, groups, executable_action_ids={"OPEN_BC_00"},
        horizon=horizon, state_limit=100_000,
    )
    return {
        "measurement_scope": "bounded_irreversible_action_subproblem",
        "groups": groups_count,
        "horizon": horizon,
        "generated_states": plan.generated_states,
        "expanded_states": plan.evaluated_states,
        "dominated_states": plan.dominated_states,
        "state_reduction_pct": round(
            100 * plan.dominated_states / plan.generated_states, 2
        ) if plan.generated_states else 0.0,
        "selected_plan_length": len(plan.action_ids),
        "net_utility": round(plan.net_utility, 4),
        "search_complete": int(plan.complete),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure duplicate-state pruning in bounded joint mission decision planning."
    )
    parser.add_argument("--groups", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/combined_state_space.csv"))
    args = parser.parse_args()
    if args.horizon < 1 or any(groups < 1 for groups in args.groups):
        parser.error("horizon and all group counts must be positive")
    rows = [measure(groups, args.horizon) for groups in args.groups]
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_title(
        "Irreversible-planning search demonstration",
        "Bounded action subproblem; not the production simulator's full state space",
    )
    print_section("Results")
    print_table(
        ["Groups", "Horizon", "Generated", "Expanded", "Pruned", "Reduction", "Plan length", "Complete"],
        [(row["groups"], row["horizon"], row["generated_states"], row["expanded_states"],
          row["dominated_states"], f"{row['state_reduction_pct']:.1f}%",
          row["selected_plan_length"], "yes" if row["search_complete"] else "no") for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")
    print("Scope: bounded irreversible-action subproblem; not full production-system search.")


if __name__ == "__main__":
    main()
