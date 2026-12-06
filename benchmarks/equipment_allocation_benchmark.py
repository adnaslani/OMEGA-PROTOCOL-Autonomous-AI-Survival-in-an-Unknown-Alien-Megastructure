from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_section, print_table, print_title
from src.resource_allocation import (
    branch_and_bound_allocation,
    dynamic_programming_allocation,
    greedy_allocation,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare dynamic programming, branch-and-bound, and greedy equipment loadouts."
    )
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--items", type=int, default=12)
    parser.add_argument("--capacity", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5,
                        help="number of timed runs; the median runtime is reported")
    parser.add_argument("--node-limit", type=int, default=100_000,
                        help="maximum branch-and-bound nodes before reporting an incomplete search")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/equipment_allocation.csv"))
    args = parser.parse_args()
    if min(args.robots, args.items, args.capacity, args.repeats, args.node_limit) < 1:
        parser.error("all size, repeat, and node-limit arguments must be positive")
    rng = random.Random(args.seed)
    robots = [f"BOT{i + 1:02d}" for i in range(args.robots)]
    capacities = {robot: args.capacity for robot in robots}
    abilities = ["scan", "repair", "hack", "carry", "defend", "survey"]
    items = [
        {"id": f"KIT{i + 1:03d}", "weight": rng.randint(1, max(1, args.capacity // 2)),
         "grants": [rng.choice(abilities)]}
        for i in range(args.items)
    ]
    utilities = {
        (robot, item["id"]): rng.randint(1, 100)
        for robot in robots for item in items
        if rng.random() < 0.8
    }
    rows = []
    allocators = (
        ("greedy", lambda: greedy_allocation(robots, capacities, items, utilities)),
        ("dynamic_programming", lambda: dynamic_programming_allocation(
            robots, capacities, items, utilities
        )),
        ("branch_and_bound", lambda: branch_and_bound_allocation(
            robots, capacities, items, utilities, node_limit=args.node_limit
        )),
    )
    for name, allocator in allocators:
        elapsed_runs = []
        result = None
        for _ in range(args.repeats):
            started = time.perf_counter()
            result = allocator()
            elapsed_runs.append((time.perf_counter() - started) * 1000)
        elapsed_ms = statistics.median(elapsed_runs)
        assert result is not None
        rows.append({
            "measurement_scope": "equipment_loadout_only",
            "strategy": name, "total_value": round(result.total_value, 4),
            "total_weight": result.total_weight,
            "assigned_items": sum(map(len, result.assignments.values())),
            "elapsed_ms": round(elapsed_ms, 4),
            "repeats": args.repeats,
            "states_evaluated": result.states_evaluated,
            "states_pruned": result.states_pruned,
            "search_complete": int(result.search_complete),
        })
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_title(
        "Equipment allocation benchmark",
        f"Same seeded {args.robots}-robot, {args.items}-item pool; median of {args.repeats} runs",
    )
    print_section("Results")
    print_table(
        ["Strategy", "Total value", "Weight", "Items", "States", "Pruned", "Complete", "Runtime"],
        [(row["strategy"], f"{row['total_value']:.2f}", row["total_weight"],
          row["assigned_items"], row["states_evaluated"], row["states_pruned"],
          "yes" if row["search_complete"] else "node limit", f"{row['elapsed_ms']:.3f} ms")
         for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")
    print("Scope: equipment loadout only; this does not measure a complete mission.")


if __name__ == "__main__":
    main()
