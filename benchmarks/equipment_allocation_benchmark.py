from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_section, print_table, print_title
from src.resource_allocation import dynamic_programming_allocation, greedy_allocation


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare exact and greedy equipment loadouts.")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--robots", type=int, default=4)
    parser.add_argument("--items", type=int, default=24)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/equipment_allocation.csv"))
    args = parser.parse_args()
    if min(args.robots, args.items, args.capacity) < 1:
        parser.error("--robots, --items, and --capacity must be positive")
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
    for name, allocator in (
        ("greedy", greedy_allocation),
        ("dynamic_programming", dynamic_programming_allocation),
    ):
        started = time.perf_counter()
        result = allocator(robots, capacities, items, utilities)
        elapsed_ms = (time.perf_counter() - started) * 1000
        rows.append({
            "strategy": name, "total_value": round(result.total_value, 4),
            "total_weight": result.total_weight,
            "assigned_items": sum(map(len, result.assignments.values())),
            "elapsed_ms": round(elapsed_ms, 4),
        })
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_title("Equipment allocation benchmark", "Same seeded item pool and robot capacities")
    print_section("Results")
    print_table(
        ["Strategy", "Total value", "Weight", "Items assigned", "Runtime"],
        [(row["strategy"], f"{row['total_value']:.2f}", row["total_weight"],
          row["assigned_items"], f"{row['elapsed_ms']:.3f} ms") for row in rows],
    )
    print_section("Saved data")
    print(f"CSV file: {format_path(output)}")


if __name__ == "__main__":
    main()
