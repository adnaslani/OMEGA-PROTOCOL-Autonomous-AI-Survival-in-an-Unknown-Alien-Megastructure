from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
import tracemalloc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.task_allocation import greedy_assignment, maximum_weight_assignment


DATASETS = {
    "small": (3, 10),
    "medium": (8, 50),
    "large": (25, 250),
    "extreme": (100, 2000),
}


def build_utilities(robot_count, objective_count, seed):
    rng = random.Random(seed)
    utilities = {}
    if robot_count >= 2 and objective_count >= 2:
        # A small contention trap reveals how a locally attractive choice can
        # block a much better team-wide assignment.
        utilities[("R000", "O0000")] = 100
        utilities[("R000", "O0001")] = 99
        utilities[("R001", "O0000")] = 98
        utilities[("R001", "O0001")] = 1
        first_private_robot = 2
    else:
        first_private_robot = 0
    for robot_index in range(first_private_robot, robot_count):
        robot = f"R{robot_index:03}"
        objective = f"O{robot_index:04}"
        utilities[(robot, objective)] = rng.randint(20, 100)
    return utilities


def run_one(method, robots, objectives, utilities, repetitions):
    solver = greedy_assignment if method == "greedy" else maximum_weight_assignment
    durations = []
    results = []
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        result = solver(robots, objectives, utilities)
        durations.append((time.perf_counter_ns() - start) / 1_000_000)
        results.append(result)

    tracemalloc.start()
    solver(robots, objectives, utilities)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return results[-1], statistics.median(durations), peak_bytes


def main():
    parser = argparse.ArgumentParser(description="Compare greedy and Hungarian objective allocation.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seed", type=int, default=12032026)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/task_allocation.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    rows = []
    for dataset_name in args.datasets:
        robot_count, objective_count = DATASETS[dataset_name]
        robots = [f"R{index:03}" for index in range(robot_count)]
        objectives = [f"O{index:04}" for index in range(objective_count)]
        seed = args.seed + robot_count * 10_000 + objective_count
        utilities = build_utilities(robot_count, objective_count, seed)
        results = {}
        for method in ("greedy", "hungarian"):
            result, runtime_ms, peak_bytes = run_one(
                method, robots, objectives, utilities, args.repeats
            )
            results[method] = result
            rows.append({
                "dataset": dataset_name,
                "robots": robot_count,
                "objectives": objective_count,
                "eligible_pairs": len(utilities),
                "method": method,
                "assigned_robots": result.matched_robots,
                "total_utility": result.total_utility,
                "median_runtime_ms": round(runtime_ms, 4),
                "peak_bytes": peak_bytes,
                "repetitions": args.repeats,
                "seed": seed,
            })
        if results["hungarian"].total_utility < results["greedy"].total_utility:
            raise AssertionError(f"Optimal assignment underperformed greedy on {dataset_name}")

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Task allocation comparison", "Greedy assignment vs Hungarian matching")
    print_facts([
        ("Datasets", ", ".join(args.datasets)),
        ("Repeated runs", str(args.repeats)),
    ])
    print_section("Results")
    print_table(
        ["Dataset", "Robots", "Objectives", "Method", "Assigned", "Total value", "Median time", "Peak memory"],
        [
            (
                row["dataset"], row["robots"], row["objectives"],
                "Hungarian matching" if row["method"] == "hungarian" else "Greedy",
                row["assigned_robots"], f"{row['total_utility']:.1f}",
                f"{row['median_runtime_ms']:.3f} ms", f"{row['peak_bytes']:,} bytes",
            )
            for row in rows
        ],
    )
    print_facts([("Full results", format_path(output))])


if __name__ == "__main__":
    main()
