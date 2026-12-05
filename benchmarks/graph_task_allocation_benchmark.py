from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.omega import World


DATASETS = {
    "small": (100, 300, 3, 10),
    "medium": (1_000, 4_000, 8, 50),
    "large": (10_000, 40_000, 25, 250),
    "extreme": (100_000, 500_000, 100, 2_000),
}
ABILITY_POOL = ["scan", "repair", "carry", "hack", "guard"]


def build_world_data(room_count, connection_count, robot_count, objective_count, seed):
    rng = random.Random(seed)
    rooms = [f"N{index:06}" for index in range(room_count)]
    graph = {room: [] for room in rooms}
    connections = set()
    width = max(2, int(room_count**0.5))
    height = (room_count + width - 1) // width

    def add_connection(first_index, second_index):
        if first_index == second_index:
            return
        pair = (min(first_index, second_index), max(first_index, second_index))
        if pair in connections:
            return
        connections.add(pair)
        cost = round(rng.uniform(1.0, 4.0), 3)
        energy = round(rng.uniform(1.0, 3.0), 3)
        risk = round(rng.uniform(0.0, 0.4), 3)
        first, second = rooms[pair[0]], rooms[pair[1]]
        edge_data = {"cost": cost, "energy": energy, "risk": risk}
        graph[first].append({"target": second, **edge_data})
        graph[second].append({"target": first, **edge_data})

    for y in range(height):
        for x in range(width):
            index = y * width + x
            if index >= room_count:
                continue
            if x + 1 < width and index + 1 < room_count:
                add_connection(index, index + 1)
            if y + 1 < height and index + width < room_count:
                add_connection(index, index + width)

    while len(connections) < connection_count:
        first, second = rng.sample(range(room_count), 2)
        add_connection(first, second)

    robot_positions = rng.sample(rooms, robot_count)
    robots = []
    for index, position in enumerate(robot_positions):
        abilities = rng.sample(ABILITY_POOL, k=2)
        robots.append({
            "id": f"R{index:03}",
            "role": f"Unit-{index % len(ABILITY_POOL)}",
            "position": position,
            "energy": round(rng.uniform(180.0, 320.0), 2),
            "abilities": abilities,
        })

    objectives = []
    for index in range(objective_count):
        required = None if rng.random() < 0.2 else rng.choice(ABILITY_POOL)
        objectives.append({
            "id": f"O{index:04}",
            "kind": required or "general",
            "location": rng.choice(rooms),
            "reward": rng.randint(30, 130),
            "required_ability": required,
        })

    return {
        "graph": graph,
        "robots": robots,
        "objectives": objectives,
    }


def measure_assignment(world, strategy, repetitions):
    durations = []
    results = []
    for _ in range(repetitions):
        started = time.perf_counter_ns()
        assigned = world.assign(strategy=strategy)
        durations.append((time.perf_counter_ns() - started) / 1_000_000)
        results.append((assigned, world.assignment_metrics.copy()))

    tracemalloc.start()
    world.assign(strategy=strategy)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return results[-1], statistics.median(durations), peak_bytes


def main():
    parser = argparse.ArgumentParser(
        description="Compare task allocation using generated maps, robot abilities, and energy."
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["small", "medium"])
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/graph_task_allocation.csv"),
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    rows = []
    for dataset_name in args.datasets:
        room_count, connection_count, robot_count, objective_count = DATASETS[dataset_name]
        seed = args.seed + room_count
        data = build_world_data(
            room_count, connection_count, robot_count, objective_count, seed
        )
        world = World(data)
        results = {}
        for strategy in ("greedy", "optimal"):
            (assigned, metrics), runtime_ms, peak_bytes = measure_assignment(
                world, strategy, args.repeats
            )
            results[strategy] = metrics["total_utility"]
            rows.append({
                "dataset": dataset_name,
                "rooms": room_count,
                "connections": connection_count,
                "robots": robot_count,
                "objectives": objective_count,
                "feasible_pairs": metrics["candidate_pairs"],
                "strategy": strategy,
                "assigned_robots": len(assigned),
                "total_utility": round(metrics["total_utility"], 4),
                "median_total_assignment_ms": round(runtime_ms, 4),
                "peak_assignment_bytes": peak_bytes,
                "repetitions": args.repeats,
                "seed": seed,
            })
        if results["optimal"] + 1e-9 < results["greedy"]:
            raise AssertionError(f"Optimal strategy underperformed greedy on {dataset_name}")

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Map-based task allocation", "Greedy assignment vs optimal matching")
    print_facts([
        ("Datasets", ", ".join(args.datasets)),
        ("Repeated runs", str(args.repeats)),
    ])
    print_section("Results")
    print_table(
        ["Dataset", "Robots", "Objectives", "Method", "Feasible pairs", "Assigned", "Total value", "Median time"],
        [
            (
                row["dataset"], row["robots"], row["objectives"],
                "Greedy" if row["strategy"] == "greedy" else "Optimal matching",
                row["feasible_pairs"], row["assigned_robots"],
                f"{row['total_utility']:.2f}",
                f"{row['median_total_assignment_ms']:.2f} ms",
            )
            for row in rows
        ],
    )
    print_facts([("Full results", format_path(output))])


if __name__ == "__main__":
    main()
