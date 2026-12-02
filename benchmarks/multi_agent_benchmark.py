from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.multi_agent import conflict_based_search, prioritized_planning


@dataclass
class Edge:
    target: str
    known: bool = True
    open: bool = True


def priority_trap():
    graph = {
        "A": ["B", "C", "E", "F"],
        "B": ["A", "E", "F"],
        "C": ["A"],
        "D": [],
        "E": ["A", "B"],
        "F": ["A", "B"],
    }
    return (
        {room: [Edge(target) for target in targets] for room, targets in graph.items()},
        {"A1": "F", "A2": "B"},
        {"A1": "E", "A2": "A"},
        8,
    )


def crossing_grid():
    width = height = 4
    graph = {}
    for y in range(height):
        for x in range(width):
            room = f"{x},{y}"
            graph[room] = []
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < width and 0 <= ny < height:
                    graph[room].append(Edge(f"{nx},{ny}"))
    return (
        graph,
        {"R1": "0,0", "R2": "0,3", "R3": "3,0"},
        {"R1": "3,3", "R2": "3,0", "R3": "0,3"},
        18,
    )


def measure(solver, graph, starts, goals, horizon, repetitions, high_level_limit):
    elapsed = []
    results = []
    for _ in range(repetitions):
        began = time.perf_counter_ns()
        if solver == "cbs":
            result = conflict_based_search(
                graph, starts, goals, max_time=horizon,
                max_high_level_nodes=high_level_limit,
            )
        else:
            result = prioritized_planning(
                graph, starts, goals, max_time=horizon,
                priority_order=sorted(starts),
            )
        elapsed.append((time.perf_counter_ns() - began) / 1_000_000)
        results.append(result)

    tracemalloc.start()
    if solver == "cbs":
        conflict_based_search(
            graph, starts, goals, max_time=horizon,
            max_high_level_nodes=high_level_limit,
        )
    else:
        prioritized_planning(
            graph, starts, goals, max_time=horizon,
            priority_order=sorted(starts),
        )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return results[-1], statistics.median(elapsed), peak_bytes


def main():
    parser = argparse.ArgumentParser(description="Compare Conflict-Based Search with fixed-priority planning.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--high-level-limit", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/multi_agent.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or args.high_level_limit < 1:
        parser.error("repeats and high-level limit must be positive")

    scenarios = {
        "priority_trap": priority_trap(),
        "crossing_grid_4x4": crossing_grid(),
    }
    rows = []
    for name, (graph, starts, goals, horizon) in scenarios.items():
        measured = {}
        for solver in ("prioritized", "cbs"):
            result, runtime_ms, peak_bytes = measure(
                solver, graph, starts, goals, horizon,
                args.repeats, args.high_level_limit,
            )
            measured[solver] = result
            rows.append({
                "scenario": name,
                "rooms": len(graph),
                "directed_connections": sum(len(edges) for edges in graph.values()),
                "agents": len(starts),
                "solver": solver,
                "status": result.status,
                "sum_of_costs": result.sum_of_costs,
                "makespan": result.makespan,
                "high_level_nodes": result.high_level_nodes,
                "low_level_searches": result.low_level_searches,
                "low_level_states_expanded": result.low_level_states_expanded,
                "median_runtime_ms": round(runtime_ms, 4),
                "peak_bytes": peak_bytes,
                "repetitions": args.repeats,
                "max_time": horizon,
                "high_level_limit": args.high_level_limit if solver == "cbs" else "",
            })
        if measured["cbs"].status == "solved" and measured["prioritized"].status == "solved":
            if measured["cbs"].sum_of_costs > measured["prioritized"].sum_of_costs:
                raise AssertionError(f"CBS returned a worse solution for {name}")

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results written to {output}")
    print(f"{'Scenario':<22} {'Solver':<12} {'Status':<27} {'SOC':>5} {'Makespan':>9} {'HL nodes':>9} {'Median ms':>11}")
    for row in rows:
        print(
            f"{row['scenario']:<22} {row['solver']:<12} {row['status']:<27} "
            f"{str(row['sum_of_costs']):>5} {str(row['makespan']):>9} "
            f"{row['high_level_nodes']:>9} {row['median_runtime_ms']:>11.3f}"
        )


if __name__ == "__main__":
    main()
