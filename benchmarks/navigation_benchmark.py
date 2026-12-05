from __future__ import annotations

import argparse
from dataclasses import dataclass
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
import platform
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.navigation import SearchResult, heuristic_scale, search


@dataclass
class Edge:
    target: str
    cost: float
    risk: float
    known: bool = True
    open: bool = True


def make_grid(node_count: int, seed: int):
    width = max(2, int(node_count**0.5))
    height = (node_count + width - 1) // width
    rng = random.Random(seed)
    graph = {}
    coordinates = {}

    def name(x, y):
        return f"{x},{y}"

    for y in range(height):
        for x in range(width):
            if y * width + x >= node_count:
                continue
            room = name(x, y)
            graph[room] = []
            coordinates[room] = (float(x), float(y))

    for room, (x_float, y_float) in coordinates.items():
        x, y = int(x_float), int(y_float)
        for nx, ny in ((x + 1, y), (x, y + 1)):
            neighbor = name(nx, ny)
            if neighbor not in graph:
                continue
            friction = 0.25 + rng.random() * 0.75
            risk = rng.random() * 0.15
            edge_cost = 1.0 + friction
            graph[room].append(Edge(neighbor, edge_cost, risk))
            graph[neighbor].append(Edge(room, edge_cost, risk))

    start = name(0, 0)
    goal = max(coordinates, key=lambda room: coordinates[room][0] + coordinates[room][1])
    return graph, coordinates, start, goal


def measured_search(graph, coordinates, start, goal, algorithm, repeats, risk_weight, scale):
    # Time without allocation tracing; measure allocation peak in a separate pass.
    durations_ms = []
    results: list[SearchResult] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        result = search(
            graph,
            start,
            goal,
            algorithm=algorithm,
            risk_weight=risk_weight,
            coordinates=coordinates,
            precomputed_heuristic_scale=scale,
        )
        durations_ms.append((time.perf_counter_ns() - started) / 1_000_000)
        results.append(result)

    tracemalloc.start()
    search(
        graph,
        start,
        goal,
        algorithm=algorithm,
        risk_weight=risk_weight,
        coordinates=coordinates,
        precomputed_heuristic_scale=scale,
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "result": results[-1],
        "median_ms": statistics.median(durations_ms),
        "min_ms": min(durations_ms),
        "peak_bytes": peak,
    }


def search_space_reduction_percent(reference_expansions: int, measured_expansions: int) -> float:
    """Return relative expansion reduction; negative values mean more work."""
    if reference_expansions <= 0 or measured_expansions < 0:
        raise ValueError("expansion counts must be non-negative and the reference must be positive")
    return (reference_expansions - measured_expansions) * 100.0 / reference_expansions


def run_benchmarks(sizes, repeats, seed, risk_weight):
    rows = []
    for size in sizes:
        graph, coordinates, start, goal = make_grid(size, seed + size)
        preprocessing_started = time.perf_counter_ns()
        astar_scale = heuristic_scale(graph, coordinates, risk_weight)
        heuristic_preprocessing_ms = (time.perf_counter_ns() - preprocessing_started) / 1_000_000
        by_algorithm = {
            algorithm: measured_search(
                graph, coordinates, start, goal, algorithm, repeats, risk_weight,
                astar_scale if algorithm == "astar" else 0.0,
            )
            for algorithm in ("dijkstra", "astar")
        }
        dijkstra = by_algorithm["dijkstra"]["result"]
        astar = by_algorithm["astar"]["result"]
        if dijkstra.path is None or astar.path is None:
            raise RuntimeError(f"No path found in connected benchmark map of size {size}.")
        if abs(dijkstra.total_cost - astar.total_cost) > 1e-9:
            raise AssertionError(
                f"A* cost differs from Dijkstra for {size} nodes: "
                f"{astar.total_cost} != {dijkstra.total_cost}"
            )
        expansion_reduction = search_space_reduction_percent(
            dijkstra.expanded_nodes, astar.expanded_nodes
        )
        for algorithm, measurement in by_algorithm.items():
            result = measurement["result"]
            rows.append({
                "nodes": size,
                "algorithm": algorithm,
                "path_cost": result.total_cost,
                "path_length": len(result.path),
                "expanded_nodes": result.expanded_nodes,
                "search_space_reduction_pct": round(
                    expansion_reduction if algorithm == "astar" else 0.0, 4
                ),
                "frontier_pushes": result.frontier_pushes,
                "median_runtime_ms": round(measurement["median_ms"], 4),
                "min_runtime_ms": round(measurement["min_ms"], 4),
                "heuristic_preprocessing_ms": round(
                    heuristic_preprocessing_ms if algorithm == "astar" else 0.0, 4
                ),
                "search_peak_bytes": measurement["peak_bytes"],
                "repetitions": repeats,
                "seed": seed + size,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare Dijkstra and A* on weighted grid maps.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 10000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--risk-weight", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/navigation.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 2 for size in args.sizes):
        parser.error("repeats must be positive and every map must contain at least 2 rooms")

    rows = run_benchmarks(args.sizes, args.repeats, args.seed, args.risk_weight)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Navigation comparison", "Dijkstra vs A* on weighted grid maps")
    print_facts([
        ("Map sizes", ", ".join(f"{size:,} rooms" for size in args.sizes)),
        ("Repeated runs", str(args.repeats)),
        ("Random seed", str(args.seed)),
        ("Python version", platform.python_version()),
    ])
    print_section("Results")
    print_table(
        ["Map size", "Method", "Route cost", "Rooms searched", "Search reduction", "Median time", "A* setup", "Peak memory"],
        [
            (
                f"{row['nodes']:,}", row["algorithm"].upper(), f"{row['path_cost']:.3f}",
                f"{row['expanded_nodes']:,}", f"{row['search_space_reduction_pct']:.2f}%",
                f"{row['median_runtime_ms']:.3f} ms",
                f"{row['heuristic_preprocessing_ms']:.3f} ms",
                f"{row['search_peak_bytes']:,} bytes",
            )
            for row in rows
        ],
    )
    print_section("Saved data")
    print_facts([("CSV file", format_path(output))])


if __name__ == "__main__":
    main()


