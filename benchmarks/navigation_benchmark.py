from __future__ import annotations

import argparse
from copy import deepcopy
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
from src.navigation import LifelongPlanningAStar, SearchResult, heuristic_scale, search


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


def measured_incremental_search(graph, coordinates, start, goal, repeats, risk_weight):
    """Measure one initial LPA* search followed by three local cost updates."""
    lpa_durations_ms = []
    dijkstra_durations_ms = []
    last_result = None
    total_expanded = total_pushes = total_dijkstra_expanded = 0
    edge_pairs = [
        (source, edge.target)
        for source in sorted(graph)
        for edge in graph[source]
        if source < edge.target and edge.known and edge.open
    ]
    if not edge_pairs:
        raise ValueError("incremental benchmark requires at least one traversable edge")

    def increase_edge_cost(local_graph, pair):
        source, target = pair
        for edge in local_graph[source]:
            if edge.target == target:
                edge.cost += 0.35
        for edge in local_graph[target]:
            if edge.target == source:
                edge.cost += 0.35
        return source, target

    for _ in range(repeats):
        lpa_graph = deepcopy(graph)
        began = time.perf_counter_ns()
        planner = LifelongPlanningAStar(
            lpa_graph, start, goal, risk_weight=risk_weight, coordinates=coordinates
        )
        result = planner.shortest_path()
        lpa_elapsed = time.perf_counter_ns() - began
        expanded = result.expanded_nodes
        pushes = result.frontier_pushes

        dijkstra_graph = deepcopy(graph)
        dijkstra_elapsed = 0
        began = time.perf_counter_ns()
        reference = search(dijkstra_graph, start, goal, algorithm="dijkstra", risk_weight=risk_weight)
        dijkstra_elapsed += time.perf_counter_ns() - began
        dijkstra_expanded = reference.expanded_nodes
        if result.path is None or reference.path is None or abs(result.total_cost - reference.total_cost) > 1e-9:
            raise AssertionError("initial LPA* route differs from Dijkstra")

        for update_index in range(3):
            pair = edge_pairs[update_index % len(edge_pairs)]
            source, target = increase_edge_cost(lpa_graph, pair)
            increase_edge_cost(dijkstra_graph, pair)
            began = time.perf_counter_ns()
            planner.update_graph(lpa_graph, {source, target})
            result = planner.shortest_path()
            lpa_elapsed += time.perf_counter_ns() - began
            began = time.perf_counter_ns()
            reference = search(dijkstra_graph, start, goal, algorithm="dijkstra", risk_weight=risk_weight)
            dijkstra_elapsed += time.perf_counter_ns() - began
            if result.path is None or reference.path is None or abs(result.total_cost - reference.total_cost) > 1e-9:
                raise AssertionError("LPA* route differs from Dijkstra after a dynamic edge update")
            expanded += result.expanded_nodes
            pushes += result.frontier_pushes
            dijkstra_expanded += reference.expanded_nodes

        lpa_durations_ms.append(lpa_elapsed / 1_000_000)
        dijkstra_durations_ms.append(dijkstra_elapsed / 1_000_000)
        last_result = result
        total_expanded, total_pushes = expanded, pushes
        total_dijkstra_expanded = dijkstra_expanded

    memory_graph = deepcopy(graph)
    tracemalloc.start()
    memory_planner = LifelongPlanningAStar(
        memory_graph, start, goal, risk_weight=risk_weight, coordinates=coordinates
    )
    memory_planner.shortest_path()
    for update_index in range(3):
        pair = edge_pairs[update_index % len(edge_pairs)]
        source, target = increase_edge_cost(memory_graph, pair)
        memory_planner.update_graph(memory_graph, {source, target})
        memory_planner.shortest_path()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "result": last_result,
        "median_ms": statistics.median(lpa_durations_ms),
        "min_ms": min(lpa_durations_ms),
        "dijkstra_replan_median_ms": statistics.median(dijkstra_durations_ms),
        "peak_bytes": peak,
        "expanded_nodes": total_expanded,
        "frontier_pushes": total_pushes,
        "dijkstra_replan_expanded_nodes": total_dijkstra_expanded,
        "search_space_reduction_pct": (
            (total_dijkstra_expanded - total_expanded) * 100.0 / total_dijkstra_expanded
            if total_dijkstra_expanded else 0.0
        ),
        "queries": 4,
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
            for algorithm in ("bfs", "dfs", "dijkstra", "astar")
        }
        by_algorithm["lpa*"] = measured_incremental_search(
            graph, coordinates, start, goal, repeats, risk_weight
        )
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
            expansions = measurement.get("expanded_nodes", result.expanded_nodes)
            pushes = measurement.get("frontier_pushes", result.frontier_pushes)
            rows.append({
                "nodes": size,
                "algorithm": algorithm,
                "measurement_scope": "initial_plus_3_updates" if algorithm == "lpa*" else "single_query",
                "queries": measurement.get("queries", 1),
                "dijkstra_replan_expanded_nodes": measurement.get("dijkstra_replan_expanded_nodes", ""),
                "dijkstra_replan_median_ms": measurement.get("dijkstra_replan_median_ms", ""),
                "path_cost": result.total_cost,
                "path_length": len(result.path),
                "expanded_nodes": expansions,
                "search_space_reduction_pct": round(
                    measurement.get("search_space_reduction_pct", expansion_reduction if algorithm == "astar" else ""),
                    4,
                ) if algorithm in {"astar", "lpa*"} else "",
                "frontier_pushes": pushes,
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
    parser = argparse.ArgumentParser(description="Compare BFS, DFS, Dijkstra, A*, and incremental LPA* navigation.")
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

    print_title("Navigation comparison", "Unweighted, weighted, and incremental graph search")
    print_facts([
        ("Map sizes", ", ".join(f"{size:,} rooms" for size in args.sizes)),
        ("Repeated runs", str(args.repeats)),
        ("Random seed", str(args.seed)),
        ("Python version", platform.python_version()),
    ])
    print_section("Results")
    print_table(
        ["Map size", "Method", "Scope", "Queries", "Route cost", "Expanded", "Dijkstra delta", "Method time", "Fresh replans", "Peak memory"],
        [
            (
                f"{row['nodes']:,}", row["algorithm"].upper(), row["measurement_scope"],
                row["queries"], f"{row['path_cost']:.3f}", f"{row['expanded_nodes']:,}",
                f"{row['search_space_reduction_pct']:.2f}%" if row["search_space_reduction_pct"] != "" else "n/a",
                f"{row['median_runtime_ms']:.3f} ms",
                f"{row['dijkstra_replan_median_ms']:.3f} ms" if row["dijkstra_replan_median_ms"] != "" else "n/a",
                f"{row['search_peak_bytes']:,} bytes",
            )
            for row in rows
        ],
    )
    print_section("Saved data")
    print_facts([("CSV file", format_path(output))])


if __name__ == "__main__":
    main()


