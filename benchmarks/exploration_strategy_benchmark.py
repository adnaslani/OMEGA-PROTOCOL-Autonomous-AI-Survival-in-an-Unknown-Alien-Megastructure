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


def build_map(seed: int, width: int = 10, height: int = 10) -> dict:
    rng = random.Random(seed)
    rooms = [f"N{index:04}" for index in range(width * height)]
    graph = {room: [] for room in rooms}
    links = set()

    def connect(first_index: int, second_index: int) -> None:
        link = (min(first_index, second_index), max(first_index, second_index))
        if link in links:
            return
        links.add(link)
        cost = round(rng.uniform(1.0, 3.0), 3)
        energy = round(rng.uniform(1.0, 2.5), 3)
        risk = round(rng.uniform(0.0, 0.3), 3)
        for source, target in ((first_index, second_index), (second_index, first_index)):
            graph[rooms[source]].append({
                "target": rooms[target], "cost": cost, "energy": energy, "risk": risk
            })

    for row in range(height):
        for column in range(width):
            index = row * width + column
            if column + 1 < width:
                connect(index, index + 1)
            if row + 1 < height:
                connect(index, index + width)
    for _ in range(width * height // 2):
        first, second = rng.sample(range(width * height), 2)
        connect(first, second)

    start = rng.choice(rooms)
    return {
        "graph": graph,
        "initially_known": [start],
        "initially_known_edges": [],
        "robots": [{
            "id": "SCOUT", "role": "Scout", "position": start,
            "energy": 5000, "abilities": ["scan"],
        }],
        "objectives": [],
        "scan_energy": 1,
    }


def simulate(data: dict, strategy: str, max_turns: int, *, measure_memory: bool = False) -> dict:
   
    world = World(
        data,
        exploration_strategy=strategy,
        joint_search_enabled=False,
    )
    total_edges = sum(len(edges) for edges in world.graph.values())
    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    for _ in range(max_turns):
        world.step()
        if all(edge.known for edges in world.graph.values() for edge in edges):
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_bytes = 0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    known_edges = sum(edge.known for edges in world.graph.values() for edge in edges)
    return {
        "rooms": len(world.graph),
        "links": total_edges // 2,
        "rooms_discovered": len(world.discovered),
        "room_coverage": round(len(world.discovered) / len(world.graph), 4),
        "links_mapped": known_edges // 2,
        "link_coverage": round(known_edges / total_edges, 4) if total_edges else 1.0,
        "scans": world.exploration_metrics["scans"],
        "energy_consumed": round(world.energy_consumed, 4),
        "turns": world.turn,
        "search_calls": world.search_metrics["calls"],
        "expanded_nodes": world.search_metrics["expanded_nodes"],
        "runtime_ms": round(elapsed_ms, 4),
        "average_turn_ms": round(elapsed_ms / world.turn, 4) if world.turn else 0.0,
        "peak_memory_bytes": peak_bytes,
        "completed": int(known_edges == total_edges),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare information-gain and nearest-frontier exploration strategies."
    )
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--max-turns", type=int, default=500)
    parser.add_argument(
        "--output", type=Path,
        default=Path("benchmarks/results/exploration_strategy.csv"),
    )
    args = parser.parse_args()
    if args.scenarios < 1 or args.max_turns < 1:
        parser.error("--scenarios and --max-turns must be positive")

    rows = []
    measurements = {strategy: [] for strategy in ("nearest", "information_gain")}
    for index in range(args.scenarios):
        seed = args.seed + index
        variant = build_map(seed)
        for strategy in measurements:
            print(
                f"Map {index + 1}/{args.scenarios} | {strategy}: running simulation...",
                flush=True,
            )
            result = simulate(variant, strategy, args.max_turns)
            result["peak_memory_bytes"] = ""
            if index == 0:
                print(
                    f"Map {index + 1}/{args.scenarios} | {strategy}: measuring representative peak memory...",
                    flush=True,
                )
                memory_result = simulate(
                    variant, strategy, args.max_turns, measure_memory=True
                )
                result["peak_memory_bytes"] = memory_result["peak_memory_bytes"]
            measurements[strategy].append(result)
            rows.append({"scenario": index + 1, "seed": seed, "strategy": strategy, **result})
            print(
                f"Map {index + 1}/{args.scenarios} | {strategy}: "
                f"{result['rooms_discovered']}/{result['rooms']} rooms, "
                f"{result['turns']} turns, {result['runtime_ms']:.1f} ms",
                flush=True,
            )

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Exploration strategy comparison", "Information gain vs nearest frontier")
    print_facts([
        ("Paired maps", str(args.scenarios)),
        ("Map size", "100 rooms per map"),
        ("Maximum turns", str(args.max_turns)),
        ("Random seed", str(args.seed)),
    ])
    print_section("Average results")
    summary_rows = []
    for strategy, results in measurements.items():
        coverage = statistics.mean(row["room_coverage"] for row in results) * 100
        links = statistics.mean(row["link_coverage"] for row in results) * 100
        energy = statistics.mean(row["energy_consumed"] for row in results)
        turns = statistics.mean(row["turns"] for row in results)
        complete = statistics.mean(row["completed"] for row in results) * 100
        runtime = statistics.mean(row["runtime_ms"] for row in results)
        expansions = statistics.mean(row["expanded_nodes"] for row in results)
        memory_samples = [
            row["peak_memory_bytes"] for row in results
            if row["peak_memory_bytes"] != ""
        ]
        peak_memory = statistics.mean(memory_samples) if memory_samples else 0
        summary_rows.append((
            "Nearest frontier" if strategy == "nearest" else "Information gain",
            f"{coverage:.1f}%", f"{links:.1f}%", f"{complete:.1f}%",
            f"{energy:.1f}", f"{turns:.1f}", f"{runtime:.1f} ms", f"{expansions:.0f}",
            f"{peak_memory:,.0f} bytes",
        ))
    print_table(
        ["Strategy", "Rooms mapped", "Links mapped", "Maps complete", "Energy used", "Turns", "Mean time", "Search expansions", "Peak memory (first map)"],
        summary_rows,
    )
    print_section("Saved data")
    print_facts([
        ("Run records", f"{len(rows)} ({args.scenarios} maps x 2 strategies)"),
        ("CSV file", format_path(output)),
    ])


if __name__ == "__main__":
    main()
