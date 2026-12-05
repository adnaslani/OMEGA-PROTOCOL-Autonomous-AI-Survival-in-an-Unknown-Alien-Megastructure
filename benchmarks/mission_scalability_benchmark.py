from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.omega import World


def build_scenario(room_count: int, robot_count: int, objective_count: int) -> dict:
    """Build a connected weighted chain with distributed robots and objectives."""
    rooms = [f"R{index:06d}" for index in range(room_count)]
    graph = {room: [] for room in rooms}
    for index in range(room_count - 1):
        left, right = rooms[index], rooms[index + 1]
        graph[left].append({"target": right, "cost": 1, "energy": 1})
        graph[right].append({"target": left, "cost": 1, "energy": 1})
    robots = []
    for index in range(robot_count):
        position = rooms[min(room_count - 1, index * room_count // robot_count)]
        robots.append({
            "id": f"BOT{index + 1:03d}", "role": "Engineer", "position": position,
            "energy": room_count * 2, "max_energy": room_count * 2,
            "abilities": ["repair", "scan"],
        })
    objectives = []
    for index in range(objective_count):
        location = rooms[min(room_count - 1, (index + 1) * room_count // (objective_count + 1))]
        objectives.append({
            "id": f"OBJ{index + 1:04d}", "kind": "repair", "location": location,
            "reward": 10 + index % 7, "required_ability": "repair",
        })
    return {"graph": graph, "robots": robots, "objectives": objectives}


def _run_turn(data: dict, *, measure_memory: bool = False) -> tuple[World, float, int]:
    world = World(data)
    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    world.step()
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_bytes = 0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return world, elapsed_ms, peak_bytes


def measure(room_count: int, robot_count: int, objective_count: int) -> dict:
    data = build_scenario(room_count, robot_count, objective_count)
    world, elapsed_ms, _ = _run_turn(data)
    memory_world, _, peak_bytes = _run_turn(data, measure_memory=True)
    return {
        "rooms": room_count,
        "edges": room_count - 1,
        "robots": robot_count,
        "objectives": objective_count,
        "turns": world.turn,
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_memory_bytes": peak_bytes,
        "search_calls": memory_world.search_metrics["calls"],
        "expanded_nodes": memory_world.search_metrics["expanded_nodes"],
        "candidate_pairs": memory_world.assignment_metrics["candidate_pairs"],
        "possible_pairs": memory_world.assignment_metrics["possible_pairs"],
        "candidate_pruning_pct": round(memory_world.assignment_metrics["candidate_pruning_pct"], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure one full mission decision turn on generated connected maps."
    )
    parser.add_argument("--include-extreme", action="store_true", help="also measure a 100,000-room map")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/mission_scalability.csv"))
    args = parser.parse_args()
    workloads = [(100, 3, 10), (1_000, 5, 25), (10_000, 10, 50)]
    if args.include_extreme:
        workloads.append((100_000, 10, 50))
    rows = []
    for rooms, robots, objectives in workloads:
        rows.append(measure(rooms, robots, objectives))

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_title("Mission scalability", "One complete planning and movement turn per generated map")
    print_section("Measured workloads")
    print_table(
        ["Rooms", "Robots", "Objectives", "Time", "Peak memory", "Searches", "Expanded", "Candidate pruning"],
        [(f"{r['rooms']:,}", r["robots"], r["objectives"], f"{r['elapsed_ms']:.1f} ms",
          f"{r['peak_memory_bytes']:,} bytes", r["search_calls"], f"{r['expanded_nodes']:,}",
          f"{r['candidate_pruning_pct']:.1f}%") for r in rows],
    )
    print_section("Saved data")
    print_facts([("CSV file", format_path(output)), ("Measurement scope", "one full simulation turn; not a complete mission")])


if __name__ == "__main__":
    main()
