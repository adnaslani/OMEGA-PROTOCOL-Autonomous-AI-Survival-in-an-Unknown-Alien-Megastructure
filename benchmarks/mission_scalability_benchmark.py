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
        "measurement_scope": "production_controller_single_turn",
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


def _complete_extreme_run(data: dict, *, measure_memory: bool = False) -> tuple[World, float, int]:
    world = World(data)
    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    for _ in range(10):
        world.step()
        if all(objective.complete for objective in world.objectives):
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_bytes = 0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return world, elapsed_ms, peak_bytes


def measure_complete_extreme(room_count: int = 100_000) -> dict:
    data = build_scenario(room_count, 1, 1)
    data["robots"][0]["position"] = "R000000"
    data["robots"][0]["energy"] = 10
    data["robots"][0]["max_energy"] = 10
    data["robots"][0]["abilities"] = ["repair"]
    data["objectives"][0]["location"] = "R000003"
    data["objectives"][0]["required_ability"] = "repair"
    world, elapsed_ms, _ = _complete_extreme_run(data)
    memory_world, _, peak_bytes = _complete_extreme_run(data, measure_memory=True)
    complete = all(objective.complete for objective in world.objectives)
    return {
        "measurement_scope": "production_controller_small_complete_mission_on_large_map",
        "rooms": room_count,
        "robots": len(world.robots),
        "objectives": len(world.objectives),
        "mission_complete": int(complete),
        "turns": world.turn,
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_memory_bytes": peak_bytes,
        "expanded_nodes": memory_world.search_metrics["expanded_nodes"],
        "search_calls": memory_world.search_metrics["calls"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure one full mission decision turn on generated connected maps."
    )
    parser.add_argument("--include-extreme", action="store_true", help="also measure a 100,000-room map")
    parser.add_argument("--complete-extreme", action="store_true", help="also complete a small 100,000-room mission")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/mission_scalability.csv"))
    parser.add_argument("--complete-output", type=Path, default=Path("benchmarks/results/mission_scalability_full.csv"))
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
    print_title(
        "Production simulator scalability",
        "One full World.step planning and movement turn per generated map",
    )
    print_section("Measured workloads")
    print_table(
        ["Rooms", "Robots", "Objectives", "Time", "Peak memory", "Searches", "Expanded", "Candidate pruning"],
        [(f"{r['rooms']:,}", r["robots"], r["objectives"], f"{r['elapsed_ms']:.1f} ms",
          f"{r['peak_memory_bytes']:,} bytes", r["search_calls"], f"{r['expanded_nodes']:,}",
          f"{r['candidate_pruning_pct']:.1f}%") for r in rows],
    )
    print_section("Saved data")
    print_facts([
        ("CSV file", format_path(output)),
        ("Measurement scope", "production World.step; one turn, not a complete mission"),
    ])
    if args.complete_extreme:
        full = measure_complete_extreme()
        full_output = args.complete_output if args.complete_output.is_absolute() else ROOT / args.complete_output
        full_output.parent.mkdir(parents=True, exist_ok=True)
        with full_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=full.keys())
            writer.writeheader()
            writer.writerow(full)
        print_section("100,000-room complete mission")
        print_table(
            ["Outcome", "Turns", "Runtime", "Peak memory", "Searches", "Expanded"],
            [("complete" if full["mission_complete"] else "incomplete", full["turns"],
              f"{full['elapsed_ms']:.1f} ms", f"{full['peak_memory_bytes']:,} bytes",
              full["search_calls"], f"{full['expanded_nodes']:,}")],
        )
        print(f"CSV file: {format_path(full_output)}")
        print("Scope: production simulator; small one-robot, one-objective mission on a 100,000-room map.")


if __name__ == "__main__":
    main()
