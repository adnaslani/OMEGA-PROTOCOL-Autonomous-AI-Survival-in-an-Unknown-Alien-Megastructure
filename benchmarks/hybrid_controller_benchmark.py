from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.mission_strategy_benchmark import build_variant
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.omega import World


PROFILES = {
    "hybrid": {
        "assignment_strategy": "optimal",
        "exploration_strategy": "information_gain",
        "joint_search_enabled": True,
        "coordination_strategy": "cbs",
    },
    "baseline": {
        "assignment_strategy": "greedy",
        "exploration_strategy": "nearest",
        "joint_search_enabled": False,
        "coordination_strategy": "prioritized",
    },
}


def simulate(data: dict, profile: str, max_turns: int, *, measure_memory: bool = False) -> dict:
    """Run one complete seeded mission using a consistent controller profile."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile: {profile}")
    if measure_memory:
        tracemalloc.start()
    world = World(data, **PROFILES[profile])
    started = time.perf_counter()
    for _ in range(max_turns):
        world.step()
        if world.mission_finished:
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_memory = 0
    if measure_memory:
        _, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    total = len(world.objectives)
    completed = sum(objective.complete for objective in world.objectives)
    return {
        "mission_success": int(world.mission_success),
        "objectives_completed": completed,
        "objectives_total": total,
        "extracted_robots": sum(robot.extracted for robot in world.robots),
        "surviving_robots": sum(robot.health > 0 and not robot.destroyed for robot in world.robots),
        "objective_completion_rate": completed / total if total else 1.0,
        "score": round(world.score, 4),
        "turns": world.turn,
        "energy_consumed": round(world.energy_consumed, 4),
        "blocked_moves": world.coordination_metrics["blocked_moves"],
        "prevented_conflicts": world.coordination_metrics["prevented_conflicts"],
        "actual_collisions": world.coordination_metrics["actual_collisions"],
        "cbs_calls": world.coordination_metrics["cbs_calls"],
        "cbs_solved": world.coordination_metrics["cbs_solved"],
        "cbs_fallbacks": world.coordination_metrics["cbs_fallbacks"],
        "priority_coordination_calls": world.coordination_metrics["prioritized_calls"],
        "joint_search_calls": world.joint_state_metrics["calls"],
        "joint_expanded_states": world.joint_state_metrics["expanded_states"],
        "joint_raw_actions": world.joint_state_metrics["raw_joint_actions"],
        "joint_unique_states": world.joint_state_metrics["unique_states"],
        "joint_reduction_pct": round(world.joint_state_metrics["search_space_reduction_pct"], 4),
        "path_search_expanded_nodes": world.search_metrics["expanded_nodes"],
        "elapsed_ms": round(elapsed_ms, 4),
        "peak_python_memory_bytes": peak_memory,
        "memory_measured": int(measure_memory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the full hybrid controller with a simple end-to-end baseline on paired missions."
    )
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--scenario", type=Path, default=Path("data/scenario.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/hybrid_controller.csv"))
    parser.add_argument("--measure-memory", action="store_true", help="run a second traced pass to measure peak memory")
    args = parser.parse_args()
    if args.scenarios < 1 or args.max_turns < 1:
        parser.error("--scenarios and --max-turns must be positive")

    scenario_path = args.scenario if args.scenario.is_absolute() else ROOT / args.scenario
    template = json.loads(scenario_path.read_text(encoding="utf-8"))
    rows = []
    grouped = {profile: [] for profile in PROFILES}
    for index in range(args.scenarios):
        seed = args.seed + index
        variant = build_variant(template, seed)
        for profile in PROFILES:
            print(f"Scenario {index + 1}/{args.scenarios} (seed {seed}), {profile}: running...", flush=True)
            metrics = simulate(variant, profile, args.max_turns)
            if args.measure_memory:
                metrics["peak_python_memory_bytes"] = simulate(
                    variant, profile, args.max_turns, measure_memory=True
                )["peak_python_memory_bytes"]
                metrics["memory_measured"] = 1
            grouped[profile].append(metrics)
            rows.append({"scenario": index + 1, "seed": seed, "profile": profile, **metrics})
            print(f"Scenario {index + 1}/{args.scenarios}, {profile}: complete", flush=True)

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("End-to-end controller comparison", "Hybrid controller vs simple baseline")
    print_facts([("Paired scenarios", str(args.scenarios)), ("Maximum turns", str(args.max_turns)), ("Seed", str(args.seed))])
    print_section("Average paired results")
    table = []
    for profile, measurements in grouped.items():
        table.append((
            "Hybrid" if profile == "hybrid" else "Simple baseline",
            f"{statistics.mean(row['mission_success'] for row in measurements) * 100:.1f}%",
            f"{statistics.mean(row['objective_completion_rate'] for row in measurements) * 100:.1f}%",
            f"{statistics.mean(row['score'] for row in measurements):.2f}",
            f"{statistics.mean(row['elapsed_ms'] for row in measurements):.1f} ms",
            f"{statistics.mean(row['peak_python_memory_bytes'] for row in measurements) / (1024 * 1024):.2f} MiB"
            if all(row["memory_measured"] for row in measurements) else "not measured",
            f"{statistics.mean(row['joint_expanded_states'] for row in measurements):.0f}",
            f"{statistics.mean(row['blocked_moves'] for row in measurements):.1f}",
            f"{statistics.mean(row['actual_collisions'] for row in measurements):.2f}",
        ))
    print_table(["Controller", "Missions complete", "Objectives complete", "Mean score", "Mean runtime", "Peak Python memory", "Joint states", "Blocked", "Collisions"], table)
    print_section("Saved data")
    print_facts([("CSV records", f"{len(rows)} ({args.scenarios} paired maps x 2 profiles)"), ("CSV file", format_path(output))])


if __name__ == "__main__":
    main()
