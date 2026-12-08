from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.omega import World


def build_variant(template: dict, seed: int) -> dict:
    """Create a small deterministic variation while retaining the mission rules."""
    rng = random.Random(seed)
    data = copy.deepcopy(template)
    rooms = list(data["graph"])
    for robot in data["robots"]:
        robot["position"] = rng.choice(rooms)
        robot["energy"] = rng.randint(8, 14)
        extra_abilities = rng.sample(["scan", "repair", "open_door"], k=rng.randint(0, 2))
        robot["abilities"] = sorted(set(robot["abilities"]) | set(extra_abilities))
    locations = {
        "artifact": ["D", "E", "F"],
        "repair": ["B", "C", "D"],
        "scan": ["A", "B", "E"],
    }
    for objective in data["objectives"]:
        candidates = locations.get(objective["kind"], rooms)
        objective["location"] = rng.choice(candidates)
    # Repeated work makes specialist task contention visible to both methods.
    templates = [objective for objective in data["objectives"] if objective["kind"] != "artifact"]
    for index, template_objective in enumerate(templates, start=1):
        extra = copy.deepcopy(template_objective)
        extra["id"] = f"B{index}"
        extra["location"] = rng.choice(locations[extra["kind"]])
        extra["reward"] = round(extra["reward"] * rng.uniform(0.55, 0.9), 2)
        data["objectives"].append(extra)
    return data


def mission_failure_analysis(world: World, max_turns: int) -> dict[str, object]:
    """Summarize why unfinished objectives and missions did not succeed."""
    incomplete = [objective for objective in world.objectives if not objective.complete]
    reason_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    for objective in incomplete:
        diagnostic = world.objective_diagnostics.get(objective.id, {})
        status = str(diagnostic.get("status", "undetermined"))
        status_counts[status] += 1
        reason = str(diagnostic.get("reason", "no objective diagnosis recorded"))
        if world.turn >= max_turns and status in {"assigned", "assigned_offline"}:
            reason = "turn limit reached while objective was assigned"
        reason_counts[reason] += 1

    if world.mission_success:
        finish_reason = "completed"
    elif any(robot.permanently_lost for robot in world.robots):
        finish_reason = "one or more robots permanently lost"
    elif world.mission_finished and any(
        world.objective_diagnostics.get(objective.id, {}).get("status") == "impossible"
        for objective in incomplete
    ):
        finish_reason = "mission ended after diagnosing impossible objectives"
    elif any(not objective.complete for objective in world.objectives):
        finish_reason = (
            "turn limit reached with unfinished objectives"
            if world.turn >= max_turns and not world.mission_finished
            else "mission ended with unfinished objectives"
        )
    elif world.extraction_points and any(
        robot.health > 0 and not robot.destroyed and not robot.extracted
        for robot in world.robots
    ):
        finish_reason = "surviving robots were not extracted"
    else:
        finish_reason = "mission ended without meeting all success conditions"

    return {
        "mission_finish_reason": finish_reason,
        "objectives_impossible": status_counts["impossible"],
        "objectives_waiting": status_counts["waiting"],
        "objectives_assigned_unfinished": status_counts["assigned"] + status_counts["assigned_offline"],
        "objective_failure_reasons": json.dumps(dict(sorted(reason_counts.items())), ensure_ascii=False),
    }


def simulate(data: dict, strategy: str, max_turns: int, *, measure_memory: bool = False) -> dict:
    world = World(data, assignment_strategy=strategy)
    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    for _ in range(max_turns):
        world.step()
        if world.mission_finished:
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_bytes = 0
    if measure_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    total = len(world.objectives)
    completed = sum(objective.complete for objective in world.objectives)
    alive = sum(robot.health > 0 for robot in world.robots)
    failed = sum(
        not objective.complete
        and (
            world.objective_diagnostics.get(objective.id, {}).get("status") == "impossible"
            or world.turn >= max_turns
        )
        for objective in world.objectives
    )
    failure_analysis = mission_failure_analysis(world, max_turns)
    return {
        "mission_success": int(world.mission_success),
        "extracted_robots": sum(robot.extracted for robot in world.robots),
        "surviving_robots": sum(robot.health > 0 and not robot.destroyed for robot in world.robots),
        "objectives_completed": completed,
        "objectives_total": total,
        "objective_completion_rate": completed / total if total else 1.0,
        "failed_objectives": failed,
        **failure_analysis,
        "score": round(world.score, 4),
        "turns": world.turn,
        "explored_rooms": len(world.discovered),
        "explored_environment_rate": round(len(world.discovered) / len(world.graph), 4),
        "robot_survival_rate": round(alive / len(world.robots), 4) if world.robots else 1.0,
        "energy_consumed": round(world.energy_consumed, 4),
        "energy_recharged": round(world.energy_recharged, 4),
        "blocked_moves": world.coordination_metrics["blocked_moves"],
        "prevented_conflicts": world.coordination_metrics["prevented_conflicts"],
        "robot_collisions": world.coordination_metrics["actual_collisions"],
        "robot_losses": world.hostile_metrics["robot_losses"],
        "hostile_predictions": world.hostile_metrics["predictions"],
        "two_step_threat_rooms": world.hostile_metrics["two_step_threat_rooms"],
        "hostile_encounters": world.hostile_metrics["encounters"],
        "hostile_minimax_states": world.hostile_metrics["minimax_states"],
        "hostile_attacks": world.hostile_metrics["attacks"],
        "decision_search_states": world.irreversible_metrics["search_states"],
        "decision_dominated_states": world.irreversible_metrics["dominated_states"],
        "joint_search_expanded_states": world.joint_state_metrics["expanded_states"],
        "joint_search_raw_actions": world.joint_state_metrics["raw_joint_actions"],
        "joint_search_unique_states": world.joint_state_metrics["unique_states"],
        "joint_search_reduction_pct": round(world.joint_state_metrics["search_space_reduction_pct"], 4),
        "joint_search_bounded_turns": world.joint_state_metrics["bounded_turns"],
        "joint_search_action_limit_hits": world.joint_state_metrics["action_limit_hits"],
        "joint_search_robots_fallback": world.joint_state_metrics["robot_limit_fallbacks"],
        "search_calls": world.search_metrics["calls"],
        "expanded_nodes": world.search_metrics["expanded_nodes"],
        "elapsed_ms": round(elapsed_ms, 4),
        "average_turn_ms": round(elapsed_ms / world.turn, 4) if world.turn else 0.0,
        "average_replanning_ms": round(world.average_replanning_time_ms, 4),
        "assignment_candidate_pairs": world.assignment_metrics["candidate_pairs"],
        "assignment_possible_pairs": world.assignment_metrics["possible_pairs"],
        "assignment_candidate_pruning_pct": round(world.assignment_metrics["candidate_pruning_pct"], 4),
        "peak_memory_bytes": peak_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare assignment strategies across seeded full-mission variants."
    )
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument(
        "--scenario", type=Path, default=Path("data/scenario.json"),
        help="mission scenario JSON (default: data/scenario.json)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/mission_strategy.csv")
    )
    args = parser.parse_args()
    if args.scenarios < 1 or args.max_turns < 1:
        parser.error("--scenarios and --max-turns must be positive")

    scenario_path = args.scenario if args.scenario.is_absolute() else ROOT / args.scenario
    template = json.loads(scenario_path.read_text(encoding="utf-8"))
    rows = []
    results = {strategy: [] for strategy in ("greedy", "optimal")}
    for index in range(args.scenarios):
        seed = args.seed + index
        variant = build_variant(template, seed)
        for strategy in ("greedy", "optimal"):
            print(
                f"Scenario {index + 1}/{args.scenarios} (seed {seed}), "
                f"{strategy}: running runtime and memory measurements...",
                flush=True,
            )
            metrics = simulate(variant, strategy, args.max_turns)
            memory_metrics = simulate(variant, strategy, args.max_turns, measure_memory=True)
            metrics["peak_memory_bytes"] = memory_metrics["peak_memory_bytes"]
            results[strategy].append(metrics)
            rows.append({"scenario": index + 1, "seed": seed, "strategy": strategy, **metrics})
            print(f"Scenario {index + 1}/{args.scenarios}, {strategy}: complete", flush=True)

    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print_title("Full mission comparison", "Greedy assignment vs optimal matching")
    print_facts([
        ("Paired scenarios", str(args.scenarios)),
        ("Maximum turns", str(args.max_turns)),
        ("Random seed", str(args.seed)),
    ])
    print_section("Average results")
    summary_rows = []
    for strategy, measurements in results.items():
        success_rate = statistics.mean(row["mission_success"] for row in measurements) * 100
        completion = statistics.mean(row["objective_completion_rate"] for row in measurements) * 100
        score = statistics.mean(row["score"] for row in measurements)
        turns = statistics.mean(row["turns"] for row in measurements)
        elapsed = statistics.mean(row["elapsed_ms"] for row in measurements)
        peak_memory = statistics.mean(row["peak_memory_bytes"] for row in measurements)
        summary_rows.append((
            "Greedy" if strategy == "greedy" else "Optimal matching",
            f"{success_rate:.1f}%", f"{completion:.1f}%", f"{score:.2f}",
            f"{turns:.1f}",
            f"{statistics.mean(row['failed_objectives'] for row in measurements):.2f}",
            f"{statistics.mean(row['energy_consumed'] for row in measurements):.2f}",
            f"{statistics.mean(row['blocked_moves'] for row in measurements):.1f}",
            f"{statistics.mean(row['average_replanning_ms'] for row in measurements):.3f} ms/turn",
            f"{elapsed:.2f} ms", f"{peak_memory:,.0f} bytes",
        ))
    print_table(
        ["Strategy", "Missions complete", "Objectives complete", "Mean score", "Mean turns", "Mean failed", "Mean energy", "Blocked moves", "Mean replanning", "Mean time", "Peak memory"],
        summary_rows,
    )
    paired: dict[int, dict[str, dict]] = {}
    for row in rows:
        paired.setdefault(int(row["scenario"]), {})[row["strategy"]] = row
    comparisons = {"objectives_completed": Counter(), "mission_success": Counter(), "score": Counter()}
    for pair in paired.values():
        if set(pair) != {"greedy", "optimal"}:
            continue
        for metric, counts in comparisons.items():
            difference = float(pair["optimal"][metric]) - float(pair["greedy"][metric])
            counts["optimal_better" if difference > 0 else "greedy_better" if difference < 0 else "tied"] += 1
    print_section("Paired outcome comparison")
    print_table(
        ["Metric", "Optimal better", "Tied", "Greedy better"],
        [(metric.replace("_", " "), counts["optimal_better"], counts["tied"], counts["greedy_better"])
         for metric, counts in comparisons.items()],
    )
    def primary_reason(row: dict) -> str:
        reasons = json.loads(row["objective_failure_reasons"])
        if not reasons:
            return "none"
        reason, count = max(reasons.items(), key=lambda item: item[1])
        short = {
            "turn limit reached while objective was assigned": "assigned at turn cap",
            "feasible, but left unassigned by the utility optimizer": "left unassigned",
            "no currently known safe route from the artifact to extraction": "artifact route unavailable",
        }.get(reason, reason)
        return f"{count}x {short}"

    different_pairs = []
    for seed, pair in sorted(paired.items()):
        if set(pair) != {"greedy", "optimal"}:
            continue
        greedy, optimal = pair["greedy"], pair["optimal"]
        if (
            greedy["objectives_completed"] == optimal["objectives_completed"]
            and greedy["mission_success"] == optimal["mission_success"]
        ):
            continue
        different_pairs.append((
            seed,
            f"{greedy['objectives_completed']}/{greedy['objectives_total']} vs {optimal['objectives_completed']}/{optimal['objectives_total']}",
            f"{greedy['mission_success']} vs {optimal['mission_success']}",
            f"{greedy['blocked_moves']} vs {optimal['blocked_moves']}",
            f"{greedy['energy_consumed']} vs {optimal['energy_consumed']}",
            primary_reason(greedy), primary_reason(optimal),
        ))
    print_section("Seeds with different mission outcomes")
    if different_pairs:
        print_table(
            ["Seed", "Goals G/O", "Success G/O", "Blocked G/O", "Energy G/O", "Main cause G", "Main cause O"],
            different_pairs,
        )
    else:
        print_facts([("Seed-level differences", "none")])
    print_section("Unfinished objective reasons")
    reason_rows = []
    for strategy, measurements in results.items():
        reasons: Counter[str] = Counter()
        for row in measurements:
            reasons.update(json.loads(row["objective_failure_reasons"]))
        reason_rows.extend((strategy, reason, count) for reason, count in reasons.most_common())
    print_table(["Strategy", "Reason", "Unfinished objectives"], reason_rows or [("-", "none", 0)])
    print_section("Saved data")
    print_facts([
        ("Run records", f"{len(rows)} ({args.scenarios} scenarios x 2 strategies)"),
        ("CSV file", format_path(output)),
    ])


if __name__ == "__main__":
    main()
