from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.console import format_path, print_facts, print_section, print_table, print_title
from src.omega import World


# Project-brief target scales (rooms, undirected links, robots, objectives).
PROJECT_TARGET_SCALES = (
    ("small_target", 100, 300, 3, 10),
    ("medium_target", 1_000, 4_000, 8, 50),
    ("large_target", 10_000, 40_000, 25, 250),
)


def build_scenario(
    room_count: int,
    robot_count: int,
    objective_count: int,
    *,
    edge_count: int | None = None,
) -> dict:
    """Build a connected map with an exact undirected-edge count."""
    if room_count < 2:
        raise ValueError("room_count must be at least 2")
    minimum_edges = room_count - 1
    maximum_edges = room_count * (room_count - 1) // 2
    edge_count = minimum_edges if edge_count is None else edge_count
    if (
        not isinstance(edge_count, int)
        or isinstance(edge_count, bool)
        or not minimum_edges <= edge_count <= maximum_edges
    ):
        raise ValueError(
            f"edge_count must be an integer between {minimum_edges} and {maximum_edges}"
        )
    rooms = [f"R{index:06d}" for index in range(room_count)]
    graph = {room: [] for room in rooms}
    for index in range(room_count - 1):
        left, right = rooms[index], rooms[index + 1]
        graph[left].append({"target": right, "cost": 1, "energy": 1})
        graph[right].append({"target": left, "cost": 1, "energy": 1})
    remaining_edges = edge_count - minimum_edges
    # Add deterministic, non-duplicate chords by increasing room offset. This
    # preserves the chain's connectivity while allowing reproducible dense maps.
    for offset in range(2, room_count):
        for index in range(room_count - offset):
            if remaining_edges == 0:
                break
            left, right = rooms[index], rooms[index + offset]
            graph[left].append({"target": right, "cost": 1, "energy": 1})
            graph[right].append({"target": left, "cost": 1, "energy": 1})
            remaining_edges -= 1
        if remaining_edges == 0:
            break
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
    return {
        "graph": graph,
        "robots": robots,
        "objectives": objectives,
        "extraction_points": [rooms[0]],
    }


def _run_turn(data: dict, *, measure_memory: bool = False) -> tuple[World, float, int]:
    # Keep the performance timing free of tracemalloc overhead.
    world = World(data)
    started = time.perf_counter()
    world.step()
    elapsed_ms = (time.perf_counter() - started) * 1000
    peak_bytes = 0
    if measure_memory:
        # Measure the same deterministic turn in a separate replay. Construct
        # World before tracing so this remains peak step allocation, not the
        # baseline graph/world footprint.
        memory_world = World(data)
        tracemalloc.start()
        try:
            memory_world.step()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return world, elapsed_ms, peak_bytes


def measure(
    room_count: int,
    robot_count: int,
    objective_count: int,
    *,
    edge_count: int | None = None,
    measure_memory: bool = True,
    scale_profile: str = "scaled_tree",
) -> dict:
    actual_edge_count = room_count - 1 if edge_count is None else edge_count
    data = build_scenario(
        room_count, robot_count, objective_count, edge_count=actual_edge_count
    )
    world, elapsed_ms, peak_bytes = _run_turn(data, measure_memory=measure_memory)
    return {
        "measurement_scope": "production_controller_single_turn",
        "scale_profile": scale_profile,
        "rooms": room_count,
        "edges": actual_edge_count,
        "robots": robot_count,
        "objectives": objective_count,
        "turns": world.turn,
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_memory_bytes": peak_bytes if measure_memory else "",
        "search_calls": world.search_metrics["calls"],
        "expanded_nodes": world.search_metrics["expanded_nodes"],
        "candidate_pairs": world.assignment_metrics["candidate_pairs"],
        "possible_pairs": world.assignment_metrics["possible_pairs"],
        "candidate_pruning_pct": round(world.assignment_metrics["candidate_pruning_pct"], 2),
    }


def _complete_extreme_run(data: dict, *, measure_memory: bool = False) -> tuple[World, float, int]:
    world = World(data)
    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    for _ in range(10):
        world.step()
        if world.mission_finished:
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
    complete = world.mission_success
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


def build_extreme_load_scenario(
    room_count: int = 1_000,
    *,
    robot_count: int = 100,
    objective_count: int = 2_000,
    moving_robots: bool = True,
    edge_count: int | None = None,
) -> dict:
    """Create a clustered complete-mission workload at the requested scale."""
    room_count = max(room_count, 20)
    data = build_scenario(room_count, robot_count, objective_count, edge_count=edge_count)
    target_rooms = [
        f"R{index:06d}"
        for index in range(0, room_count, max(1, room_count // 20))
    ][:20]
    data["extraction_points"] = target_rooms
    for index, robot in enumerate(data["robots"]):
        # Keep most of the extreme workload colocated so the full mission
        # completes quickly, while four robots start one room away to exercise
        # live routing and joint planning without an artificial traffic jam.
        cluster = index % len(target_rooms)
        offset = 1 if moving_robots and index < 4 else 0
        source = min(room_count - 1, int(target_rooms[cluster][1:]) + offset)
        robot["position"] = f"R{source:06d}"
        robot["energy"] = room_count * 2
        robot["max_energy"] = room_count * 2
        robot["abilities"] = ["repair"]
    for index, objective in enumerate(data["objectives"]):
        objective["location"] = target_rooms[index % len(target_rooms)]
    return data


def measure_complete_large_target() -> dict:
    """Run the project's large target dimensions through mission completion."""
    room_count, edge_count, robot_count, objective_count = 10_000, 40_000, 25, 250
    print(
        "Running completed large-target mission: 10,000 rooms, 40,000 links, "
        "25 robots, 250 objectives...",
        flush=True,
    )
    data = build_extreme_load_scenario(
        room_count, robot_count=robot_count, objective_count=objective_count,
        moving_robots=False, edge_count=edge_count,
    )
    world = World(data)
    started = time.perf_counter()
    for _ in range(100):
        world.step()
        if world.turn % 5 == 0:
            done = sum(item.complete for item in world.objectives)
            print(f"  Turn {world.turn}: {done:,}/{objective_count:,} objectives complete", flush=True)
        if world.mission_finished:
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "measurement_scope": "complete_mission_large_target_profile",
        "rooms": room_count,
        "edges": edge_count,
        "robots": len(world.robots),
        "objectives": len(world.objectives),
        "mission_complete": int(world.mission_success),
        "turns": world.turn,
        "elapsed_ms": round(elapsed_ms, 3),
        "expanded_nodes": world.search_metrics["expanded_nodes"],
        "joint_states": world.joint_state_metrics["expanded_states"],
        "joint_reduction_pct": round(world.joint_state_metrics["search_space_reduction_pct"], 3),
    }


def measure_extreme_load(
    room_count: int = 1_000,
    max_map_rooms: int = 100_000,
    max_map_edges: int = 500_000,
) -> tuple[dict, dict]:
    """Run a complete extreme team/objective mission and a 100k-room turn."""
    print("Running complete mission: 100 robots, 2,000 objectives...", flush=True)
    data = build_extreme_load_scenario(room_count)
    world = World(data)
    started = time.perf_counter()
    for _ in range(60):
        world.step()
        if world.turn % 5 == 0:
            print(f"  Turn {world.turn}: {sum(item.complete for item in world.objectives):,}/2,000 objectives complete", flush=True)
        if world.mission_finished:
            break
    elapsed_ms = (time.perf_counter() - started) * 1000
    complete_result = {
        "measurement_scope": "complete_mission_100_robots_2000_objectives",
        "rooms": room_count,
        "edges": room_count - 1,
        "robots": len(world.robots),
        "objectives": len(world.objectives),
        "mission_complete": int(world.mission_success),
        "turns": world.turn,
        "elapsed_ms": round(elapsed_ms, 3),
        "expanded_nodes": world.search_metrics["expanded_nodes"],
        "joint_states": world.joint_state_metrics["expanded_states"],
        "joint_reduction_pct": round(world.joint_state_metrics["search_space_reduction_pct"], 3),
    }

    print(
        f"Running one production turn: {max_map_rooms:,} rooms, {max_map_edges:,} links, "
        "100 robots, 2,000 objectives...",
        flush=True,
    )
    # Keep the 100k case focused on graph size and assignment throughput. The
    # separate completed mission above exercises live joint planning on a
    # smaller map; combining both maxima makes the bounded search impractical.
    scale_data = build_extreme_load_scenario(
        max_map_rooms, moving_robots=False, edge_count=max_map_edges
    )
    scale_world, scale_ms, _ = _run_turn(scale_data)
    scale_metrics = {
        "robots": len(scale_world.robots),
        "objectives": len(scale_world.objectives),
        "turns": scale_world.turn,
        "expanded_nodes": scale_world.search_metrics["expanded_nodes"],
        "joint_states": scale_world.joint_state_metrics["expanded_states"],
        "joint_reduction_pct": round(scale_world.joint_state_metrics["search_space_reduction_pct"], 3),
    }
    del scale_world
    gc.collect()
    print("Untraced 100,000-room turn finished; skipping allocation tracing for this extreme workload.", flush=True)
    scale_result = {
        "measurement_scope": "production_controller_single_turn_100k_rooms_100_robots_2000_objectives",
        "rooms": max_map_rooms,
        "edges": max_map_edges,
        "robots": scale_metrics["robots"],
        "objectives": scale_metrics["objectives"],
        # This row measures a single controller turn; completion is not tested.
        "mission_complete": "",
        "turns": scale_metrics["turns"],
        "elapsed_ms": round(scale_ms, 3),
        "peak_memory_bytes": "",
        "expanded_nodes": scale_metrics["expanded_nodes"],
        "joint_states": scale_metrics["joint_states"],
        "joint_reduction_pct": scale_metrics["joint_reduction_pct"],
    }
    return complete_result, scale_result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure production mission turns on generated connected maps."
    )
    parser.add_argument("--include-extreme", action="store_true", help="also measure a 100,000-room, 500,000-link map with 10 robots and 50 objectives; skips memory tracing")
    parser.add_argument("--target-scales", action="store_true", help="also measure the exact small, medium, and large map/team sizes listed in the project brief")
    parser.add_argument("--maximum-only", action="store_true", help="run only the maximum-map one-turn workload (100,000 rooms, 500,000 links, 10 robots, 50 objectives)")
    parser.add_argument("--complete-extreme", action="store_true", help="also complete a small 100,000-room mission")
    parser.add_argument("--full-extreme", action="store_true", help="run a complete 100-robot/2,000-objective mission and a 100,000-room production turn at the same load")
    parser.add_argument("--complete-large-target", action="store_true", help="run a complete 10,000-room, 40,000-link, 25-robot, 250-objective mission")
    parser.add_argument("--extreme-rooms", type=int, default=1_000, help="map size for the complete high-load mission")
    parser.add_argument("--maximum-rooms", type=int, default=100_000, help="room count for maximum-map one-turn measurements")
    parser.add_argument("--maximum-edges", type=int, default=500_000, help="unique undirected links for maximum-map measurements")
    parser.add_argument("--extreme-output", type=Path, default=Path("benchmarks/results/mission_extreme.csv"))
    parser.add_argument("--large-mission-output", type=Path, default=Path("benchmarks/results/mission_large_target.csv"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/mission_scalability.csv"))
    parser.add_argument("--complete-output", type=Path, default=Path("benchmarks/results/mission_scalability_full.csv"))
    args = parser.parse_args()
    if args.maximum_rooms < 2:
        parser.error("--maximum-rooms must be at least 2")
    minimum_maximum_edges = args.maximum_rooms - 1
    maximum_possible_edges = args.maximum_rooms * (args.maximum_rooms - 1) // 2
    if not minimum_maximum_edges <= args.maximum_edges <= maximum_possible_edges:
        parser.error(
            f"--maximum-edges must be between {minimum_maximum_edges} and "
            f"{maximum_possible_edges} for this room count"
        )
    workloads = [] if args.full_extreme or args.maximum_only or args.complete_large_target else [(100, 3, 10), (1_000, 5, 25), (10_000, 10, 50)]
    rows = []
    for rooms, robots, objectives in workloads:
        rows.append(measure(rooms, robots, objectives, scale_profile="scaled_tree"))
    if args.target_scales and not args.full_extreme and not args.maximum_only and not args.complete_large_target:
        for profile, rooms, links, robots, objectives in PROJECT_TARGET_SCALES:
            rows.append(measure(
                rooms, robots, objectives, edge_count=links,
                measure_memory=profile != "large_target",
                scale_profile=profile,
            ))
    if (args.include_extreme or args.maximum_only) and not args.full_extreme:
        rows.append(measure(
            args.maximum_rooms, 10, 50,
            edge_count=args.maximum_edges,
            measure_memory=False,
        ))

    if rows:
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
            ["Profile", "Rooms", "Links", "Robots", "Objectives", "Time", "Peak step memory", "Searches", "Expanded", "Candidate pruning"],
            [(r["scale_profile"], f"{r['rooms']:,}", f"{r['edges']:,}", r["robots"], r["objectives"], f"{r['elapsed_ms']:.1f} ms",
              f"{r['peak_memory_bytes']:,} bytes" if r["peak_memory_bytes"] else "not measured", r["search_calls"], f"{r['expanded_nodes']:,}",
              f"{r['candidate_pruning_pct']:.1f}%") for r in rows],
        )
        print_section("Saved data")
        print_facts([
            ("CSV file", format_path(output)),
            ("Measurement scope", "production World.step; one turn, not a complete mission"),
            ("Scale profiles", "scaled_tree rows are reduced workloads; *_target rows use exact project-brief dimensions"),
            ("Timing and memory", "runtime is untraced; peak step allocation is measured in a separate replay and excludes graph/world baseline memory"),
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
    if args.full_extreme:
        if args.extreme_rooms < 20:
            parser.error("--extreme-rooms must be at least 20")
        complete_result, scale_result = measure_extreme_load(
            args.extreme_rooms, args.maximum_rooms, args.maximum_edges
        )
        extreme_output = args.extreme_output if args.extreme_output.is_absolute() else ROOT / args.extreme_output
        extreme_output.parent.mkdir(parents=True, exist_ok=True)
        with extreme_output.open("w", newline="", encoding="utf-8") as handle:
            fields = list(dict.fromkeys((*complete_result.keys(), *scale_result.keys())))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([complete_result, scale_result])
        print_section("Full extreme-load validation")
        print_table(
            ["Scope", "Rooms", "Links", "Robots", "Objectives", "Complete", "Turns", "Runtime", "Peak memory"],
            [(row["measurement_scope"], f"{row['rooms']:,}", f"{row['edges']:,}", row["robots"], row["objectives"],
              "yes" if row["mission_complete"] else "one-turn measurement", row["turns"],
              f"{row['elapsed_ms']:.1f} ms",
              f"{row['peak_memory_bytes']:,} bytes" if row.get("peak_memory_bytes") else "not measured")
             for row in (complete_result, scale_result)],
        )
        print(f"CSV file: {format_path(extreme_output)}")
        print("Scope: the 100,000-room / 500,000-link row is one controller turn, not a completed mission.")
    if args.complete_large_target:
        result = measure_complete_large_target()
        output = args.large_mission_output if args.large_mission_output.is_absolute() else ROOT / args.large_mission_output
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=result.keys())
            writer.writeheader()
            writer.writerow(result)
        print_section("Completed large-target mission")
        print_table(
            ["Outcome", "Rooms", "Links", "Robots", "Objectives", "Turns", "Runtime", "Joint states"],
            [("complete" if result["mission_complete"] else "incomplete", f"{result['rooms']:,}",
              f"{result['edges']:,}", result["robots"], result["objectives"], result["turns"],
              f"{result['elapsed_ms']:.1f} ms", f"{result['joint_states']:,}")],
        )
        print(f"CSV file: {format_path(output)}")
        print("Scope: complete clustered-route mission at the exact large target dimensions.")


if __name__ == "__main__":
    main()
