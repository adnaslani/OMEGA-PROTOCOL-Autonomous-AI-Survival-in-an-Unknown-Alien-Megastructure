from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.exploration_strategy_benchmark import build_map
from src.omega import World


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the scout in a seeded 100-room map it has not seen before."
    )
    parser.add_argument("--seed", type=int, default=7319)
    parser.add_argument("--max-turns", type=int, default=500)
    parser.add_argument(
        "--strategy", choices=("information_gain", "nearest"), default="information_gain"
    )
    args = parser.parse_args()
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")

    data = build_map(args.seed)
    world = World(data, exploration_strategy=args.strategy)
    total_edges = sum(len(edges) for edges in world.graph.values())
    print(
        f"OMEGA PROTOCOL unseen-map demonstration | seed {args.seed} | "
        f"{len(world.graph)} rooms | {total_edges // 2} links"
    )
    print(f"Starting map knowledge: {len(world.discovered)} rooms, 0 links")

    for _ in range(args.max_turns):
        events = world.step()
        if world.turn % 10 == 0 or all(
            edge.known for edges in world.graph.values() for edge in edges
        ):
            known_edges = sum(edge.known for edges in world.graph.values() for edge in edges)
            print(
                f"Turn {world.turn:>3}: rooms {len(world.discovered):>3}/{len(world.graph)}, "
                f"links {known_edges // 2:>3}/{total_edges // 2}, "
                f"energy spent {world.energy_consumed:.1f}"
            )
        if all(edge.known for edges in world.graph.values() for edge in edges):
            break

    known_edges = sum(edge.known for edges in world.graph.values() for edge in edges)
    complete = known_edges == total_edges
    print(
        f"Result: {'full map recovered' if complete else 'turn limit reached'}; "
        f"coverage {len(world.discovered) / len(world.graph):.1%} rooms, "
        f"{known_edges / total_edges:.1%} links; "
        f"{world.exploration_metrics['scans']} scans; "
        f"{world.energy_consumed:.1f} energy; "
        f"{world.search_metrics['expanded_nodes']} search nodes expanded."
    )


if __name__ == "__main__":
    main()
