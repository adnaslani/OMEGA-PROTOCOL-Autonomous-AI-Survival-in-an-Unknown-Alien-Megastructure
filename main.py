from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.omega import load_world


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run an OMEGA PROTOCOL simulation scenario.")
    parser.add_argument(
        "scenario",
        nargs="?",
        default="data/scenario.json",
        help="scenario JSON file (default: data/scenario.json)",
    )
    scenario_path = Path(parser.parse_args(argv).scenario)
    if not scenario_path.is_absolute():
        scenario_path = Path(__file__).parent / scenario_path

    world = load_world(scenario_path)
    print("OMEGA PROTOCOL - starter simulation")
    print(world.summary())
    for _ in range(12):
        events = world.step()
        if events:
            print(f"\nTurn {world.turn}")
            print("\n".join("  " + event for event in events))
        if all(
            objective.complete
            or world.objective_diagnostics.get(objective.id, {}).get("status") == "impossible"
            for objective in world.objectives
        ):
            break

    print("\nFinal state")
    print(world.summary())
    delivered_artifacts = sum(
        objective.kind == "artifact" and objective.complete
        for objective in world.objectives
    )
    print(f"Artifacts delivered: {delivered_artifacts}")
    unresolved = [objective for objective in world.objectives if not objective.complete]
    if unresolved:
        print("Unresolved objectives:")
        for objective in unresolved:
            diagnostic = world.objective_diagnostics.get(
                objective.id,
                {"status": "waiting", "reason": "no assignment diagnosis available"},
            )
            print(f"  {objective.id}: {diagnostic['status']} - {diagnostic['reason']}")
    print("Discovered rooms:", ", ".join(sorted(world.discovered)))
    print(
        "Exploration:",
        f"{world.exploration_metrics['scans']} scans,",
        f"{world.exploration_metrics['rooms_revealed']} new rooms revealed",
    )
    print(
        "Dynamic events:",
        f"{world.event_metrics['applied']} applied,",
        f"{world.event_metrics['routes_invalidated']} planned routes invalidated",
    )
    print(
        "Energy:",
        f"{world.energy_consumed:g} consumed,",
        f"{world.energy_recharged:g} recharged",
    )
    print(
        "Hostile activity:",
        f"{world.hostile_metrics['pursuit_moves']} pursuit moves,",
        f"{world.hostile_metrics['attacks']} attacks,",
        f"{world.hostile_metrics['robot_losses']} robot losses",
    )
    print(
        "Task allocation:",
        f"{world.assignment_metrics['strategy']} strategy,",
        f"{world.assignment_metrics['assigned_robots']} robots assigned,",
        f"utility {world.assignment_metrics['total_utility']:.2f}",
    )
    print(
        "Pathfinding metrics:",
        f"{world.search_metrics['calls']} searches,",
        f"{world.search_metrics['expanded_nodes']} expanded nodes,",
        f"{world.search_metrics['frontier_pushes']} frontier pushes",
    )
    print(
        "Coordination metrics:",
        f"{world.coordination_metrics['prevented_conflicts']} conflicts prevented,",
        f"{world.coordination_metrics['rerouted_moves']} rerouted moves,",
        f"{world.coordination_metrics['blocked_moves']} blocked moves,",
        f"{world.coordination_metrics['yield_moves']} passage yields",
    )


if __name__ == "__main__":
    main()
