from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decision_planning import evaluate_irreversible_action, _apply_edge_effects
from src.omega import World


def _select_action(world: World, actions: list[dict], strategy: str) -> tuple[dict | None, dict]:
    if strategy == "immediate":
        # The baseline checks only ability, route and energy feasibility, then
        # scores the action's immediate reward and travel/energy cost.
        evaluations = {}
        for action in actions:
            robot = next(
                (item for item in world.robots if item.id == action.get("robot_id")),
                None,
            )
            if robot is None or robot.health <= 0:
                continue
            required_ability = action.get("required_ability")
            if required_ability and required_ability not in robot.capabilities:
                continue
            route = world.find_path(robot.position, action["room"])
            if route.path is None:
                continue
            travel_energy = sum(
                world.edge(source, target).energy
                for source, target in zip(route.path, route.path[1:])
            )
            total_energy = travel_energy + float(action.get("energy_cost", 0.0))
            if total_energy > robot.energy:
                continue
            immediate = (
                float(action.get("reward", 0.0))
                - 0.5 * total_energy
                - 0.25 * route.total_cost
            )
            evaluations[action["id"]] = (immediate, None)
        selected = max(
            (action for action in actions if action["id"] in evaluations),
            key=lambda action: (evaluations[action["id"]][0], action["id"]),
            default=None,
        )
    elif strategy == "lookahead":
        evaluations = {
            action["id"]: evaluate_irreversible_action(world, action, action["robot_id"])
            for action in actions
        }
        recommended = [action for action in actions
                       if evaluations[action["id"]].feasible
                       and evaluations[action["id"]].recommended]
        selected = max(
            recommended,
            key=lambda action: (evaluations[action["id"]].net_utility, action["id"]),
            default=None,
        )
        evaluations = {
            action_id: (item.immediate_utility, item.net_utility)
            for action_id, item in evaluations.items()
        }
    else:
        raise ValueError("strategy must be 'immediate' or 'lookahead'")
    return selected, evaluations


def simulate_policy(scenario: dict, strategy: str, max_turns: int = 30) -> dict:
    """Apply the policy's choice, then finish the same cloned mission."""
    decision_started = time.perf_counter()
    world = World(scenario)
    actions = list(scenario.get("irreversible_actions", []))
    selected, evaluations = _select_action(world, actions, strategy)
    decision_ms = (time.perf_counter() - decision_started) * 1000
    if selected is not None:
        robot = next(item for item in world.robots if item.id == selected["robot_id"])
        # The supplied comparison scenario places the eligible engineer at the
        # action room. Keep this guard so the benchmark cannot silently skip travel.
        if robot.position != selected["room"]:
            raise ValueError("benchmark action must be executable from the starting room")
        cost = float(selected.get("energy_cost", 0.0))
        robot.energy -= cost
        world.energy_consumed += cost
        world.mission_rewards += float(selected.get("reward", 0.0))
        _apply_edge_effects(world, selected)
        world.invalidate_navigation_cache()
    # The choice is committed in both variants; remove the mutually exclusive
    # decision group so the production controller cannot make a second choice.
    world.irreversible_actions = []

    started = time.perf_counter()
    for _ in range(max_turns):
        if world.mission_finished:
            break
        world.step()
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "strategy": strategy,
        "selected_action": selected["id"] if selected else "none",
        "immediate_utility": (
            evaluations[selected["id"]][0] if selected else 0.0
        ),
        "lookahead_net_utility": (
            evaluations[selected["id"]][1] if selected else ""
        ),
        "completed_objectives": sum(obj.complete for obj in world.objectives),
        "failed_objectives": sum(
            details.get("status") == "impossible"
            for details in world.objective_diagnostics.values()
        ),
        "mission_success": int(world.mission_success),
        "final_score": round(world.score, 4),
        "turns": world.turn,
        "decision_ms": round(decision_ms, 3),
        "mission_ms": round(elapsed_ms, 3),
        "total_ms": round(decision_ms + elapsed_ms, 3),
    }


def run_benchmark(scenario: dict) -> list[dict]:
    return [simulate_policy(scenario, strategy) for strategy in ("immediate", "lookahead")]


def main() -> None:
    scenario_path = ROOT / "data" / "irreversible_scenario.json"
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    rows = run_benchmark(scenario)
    output = ROOT / "benchmarks" / "results" / "irreversible_strategy.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("OMEGA PROTOCOL | Irreversible decision A/B")
    print("Same starting scenario; greedy immediate utility vs bounded mission lookahead")
    print("No randomized inputs; one paired scenario. This is an illustrative controlled case.\n")
    print("Strategy  | Chosen action       | Objectives | Success | Score  | Turns | Decision | Mission")
    print("----------+---------------------+------------+---------+--------+-------+----------+--------")
    for row in rows:
        print(
            f"{row['strategy']:<9} | {row['selected_action']:<19} | "
            f"{row['completed_objectives']}/1          | "
            f"{'yes' if row['mission_success'] else 'no':<7} | "
            f"{row['final_score']:>6.2f} | {row['turns']:>5} | "
            f"{row['decision_ms']:>6.2f} ms | {row['mission_ms']:>6.2f} ms"
        )
    print(f"\nCSV: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
