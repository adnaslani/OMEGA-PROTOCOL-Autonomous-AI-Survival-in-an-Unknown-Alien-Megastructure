from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decision_planning import evaluate_irreversible_action
from src.omega import World


def main() -> None:
    scenario_path = ROOT / "data" / "irreversible_scenario.json"
    data = json.loads(scenario_path.read_text(encoding="utf-8"))
    world = World(data)
    print("OMEGA PROTOCOL | Irreversible decision check")
    print("Each option starts from the same mission state. No action is executed.")
    print("Value points combine mission rewards with travel and energy costs.\n")

    for number, action in enumerate(data["irreversible_actions"], start=1):
        result = evaluate_irreversible_action(world, action, action["robot_id"])
        print(f"OPTION {number}: {action.get('name', action['id'])}")
        if not result.feasible:
            print(f"  Recommendation: NOT AVAILABLE ({result.reason})\n")
            continue

        recommendation = "TAKE ACTION" if result.recommended else "DO NOT TAKE ACTION"
        future_change = result.projected_mission_utility - result.baseline_mission_utility
        print(f"  Recommendation: {recommendation}")
        print(f"  Immediate reward: {action.get('reward', 0):+.2f} points")
        print(f"  Immediate value after travel/energy: {result.immediate_utility:+.2f} points")
        print(
            "  Future mission value: "
            f"{result.baseline_mission_utility:.2f} -> "
            f"{result.projected_mission_utility:.2f} points ({future_change:+.2f})"
        )
        print(f"  Estimated total benefit: {result.net_utility:+.2f} points")
        reason = (
            "The reward and route improvement are worth more than the costs."
            if result.recommended
            else "The future mission loss is greater than the immediate reward."
        )
        print(f"  Reason: {reason}\n")


if __name__ == "__main__":
    main()
