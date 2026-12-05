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
    print("OMEGA PROTOCOL irreversible-action lookahead")
    print("Each option is evaluated from the same starting state; no action is executed.\n")

    for action in data["irreversible_actions"]:
        result = evaluate_irreversible_action(world, action, action["robot_id"])
        verdict = "RECOMMEND" if result.recommended else "REJECT"
        print(
            f"{action['id']}: {verdict} | immediate {result.immediate_utility:.2f} | "
            f"mission utility {result.baseline_mission_utility:.2f} -> "
            f"{result.projected_mission_utility:.2f} | net {result.net_utility:.2f}"
        )
        print(f"  {result.reason}")


if __name__ == "__main__":
    main()
