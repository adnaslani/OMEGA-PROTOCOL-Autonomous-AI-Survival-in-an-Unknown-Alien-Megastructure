import unittest

from src.decision_planning import evaluate_irreversible_action, plan_irreversible_sequence
from src.omega import World


class IrreversibleDecisionTests(unittest.TestCase):
    def test_bounded_lookahead_finds_a_profitable_two_action_sequence(self):
        world = World({
            "initially_known_edges": [["A", "B"], ["B", "C"]],
            "graph": {
                "A": [{"target": "B", "open": False}],
                "B": [{"target": "A", "open": False}, {"target": "C", "open": False}],
                "C": [{"target": "B", "open": False}],
            },
            "robots": [{"id": "R1", "role": "Engineer", "position": "A", "energy": 10,
                        "abilities": ["hack", "repair"]}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "C", "reward": 30,
                            "required_ability": "repair"}],
        })
        groups = [[{
            "id": "OPEN_AB", "room": "A", "required_ability": "hack",
            "open_edges": [["A", "B"]], "energy_cost": 1,
        }], [{
            "id": "OPEN_BC", "room": "B", "required_ability": "hack",
            "open_edges": [["B", "C"]], "energy_cost": 1,
        }]]

        plan = plan_irreversible_sequence(
            world, groups, executable_action_ids={"OPEN_AB"}, horizon=2,
        )

        self.assertEqual(plan.action_ids, ("OPEN_AB", "OPEN_BC"))
        self.assertGreater(plan.net_utility, 0)
        self.assertTrue(plan.complete)
        self.assertFalse(world.edge("A", "B").open)
        self.assertFalse(world.edge("B", "C").open)

    def test_lookahead_reports_when_search_reaches_its_state_limit(self):
        world = World({
            "graph": {"A": []},
            "robots": [{"id": "R1", "role": "Engineer", "position": "A", "energy": 5}],
            "objectives": [],
        })
        groups = [[{"id": f"A{i}", "room": "A", "reward": i} for i in range(5)]]

        plan = plan_irreversible_sequence(
            world, groups, executable_action_ids={"A0", "A1", "A2", "A3", "A4"},
            horizon=3, state_limit=1,
        )

        self.assertFalse(plan.complete)
        self.assertEqual(plan.evaluated_states, 1)

    def test_simulation_executes_best_recommended_action_from_a_choice_group(self):
        from pathlib import Path
        import json

        scenario_path = Path(__file__).resolve().parents[1] / "data" / "irreversible_scenario.json"
        world = World(json.loads(scenario_path.read_text(encoding="utf-8")))

        events = world.step()

        self.assertIn("DECISION open_service_route", "\n".join(events))
        self.assertTrue(world.edge("B", "C").open)
        self.assertTrue(world.edge("A", "D").open)
        self.assertEqual(world.irreversible_metrics["executed"], 1)
        self.assertEqual(world.mission_rewards, 2)

    def test_recommends_opening_route_when_it_enables_a_valuable_objective(self):
        world = World({
            "initially_known_edges": [["A", "B"], ["B", "C"]],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C", "open": False}],
                "C": [{"target": "B", "open": False}],
            },
            "robots": [{
                "id": "R1", "role": "Engineer", "position": "A", "energy": 10,
                "abilities": ["repair", "hack"],
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "C", "reward": 20,
                "required_ability": "repair",
            }],
        })
        action = {
            "id": "A1", "room": "A", "required_ability": "hack",
            "open_edges": [["B", "C"]], "reward": 0, "energy_cost": 1,
        }

        evaluation = evaluate_irreversible_action(world, action, "R1")

        self.assertTrue(evaluation.feasible)
        self.assertTrue(evaluation.recommended)
        self.assertGreater(evaluation.projected_mission_utility, evaluation.baseline_mission_utility)
        self.assertFalse(world.edge("B", "C").open)

    def test_rejects_closing_the_only_route_to_a_valuable_objective(self):
        world = World({
            "initially_known_edges": [["A", "B"], ["B", "C"]],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            "robots": [{
                "id": "R1", "role": "Engineer", "position": "A", "energy": 10,
                "abilities": ["repair", "hack"],
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "C", "reward": 20,
                "required_ability": "repair",
            }],
        })

        evaluation = evaluate_irreversible_action(
            world,
            {"id": "A2", "room": "A", "required_ability": "hack", "close_edges": [["B", "C"]]},
            "R1",
        )

        self.assertTrue(evaluation.feasible)
        self.assertFalse(evaluation.recommended)
        self.assertLess(evaluation.net_utility, 0)
        self.assertTrue(world.edge("B", "C").open)

    def test_marks_action_infeasible_when_robot_cannot_reach_it(self):
        world = World({
            "initially_known_edges": [],
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A", "energy": 5,
                "abilities": ["scan"],
            }],
            "objectives": [],
        })

        evaluation = evaluate_irreversible_action(
            world, {"id": "A3", "room": "B", "open_edges": []}, "R1"
        )

        self.assertFalse(evaluation.feasible)
        self.assertFalse(evaluation.recommended)
        self.assertIn("not reachable", evaluation.reason)

    def test_rejects_action_that_cuts_off_return_to_charger(self):
        world = World({
            "initially_known_edges": [["A", "B"], ["B", "C"]],
            "graph": {
                "A": [{"target": "B", "energy": 1}],
                "B": [{"target": "A", "energy": 1}, {"target": "C", "energy": 1}],
                "C": [{"target": "B", "energy": 1}],
            },
            "robots": [{
                "id": "R1", "role": "Engineer", "position": "A", "energy": 3,
                "max_energy": 3, "abilities": ["hack"],
            }],
            "objectives": [],
            "charging_stations": [{"room": "A", "rate": 1}],
        })

        evaluation = evaluate_irreversible_action(
            world,
            {"id": "A4", "room": "B", "energy_cost": 1, "close_edges": [["A", "B"]]},
            "R1",
        )

        self.assertFalse(evaluation.feasible)
        self.assertIn("charging station", evaluation.reason)


if __name__ == "__main__":
    unittest.main()
