import unittest
import random

from src.omega import World
from src.resource_allocation import (
    branch_and_bound_allocation,
    dynamic_programming_allocation,
    greedy_allocation,
)


class EquipmentAllocationTests(unittest.TestCase):
    def setUp(self):
        self.robots = ["R1", "R2"]
        self.capacities = {"R1": 1, "R2": 1}
        self.items = [
            {"id": "G1", "weight": 1},
            {"id": "G2", "weight": 1},
        ]
        self.utilities = {
            ("R1", "G1"): 100,
            ("R1", "G2"): 99,
            ("R2", "G1"): 98,
        }

    def test_dynamic_programming_avoids_greedy_equipment_contention(self):
        greedy = greedy_allocation(self.robots, self.capacities, self.items, self.utilities)
        optimal = dynamic_programming_allocation(
            self.robots, self.capacities, self.items, self.utilities
        )

        self.assertEqual(greedy.total_value, 100)
        self.assertEqual(optimal.total_value, 197)
        self.assertEqual(optimal.assignments, {"R1": ["G2"], "R2": ["G1"]})

    def test_dynamic_programming_respects_per_robot_capacity_and_unique_items(self):
        result = dynamic_programming_allocation(
            self.robots,
            {"R1": 0, "R2": 1},
            [{"id": "G1", "weight": 2}, {"id": "G2", "weight": 1}],
            {("R1", "G1"): 100, ("R2", "G1"): 90, ("R2", "G2"): 10},
        )

        self.assertEqual(result.assignments, {"R1": [], "R2": ["G2"]})
        self.assertEqual(result.total_weight, 1)

    def test_branch_and_bound_matches_dynamic_programming_on_small_instances(self):
        rng = random.Random(271828)
        for case in range(30):
            robots = ["R1", "R2", "R3"][: 1 + case % 3]
            capacities = {robot: rng.randint(1, 5) for robot in robots}
            items = [
                {"id": f"I{index}", "weight": rng.randint(1, 3)}
                for index in range(1 + case % 7)
            ]
            utilities = {
                (robot, item["id"]): rng.randint(1, 20)
                for robot in robots
                for item in items
                if rng.random() < 0.75
            }

            dp = dynamic_programming_allocation(robots, capacities, items, utilities)
            bnb = branch_and_bound_allocation(
                robots, capacities, items, utilities, node_limit=100_000
            )

            self.assertTrue(bnb.search_complete)
            self.assertEqual(bnb.total_value, dp.total_value)
            assigned = [item_id for loadout in bnb.assignments.values() for item_id in loadout]
            self.assertEqual(len(assigned), len(set(assigned)))
            for robot, loadout in bnb.assignments.items():
                weights = {item["id"]: item["weight"] for item in items}
                self.assertLessEqual(sum(weights[item_id] for item_id in loadout), capacities[robot])

    def test_branch_and_bound_reports_when_node_limit_stops_exact_search(self):
        result = branch_and_bound_allocation(
            self.robots, self.capacities, self.items, self.utilities, node_limit=1
        )

        self.assertFalse(result.search_complete)
        self.assertEqual(result.states_evaluated, 1)

    def test_world_can_select_branch_and_bound_for_equipment(self):
        world = World({
            "graph": {"A": []},
            "robots": [{"id": "R1", "role": "Engineer", "position": "A",
                        "energy": 5, "equipment_capacity": 1}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "A",
                            "reward": 10, "required_ability": "repair"}],
            "equipment_pool": [{"id": "repair-kit", "weight": 1, "grants": ["repair"]}],
        })

        world.allocate_equipment(strategy="branch_and_bound")

        self.assertEqual(world.robots[0].equipment, ["repair-kit"])
        self.assertTrue(world.equipment_metrics["search_complete"])

    def test_world_equips_robot_with_ability_needed_for_mission(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A", "energy": 4,
                "abilities": ["scan"], "equipment_capacity": 1,
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "B", "reward": 12,
                "required_ability": "repair",
            }],
            "equipment_pool": [{
                "id": "repair_kit", "weight": 1, "grants": ["repair"],
            }],
        })

        assignments = world.assign()

        self.assertEqual(world.robots[0].equipment, ["repair_kit"])
        self.assertIn("repair", world.robots[0].capabilities)
        self.assertEqual(assignments["R1"].id, "O1")


if __name__ == "__main__":
    unittest.main()
