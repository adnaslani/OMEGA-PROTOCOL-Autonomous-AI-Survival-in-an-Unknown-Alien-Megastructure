import unittest

from src.omega import World
from src.resource_allocation import dynamic_programming_allocation, greedy_allocation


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
