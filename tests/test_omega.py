import unittest

from src.omega import World


def make_world(graph, robots=None, objectives=None):
    return World({
        "graph": graph,
        "robots": robots or [],
        "objectives": objectives or [],
    })


class NavigationTests(unittest.TestCase):
    def test_path_avoids_risky_shortcut(self):
        world = make_world({
            "A": [
                {"target": "B", "cost": 1, "risk": 1.0},
                {"target": "C", "cost": 2, "risk": 0.0},
            ],
            "B": [{"target": "D", "cost": 1, "risk": 0.0}],
            "C": [{"target": "D", "cost": 2, "risk": 0.0}],
            "D": [],
        })
        self.assertEqual(world.path("A", "D"), ["A", "C", "D"])

    def test_path_ignores_closed_and_unknown_links(self):
        world = make_world({
            "A": [
                {"target": "B", "open": False},
                {"target": "C", "known": False},
            ],
            "B": [],
            "C": [],
        })
        self.assertIsNone(world.path("A", "B"))
        self.assertIsNone(world.path("A", "C"))


class AssignmentAndSimulationTests(unittest.TestCase):
    def test_assignment_requires_ability_and_enough_energy(self):
        world = make_world(
            {"A": [{"target": "B", "energy": 3}], "B": []},
            robots=[
                {"id": "scout", "role": "Scout", "position": "A", "energy": 5, "abilities": ["scan"]},
                {"id": "carrier", "role": "Carrier", "position": "A", "energy": 2, "abilities": ["carry"]},
            ],
            objectives=[
                {"id": "artifact", "kind": "artifact", "location": "B", "reward": 10, "required_ability": "carry"},
                {"id": "scan", "kind": "scan", "location": "B", "reward": 5, "required_ability": "scan"},
            ],
        )
        assignments = world.assign()
        self.assertEqual(assignments["scout"].id, "scan")
        self.assertNotIn("carrier", assignments)

    def test_reaching_objective_consumes_energy_and_adds_score(self):
        world = make_world(
            {"A": [{"target": "B", "energy": 2}], "B": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 4, "abilities": ["scan"]}],
            objectives=[{"id": "O1", "kind": "scan", "location": "B", "reward": 7, "required_ability": "scan"}],
        )
        events = world.step()
        self.assertEqual(world.robots[0].position, "B")
        self.assertEqual(world.robots[0].energy, 2)
        self.assertEqual(world.score, 7)
        self.assertTrue(world.objectives[0].complete)
        self.assertTrue(any("completed" in event for event in events))


if __name__ == "__main__":
    unittest.main()
