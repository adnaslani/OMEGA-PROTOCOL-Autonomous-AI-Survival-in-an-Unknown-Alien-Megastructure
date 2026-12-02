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

    def test_robots_take_alternate_routes_to_avoid_same_room(self):
        world = make_world(
            {
                "A": [{"target": "C"}],
                "B": [{"target": "C"}, {"target": "D"}],
                "C": [{"target": "G"}, {"target": "H"}],
                "D": [{"target": "H"}],
                "G": [],
                "H": [],
            },
            robots=[
                {"id": "R1", "role": "Scout", "position": "A", "energy": 5, "abilities": ["alpha"]},
                {"id": "R2", "role": "Engineer", "position": "B", "energy": 5, "abilities": ["beta"]},
            ],
            objectives=[
                {"id": "O1", "kind": "scan", "location": "G", "reward": 10, "required_ability": "alpha"},
                {"id": "O2", "kind": "repair", "location": "H", "reward": 10, "required_ability": "beta"},
            ],
        )
        world.step()
        positions = [robot.position for robot in world.robots]
        self.assertEqual(positions, ["C", "D"])
        self.assertEqual(len(positions), len(set(positions)))
        self.assertEqual(world.coordination_metrics["rerouted_moves"], 1)
        self.assertEqual(world.coordination_metrics["prevented_conflicts"], 1)

    def test_opposing_edge_swap_is_blocked_safely(self):
        world = make_world(
            {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}],
            },
            robots=[
                {"id": "R1", "role": "Scout", "position": "A", "energy": 5, "abilities": ["alpha"]},
                {"id": "R2", "role": "Engineer", "position": "B", "energy": 5, "abilities": ["beta"]},
            ],
            objectives=[
                {"id": "O1", "kind": "scan", "location": "B", "reward": 10, "required_ability": "alpha"},
                {"id": "O2", "kind": "repair", "location": "A", "reward": 10, "required_ability": "beta"},
            ],
        )
        world.step()
        self.assertEqual([robot.position for robot in world.robots], ["A", "B"])
        self.assertEqual(world.coordination_metrics["prevented_conflicts"], 2)

    def test_objective_at_current_position_is_completed_without_moving(self):
        world = make_world(
            {"A": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 3, "abilities": ["scan"]}],
            objectives=[{"id": "O1", "kind": "scan", "location": "A", "reward": 4, "required_ability": "scan"}],
        )
        world.step()
        self.assertEqual(world.score, 4)
        self.assertTrue(world.objectives[0].complete)
        self.assertEqual(world.robots[0].position, "A")

    def test_idle_robot_yields_a_passage_blocking_another_route(self):
        world = make_world(
            {
                "C": [{"target": "D"}],
                "D": [{"target": "C"}, {"target": "B"}, {"target": "F"}],
                "B": [{"target": "D"}],
                "F": [{"target": "D"}],
            },
            robots=[
                {"id": "R1", "role": "Carrier", "position": "C", "energy": 5, "abilities": ["carry"]},
                {"id": "R2", "role": "Engineer", "position": "D", "energy": 5, "abilities": ["repair"]},
            ],
            objectives=[
                {"id": "O1", "kind": "artifact", "location": "F", "reward": 10, "required_ability": "carry"},
                {"id": "O2", "kind": "repair", "location": "D", "reward": 8, "required_ability": "repair", "complete": True},
            ],
        )
        world.step()
        self.assertEqual([robot.position for robot in world.robots], ["D", "B"])
        self.assertEqual(world.coordination_metrics["yield_moves"], 1)
        world.step()
        self.assertTrue(world.objectives[0].complete)
        self.assertEqual(world.score, 10)


if __name__ == "__main__":
    unittest.main()
