import unittest

from src.omega import World


def mission(*, block_exit=False, extraction=True):
    data = {
        "initially_known": ["A", "B", "C"],
        "graph": {
            "A": [{"target": "B"}],
            "B": [{"target": "A"}, {"target": "C"}],
            "C": [{"target": "B"}],
        },
        "robots": [{
            "id": "R1", "role": "Engineer", "position": "A", "energy": 20,
            "max_energy": 20, "abilities": ["repair"],
        }],
        "objectives": [{
            "id": "O1", "kind": "repair", "location": "C", "reward": 5,
            "required_ability": "repair",
        }],
    }
    if extraction:
        data["extraction_points"] = ["A"]
    if block_exit:
        data["events"] = [{
            "id": "close-exit", "turn": 3, "type": "block_extraction", "room": "A",
        }]
    return data


class RobotExtractionTests(unittest.TestCase):
    def test_success_requires_objectives_and_survivors_to_reach_extraction(self):
        world = World(mission())
        first_log = world.step()
        self.assertFalse(world.objectives[0].complete)
        self.assertFalse(world.mission_success)

        second_log = world.step()
        self.assertTrue(world.objectives[0].complete)
        self.assertFalse(world.mission_finished)
        self.assertFalse(world.robots[0].extracted)

        all_logs = first_log + second_log
        while not world.mission_finished and world.turn < 8:
            all_logs.extend(world.step())

        self.assertTrue(world.mission_finished)
        self.assertTrue(world.mission_success)
        self.assertTrue(world.robots[0].extracted)
        self.assertEqual(world.robots[0].status, "extracted")
        self.assertIn("EXTRACTION R1: evacuated at A", all_logs)
        extracted_room = world.robots[0].position
        extracted_energy = world.robots[0].energy
        world.step()
        self.assertEqual(world.robots[0].position, extracted_room)
        self.assertEqual(world.robots[0].energy, extracted_energy)

    def test_blocked_extraction_prevents_success_and_reports_no_safe_route(self):
        world = World(mission(block_exit=True))
        all_logs = []
        for _ in range(6):
            all_logs.extend(world.step())
            if world.mission_finished:
                break

        self.assertTrue(world.objectives[0].complete)
        self.assertFalse(world.robots[0].extracted)
        self.assertFalse(world.mission_success)
        self.assertIn(
            "EXTRACTION R1: no known safe route to an open extraction point",
            all_logs,
        )

    def test_scenarios_without_extraction_keep_their_existing_completion_rule(self):
        world = World(mission(extraction=False))
        for _ in range(4):
            world.step()
            if world.mission_finished:
                break

        self.assertTrue(world.objectives[0].complete)
        self.assertTrue(world.mission_finished)
        self.assertTrue(world.mission_success)
        self.assertFalse(world.robots[0].extracted)

    def test_robot_keeps_enough_energy_to_return_after_an_objective(self):
        data = mission()
        data["robots"][0]["energy"] = 3
        data["robots"][0]["max_energy"] = 3
        world = World(data)

        events = world.step()

        self.assertEqual(world.robots[0].position, "A")
        self.assertFalse(world.objectives[0].complete)
        self.assertTrue(any("round trip needs 4 energy" in event for event in events))


if __name__ == "__main__":
    unittest.main()
