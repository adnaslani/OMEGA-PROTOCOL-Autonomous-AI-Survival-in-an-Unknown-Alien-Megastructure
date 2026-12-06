import unittest

from src.mission_state_search import bounded_mission_search


class CombinedMissionStateSearchTests(unittest.TestCase):
    def setUp(self):
        self.scenario = {
            "graph": {
                room: [] for room in ["A", "B", "C", "D", "E", "F"]
            },
            "robots": [
                {"id": "R1", "position": "A", "energy": 4, "max_energy": 4,
                 "health": 3, "abilities": ["repair"]},
                {"id": "R2", "position": "D", "energy": 4, "max_energy": 4,
                 "health": 3, "abilities": ["scan"]},
            ],
            "objectives": [
                {"id": "O1", "location": "C", "required_ability": "repair"},
                {"id": "O2", "location": "E", "required_ability": "scan"},
            ],
            "hostiles": [{"id": "H1", "position": "F", "detection_range": 0}],
            "charging_rooms": ["A", "D"],
        }
        rooms = list(self.scenario["graph"])
        for index, room in enumerate(rooms):
            next_room = rooms[(index + 1) % len(rooms)]
            self.scenario["graph"][room].append({"target": next_room})
            self.scenario["graph"][next_room].append({"target": room})

    def test_search_completes_joint_mission_and_counts_pruning(self):
        result = bounded_mission_search(self.scenario, horizon=4)

        self.assertTrue(result.complete)
        self.assertTrue(result.search_complete)
        self.assertGreater(result.generated_joint_actions, result.unique_states)
        self.assertGreater(result.search_space_reduction_pct, 0)
        self.assertGreater(result.duplicate_states, 0)

    def test_search_limit_is_reported_separately_from_mission_outcome(self):
        result = bounded_mission_search(self.scenario, horizon=4, state_limit=1)

        self.assertFalse(result.complete)
        self.assertFalse(result.search_complete)


if __name__ == "__main__":
    unittest.main()
