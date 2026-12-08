import unittest

from benchmarks.hybrid_controller_benchmark import PROFILES, simulate
from src.omega import World


def crossing_mission():
    return {
        "initially_known": ["A", "B", "C", "D"],
        "graph": {
            "A": [{"target": "B"}],
            "B": [{"target": "A"}, {"target": "C"}, {"target": "D"}],
            "C": [{"target": "B"}],
            "D": [{"target": "B"}],
        },
        "robots": [
            {"id": "R1", "role": "Scout", "position": "A", "energy": 12, "abilities": ["scan"]},
            {"id": "R2", "role": "Scout", "position": "C", "energy": 12, "abilities": ["scan"]},
        ],
        "objectives": [
            {"id": "O1", "kind": "scan", "location": "C", "reward": 5, "required_ability": "scan"},
            {"id": "O2", "kind": "scan", "location": "A", "reward": 5, "required_ability": "scan"},
        ],
    }


class HybridControllerBenchmarkTests(unittest.TestCase):
    def test_profiles_change_the_expected_controller_components(self):
        hybrid = World(crossing_mission(), **PROFILES["hybrid"])
        simple = World(crossing_mission(), **PROFILES["baseline"])
        self.assertEqual(hybrid.assignment_strategy, "optimal")
        self.assertTrue(hybrid.joint_search_enabled)
        self.assertEqual(hybrid.coordination_strategy, "cbs")
        self.assertEqual(simple.assignment_strategy, "greedy")
        self.assertFalse(simple.joint_search_enabled)
        self.assertEqual(simple.coordination_strategy, "prioritized")

    def test_simulation_reports_comparable_end_to_end_metrics(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                result = simulate(crossing_mission(), profile, max_turns=8)
                self.assertEqual(result["objectives_total"], 2)
                self.assertIn(result["mission_success"], {0, 1})
                self.assertGreaterEqual(result["elapsed_ms"], 0)
                self.assertGreaterEqual(result["actual_collisions"], 0)
                self.assertGreaterEqual(result["joint_expanded_states"], 0)

    def test_memory_run_includes_world_construction_and_reports_a_peak(self):
        result = simulate(crossing_mission(), "hybrid", max_turns=8, measure_memory=True)
        self.assertEqual(result["memory_measured"], 1)
        self.assertGreater(result["peak_python_memory_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
