import json
import unittest
from types import SimpleNamespace

from benchmarks.mission_strategy_benchmark import mission_failure_analysis


class MissionStrategyBenchmarkTests(unittest.TestCase):
    def test_failure_analysis_distinguishes_turn_limit_and_impossible_objectives(self):
        world = SimpleNamespace(
            objectives=[
                SimpleNamespace(id="O1", complete=False),
                SimpleNamespace(id="O2", complete=False),
                SimpleNamespace(id="O3", complete=True),
            ],
            objective_diagnostics={
                "O1": {"status": "assigned", "reason": "assigned to R1"},
                "O2": {"status": "impossible", "reason": "no safe route exists"},
            },
            turn=30,
            mission_success=False,
            mission_finished=False,
            robots=[],
            extraction_points=[],
        )

        result = mission_failure_analysis(world, max_turns=30)

        self.assertEqual(result["mission_finish_reason"], "turn limit reached with unfinished objectives")
        self.assertEqual(result["objectives_impossible"], 1)
        self.assertEqual(result["objectives_assigned_unfinished"], 1)
        self.assertEqual(
            json.loads(result["objective_failure_reasons"]),
            {
                "no safe route exists": 1,
                "turn limit reached while objective was assigned": 1,
            },
        )

    def test_failure_analysis_names_an_impossible_objective_mission_end(self):
        world = SimpleNamespace(
            objectives=[SimpleNamespace(id="O1", complete=False)],
            objective_diagnostics={"O1": {"status": "impossible", "reason": "no safe route"}},
            turn=4,
            mission_success=False,
            mission_finished=True,
            robots=[],
            extraction_points=[],
        )

        result = mission_failure_analysis(world, max_turns=30)

        self.assertEqual(
            result["mission_finish_reason"],
            "mission ended after diagnosing impossible objectives",
        )


if __name__ == "__main__":
    unittest.main()
