import unittest

from src.multi_agent import conflict_based_search, prioritized_planning


class Edge:
    def __init__(self, target, known=True, open=True):
        self.target = target
        self.known = known
        self.open = open


def priority_trap_map():
    return {
        "A": [Edge("B"), Edge("C"), Edge("E"), Edge("F")],
        "B": [Edge("A"), Edge("E"), Edge("F")],
        "C": [Edge("A")],
        "D": [],
        "E": [Edge("A"), Edge("B")],
        "F": [Edge("A"), Edge("B")],
    }


def assert_conflict_free(test, paths):
    agents = sorted(paths)
    horizon = len(next(iter(paths.values())))
    for time in range(horizon):
        positions = [paths[agent][time] for agent in agents]
        test.assertEqual(len(positions), len(set(positions)))
        if time == 0:
            continue
        for index, first in enumerate(agents):
            for second in agents[index + 1:]:
                first_move = (paths[first][time - 1], paths[first][time])
                second_move = (paths[second][time - 1], paths[second][time])
                test.assertNotEqual(first_move, second_move[::-1])


class ConflictBasedSearchTests(unittest.TestCase):
    def test_cbs_improves_sum_of_costs_over_fixed_priority(self):
        graph = priority_trap_map()
        starts = {"A1": "F", "A2": "B"}
        goals = {"A1": "E", "A2": "A"}

        prioritized = prioritized_planning(
            graph, starts, goals, max_time=8, priority_order=["A1", "A2"]
        )
        cbs = conflict_based_search(graph, starts, goals, max_time=8)

        self.assertEqual(prioritized.status, "solved")
        self.assertEqual(prioritized.sum_of_costs, 4)
        self.assertEqual(cbs.status, "solved")
        self.assertEqual(cbs.sum_of_costs, 3)
        self.assertGreater(cbs.conflicts_detected, 0)
        assert_conflict_free(self, cbs.paths)

    def test_cbs_does_not_allow_opposite_edge_swaps(self):
        graph = {"A": [Edge("B")], "B": [Edge("A")]}
        result = conflict_based_search(
            graph,
            {"R1": "A", "R2": "B"},
            {"R1": "B", "R2": "A"},
            max_time=4,
            max_high_level_nodes=100,
        )
        self.assertEqual(result.status, "no_solution_within_horizon")
        self.assertIsNone(result.paths)
        self.assertGreater(result.low_level_states_expanded, 0)

    def test_horizon_and_high_level_limits_are_reported(self):
        graph = priority_trap_map()
        starts = {"A1": "F", "A2": "B"}
        goals = {"A1": "E", "A2": "A"}
        too_short = conflict_based_search(graph, starts, goals, max_time=1)
        self.assertEqual(too_short.status, "no_solution_within_horizon")

        limited = conflict_based_search(
            graph, starts, goals, max_time=8, max_high_level_nodes=1
        )
        self.assertEqual(limited.status, "high_level_limit")


if __name__ == "__main__":
    unittest.main()
