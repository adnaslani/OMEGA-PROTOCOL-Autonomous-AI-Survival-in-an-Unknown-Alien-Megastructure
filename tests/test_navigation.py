import unittest

from benchmarks.navigation_benchmark import search_space_reduction_percent
from src.navigation import search
from src.omega import World


class Edge:
    def __init__(self, target, cost=1.0, risk=0.0, known=True, open=True):
        self.target = target
        self.cost = cost
        self.risk = risk
        self.known = known
        self.open = open


class SearchAlgorithmTests(unittest.TestCase):
    def test_search_space_reduction_percentage_allows_regressions(self):
        self.assertEqual(search_space_reduction_percent(100, 75), 25.0)
        self.assertEqual(search_space_reduction_percent(100, 120), -20.0)

    def test_astar_matches_dijkstra_and_expands_no_more_nodes(self):
        graph = {
            "A": [Edge("B", 1), Edge("C", 1)],
            "B": [Edge("A", 1), Edge("D", 1)],
            "C": [Edge("A", 1), Edge("D", 1)],
            "D": [Edge("B", 1), Edge("C", 1)],
        }
        coordinates = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)}
        dijkstra = search(graph, "A", "D", algorithm="dijkstra", coordinates=coordinates)
        astar = search(graph, "A", "D", algorithm="astar", coordinates=coordinates)
        self.assertEqual(astar.total_cost, dijkstra.total_cost)
        self.assertEqual(astar.path[0], "A")
        self.assertEqual(astar.path[-1], "D")
        self.assertLessEqual(astar.expanded_nodes, dijkstra.expanded_nodes)

    def test_astar_falls_back_to_zero_heuristic_for_incomplete_coordinates(self):
        graph = {"A": [Edge("B", 1)], "B": [Edge("C", 1)], "C": []}
        result = search(
            graph,
            "A",
            "C",
            algorithm="astar",
            coordinates={"A": (0, 0), "C": (2, 0)},
        )
        self.assertEqual(result.total_cost, 2)
        self.assertEqual(result.path, ["A", "B", "C"])

    def test_negative_risk_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            search({"A": []}, "A", "A", risk_weight=-1)

    def test_world_uses_measured_baseline_and_can_clear_astar_cache(self):
        world = World({
            "graph": {
                "A": [{"target": "B", "cost": 1}],
                "B": [],
            },
            "coordinates": {"A": [0, 0], "B": [1, 0]},
            "robots": [],
            "objectives": [],
        })
        self.assertEqual(world.find_path("A", "B").algorithm, "dijkstra")
        world.find_path("A", "B", algorithm="astar")
        self.assertIn(2.0, world._heuristic_scale_cache)
        world.invalidate_navigation_cache()
        self.assertFalse(world._heuristic_scale_cache)

    def test_scanning_new_low_cost_link_refreshes_astar_heuristic_cache(self):
        world = World({
            "graph": {
                "A": [
                    {"target": "B", "cost": 5, "energy": 1},
                    {"target": "C", "cost": 4.9, "energy": 1},
                ],
                "B": [{"target": "A", "cost": 5, "energy": 1}],
                "C": [
                    {"target": "A", "cost": 4.9, "energy": 1},
                    {"target": "B", "cost": 0.01, "energy": 1, "known": False},
                ],
            },
            "coordinates": {"A": [0, 0], "B": [1, 0], "C": [10, 0]},
            "robots": [{"id": "R1", "role": "Scout", "position": "C", "energy": 4, "abilities": ["scan"]}],
            "objectives": [],
            "initially_known_edges": [["A", "B"], ["A", "C"]],
        })

        original = world.find_path("A", "B", algorithm="astar")
        self.assertEqual(original.path, ["A", "B"])
        self.assertTrue(world._heuristic_scale_cache)

        world.scan("R1")
        updated = world.find_path("A", "B", algorithm="astar")

        self.assertEqual(updated.path, ["A", "C", "B"])
        self.assertAlmostEqual(updated.total_cost, 4.91)
        self.assertGreater(updated.total_cost, 0)


if __name__ == "__main__":
    unittest.main()
