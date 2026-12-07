import unittest

from benchmarks.navigation_benchmark import search_space_reduction_percent
from src.navigation import LifelongPlanningAStar, search
from src.omega import World


class Edge:
    def __init__(self, target, cost=1.0, risk=0.0, known=True, open=True):
        self.target = target
        self.cost = cost
        self.risk = risk
        self.known = known
        self.open = open


class SearchAlgorithmTests(unittest.TestCase):
    def test_bfs_chooses_fewest_edges_even_when_weighted_route_cost_is_higher(self):
        graph = {
            "S": [Edge("A", 1), Edge("G", 5)],
            "A": [Edge("G", 1)],
            "G": [],
        }

        breadth_first = search(graph, "S", "G", algorithm="bfs")
        dijkstra = search(graph, "S", "G", algorithm="dijkstra")

        self.assertEqual(breadth_first.path, ["S", "G"])
        self.assertEqual(breadth_first.total_cost, 5)
        self.assertEqual(dijkstra.path, ["S", "A", "G"])
        self.assertEqual(dijkstra.total_cost, 2)

    def test_dfs_returns_a_valid_depth_first_route_without_optimality_claim(self):
        graph = {
            "S": [Edge("A"), Edge("G")],
            "A": [Edge("C")],
            "C": [Edge("G")],
            "G": [],
        }

        result = search(graph, "S", "G", algorithm="dfs")

        self.assertEqual(result.path, ["S", "A", "C", "G"])
        self.assertEqual(result.total_cost, 3)

    def test_bfs_and_dfs_respect_unknown_closed_and_forbidden_edges(self):
        graph = {
            "S": [Edge("A", open=False), Edge("B", known=False), Edge("G")],
            "G": [Edge("S")],
            "A": [],
            "B": [],
        }
        for algorithm in ("bfs", "dfs"):
            result = search(
                graph, "S", "G", algorithm=algorithm,
                forbidden_edges={tuple(sorted(("S", "G")))},
            )
            self.assertIsNone(result.path)

    def test_lpa_star_reuses_state_after_dynamic_edge_closure(self):
        graph = {
            "A": [Edge("B"), Edge("C")],
            "B": [Edge("A"), Edge("D")],
            "C": [Edge("A"), Edge("D")],
            "D": [Edge("B"), Edge("C")],
        }
        planner = LifelongPlanningAStar(graph, "A", "D")
        original = planner.shortest_path()
        self.assertEqual(original.total_cost, 2)

        graph["A"][0].open = False
        graph["B"][0].open = False
        planner.update_graph(graph, {"A", "B"})
        updated = planner.shortest_path()
        dijkstra = search(graph, "A", "D", algorithm="dijkstra")

        self.assertEqual(updated.path, ["A", "C", "D"])
        self.assertEqual(updated.total_cost, dijkstra.total_cost)
        self.assertEqual(updated.algorithm, "lpa*")

    def test_lpa_star_recovers_when_a_closed_edge_reopens(self):
        graph = {
            "A": [Edge("B", open=False)],
            "B": [Edge("A", open=False)],
        }
        planner = LifelongPlanningAStar(graph, "A", "B")
        self.assertIsNone(planner.shortest_path().path)

        graph["A"][0].open = True
        graph["B"][0].open = True
        planner.update_graph(graph, {"A", "B"})
        self.assertEqual(planner.shortest_path().path, ["A", "B"])

    def test_lpa_star_drops_heuristic_when_a_cheaper_edge_is_discovered(self):
        graph = {
            "A": [Edge("B", 5), Edge("C", 3)],
            "B": [Edge("A", 5), Edge("C", 0.1, known=False)],
            "C": [Edge("A", 3), Edge("B", 0.1, known=False)],
        }
        coordinates = {"A": (0, 0), "B": (1, 0), "C": (0, 5)}
        planner = LifelongPlanningAStar(graph, "A", "B", coordinates=coordinates)
        self.assertEqual(planner.shortest_path().total_cost, 5)

        graph["B"][1].known = True
        graph["C"][1].known = True
        planner.update_graph(graph, {"B", "C"})
        updated = planner.shortest_path()
        reference = search(graph, "A", "B", algorithm="dijkstra")

        self.assertAlmostEqual(updated.total_cost, 3.1)
        self.assertEqual(updated.total_cost, reference.total_cost)

    def test_world_lpa_route_reuses_state_after_dynamic_event(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}, {"target": "C"}],
                "B": [{"target": "A"}, {"target": "D"}],
                "C": [{"target": "A"}, {"target": "D"}],
                "D": [{"target": "B"}, {"target": "C"}],
            },
            "robots": [],
            "objectives": [],
            "events": [{
                "id": "close-A-B", "turn": 1, "type": "close_edge",
                "source": "A", "target": "B",
            }],
        })
        original = world.find_path("A", "D", algorithm="lpa*")
        self.assertEqual(original.path, ["A", "B", "D"])

        world.turn = 1
        world._apply_dynamic_events()
        updated = world.find_path("A", "D", algorithm="lpa*")

        self.assertEqual(updated.path, ["A", "C", "D"])
        self.assertGreater(world.search_metrics["calls"], 1)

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
