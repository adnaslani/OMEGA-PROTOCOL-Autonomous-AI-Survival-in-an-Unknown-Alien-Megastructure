import unittest

from benchmarks.mission_scalability_benchmark import build_scenario


class MissionScalabilityBenchmarkTests(unittest.TestCase):
    def test_builder_creates_connected_map_with_requested_link_count(self):
        room_count = 24
        requested_edges = 57
        data = build_scenario(room_count, 2, 3, edge_count=requested_edges)
        graph = data["graph"]

        measured_edges = sum(len(edges) for edges in graph.values()) // 2
        reached = {"R000000"}
        frontier = ["R000000"]
        while frontier:
            room = frontier.pop()
            for edge in graph[room]:
                if edge["target"] not in reached:
                    reached.add(edge["target"])
                    frontier.append(edge["target"])

        self.assertEqual(len(graph), room_count)
        self.assertEqual(measured_edges, requested_edges)
        self.assertEqual(len(reached), room_count)

    def test_builder_defaults_to_minimum_connected_tree(self):
        data = build_scenario(10, 1, 1)

        self.assertEqual(sum(map(len, data["graph"].values())) // 2, 9)

    def test_builder_rejects_link_counts_that_cannot_form_requested_map(self):
        with self.assertRaisesRegex(ValueError, "edge_count"):
            build_scenario(10, 1, 1, edge_count=8)


if __name__ == "__main__":
    unittest.main()
