import unittest

from src.joint_mission_planning import _forecast_events, search_joint_mission
from src.omega import Edge, Objective, Robot, World
from benchmarks.mission_scalability_benchmark import build_extreme_load_scenario


class JointMissionPlanningTests(unittest.TestCase):
    @staticmethod
    def _moving_team_world(robot_count):
        data = build_extreme_load_scenario(
            100,
            robot_count=robot_count,
            objective_count=robot_count * 2,
            moving_robots=False,
        )
        for index, robot in enumerate(data["robots"]):
            robot["position"] = f"R{(index % 20) * 5 + 1:06d}"
        return World(data)

    def test_live_joint_search_plans_all_eight_supported_robots(self):
        world = self._moving_team_world(8)

        world.step()

        self.assertEqual(world.joint_state_metrics["robots_planned"], 8)
        self.assertEqual(world.joint_state_metrics["robot_limit_fallbacks"], 0)
        self.assertGreater(world.joint_state_metrics["expanded_states"], 0)

    def test_ninth_robot_uses_joint_and_cbs_fallbacks(self):
        world = self._moving_team_world(9)

        world.step()

        self.assertEqual(world.joint_state_metrics["robots_planned"], 8)
        self.assertEqual(world.joint_state_metrics["robot_limit_fallbacks"], 1)
        self.assertEqual(world.coordination_metrics["cbs_fallbacks"], 1)
        self.assertEqual(world.coordination_metrics["cbs_calls"], 0)

    def test_robot_without_assigned_goal_keeps_well_formed_wait_action(self):
        result = search_joint_mission(
            graph={"A": [Edge("B")], "B": [Edge("A")]},
            robots=[Robot("R1", "Scout", "A", 5)],
            objectives=[],
            hostiles=[],
            targets={},
            objective_assignments={},
            chargers={},
            known_rooms={"A", "B"},
            horizon=2,
        )

        self.assertEqual(result.first_moves, {})
        self.assertGreater(result.generated_joint_actions, 0)

    def test_future_resource_hazard_and_communication_events_are_forecast(self):
        graph = {"A": [Edge("B")], "B": [Edge("A")]}
        forecast = _forecast_events(
            graph,
            {"B": 4},
            ("B",),
            [
                {"id": "reactor", "turn": 2, "type": "reactor_shutdown", "room": "B"},
                {"id": "hazard", "turn": 2, "type": "hazard_appearance", "room": "A", "risk": 3},
                {"id": "comms", "turn": 2, "type": "communication_loss", "robot_ids": ["R1"], "duration": 1},
            ],
            current_turn=1,
            horizon=3,
            applied_ids=set(),
            robot_ids=("R1",),
            communication_connected={"R1": True},
            communication_restore_turns={},
        )

        self.assertNotIn("B", forecast[1]["chargers"])
        self.assertEqual(forecast[1]["graph"]["A"][0].risk, 3)
        self.assertEqual(forecast[1]["communication"], (False,))
        self.assertEqual(forecast[2]["communication"], (True,))

    def test_joint_state_tracks_artifact_carrier_and_delivery_leg(self):
        graph = {
            "A": [Edge("B")],
            "B": [Edge("A"), Edge("C")],
            "C": [Edge("B")],
        }
        robot = Robot("R1", "Carrier", "A", 5, abilities=["carry"], cargo_capacity=2)
        objective = Objective(
            "O1", "artifact", "B", 10, required_ability="carry", cargo_weight=1
        )

        result = search_joint_mission(
            graph=graph,
            robots=[robot],
            objectives=[objective],
            hostiles=[],
            targets={"R1": "B"},
            objective_assignments={"R1": "O1"},
            chargers={},
            known_rooms={"A", "B", "C"},
            extraction_points=("C",),
            horizon=3,
        )

        self.assertEqual(result.first_moves, {"R1": "B"})
        self.assertGreater(result.generated_joint_actions, 0)

    def test_goal_distance_cache_respects_directed_edges(self):
        graph = {
            "A": [Edge("B"), Edge("C")],
            "B": [Edge("D")],
            "C": [],
            "D": [],
        }
        result = search_joint_mission(
            graph=graph,
            robots=[Robot("R1", "Scout", "A", 5)],
            objectives=[Objective("O1", "repair", "D", 10)],
            hostiles=[],
            targets={"R1": "D"},
            objective_assignments={"R1": "O1"},
            chargers={},
            known_rooms=set(graph),
            horizon=1,
        )

        self.assertEqual(result.first_moves, {"R1": "B"})

    def test_action_budget_stops_search_and_reports_partial_measurement(self):
        graph = {
            "A": [Edge("B"), Edge("C")],
            "B": [Edge("A"), Edge("C")],
            "C": [Edge("A"), Edge("B")],
        }
        robots = [Robot("R1", "Scout", "A", 5), Robot("R2", "Scout", "B", 5)]

        result = search_joint_mission(
            graph=graph,
            robots=robots,
            objectives=[],
            hostiles=[],
            targets={"R1": "C", "R2": "C"},
            objective_assignments={},
            chargers={},
            known_rooms={"A", "B", "C"},
            horizon=3,
            joint_action_limit=1,
        )

        self.assertTrue(result.action_limit_hit)
        self.assertFalse(result.search_complete)
        self.assertEqual(result.generated_joint_actions, 1)
        self.assertGreaterEqual(result.search_space_reduction_pct, 0)
        self.assertEqual(result.robots_planned, 2)

    def test_production_search_runs_on_maps_larger_than_previous_cutoff(self):
        room_count = 600
        graph = {str(index): [] for index in range(room_count)}
        for index in range(room_count - 1):
            graph[str(index)].append({"target": str(index + 1)})
            graph[str(index + 1)].append({"target": str(index)})
        world = World({
            "graph": graph,
            "robots": [{"id": "R1", "role": "Scout", "position": "0", "energy": 8}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "3", "reward": 5}],
        })

        world.step()

        self.assertEqual(world.joint_state_metrics["calls"], 1)
        self.assertEqual(world.joint_state_metrics["large_map_fallbacks"], 0)
        self.assertGreater(world.joint_state_metrics["raw_joint_actions"], 0)
        self.assertGreaterEqual(world.joint_state_metrics["search_space_reduction_pct"], 0)

    def test_known_future_corridor_closure_changes_joint_plan(self):
        graph = {
            "A": [Edge("B"), Edge("D")],
            "B": [Edge("A"), Edge("C")],
            "C": [Edge("B"), Edge("D")],
            "D": [Edge("A"), Edge("C")],
        }
        result = search_joint_mission(
            graph=graph,
            robots=[Robot("R1", "Scout", "A", 10)],
            objectives=[Objective("O1", "repair", "C", 10)],
            hostiles=[],
            targets={"R1": "C"},
            objective_assignments={"R1": "O1"},
            chargers={},
            known_rooms=set(graph),
            future_events=[{
                "id": "close-shortcut", "turn": 2, "type": "close_edge",
                "source": "B", "target": "C",
            }],
            current_turn=1,
            horizon=3,
        )

        self.assertEqual(result.first_moves["R1"], "D")



if __name__ == "__main__":
    unittest.main()
