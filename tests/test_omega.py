import unittest
from pathlib import Path

from src.omega import Hostile, World
from src.adversarial_planning import minimax_hostile_response
from src.joint_mission_planning import search_joint_mission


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
    def test_offline_robots_plan_locally_then_reconcile_conflicting_routes(self):
        world = World({
            "initially_known": ["A", "B", "C", "D"],
            "initially_known_edges": [["A", "B"], ["B", "C"], ["B", "D"], ["D", "C"]],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}, {"target": "D"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "B"}, {"target": "C"}],
            },
            "robots": [
                {"id": "R1", "role": "Engineer", "position": "A", "energy": 10,
                 "abilities": ["repair"]},
                {"id": "R2", "role": "Scout", "position": "C", "energy": 10,
                 "abilities": ["scan"]},
            ],
            "objectives": [
                {"id": "O1", "kind": "repair", "location": "C", "reward": 8,
                 "required_ability": "repair"},
                {"id": "O2", "kind": "scan", "location": "A", "reward": 8,
                 "required_ability": "scan"},
            ],
            "events": [{
                "id": "blackout", "turn": 1, "type": "communication_loss",
                "robot_ids": ["R1", "R2"], "duration": 2,
            }],
        })
        first_turn = world.step()

        self.assertEqual([robot.position for robot in world.robots], ["B", "C"])
        self.assertEqual(world.communication_metrics["local_route_plans"], 2)
        self.assertEqual(world.communication_metrics["local_safety_waits"], 1)
        self.assertEqual(world.coordination_metrics["cbs_calls"], 0)
        self.assertTrue(any("local safety wait at B" in event for event in first_turn))

        second_turn = world.step()
        self.assertEqual([robot.position for robot in world.robots], ["B", "C"])
        self.assertEqual(world.communication_metrics["local_safety_waits"], 3)
        self.assertEqual(world.coordination_metrics["cbs_calls"], 0)

        world.step()

        self.assertTrue(all(world.communication_connected.values()))
        self.assertEqual(world.communication_metrics["assignment_reconciliations"], 2)
        self.assertEqual(world.coordination_metrics["cbs_calls"], 1)
        self.assertNotEqual([robot.position for robot in world.robots], ["B", "C"])

    def test_cbs_route_energy_counts_moves_but_not_waits(self):
        world = make_world({
            "A": [{"target": "B", "energy": 2}],
            "B": [],
            "C": [],
        })

        self.assertEqual(world._path_energy(["A", "A", "B"]), 2)
        self.assertIsNone(world._path_energy(["A", "C"]))

    def test_live_joint_search_avoids_a_shared_destination(self):
        world = make_world(
            {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            robots=[
                {"id": "R1", "role": "Scout", "position": "A", "energy": 5},
                {"id": "R2", "role": "Scout", "position": "C", "energy": 5},
            ],
            objectives=[],
        )

        result = search_joint_mission(
            graph=world.graph,
            robots=world.robots,
            objectives=world.objectives,
            hostiles=world.hostiles,
            targets={"R1": "B", "R2": "B"},
            objective_assignments={},
            chargers=world.charging_stations,
            known_rooms=world.discovered,
            horizon=2,
            beam_width=16,
            state_limit=64,
        )

        self.assertGreater(result.expanded_states, 0)
        self.assertGreater(result.generated_joint_actions, 0)
        self.assertFalse(
            result.first_moves.get("R1") == "B"
            and result.first_moves.get("R2") == "B"
        )

    def test_production_step_records_live_joint_state_search(self):
        world = make_world(
            {"A": [{"target": "B"}], "B": []},
            robots=[{"id": "R1", "role": "Engineer", "position": "A", "energy": 3}],
            objectives=[{"id": "O1", "kind": "repair", "location": "B", "reward": 5}],
        )

        world.step()

        self.assertEqual(world.joint_state_metrics["calls"], 1)
        self.assertGreater(world.joint_state_metrics["expanded_states"], 0)
        self.assertGreater(world.joint_state_metrics["generated_joint_actions"], 0)
        self.assertEqual(
            world.joint_state_metrics["raw_joint_actions"],
            world.joint_state_metrics["generated_joint_actions"],
        )
        self.assertGreaterEqual(world.joint_state_metrics["search_space_reduction_pct"], 0)

    def test_energy_cache_restores_battery_and_leaves_excess_in_room(self):
        world = World({
            "graph": {"A": [{"target": "B", "energy": 1}], "B": []},
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 2, "max_energy": 5}],
            "objectives": [],
            "resources": [{"id": "cell-1", "kind": "energy", "room": "B", "amount": 5}],
        })

        events = world.step()

        self.assertEqual(world.robots[0].position, "B")
        self.assertEqual(world.robots[0].energy, 5)
        self.assertEqual(world.energy_recovered, 4)
        self.assertEqual(world.resources[0].amount, 1)
        self.assertFalse(world.resources[0].collected)
        self.assertTrue(any("recovered +4 energy" in event for event in events))

    def test_hidden_equipment_cache_is_revealed_recovered_and_enables_objective(self):
        world = World({
            "initially_known": ["A"],
            "initially_known_edges": [],
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A", "energy": 5,
                "abilities": ["scan"], "cargo_capacity": 1, "equipment_capacity": 1,
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "B", "reward": 12,
                "required_ability": "repair",
            }],
            "resources": [{
                "id": "kit-cache", "kind": "equipment", "room": "B",
                "item": {"id": "repair-kit", "weight": 1, "grants": ["repair"]},
            }],
        })

        first_turn = world.step()

        self.assertTrue(world.resources[0].known)
        self.assertTrue(world.resources[0].collected)
        self.assertIn("repair", world.robots[0].capabilities)
        self.assertEqual(world.resource_metrics["equipment_recovered"], 1)
        self.assertEqual(world.equipment_metrics["assigned_items"], 1)
        self.assertEqual(world.robots[0].position, "B")
        self.assertFalse(world.objectives[0].complete)
        self.assertTrue(any("discovered equipment cache kit-cache" in event for event in first_turn))

        world.step()

        self.assertTrue(world.objectives[0].complete)

    def test_equipment_cache_is_not_targeted_without_courier_capacity(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": []},
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 5, "equipment_capacity": 1, "cargo_capacity": 0}],
            "objectives": [],
            "resources": [{
                "id": "kit-cache", "kind": "equipment", "room": "B",
                "item": {"id": "repair-kit", "weight": 1, "grants": ["repair"]},
            }],
        })

        world.step()

        self.assertEqual(world.robots[0].position, "A")
        self.assertFalse(world.resources[0].collected)
        self.assertEqual(world.equipment_pool, [])

    def test_robot_travels_to_room_before_executing_recommended_permanent_action(self):
        world = World({
            "initially_known": ["A", "B", "C"],
            "initially_known_edges": [["A", "B"], ["B", "C"]],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C", "open": False}],
                "C": [{"target": "B", "open": False}],
            },
            "robots": [{"id": "R1", "role": "Engineer", "position": "A", "energy": 10, "abilities": ["hack", "repair"]}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "C", "reward": 20, "required_ability": "repair"}],
            "irreversible_actions": [{
                "id": "OPEN_BC", "choice_group": "route", "room": "B",
                "required_ability": "hack", "energy_cost": 1, "open_edges": [["B", "C"]],
            }],
        })

        first_turn = world.step()
        self.assertEqual(world.robots[0].position, "B")
        self.assertFalse(world.edge("B", "C").open)
        self.assertTrue(any("reach room B before execution" in event for event in first_turn))

        second_turn = world.step()
        self.assertTrue(world.edge("B", "C").open)
        self.assertEqual(world.irreversible_metrics["executed"], 1)
        self.assertTrue(any("DECISION OPEN_BC: executed" in event for event in second_turn))

    def test_permanent_action_route_reserves_energy_for_action_cost(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{"id": "R1", "role": "Engineer", "position": "A", "energy": 1, "abilities": ["hack"]}],
            "objectives": [],
            "irreversible_actions": [{
                "id": "OPEN_B", "choice_group": "route", "room": "B",
                "required_ability": "hack", "energy_cost": 1, "reward": 100,
                "open_edges": [["A", "B"]],
            }],
        })

        events = world.step()

        self.assertEqual(world.robots[0].position, "A")
        self.assertEqual(world.irreversible_metrics["executed"], 0)
        self.assertTrue(world.edge("A", "B").open)
        self.assertFalse(any("assigned to reach room B" in event for event in events))

    def test_exploration_strategy_defaults_to_information_gain(self):
        world = World({"graph": {"A": []}, "robots": [], "objectives": []})
        self.assertEqual(world.exploration_strategy, "information_gain")

    def test_exploration_strategy_rejects_unknown_policy(self):
        with self.assertRaisesRegex(ValueError, "exploration_strategy"):
            World(
                {"graph": {"A": []}, "robots": [], "objectives": []},
                exploration_strategy="random",
            )

    def test_nearest_and_information_gain_choose_different_frontiers(self):
        scenario = {
            "initially_known": ["A", "B"],
            "initially_known_edges": [["A", "B"]],
            "graph": {
                "A": [
                    {"target": "B", "cost": 1},
                    {"target": "C", "known": False},
                ],
                "B": [
                    {"target": "A", "cost": 1},
                    {"target": "D", "known": False},
                    {"target": "E", "known": False},
                ],
                "C": [{"target": "A", "known": False}],
                "D": [{"target": "B", "known": False}],
                "E": [{"target": "B", "known": False}],
            },
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A",
                "energy": 10, "abilities": ["scan"],
            }],
            "objectives": [],
        }
        informed = World(scenario)
        nearest = World(scenario, exploration_strategy="nearest")

        self.assertEqual(informed._frontier_target(informed.robots[0]), ("B", 2))
        self.assertEqual(nearest._frontier_target(nearest.robots[0]), ("A", 1))

    def test_scenario_rejects_connections_to_unknown_rooms(self):
        with self.assertRaisesRegex(ValueError, "unknown room"):
            make_world(
                {"A": [{"target": "missing"}]},
                robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 1}],
            )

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

    def test_assignment_reports_feasibility_pruning_separately_from_state_space(self):
        world = make_world(
            {"A": [{"target": "B"}], "B": [], "C": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 3,
                     "abilities": ["scan"]}],
            objectives=[
                {"id": "O1", "kind": "scan", "location": "B", "reward": 5,
                 "required_ability": "scan"},
                {"id": "O2", "kind": "repair", "location": "C", "reward": 5,
                 "required_ability": "repair"},
            ],
        )

        world.assign()

        self.assertEqual(world.assignment_metrics["possible_pairs"], 2)
        self.assertEqual(world.assignment_metrics["candidate_pairs"], 1)
        self.assertEqual(world.assignment_metrics["candidate_pruning_pct"], 50)

    def test_few_objective_assignment_stops_search_near_targets_on_large_map(self):
        room_count = 6001
        graph = {str(index): [] for index in range(room_count)}
        for index in range(room_count - 1):
            graph[str(index)].append({"target": str(index + 1)})
            graph[str(index + 1)].append({"target": str(index)})
        world = World({
            "graph": graph,
            "robots": [{"id": "R1", "role": "Scout", "position": "0", "energy": 10,
                        "abilities": ["repair"]}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "3", "reward": 8,
                            "required_ability": "repair"}],
        })

        assignments = world.assign()

        self.assertEqual(assignments["R1"].id, "O1")
        self.assertLess(world.search_metrics["expanded_nodes"], room_count)

    def test_reaching_objective_consumes_energy_and_adds_score(self):
        world = make_world(
            {"A": [{"target": "B", "energy": 2}], "B": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 4, "abilities": ["scan"]}],
            objectives=[{"id": "O1", "kind": "scan", "location": "B", "reward": 7, "required_ability": "scan"}],
        )
        events = world.step()
        self.assertEqual(world.robots[0].position, "B")
        self.assertEqual(world.robots[0].energy, 2)
        self.assertEqual(world.mission_rewards, 7)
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
        self.assertEqual(world.coordination_metrics["actual_collisions"], 0)
        self.assertEqual(world.coordination_metrics["cbs_calls"], 1)
        self.assertEqual(world.coordination_metrics["cbs_solved"], 1)

    def test_dynamic_events_cover_collapse_hazard_reactor_reveal_and_hostile_change(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "initially_known": ["A"],
            "initially_known_edges": [],
            "robots": [],
            "objectives": [],
            "charging_stations": [{"room": "B", "rate": 4}],
            "hostiles": [{"id": "H1", "position": "A"}],
            "events": [
                {"id": "collapse", "turn": 1, "type": "corridor_collapse", "source": "A", "target": "B"},
                {"id": "hazard", "turn": 1, "type": "hazard_appearance", "room": "A", "risk": 2},
                {"id": "reactor", "turn": 1, "type": "reactor_shutdown", "room": "B"},
                {"id": "reveal", "turn": 1, "type": "reveal_room", "room": "B"},
                {"id": "behavior", "turn": 1, "type": "hostile_behavior_change", "hostile_id": "H1", "strategy": "probabilistic", "pursuit_probability": 0.3},
            ],
        })

        world.step()

        self.assertTrue(world.edge("A", "B").collapsed)
        self.assertFalse(world.edge("A", "B").open)
        self.assertEqual(world.room_hazards["A"], 2)
        self.assertNotIn("B", world.charging_stations)
        self.assertIn("B", world.discovered)
        self.assertEqual(world.hostiles[0].strategy, "probabilistic")
        self.assertEqual(world.event_metrics["corridors_collapsed"], 1)
        self.assertEqual(world.event_metrics["hazards_added"], 1)
        self.assertEqual(world.event_metrics["reactors_shutdown"], 1)
        self.assertEqual(world.event_metrics["rooms_revealed"], 1)

        world.dynamic_events.append({
            "id": "reopen", "turn": 2, "type": "open_edge", "source": "A", "target": "B"
        })
        with self.assertRaisesRegex(ValueError, "collapsed corridor"):
            world.step()

    def test_blocked_extraction_reassigns_collected_artifact(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}, {"target": "C"}],
                "B": [{"target": "A"}],
                "C": [{"target": "A"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 5}],
            "objectives": [{"id": "O1", "kind": "artifact", "location": "A", "reward": 5, "collected": True, "carrier_id": "R1", "delivery_location": "B"}],
            "extraction_points": ["B", "C"],
            "events": [{"id": "block-B", "turn": 1, "type": "block_extraction", "room": "B"}],
        })
        world.turn = 1

        world._apply_dynamic_events()

        self.assertEqual(world._objective_target(world.objectives[0]), "C")
        self.assertEqual(world.objectives[0].delivery_location, "C")
        self.assertEqual(world.event_metrics["routes_invalidated"], 1)

    def test_probabilistic_hostile_learns_from_observed_robot_approach(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "C"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "D", "energy": 5, "abilities": ["scan"]}],
            "objectives": [{"id": "O1", "kind": "scan", "location": "C", "reward": 5, "required_ability": "scan"}],
            "hostiles": [{"id": "H1", "position": "A", "strategy": "probabilistic", "pursuit_probability": 0.5, "detection_range": 3}],
        })

        world.robots[0].position = "C"
        events = []
        world._observe_hostile_learning({"R1": "D"}, {"H1": "A"}, events)

        hostile = world.hostiles[0]
        self.assertGreater(hostile.observed_approaches, 0)
        self.assertGreater(world._learned_pursuit_probability(hostile), 0.5)
        self.assertEqual(world.hostile_metrics["learned_observations"], hostile.observed_approaches + hostile.observed_retreats)
        self.assertTrue(any("learned from" in event for event in events))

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
        self.assertEqual(world.coordination_metrics["actual_collisions"], 0)

    def test_objective_at_current_position_is_completed_without_moving(self):
        world = make_world(
            {"A": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 3, "abilities": ["scan"]}],
            objectives=[{"id": "O1", "kind": "scan", "location": "A", "reward": 4, "required_ability": "scan"}],
        )
        world.step()
        self.assertEqual(world.mission_rewards, 4)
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
        self.assertEqual(world.mission_rewards, 10)

    def test_scan_reveals_only_adjacent_unknown_links_and_costs_energy(self):
        world = World({
            "initially_known": ["A"],
            "initially_known_edges": [],
            "scan_energy": 1,
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 4, "abilities": ["scan"]}],
            "objectives": [],
        })
        discoveries = world.scan("R1")
        self.assertTrue(discoveries)
        self.assertEqual(world.discovered, {"A", "B"})
        self.assertTrue(world.graph["A"][0].known)
        self.assertFalse(world.graph["B"][1].known)
        self.assertEqual(world.robots[0].energy, 3)
        self.assertEqual(world.energy_consumed, 1)

    def test_sensor_range_reveals_rooms_and_links_only_inside_hop_radius(self):
        world = World({
            "initially_known": ["A"],
            "initially_known_edges": [],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "C"}],
            },
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A", "energy": 3,
                "abilities": ["scan"], "sensor_range": 2,
            }],
            "objectives": [],
        })

        events = world.scan("R1")

        self.assertEqual(world.discovered, {"A", "B", "C"})
        self.assertTrue(world.edge("B", "C").known)
        self.assertFalse(world.edge("C", "D").known)
        self.assertEqual(world.robots[0].energy, 2)
        self.assertTrue(any("discovered room C" in event for event in events))

    def test_disconnected_robot_keeps_private_map_until_reconnection(self):
        world = World({
            "initially_known": ["A"],
            "initially_known_edges": [],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            "robots": [{
                "id": "R1", "role": "Scout", "position": "A", "energy": 5,
                "abilities": ["scan"],
            }, {
                "id": "R2", "role": "Engineer", "position": "C", "energy": 5,
                "abilities": ["repair"],
            }],
            "objectives": [],
            "events": [{
                "id": "blackout", "turn": 1, "type": "communication_loss",
                "robot_ids": ["R1"], "duration": 1,
            }],
        })

        first_turn = world.step()

        self.assertFalse(world.communication_connected["R1"])
        self.assertIn("B", world.robot_discovered["R1"])
        self.assertNotIn("B", world.discovered)
        self.assertNotIn("B", world.robot_discovered["R2"])
        self.assertNotIn(("A", "B"), world.robot_known_edges["R2"])
        self.assertFalse(world.edge("A", "B").known)
        self.assertTrue(any("locally discovered room B" in event for event in first_turn))

        second_turn = world.step()

        self.assertTrue(world.communication_connected["R1"])
        self.assertIn("B", world.discovered)
        self.assertIn("B", world.robot_discovered["R2"])
        self.assertIn(("A", "B"), world.robot_known_edges["R2"])
        self.assertTrue(world.edge("A", "B").known)
        self.assertEqual(world.communication_metrics["map_reconciliations"], 1)
        self.assertEqual(world.communication_metrics["rooms_shared_after_outage"], 1)
        self.assertEqual(world.communication_metrics["links_shared_after_outage"], 1)
        self.assertTrue(any("merged local map (+1 rooms, +1 links)" in event for event in second_turn))

    def test_movement_speed_crosses_multiple_corridors_per_turn(self):
        world = World({
            "initially_known": ["A", "B", "C", "D"],
            "initially_known_edges": [["A", "B"], ["B", "C"], ["C", "D"]],
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "C"}],
            },
            "robots": [{
                "id": "R1", "role": "Engineer", "position": "A", "energy": 5,
                "abilities": ["repair"], "movement_speed": 2,
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "D", "reward": 5,
                "required_ability": "repair",
            }],
        })

        events = world.step()

        self.assertEqual(world.robots[0].position, "C")
        self.assertEqual(world.robots[0].energy, 3)
        self.assertTrue(any("R1 -> B" in event for event in events))
        self.assertTrue(any("R1 -> C" in event for event in events))
        self.assertFalse(world.objectives[0].complete)

        world.step()

        self.assertEqual(world.robots[0].position, "D")
        self.assertTrue(world.objectives[0].complete)

    def test_zero_reliability_causes_repeatable_movement_failure(self):
        scenario = {
            "seed": 71,
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{
                "id": "R1", "role": "Engineer", "position": "A", "energy": 3,
                "abilities": ["repair"], "reliability": 0,
            }],
            "objectives": [{
                "id": "O1", "kind": "repair", "location": "B", "reward": 5,
                "required_ability": "repair",
            }],
        }
        first = World(scenario)
        second = World(scenario)

        first_events = first.step()
        second_events = second.step()

        self.assertEqual(first.robots[0].position, "A")
        self.assertEqual(second.robots[0].position, "A")
        self.assertEqual(first.reliability_metrics, second.reliability_metrics)
        self.assertEqual(first.reliability_metrics["failures"], 1)
        self.assertTrue(any("movement failed (reliability 0%)" in event for event in first_events))
        self.assertEqual(first_events, second_events)

    def test_scan_preserves_energy_needed_to_return_to_charger(self):
        world = World({
            "graph": {
                "A": [{"target": "B", "energy": 1}],
                "B": [
                    {"target": "A", "energy": 1},
                    {"target": "C", "energy": 1, "known": False},
                ],
                "C": [{"target": "B", "energy": 1, "known": False}],
            },
            "initially_known_edges": [["A", "B"]],
            "robots": [{
                "id": "R1", "role": "Scout", "position": "B", "energy": 2,
                "max_energy": 2, "abilities": ["scan"],
            }],
            "objectives": [],
            "scan_energy": 2,
            "charging_stations": [{"room": "A", "rate": 1}],
        })

        events = world.scan("R1")

        self.assertTrue(any("preserve return-to-charge energy" in event for event in events))
        self.assertEqual(world.robots[0].energy, 2)
        self.assertFalse(world.graph["B"][1].known)

    def test_robot_returns_to_recharge_before_completing_energy_limited_task(self):
        scenario_path = Path(__file__).resolve().parents[1] / "data" / "charging_scenario.json"
        import json
        with scenario_path.open(encoding="utf-8") as handle:
            world = World(json.load(handle))

        self.assertEqual(world.assign(), {})
        events = []
        for _ in range(5):
            events.extend(world.step())
        self.assertTrue(world.objectives[0].collected)
        self.assertFalse(world.objectives[0].complete)
        self.assertEqual(world.robots[0].cargo_items, ["O1"])
        for _ in range(3):
            events.extend(world.step())
            if all(objective.complete for objective in world.objectives):
                break

        self.assertTrue(all(objective.complete for objective in world.objectives))
        self.assertEqual(world.robots[0].position, "A")
        self.assertEqual(world.robots[0].energy, 2)
        self.assertEqual(world.energy_recharged, 6)
        self.assertFalse(world.objectives[0].collected)
        self.assertEqual(world.robots[0].cargo_items, [])
        self.assertTrue(any("returning to recharge at A" in event for event in events))
        self.assertTrue(any("delivered O1 at A" in event for event in events))

    def test_artifact_over_carrier_capacity_is_impossible(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}], "C": []},
            "robots": [{
                "id": "R1", "role": "Carrier", "position": "A", "energy": 5,
                "abilities": ["carry"], "cargo_capacity": 1,
            }],
            "objectives": [{
                "id": "O1", "kind": "artifact", "location": "B", "reward": 10,
                "required_ability": "carry", "cargo_weight": 2,
            }],
            "extraction_points": ["A"],
        })

        events = world.step()

        self.assertEqual(world.objective_diagnostics["O1"]["status"], "impossible")
        self.assertTrue(any("no active carrier has enough cargo capacity" in event for event in events))

    def test_objective_exceeding_full_battery_capacity_is_reported_impossible(self):
        world = World({
            "graph": {
                "A": [{"target": "B", "energy": 2}],
                "B": [{"target": "A", "energy": 2}],
            },
            "robots": [{
                "id": "R1", "role": "Carrier", "position": "A",
                "energy": 2, "max_energy": 2, "abilities": ["carry"],
            }],
            "objectives": [{
                "id": "O1", "kind": "artifact", "location": "B",
                "reward": 10, "required_ability": "carry",
            }],
            "charging_stations": [{"room": "A", "rate": 1}],
        })

        events = world.step()

        self.assertEqual(world.objective_diagnostics["O1"]["status"], "impossible")
        self.assertIn("above every capable robot's battery capacity", world.objective_diagnostics["O1"]["reason"])
        self.assertTrue(any("OBJECTIVE O1 impossible" in event for event in events))

    def test_objective_without_an_active_robot_with_required_ability_is_impossible(self):
        world = make_world(
            {"A": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 2, "abilities": ["scan"]}],
            objectives=[{"id": "O1", "kind": "artifact", "location": "A", "reward": 5, "required_ability": "carry"}],
        )

        events = world.step()

        self.assertEqual(world.objective_diagnostics["O1"]["status"], "impossible")
        self.assertIn("no active robot", world.objective_diagnostics["O1"]["reason"])
        self.assertTrue(any("OBJECTIVE O1 impossible" in event for event in events))

    def test_dynamic_door_closure_replans_around_old_route(self):
        world = make_world(
            {
                "A": [{"target": "B"}, {"target": "D"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "A"}, {"target": "C"}],
            },
            robots=[{"id": "R1", "role": "Engineer", "position": "A", "energy": 8, "abilities": ["repair"]}],
            objectives=[{"id": "O1", "kind": "repair", "location": "C", "reward": 10, "required_ability": "repair"}],
        )
        world.dynamic_events = [{
            "id": "close-B-C", "turn": 2, "type": "close_edge", "source": "B", "target": "C"
        }]
        world.step()
        self.assertEqual(world.robots[0].position, "B")
        self.assertEqual(world._last_planned_routes["R1"], ["A", "B", "C"])
        events = world.step()
        self.assertFalse(world.edge("B", "C").open)
        self.assertEqual(world.event_metrics["routes_invalidated"], 1)
        self.assertEqual(world._last_planned_routes["R1"], ["B", "A", "D", "C"])
        self.assertEqual(world.robots[0].position, "A")
        self.assertTrue(any("EVENT close-B-C" in event for event in events))
        world.step()
        world.step()
        self.assertTrue(world.objectives[0].complete)

    def test_hostile_pursues_nearest_detected_robot(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "C", "energy": 3}],
            "objectives": [],
            "hostiles": [{"id": "H1", "position": "A", "detection_range": 3}],
        })

        events = world.step()

        self.assertEqual(world.hostiles[0].position, "B")
        self.assertEqual(world.hostile_metrics["pursuit_moves"], 1)
        self.assertEqual(world.hostile_metrics["predictions"], 1)
        self.assertGreater(world.hostile_metrics["encounters"], 0)
        self.assertTrue(any("HOSTILE H1 moved to B" in event for event in events))

    def test_hostile_attack_reduces_robot_health_and_counts_damage(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [{"id": "R1", "role": "Scout", "position": "B", "energy": 3, "health": 50}],
            "objectives": [],
            "hostiles": [{
                "id": "H1", "position": "A", "detection_range": 2,
                "attack_range": 0, "damage": 15,
            }],
        })

        events = world.step()

        self.assertEqual(world.robots[0].health, 35)
        self.assertEqual(world.robots[0].status, "damaged")
        self.assertEqual(world.hostile_metrics["attacks"], 1)
        self.assertTrue(any("hit R1" in event for event in events))

    def test_idle_robot_does_not_yield_into_hostile_room(self):
        world = make_world(
            {
                "S": [{"target": "X"}],
                "X": [{"target": "S"}, {"target": "G"}, {"target": "Y"}],
                "G": [{"target": "X"}],
                "Y": [{"target": "X"}],
            },
            robots=[
                {"id": "R1", "role": "Carrier", "position": "S", "energy": 5, "abilities": ["carry"]},
                {"id": "R2", "role": "Engineer", "position": "X", "energy": 5},
            ],
            objectives=[{"id": "O1", "kind": "artifact", "location": "G", "reward": 10, "required_ability": "carry"}],
        )
        world.hostiles = [Hostile("H1", "Y", detection_range=0)]

        world.step()

        self.assertEqual(world.robots[1].position, "X")
        self.assertNotEqual(world.robots[1].position, world.hostiles[0].position)

    def test_hostile_patrol_advances_between_waypoints(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [],
            "objectives": [],
            "hostiles": [{"id": "H1", "position": "B", "patrol": ["B", "A"]}],
        })

        world.step()
        self.assertEqual(world.hostiles[0].position, "A")
        world.step()
        self.assertEqual(world.hostiles[0].position, "B")

    def test_hostile_prediction_includes_patrol_destination(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [],
            "objectives": [],
            "hostiles": [{"id": "H1", "position": "A", "patrol": ["A", "B"]}],
        })

        moves, predicted_rooms, _, _, second_step_rooms, _ = world._hostile_moves()

        self.assertEqual(moves["H1"], "B")
        self.assertEqual(predicted_rooms, {"A", "B"})
        self.assertEqual(second_step_rooms, {"A"})

    def test_minimax_hostile_chooses_shortest_forcing_response_and_reports_states(self):
        graph = {
            "A": [{"target": "B", "open": True}],
            "B": [{"target": "A", "open": True}, {"target": "C", "open": True}],
            "C": [{"target": "B", "open": True}, {"target": "D", "open": True}],
            "D": [{"target": "C", "open": True}],
        }

        selected, responses, states = minimax_hostile_response(graph, "A", "D", depth=2)

        self.assertEqual(selected, "B")
        self.assertIn(selected, responses)
        self.assertGreater(states, 0)

    def test_minimax_strategy_runs_in_live_hostile_simulation(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}, {"target": "C"}],
                      "C": [{"target": "B"}]},
            "robots": [{"id": "R1", "role": "Scout", "position": "C", "energy": 4}],
            "objectives": [],
            "hostiles": [{"id": "H1", "position": "A", "strategy": "minimax",
                           "detection_range": 3, "damage": 1}],
        })

        world.step()

        self.assertGreater(world.hostile_metrics["minimax_states"], 0)

    def test_minimax_depth_is_configurable_and_validated(self):
        graph = {f"R{i}": [] for i in range(8)}
        for index in range(7):
            graph[f"R{index}"].append({"target": f"R{index + 1}"})
            graph[f"R{index + 1}"].append({"target": f"R{index}"})

        def expanded_at_depth(depth):
            world = World({
                "graph": graph,
                "robots": [{"id": "R1", "role": "Scout", "position": "R7", "energy": 10}],
                "objectives": [],
                "hostiles": [{
                    "id": "H1", "position": "R0", "strategy": "minimax",
                    "minimax_depth": depth, "detection_range": 10,
                }],
            })
            world._hostile_moves()
            return world.hostile_metrics["minimax_states"]

        self.assertGreater(expanded_at_depth(4), expanded_at_depth(1))
        with self.assertRaisesRegex(ValueError, "minimax_depth"):
            World({
                "graph": graph,
                "robots": [{"id": "R1", "role": "Scout", "position": "R7", "energy": 10}],
                "objectives": [],
                "hostiles": [{
                    "id": "H1", "position": "R0", "strategy": "minimax",
                    "minimax_depth": 5,
                }],
            })

    def test_probabilistic_hostile_is_seeded_and_predicts_both_branches(self):
        scenario = {
            "seed": 451,
            "graph": {
                "A": [{"target": "B"}, {"target": "C"}],
                "B": [{"target": "A"}, {"target": "D"}],
                "C": [{"target": "A"}, {"target": "D"}],
                "D": [{"target": "B"}, {"target": "C"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "B", "energy": 5}],
            "objectives": [],
            "hostiles": [{
                "id": "H1", "position": "A", "patrol": ["A", "C"],
                "detection_range": 3, "strategy": "probabilistic",
                "pursuit_probability": 0.5,
            }],
        }
        world = World(scenario)

        first_prediction = world._hostile_moves()
        repeated_prediction = world._hostile_moves()

        self.assertEqual(first_prediction[0], repeated_prediction[0])
        self.assertEqual(first_prediction[5], repeated_prediction[5])
        self.assertEqual(first_prediction[0]["H1"], "B" if first_prediction[5]["H1"] == "pursuit" else "C")
        self.assertTrue({"B", "C"}.issubset(first_prediction[1]))
        self.assertTrue({"A", "D"}.issubset(first_prediction[4]))

    def test_probabilistic_hostile_probability_extremes_and_live_metrics(self):
        base = {
            "graph": {
                "A": [{"target": "B"}, {"target": "C"}],
                "B": [{"target": "A"}, {"target": "D"}],
                "C": [{"target": "A"}, {"target": "D"}],
                "D": [{"target": "B"}, {"target": "C"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "B", "energy": 5}],
            "objectives": [],
        }
        chase_world = World({
            **base,
            "hostiles": [{"id": "H1", "position": "A", "patrol": ["A", "C"],
                          "detection_range": 3, "strategy": "probabilistic",
                          "pursuit_probability": 1.0}],
        })
        patrol_world = World({
            **base,
            "hostiles": [{"id": "H1", "position": "A", "patrol": ["A", "C"],
                          "detection_range": 3, "strategy": "probabilistic",
                          "pursuit_probability": 0.0}],
        })

        self.assertEqual(chase_world._hostile_moves()[0]["H1"], "B")
        self.assertEqual(patrol_world._hostile_moves()[0]["H1"], "C")
        chase_world.step()
        self.assertEqual(chase_world.hostile_metrics["probabilistic_decisions"], 1)
        self.assertEqual(chase_world.hostile_metrics["probabilistic_pursuits"], 1)
        self.assertEqual(chase_world.hostile_metrics["probabilistic_patrols"], 0)

    def test_example_runs_with_exploration_event_replanning_and_all_goals(self):
        scenario_path = Path(__file__).resolve().parents[1] / "data" / "scenario.json"
        import json
        with scenario_path.open(encoding="utf-8") as handle:
            world = World(json.load(handle))
        for _ in range(12):
            world.step()
            if all(objective.complete for objective in world.objectives):
                break
        self.assertTrue(all(objective.complete for objective in world.objectives))
        self.assertEqual(world.mission_rewards, 40)
        self.assertGreater(world.exploration_metrics["scans"], 0)
        self.assertGreater(world.event_metrics["applied"], 0)
        self.assertGreater(world.event_metrics["routes_invalidated"], 0)

    def test_step_reports_average_replanning_time(self):
        world = make_world(
            {"A": [{"target": "B"}], "B": []},
            robots=[{"id": "R1", "role": "Engineer", "position": "A", "energy": 3}],
            objectives=[{"id": "O1", "kind": "repair", "location": "B", "reward": 5}],
        )

        world.step()

        self.assertEqual(world.planning_metrics["turns"], 1)
        self.assertGreater(world.average_replanning_time_ms, 0)

    def test_urgent_objective_wins_assignment_over_equal_reward_baseline(self):
        world = make_world(
            {"A": [{"target": "B"}, {"target": "C"}], "B": [], "C": []},
            robots=[{"id": "R1", "role": "Scout", "position": "A", "energy": 5}],
            objectives=[
                {"id": "routine", "kind": "repair", "location": "B", "reward": 10},
                {"id": "urgent", "kind": "repair", "location": "C", "reward": 10,
                 "urgency": 1.0},
            ],
        )
        self.assertEqual(world.assign()["R1"].id, "urgent")

    def test_nearer_deadline_increases_assignment_utility(self):
        world = make_world(
            {"A": [{"target": "B"}, {"target": "C"}], "B": [], "C": []},
            robots=[{"id": "R1", "role": "Engineer", "position": "A", "energy": 5}],
            objectives=[
                {"id": "later", "kind": "repair", "location": "B", "reward": 10,
                 "deadline": 10},
                {"id": "soon", "kind": "repair", "location": "C", "reward": 10,
                 "deadline": 2},
            ],
        )
        self.assertEqual(world.assign()["R1"].id, "soon")

    def test_score_uses_all_project_formula_components(self):
        world = World({
            "graph": {"A": [{"target": "B", "known": False}], "B": []},
            "initially_known": ["A"],
            "initially_known_edges": [],
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 5}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "B", "reward": 20}],
        })
        world.scoring_weights = {
            "mission_reward_multiplier": 1,
            "exploration_per_room": 3, "survival_per_robot": 10,
            "energy_per_unit": 0.5, "robot_loss": 7,
            "mission_failure": 11, "search_state_per_1000": 2,
        }
        world.mission_rewards = 20
        world.discovered.add("B")
        world.robots[0].health = 0
        world.energy_consumed = 5
        world.search_metrics["expanded_nodes"] = 1000

        self.assertEqual(world.score_breakdown, {
            "mission_rewards": 20, "exploration_rewards": 3,
            "survival_rewards": 0.0, "energy_penalties": 2.5,
            "robot_loss_penalties": 7, "mission_failure_penalties": 11,
            "computational_cost_penalties": 2,
        })
        self.assertEqual(world.score, 0.5)

    def test_repair_capable_robot_recovers_a_disabled_teammate(self):
        world = make_world(
            {"A": []},
            robots=[
                {"id": "engineer", "role": "Engineer", "position": "A", "energy": 3,
                 "abilities": ["repair"]},
                {"id": "scout", "role": "Scout", "position": "A", "energy": 0,
                 "health": 0},
            ],
            objectives=[],
        )

        events = world.step()

        self.assertEqual(world.robots[1].status, "damaged")
        self.assertEqual(world.robots[1].health, 25)
        self.assertEqual(world.robots[0].energy, 2)
        self.assertEqual(world.recovery_metrics["robots_recovered"], 1)
        self.assertTrue(any("repaired scout" in event for event in events))

    def test_destroyed_robot_can_be_rescued_and_permanent_loss_cannot(self):
        world = World({
            "graph": {"A": [{"target": "B"}], "B": [{"target": "A"}]},
            "robots": [
                {"id": "engineer", "role": "Engineer", "position": "A", "energy": 5,
                 "abilities": ["repair"]},
                {"id": "scout", "role": "Scout", "position": "B", "energy": 0},
            ],
            "objectives": [],
            "events": [{
                "id": "core_failure", "turn": 1, "type": "destroy_robot",
                "robot_id": "scout",
            }],
        })

        first_events = world.step()
        scout = next(robot for robot in world.robots if robot.id == "scout")
        self.assertEqual(scout.status, "destroyed")
        self.assertEqual(next(robot for robot in world.robots if robot.id == "engineer").position, "B")
        self.assertTrue(any("assigned to rescue destroyed teammate scout" in event for event in first_events))

        rescue_events = world.step()
        self.assertEqual(scout.status, "damaged")
        self.assertEqual(scout.health, 25)
        self.assertEqual(world.recovery_metrics["robots_recovered"], 1)
        self.assertEqual(world.recovery_metrics["wrecks_recovered"], 1)
        self.assertTrue(any("rescued and repaired wreck scout" in event for event in rescue_events))

        permanent_world = World({
            "graph": {"A": []},
            "robots": [
                {"id": "engineer", "role": "Engineer", "position": "A", "energy": 5,
                 "abilities": ["repair"]},
                {"id": "scout", "role": "Scout", "position": "A", "energy": 0},
            ],
            "objectives": [],
            "events": [{
                "id": "core_failure", "turn": 1, "type": "destroy_robot",
                "robot_id": "scout", "permanent": True,
            }],
        })
        permanent_world.step()
        permanent_scout = next(robot for robot in permanent_world.robots if robot.id == "scout")
        self.assertEqual(permanent_scout.health, 0)
        self.assertTrue(permanent_scout.destroyed)
        self.assertTrue(permanent_scout.permanently_lost)
        self.assertEqual(permanent_scout.status, "lost")
        self.assertEqual(permanent_world.recovery_metrics["wrecks_recovered"], 0)
        self.assertEqual(permanent_world.recovery_metrics["robots_permanently_lost"], 1)
        self.assertEqual(permanent_world.hostile_metrics["robots_destroyed"], 1)

    def test_robot_status_distinguishes_full_health_and_disabled(self):
        world = make_world(
            {"A": []},
            robots=[
                {"id": "active", "role": "Scout", "position": "A", "energy": 1},
                {"id": "disabled", "role": "Scout", "position": "A", "energy": 1, "health": 0},
            ],
            objectives=[],
        )

        self.assertEqual(world.robots[0].status, "active")
        self.assertEqual(world.robots[1].status, "disabled")

    def test_damage_dynamic_event_triggers_local_robot_recovery(self):
        world = World({
            "graph": {"A": []},
            "robots": [
                {"id": "engineer", "role": "Engineer", "position": "A", "energy": 3,
                 "abilities": ["repair"]},
                {"id": "scout", "role": "Scout", "position": "A", "energy": 0},
            ],
            "objectives": [],
            "events": [{
                "id": "ambush", "turn": 1, "type": "damage_robot",
                "robot_id": "scout", "damage": 100,
            }],
        })

        events = world.step()

        self.assertEqual(world.robots[1].health, 25)
        self.assertEqual(world.event_metrics["robots_damaged"], 1)
        self.assertEqual(world.event_metrics["damage_received"], 100)
        self.assertEqual(world.recovery_metrics["robots_recovered"], 1)
        self.assertTrue(any("EVENT ambush" in event for event in events))
        self.assertTrue(any("repaired scout" in event for event in events))

    def test_communication_loss_keeps_cached_task_and_reconciles_on_restore(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}],
            },
            "robots": [{"id": "R1", "role": "Scout", "position": "A", "energy": 5}],
            "objectives": [{"id": "O1", "kind": "repair", "location": "C", "reward": 8}],
            "events": [{
                "id": "radio-blackout", "turn": 2, "type": "communication_loss",
                "robot_ids": ["R1"], "duration": 2,
            }],
        })

        world.step()
        self.assertEqual(world._cached_objective_ids["R1"], "O1")
        events = world.step()
        self.assertFalse(world.communication_connected["R1"])
        self.assertTrue(world.objectives[0].complete)
        self.assertEqual(world.communication_metrics["local_task_turns"], 1)
        self.assertTrue(any("continuing cached task O1" in event for event in events))

        world.step()
        world.step()

        self.assertTrue(world.communication_connected["R1"])
        self.assertEqual(world.communication_metrics["offline_robot_turns"], 2)
        self.assertEqual(world.communication_metrics["reconnections"], 1)
        self.assertEqual(world.communication_metrics["assignment_reconciliations"], 1)

    def test_sample_outage_scenario_waits_then_completes_after_reconnection(self):
        scenario_path = (
            Path(__file__).resolve().parents[1]
            / "data" / "communication_outage_scenario.json"
        )
        import json
        with scenario_path.open(encoding="utf-8") as handle:
            world = World(json.load(handle))

        for _ in range(8):
            world.step()
            if all(objective.complete for objective in world.objectives):
                break

        self.assertTrue(all(objective.complete for objective in world.objectives))
        self.assertEqual(world.communication_metrics["offline_robot_turns"], 2)
        self.assertEqual(world.communication_metrics["reconnections"], 1)

    def test_outage_reserves_cached_objective_from_connected_teammates(self):
        world = World({
            "graph": {
                "A": [{"target": "B"}],
                "B": [{"target": "A"}, {"target": "C"}],
                "C": [{"target": "B"}, {"target": "D"}],
                "D": [{"target": "C"}, {"target": "E"}],
                "E": [{"target": "D"}],
            },
            "robots": [
                {"id": "R1", "role": "Engineer", "position": "A", "energy": 8,
                 "abilities": ["repair"]},
                {"id": "R2", "role": "Engineer", "position": "E", "energy": 8,
                 "abilities": ["repair"]},
            ],
            "objectives": [
                {"id": "O1", "kind": "repair", "location": "C", "reward": 10,
                 "required_ability": "repair"},
                {"id": "O2", "kind": "repair", "location": "D", "reward": 9,
                 "required_ability": "repair"},
            ],
            "events": [{
                "id": "R1-blackout", "turn": 2, "type": "communication_loss",
                "robot_ids": ["R1"], "duration": 2,
            }],
        })

        world.step()
        self.assertEqual(world._cached_objective_ids["R1"], "O1")
        self.assertTrue(world.objectives[1].complete)

        world.step()

        self.assertTrue(world.objectives[0].complete)
        self.assertEqual(world.robots[1].position, "D")
        self.assertIsNone(world._cached_objective_ids["R2"])


if __name__ == "__main__":
    unittest.main()
