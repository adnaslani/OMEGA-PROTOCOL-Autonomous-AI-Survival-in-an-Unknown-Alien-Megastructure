import itertools
import random
import unittest

from src.task_allocation import greedy_assignment, maximum_weight_assignment
from src.omega import World


class TaskAllocationTests(unittest.TestCase):
    def test_assignment_rejects_utility_for_unknown_robot_or_objective(self):
        with self.assertRaisesRegex(ValueError, "unknown robot or objective"):
            maximum_weight_assignment(["R1"], ["O1"], {("R2", "O1"): 5})

    def test_hungarian_beats_row_order_greedy_on_competing_tasks(self):
        utilities = {
            ("R1", "O1"): 10,
            ("R1", "O2"): 9,
            ("R2", "O1"): 8,
            ("R2", "O2"): 1,
        }
        greedy = greedy_assignment(["R1", "R2"], ["O1", "O2"], utilities)
        optimal = maximum_weight_assignment(["R1", "R2"], ["O1", "O2"], utilities)
        self.assertEqual(greedy.total_utility, 11)
        self.assertEqual(optimal.total_utility, 17)
        self.assertEqual(optimal.assignments, {"R1": "O2", "R2": "O1"})

    def test_idle_dummy_is_chosen_over_nonpositive_task_utility(self):
        result = maximum_weight_assignment(
            ["R1", "R2"], ["O1"], {("R1", "O1"): -2, ("R2", "O1"): 0}
        )
        self.assertEqual(result.assignments, {})
        self.assertEqual(result.total_utility, 0)

    def test_hungarian_matches_exhaustive_optimum_for_small_random_instances(self):
        rng = random.Random(451)
        for robot_count in range(1, 5):
            robots = [f"R{i}" for i in range(robot_count)]
            objectives = [f"O{i}" for i in range(robot_count + 1)]
            for _ in range(12):
                utilities = {
                    (robot, objective): rng.randint(-4, 15)
                    for robot in robots
                    for objective in objectives
                    if rng.random() < 0.75
                }
                result = maximum_weight_assignment(robots, objectives, utilities)
                best = 0
                choices = [None, *objectives]
                for proposed in itertools.product(choices, repeat=robot_count):
                    used = [objective for objective in proposed if objective is not None]
                    if len(used) != len(set(used)):
                        continue
                    score = sum(
                        max(0, utilities.get((robot, objective), 0))
                        for robot, objective in zip(robots, proposed)
                    )
                    best = max(best, score)
                self.assertEqual(result.total_utility, best)

    def test_world_optimal_assignment_avoids_greedy_starvation(self):
        world = World({
            "graph": {
                "A": [
                    {"target": "B", "energy": 1},
                    {"target": "C", "energy": 1},
                ],
                "B": [],
                "C": [],
            },
            "robots": [
                {"id": "R1", "role": "Scout", "position": "A", "energy": 5, "abilities": ["special", "general"]},
                {"id": "R2", "role": "Engineer", "position": "A", "energy": 5, "abilities": ["special"]},
            ],
            "objectives": [
                {"id": "O1", "kind": "special", "location": "B", "reward": 10, "required_ability": "special"},
                {"id": "O2", "kind": "general", "location": "C", "reward": 9, "required_ability": "general"},
            ],
        })
        greedy = world.assign(strategy="greedy")
        self.assertEqual(greedy["R1"].id, "O1")
        self.assertNotIn("R2", greedy)

        optimal = world.assign()
        self.assertEqual({robot: objective.id for robot, objective in optimal.items()}, {"R1": "O2", "R2": "O1"})
        self.assertEqual(world.assignment_metrics["assigned_robots"], 2)


if __name__ == "__main__":
    unittest.main()
