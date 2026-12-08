OMEGA PROTOCOL: Autonomous AI Survival in an Unknown Alien Megastructure

PROBLEM DESCRIPTION:
A team of autonomous exploration robots has entered an enormous alien megastructure beneath the surface of a distant planet. The structure contains thousands of interconnected chambers, unknown technologies, energy sources, dangerous traps, hostile autonomous machines, and sealed areas. The robots must explore the structure, recover valuable artifacts, activate ancient systems, rescue stranded units, and reach an extraction point. However, the environment is only partially known. Some chambers remain unexplored, doors can close permanently, energy supplies are limited, and hostile machines react to the robots' movements. The objective is to develop an algorithmic system that coordinates multiple robots to maximize mission success while minimizing energy consumption, exploration time, robot losses, and computational cost. The system must continuously make decisions under uncertainty and recover from unexpected events.

MAIN OBJECTIVES:
1. Represent the megastructure as a large graph of interconnected chambers.
2. Coordinate multiple robots with different abilities and resource constraints.
3. Explore unknown areas while maintaining and updating the map.
4. Find routes to objectives while avoiding traps and hostile units.
5. Allocate energy, equipment, and recovered resources among robots.
6. Assign objectives according to urgency, reward, distance, risk, and robot capabilities.
7. Detect dead ends, dangerous regions, and potentially irreversible decisions.
8. Predict hostile-machine behavior from observed movements.
9. Recover when robots are damaged, disconnected, or destroyed.
10. Re-plan when doors close, corridors collapse, or new hazards appear.
11. Reduce redundant exploration by sharing information between robots.
12. Produce high-quality decisions within strict runtime and memory limits.

ENVIRONMENT REPRESENTATION:
Represent the megastructure as a directed or undirected graph G = (V, E). Vertices represent chambers, rooms, or important locations. Edges represent corridors, doors, elevators, or teleportation links. Each edge has a travel cost, energy cost, risk level, and availability status. Some vertices and edges are initially unknown. The graph changes as robots explore and discover new information. Students must select appropriate graph data structures and justify their choices.

ROBOT MODEL:
Each robot has a current position, energy level, health, sensor range, cargo capacity, movement speed, reliability, and special abilities. Example robot types include Scout, Engineer, Guardian, Carrier, and Hacker. Scouts detect hidden chambers and traps. Engineers open sealed doors and repair systems. Guardians protect other robots. Carriers transport heavy artifacts. Hackers disable security systems. Students must coordinate robots while respecting their capabilities and physical constraints.

REQUIREMENT 1 - GRAPH SEARCH AND NAVIGATION:
Implement efficient navigation through known and partially explored areas. The system must select routes based on distance, energy, risk, and mission objectives. Investigate Breadth-First Search, Depth-First Search, Dijkstra's algorithm, A* search, and incremental graph-search algorithms. Students must compare at least two navigation strategies experimentally.

REQUIREMENT 2 - MULTI-ROBOT COORDINATION:
Assign robots to exploration tasks and mission objectives. Prevent unnecessary duplication of work and resolve conflicts when robots need to use the same corridor or occupy the same chamber. Investigate bipartite matching, task allocation, multi-agent pathfinding, and Conflict-Based Search. The system must explain how assignments and routes are updated when conditions change.

REQUIREMENT 3 - RESOURCE OPTIMIZATION:
Movement, scanning, combat, door opening, and repairs consume energy. Each robot has limited energy and cargo capacity. The system must decide when to continue exploring, return to recharge, transport an artifact, or reserve energy for emergencies. Investigate greedy algorithms, dynamic programming, knapsack optimization, and branch and bound. Resource allocation decisions must respect the available energy and equipment.

REQUIREMENT 4 - HOSTILE AI AND ADVERSARIAL PLANNING:
Hostile machines patrol the environment, protect important chambers, pursue detected robots, and sometimes block escape routes. Students must design strategies that account for hostile responses. Possible techniques include minimax search, alpha-beta pruning, heuristic evaluation, Monte Carlo Tree Search, and probabilistic behavior prediction. The system should consider whether avoiding an enemy is better than confronting it.

REQUIREMENT 5 - DYNAMIC EVENTS:
The environment changes during the simulation. Events may include collapsing corridors, closing doors, robot damage, communication failures, hostile-machine behavior changes, reactor shutdowns, newly discovered chambers, and blocked extraction routes. The system must detect which previous decisions have become invalid and update affected parts of the solution without unnecessarily restarting the entire planning process.

REQUIREMENT 6 - PARTIAL OBSERVABILITY:
Robots do not initially know the complete map. They must decide whether to explore unknown areas, collect additional information, or pursue known objectives. Students should investigate exploration heuristics and compare the value of discovering new information against the cost and risk of exploration.

REQUIREMENT 7 - IRREVERSIBLE DECISIONS:
Some actions permanently alter the environment. Opening a reactor might reveal a shortcut while exposing nearby chambers to radiation. Activating a system might unlock new areas but disable other routes. Students must identify potentially irreversible actions and develop strategies to evaluate their long-term consequences.

REQUIREMENT 8 - SEARCH-SPACE REDUCTION:
The combined state of the environment may include robot positions, energy levels, health, inventory, discovered chambers, hostile-machine locations, active objectives, and available routes. The number of possible states can become enormous. Students must use appropriate techniques such as pruning, memoization, state compression, heuristic search, dominance rules, duplicate-state elimination, or beam search. They must measure how effectively these techniques reduce computation.

INPUT:
1. Initial megastructure map and known connections.
2. Unknown or unexplored regions.
3. Robot specifications, positions, abilities, and initial resources.
4. Mission objectives, rewards, priorities, and deadlines.
5. Known hazards and hostile-machine observations.
6. Rules for movement, energy consumption, damage, doors, and extraction.
7. Dynamic events or a probability model for generating them.
8. Computational time and memory limits.

OUTPUT:
1. Robot-to-objective assignments.
2. Planned routes for each robot.
3. Exploration priorities.
4. Energy and equipment allocation.
5. Predicted hostile encounters.
6. Responses to dynamic events.
7. Recovery and extraction decisions.
8. Final mission outcome.
9. Overall mission score.
10. Detailed performance statistics.

EVALUATION METRICS:
The system must report mission success rate, artifacts recovered, percentage of the environment explored, robot survival rate, total energy consumed, total mission completion time, number of collisions, number of blocked movements, number of hostile encounters, number of failed objectives, graph nodes explored, search states evaluated, average re-planning time, total execution time, peak memory consumption, and search-space reduction percentage.

DATASET SIZES:
SMALL: 100 chambers, 300 connections, 3 robots, 10 objectives.
MEDIUM: 1,000 chambers, 4,000 connections, 8 robots, 50 objectives.
LARGE: 10,000 chambers, 40,000 connections, 25 robots, 250 objectives.
EXTREME: 100,000 chambers, 500,000 connections, 100 robots, 2,000 objectives.
These sizes are target benchmarks. Students should document any limitations and may use appropriately scaled test cases when exact algorithms become computationally impractical.

MANDATORY ALGORITHM REQUIREMENTS:
Each team must implement at least four techniques:
1. A graph-search algorithm for navigation.
2. An optimization algorithm for allocating robots or resources.
3. A multi-agent coordination algorithm that handles conflicting movements or tasks.
4. A dynamic or adversarial planning technique that responds to changing conditions.
At least one algorithm must be designed or significantly modified by the students. Students must compare at least two approaches to a major subproblem. Core algorithmic logic must be implemented and analyzed by students rather than delegated entirely to an external optimization library.

COMPLEXITY ANALYSIS:
For each major algorithm, provide best-case, average-case where meaningful, and worst-case time complexity, space complexity, and practical performance measurements. Explain the relevant input parameters and distinguish theoretical complexity from observed runtime. Provide correctness arguments where formal guarantees are possible. For heuristic algorithms, explain their assumptions, expected behavior, limitations, and cases where they may fail.

ADVANCED CHALLENGE 1 - LEARNING WITHOUT KNOWING THE MAP:
The robots begin with incomplete information and improve their decisions as they discover new areas. Compare strategies that balance information gathering against immediate mission rewards. Evaluate exploration efficiency, mission success, and computational cost.

ADVANCED CHALLENGE 2 - COOPERATIVE PLANNING UNDER COMMUNICATION FAILURE:
Robots can temporarily lose contact with the central controller. They must continue operating using local information and later reconcile conflicting plans when communication returns. Measure the effect of communication failures on mission performance.

ADVANCED CHALLENGE 3 - IRREVERSIBLE ENVIRONMENTAL CHANGES:
Develop a planning method that evaluates actions with permanent consequences. Compare a strategy that considers only immediate rewards with one that accounts for future consequences. Demonstrate scenarios in which short-term decisions lead to worse long-term outcomes.

ADVANCED CHALLENGE 4 - HYBRID OPTIMIZATION:
Develop a hybrid approach combining multiple techniques, such as heuristic task assignment, A* navigation, local search, constraint repair, and dynamic re-planning. Compare the hybrid approach with simpler baselines using solution quality, runtime, memory, and search states explored.

SCORING MODEL:
A possible score is:
Final Score = Mission Rewards + Exploration Rewards + Survival Rewards - Energy Penalties - Robot Loss Penalties - Mission Failure Penalties - Computational Cost Penalties.
Students must define a precise scoring function, explain the weights, and ensure that the evaluation rewards successful and efficient decisions rather than exploration alone.

DELIVERABLES:
1. Source code with modular architecture, documentation, build instructions, execution instructions, and test cases.
2. Technical report containing the formal problem definition, assumptions, mathematical formulation, data structures, algorithm designs, pseudocode, correctness arguments, complexity analysis, and limitations.
3. Experimental evaluation comparing algorithms across different dataset sizes.
4. Performance graphs and tables showing runtime, memory, mission quality, and scalability.
5. Demonstration using a previously unseen environment.
6. Final presentation explaining the design decisions, algorithmic trade-offs, and experimental findings.

ASSESSMENT CRITERIA:
The project will be evaluated on problem decomposition, algorithm selection, original algorithm design, data structure selection, correctness, time and space complexity analysis, search-space reduction, multi-agent coordination, dynamic re-planning, resource optimization, experimental methodology, and scalability. A visually impressive simulation with weak algorithms will not receive a high grade. A basic 2D visualization is sufficient; the primary focus is algorithmic reasoning and measurable performance.
## Running the starter simulation

Requires Python 3.10 or newer. From the project directory, run:

```powershell
python main.py
```

## Running the automated checks

The starter includes unit tests using Python's built-in `unittest` module. No extra packages are required:

```powershell
python -m unittest discover -s tests -v
```

The current checks cover BFS/DFS route behavior, weighted Dijkstra/A* optimality, LPA* repair after map changes, risk-aware navigation, closed and unknown links, robot ability and energy constraints, objective completion, collision-free movement, multi-agent planning, and both frontier-selection policies.

## Creating report charts

The benchmark CSV files are already saved under `benchmarks/results/`. Create or refresh the report-ready SVG figures with:

    python benchmarks/create_result_charts.py

The script uses Python's standard library only and writes vector charts to `reports/figures/`, including a separate incremental-navigation chart when the updated navigation CSV is present. It does not rerun the benchmarks. To recreate a chart after collecting new benchmark data, run the command again.

## Navigation strategy comparison

The navigation module implements BFS, DFS, Dijkstra, A*, and incremental LPA*. BFS returns a route with the fewest edges; it does not necessarily minimize energy, risk, or weighted cost. DFS returns the first route found in deterministic depth-first order and is a baseline, not an optimal planner. Dijkstra and A* optimize the same effective route cost:

    edge cost + risk weight * edge risk

A* uses a Manhattan lower bound scaled by the smallest traversable edge-cost-to-distance ratio. This keeps its heuristic admissible for geometric maps. If coordinates are missing or incomplete, the heuristic safely becomes zero, so A* behaves as Dijkstra and still returns an optimal route. The scale is computed once per risk weight and cached for repeated route queries. `LifelongPlanningAStar` (LPA*) retains its g/rhs state across edge changes and repairs the affected part of a previous search. It uses the same admissible geometric lower bound when coordinates are available and resets to the safe zero heuristic if a newly available or cheaper edge could invalidate that bound. `World.find_path(..., algorithm="lpa*")` reuses this planner for repeated queries with the same start, goal, and risk weight. Map changes made through scanning and scheduled door events notify cached planners; after manually changing graph edges, call `World.invalidate_navigation_cache(changed_sources={...})`. LPA* is for unconstrained single-route queries; queries with per-call forbidden rooms or passages are not supported by its incremental cache. Route searches report expanded nodes and frontier pushes; the simulation accumulates these counts. Dijkstra remains the simulation default. BFS, DFS, and LPA* are available for comparison and targeted repeated-route workloads.

Run the deterministic benchmark from the project directory:

    python benchmarks/navigation_benchmark.py

The default experiment compares BFS, DFS, Dijkstra, and A* on seeded 100-, 1,000-, and 10,000-room weighted grid maps, repeats each query five times, and checks that Dijkstra and A* return equal-cost solutions. It also compares LPA* with fresh Dijkstra replanning over an initial route and three edge-cost updates, checking route-cost equality after every update. Results are written to `benchmarks/results/navigation.csv`. The CSV records route cost and length, expanded nodes, frontier pushes, query count and scope, median runtime for LPA* and its repeated Dijkstra baseline, and peak memory from an LPA*-only traced run. Timing excludes graph-copy setup and route-correctness verification. Dijkstra expansion change is reported for A* and cumulative LPA* replanning; it is not reported for BFS/DFS because their route-quality objectives differ and not for a single Dijkstra run because that is the reference. LPA* update totals cover four searches while the other methods cover one, so compare them only within their stated scope. This experiment measures path-search work, not reduction of the combined mission state space.

To include the 100,000-room target, run:

    python benchmarks/navigation_benchmark.py --sizes 100 1000 10000 100000 --repeats 3

Benchmark timings depend on the computer and Python version. The grid workload is a controlled comparison, not a substitute for tests on irregular maps with traps, doors, and changing hazards.

## Complexity

For V rooms and E traversable connections, BFS and DFS take O(V + E) time and O(V) space. BFS is optimal by hop count only when every move has equal cost; DFS has no shortest-path guarantee. Dijkstra with a binary heap has worst-case time O((V + E) log V) and space O(V). A* has the same search bound, plus O(E) heuristic-scale preprocessing per risk weight; it can expand fewer rooms when its heuristic is informative. LPA* stores O(V) vertex state plus O(E) adjacency state and uses a priority queue to repair inconsistent vertices after an update. Its worst case can still revisit most of the graph; incremental state reuse does not guarantee lower runtime. In the saved run, LPA* expanded 12.32% fewer nodes than four fresh Dijkstra searches on the 10,000-room case, but took about 625 ms versus 139 ms; at 100 and 1,000 rooms it expanded more nodes. Therefore it remains available for study and is not the simulation default.

## Objective assignment and resource-aware optimization

World.assign builds feasible robot/objective pairs using shortest-path searches over the currently known safe map. It reuses a full Dijkstra tree when there are several objectives, and uses target-directed searches on maps over 5,000 rooms when at most four objectives remain, avoiding a full-graph traversal for each robot in that case. A pair is infeasible if the robot lacks the required ability, no known route exists, or its current energy cannot cover the route and required return reserve. Its utility is:

    reward - energy_weight * mission_energy - route_cost_weight * weighted_route_cost

The defaults are energy_weight=0.5 and route_cost_weight=0.25. Weighted route cost includes travel cost and risk; both weights can be adjusted for experiments. `mission_energy` includes travel to the objective, artifact delivery travel when applicable, and the minimum return energy to a known charging station; return energy is zero when the scenario has no stations. Hungarian maximum-weight matching assigns each objective to at most one robot and gives every robot a zero-utility idle option. The exact matcher removes nonpositive robot/objective choices and solves disconnected feasible groups separately; both are safe because zero-utility idle choices exist, and sparse cases become smaller. Unassigned objectives receive a diagnostic: the simulation distinguishes permanently impossible goals from goals waiting for energy, map discovery, or another assignment. This avoids giving a flexible robot the only objective another robot can perform. Use World.assign(strategy="greedy") to compare the deterministic row-order greedy baseline.

Run the assignment benchmark:

    python benchmarks/task_allocation_benchmark.py

It measures small, medium, large, and extreme robot/objective counts and writes results to benchmarks/results/task_allocation.csv. The seeded utility matrix includes a constructed contention case where greedy takes utility 100 and leaves a specialist with utility 1, while Hungarian assigns utilities 99 and 98 for a team total of 197. Private objectives for the remaining robots keep the assignment workload scalable. In the recorded run, total utility was 161 versus 257 (small), 549 versus 645 (medium), 1,496 versus 1,592 (large), and 5,565 versus 5,661 (extreme), greedy versus Hungarian. On the extreme 100-robot/2,000-objective matrix, Hungarian took about 191 ms versus 46 ms for greedy. These scores come from a deliberately constructed synthetic matrix, not a full mission simulation. The experiment checks that the optimal result is never worse than greedy on the same matrix. It measures the assignment solver separately from route discovery; World.assign also performs the per-robot Dijkstra searches needed to build feasible candidates.

For R robots and O objectives, the rectangular Hungarian solver takes O(R^2(O + R)) time and O(R(O + R)) matrix space. Route discovery takes O(R(E + V) log V) in the worst case, reduced when robots share starting rooms. Greedy assignment takes O(R O) time after candidate utilities are computed. Cargo capacity is enforced as a feasibility constraint. Assignment utility also adds `5 * urgency` (urgency ranges from 0 to 1) and a deadline-pressure bonus of `5 / (1 + max(0, slack))`, where slack is the deadline turn minus the current turn and estimated travel turns. A deadline is a priority signal, not a hard cutoff: overdue objectives remain assignable. These weights can be overridden in `World.assign`; equipment remains a separate setup allocation.

## Energy reserve and recharging

Robots may set `max_energy` above their starting `energy`; if omitted, capacity defaults to the starting level. Add `charging_stations` entries with a room and a per-turn `rate`. When stations are configured, task assignment requires enough energy for the selected route and a minimum-energy return route to a known, reachable station. Exploration and scanning use the same return reserve. Robots that cannot safely continue head toward a station and recharge there, up to their capacity. Movement coordination also checks that a detour preserves the return reserve. Scenarios without charging stations retain the basic energy-feasibility behavior.

## Equipment allocation

Robots can declare an integer `equipment_capacity`, and a scenario can provide unique items in `equipment_pool`. Each item has a positive integer `weight` and a list of abilities in `grants`. At mission setup, a sparse multi-capacity dynamic program assigns each item to at most one robot, subject to that robot's capacity. Without an explicit item value, the estimate sums the rewards of unfinished objectives requiring abilities granted by the item; task assignment subsequently checks route and energy feasibility. The chosen abilities join the robot's built-in capabilities for task assignment. `World.allocate_equipment(strategy="greedy")` selects the value-per-weight baseline for comparison. The exact DP is intended for small mission equipment pools; its state count depends on the product of robot capacities.

Scenarios may also place recoverable caches in the map with a top-level `resources` list. An energy cache uses `{"id":"cell-1","kind":"energy","room":"B","amount":4}`; the robot collects as much as fits in its battery and any remainder stays available in the room. An equipment cache uses `{"id":"kit-cache","kind":"equipment","room":"B","item":{"id":"repair-kit","weight":1,"grants":["repair"]}}`. Equipment caches can include an optional `value` on the resource or item. Resources in known rooms are known at mission start; hidden rooms reveal their caches when scanning or entering the room. Idle robots can route to useful known caches if they have enough energy for the route (and return reserve when chargers are configured). The courier must have cargo capacity, and at least one robot must have equipment capacity. On pickup, the item joins the shared equipment pool and the selected allocator runs again, so its abilities can make objectives assignable on a later turn. Equipment recovery uses a central shared inventory; it does not model private inventories or transfer time between robots.

Try a mission that discovers and recovers both kinds of resource:

    python main.py data/recovered_resources_scenario.json

Try a robot that receives a repair kit for a mission that requires repair with:

    python main.py data/equipment_scenario.json

Run the recharge example with:

    python main.py data/charging_scenario.json

This example forces the carrier to return to station A, recharge, collect the artifact at C, and deliver it to A. The simulation reports energy spent and restored. Charging applies to battery energy; equipment loadouts are allocated separately at mission setup.

## Artifact transport and cargo capacity

Add extraction rooms with `extraction_points`, robot limits with `cargo_capacity`, and artifact weights with `cargo_weight`. Transported artifacts require the `carry` ability. Assignment checks capacity and the energy needed to reach the artifact, deliver it to an extraction room, and preserve any configured return reserve. Picking up an artifact loads it into the robot's cargo but does not complete the objective or award its reward; delivery completes it. A carrier prioritizes delivering its current artifact before accepting another task. For compatibility, artifacts in scenarios without `extraction_points` keep the earlier behavior of completing at their objective room, and omitted cargo capacity means unlimited capacity.

The main scenario carries artifact O1 from F to extraction room A, so the run now takes four turns and awards the artifact reward on delivery.

Equipment is allocated at mission setup and reallocated when new cache equipment is recovered. Each unique item has a weight, optional explicit value, and ability grants; absent an explicit value, its estimated value is the sum of rewards for unfinished objectives whose required ability it supplies. This is a potential-value estimate; route and energy feasibility are rechecked by task assignment after allocation. A sparse multi-capacity dynamic program finds the maximum-value loadout under every robot's weight limit. An exact branch-and-bound alternative uses an optimistic remaining-value bound, capacity checks, and duplicate-state dominance; its default search limit is 100,000 nodes and an incomplete result is marked as such. Both exact methods can be selected with `World.allocate_equipment(strategy="dynamic_programming")` or `World.allocate_equipment(strategy="branch_and_bound")`; a deterministic greedy baseline remains available. Compare all three on the same small seeded pool with `python benchmarks/equipment_allocation_benchmark.py`; use `--robots`, `--items`, `--capacity`, `--seed`, `--repeats`, and `--node-limit` to alter the workload. The default 3-robot, 12-item seed produced value 659 with both exact methods and 658 with greedy. Timings are medians; state/node counters use each algorithm's own definition and should not be treated as identical units. The sample loadout can be inspected with `python main.py data/equipment_scenario.json`.

The synthetic assignment benchmark isolates solver scale and a known greedy failure case. For a map-derived comparison that includes route discovery, run:

    python benchmarks/graph_task_allocation_benchmark.py

This generates connected weighted graphs, robot ability sets, energy budgets, objective locations, and rewards, then compares World.assign(strategy="greedy") with the optimal strategy. The default run uses the 100-room and 1,000-room datasets. Add --datasets large to include 10,000 rooms, 40,000 links, 25 robots, and 250 objectives; this run is slower because it computes a Dijkstra tree for each robot. Results include feasible candidate pairs, assignments, utility, total assignment runtime, and peak memory in benchmarks/results/graph_task_allocation.csv. The 100,000-room map is intentionally omitted from the default because route discovery for 100 robots can be expensive; use it as a separately bounded experiment if the available computer has enough time and memory.

To compare assignment strategies through complete mission runs, use:

    python benchmarks/mission_strategy_benchmark.py

The benchmark runs both strategies on each of 20 identical, seeded variants of the sample mission. It varies robot starts, energy and some overlapping abilities, objective locations and rewards, and adds a small amount of repeated repair and scan work to create specialist contention. Each run stops when all objectives are completed or diagnosed as impossible, or after 30 turns. It writes one row per run to benchmarks/results/mission_strategy.csv. The output includes mission success, completed and failed objectives, explored-environment percentage, robot survival, score, turns, energy consumed and recharged, hostile predictions and encounters, attacks, actual collisions, blocked moves, prevented conflicts, path-search calls and expansions, total and average turn runtime, average replanning time, candidate-pair feasibility pruning, and peak memory. Runtime and memory are measured in separate runs so memory tracing does not distort the runtime value. Replanning time sums measured assignment, route search, exploration-target selection, hostile prediction, charger-route planning, and irreversible-action evaluation times per simulation turn. Change the workload with `--scenarios`, `--seed`, and `--max-turns`. These are controlled variations of a small mission, so results complement the isolated and map-scale assignment benchmarks; they do not establish performance on the project's 100,000-room target.

For an integrated scalability measurement, run:

    python benchmarks/mission_scalability_benchmark.py

This generates connected 100-, 1,000-, and 10,000-room maps and measures one full simulation turn, including assignment, routing, coordination, hostile prediction, and movement. Add `--include-extreme` to add a 100,000-room map with exactly 500,000 unique undirected links, 10 robots, and 50 objectives. Use `--maximum-only` to run only that workload. The maximum-map row runs one production turn and skips `tracemalloc`; its peak step memory is therefore blank, and the graph/world baseline memory is not measured. Runtime includes the controller turn, not map construction. The standard rows trace peak allocation during a separate `World.step` run; that measurement also excludes the already-built world's baseline memory. The CSV records elapsed time, link count, peak step allocation when measured, expanded search nodes, and feasible-versus-possible robot/objective pairs. Candidate-pair pruning measures feasibility filtering before matching; it is not a count of the combined mission state space. Add `--complete-extreme` to run a small one-robot/one-objective mission on a connected 100,000-room chain. Add `--full-extreme` to run a complete mission with 100 robots and 2,000 objectives on a connected 1,000-room map, plus one production decision turn at 100,000 rooms and 500,000 links with the same team/objective load; both rows are written to `benchmarks/results/mission_extreme.csv`. The complete 1,000-room mission includes active movers and exercises live joint planning. The maximum-map turn keeps robots at their assigned objectives to measure graph and assignment scale without triggering an expensive joint search; it is not a full mission. This provides a measured maximum-size graph and a bounded controller workload, not a completed mission at every maximum dimension simultaneously.

### Production measurements versus bounded search demonstrations

`mission_strategy_benchmark.py` runs the production `World` controller through complete small seeded missions. `mission_scalability_benchmark.py` measures complete `World.step` calls at generated scales, can complete a small mission on 100,000 rooms, and has opt-in maximum-map checks for 100,000 rooms and 500,000 links. Its complete high-load mission uses 100 robots and 2,000 objectives on a 1,000-room graph; the separate maximum-map row measures one production turn at that team/objective load. It does not claim a completed mission at all three maximum dimensions simultaneously.

During each live turn, the production controller runs a bounded joint mission-state beam search on maps of any size for up to four selected active robots. It looks up to five turns ahead and tracks positions, energy, health, cargo ownership and load, the selected robots' assigned objective statuses, visited rooms, communication state, and hostile positions. It forecasts scheduled corridor changes/collapse, hazards, room reveals, reactor shutdowns, extraction blocking, robot damage, and communication loss/restoration. It holds the current assigned goals fixed through the forecast; future task reassignments, scans, and equipment changes are not simulated. Future enemies use deterministic chase-on-detection, while patrol waypoint progression, probabilistic outcomes, and minimax policy changes are not simulated inside this search. Feasible joint actions reject shared destinations, edge swaps, energy violations, and immediate hostile threats. The chosen first moves guide live conflict resolution; the existing controller still handles the rest of the team and later replans. Limits are 64 beam states, 512 expanded states, and 50,000 generated joint actions per turn. If a limit is reached, the result is partial and reported as bounded. This is production-state lookahead, not exhaustive search of every possible mission state.

`mission_state_search_benchmark.py` remains a separate, bounded two-robot toy model, and `combined_state_space_benchmark.py` measures only the irreversible-action planning subproblem. Live production search reports the ratio of unique feasible successor states retained before beam truncation to raw joint actions generated, accumulated by search depth across turns. The printed reduction percentage describes this bounded production search workload only; it is not the percentage reduction of the theoretical full mission state space.

## Multi-robot movement coordination

Each simulation turn assigns objectives, then orders proposed moves by reward per baseline route-energy with robot ID as a deterministic tie-break. The prioritized planner reserves destination rooms and undirected passages for the turn. It replans lower-priority routes around occupied rooms and reservations, allowing safe detours while preventing two robots from entering the same room or traversing the same passage in opposite directions. Idle robots yield to an active mission when they occupy its planned route and can move to a safe neighboring room. A move is only accepted if the full conflict-free route fits the robot's remaining energy. Robots already at their assigned objective complete it without moving.

The simulation reports avoided conflicts, rerouted moves, blocked moves, and passage yields. Each robot requires at most one additional shortest-path query per turn for movement coordination, so the movement phase is O(R(E + V) log V) in the worst case for R robots, plus objective-assignment searches. Reservation state uses O(R) space beyond the pathfinder's O(V) search memory.

The live controller runs bounded full-route CBS whenever at least two robots have active routes, all have the default one-link-per-turn speed, the map has at most 2,000 rooms, and there are at most eight active robots. CBS plans discrete one-room-per-turn paths with waits and prevents shared-room and opposite-direction passage conflicts. Faster robots use the prioritized route planner, which checks every corridor in a multi-link move and stops before occupied, reserved, or hostile rooms. Before accepting a CBS solution, the simulator checks each route's energy and return-to-charger reserve. CBS optimizes sum of arrival times, not the simulator's risk-weighted cost, so the chosen path may not be the lowest-risk route. If the CBS horizon/node bound is reached, a route is infeasible, or the map/team exceeds these limits, the established prioritized planner safely handles movement for that turn. Reports expose CBS calls, successful plans, fallbacks, conflicts, search nodes, and planning time. The simulator also reports actual collisions separately from conflicts it prevents.

## Partial map knowledge and dynamic replanning

Robots can set `sensor_range` (positive integer graph hops, default 1), `movement_speed` (maximum links traversed per turn, default 1), and `reliability` (success probability from 0 to 1, default 1). A scan with `scan` ability reveals unknown rooms and links within the robot's hop radius and costs `scan_energy`. A successful movement may cross up to `movement_speed` links, stopping early at its target, a conflict, a threat, or an energy reserve. A failed movement or scan uses a deterministic seeded draw, costs no energy, and consumes that action opportunity. Reliability counters appear in the mission report. These defaults preserve the original one-link movement and adjacent-only scanning behavior.

The world can contain connections that robots have not discovered yet. Set `initially_known` to the rooms in the starting map and `initially_known_edges` to the connections visible at mission start. Navigation and task assignment use only known, open connections. Unassigned scouts select a reachable frontier by the number of unknown exits relative to travel cost, then move toward it and scan on arrival.

The sample scenario starts with a partial map. At turn 3, event E1 closes connection D-F. `World.step` applies due events before assigning tasks, records affected routes, clears cached navigation data, and plans again. Supported events include `close_edge`, `open_edge`, irreversible `corridor_collapse`, `hazard_appearance` (adds risk to links touching a room), `reactor_shutdown`, `block_extraction`, `reveal_room`, `damage_robot`, communication outages/restoration, and `hostile_behavior_change`. A blocked extraction point is excluded from artifact delivery and carried artifacts are redirected to another reachable extraction point when available. A collapsed passage cannot be reopened by a later event or irreversible action. Event counts and route impacts appear in the mission report.

The default exploration policy chooses a reachable frontier by unknown exits per estimated travel cost. Set `exploration_strategy="nearest"` when creating a `World` to use the nearest reachable frontier as a baseline. Compare both policies on the same seeded partial maps with:

    python benchmarks/exploration_strategy_benchmark.py

The benchmark writes paired results to benchmarks/results/exploration_strategy.csv and prints progress after each strategy/map run. Since each generated map has one scout and no mission objectives, it disables the multi-robot joint lookahead and measures the two frontier policies with the production route planner. Runtime is measured for every run; peak memory is traced on the first paired map only, with that representative value recorded on each strategy's first CSV row. This avoids repeating the expensive memory-traced simulation for every seed. The benchmark reports room and connection coverage, scans, energy, turns, path-search effort, runtime, and representative peak memory for 100-room maps. These generated maps isolate exploration from mission assignment and hostile behavior; they complement the full-mission benchmark rather than predict every mission outcome.

To demonstrate exploration on a fresh generated map, run:

    python benchmarks/unseen_environment_demo.py

The demo starts with one scout and no known connections in a seeded 100-room map. It prints mapping progress every ten turns and the final room/link coverage. Choose a different deterministic map with `--seed 123` or compare the nearest-frontier baseline with `--strategy nearest`.

Dynamic event input is a deterministic schedule in the scenario JSON. The current event handler supports close_edge, open_edge, damage_robot, destroy_robot, communication_loss, and communication_restore, along with the other environment events described above. Link changes invalidate navigation preprocessing and cause routes to be recalculated on the next planning pass. A `destroy_robot` event permanently removes a unit; repairs cannot reverse it.

A `communication_loss` event lists `robot_ids` and a positive `duration` in turns. Each robot keeps its last synchronized objective and a private map, then chooses routes using only its local map. Offline robots are excluded from the joint mission search and CBS. They do not receive central route detours or task reassignment; their local safety check waits if the next room or passage has just been occupied. Connected robots continue using central task assignment and route coordination. New map and cache discoveries stay private until the link returns, when they are merged and the connected controller reassigns unfinished tasks. A turn-1 outage first issues the initial synchronized assignments, then interrupts communication. A `communication_restore` event can restore selected robots early. The simulator still enforces real corridor closures and records actual collisions and local safety waits.

Run the single-robot outage example with `python main.py data/communication_outage_scenario.json`. To see two offline robots independently select the same narrow passage and later resume coordinated movement, run `python main.py data/decentralized_outage_scenario.json`. Compare no outage and several blackout durations with `python benchmarks/communication_outage_benchmark.py`; the paired CSV reports completion, energy, local route plans and safety waits, blocked moves, collisions, CBS recovery, and task reconciliation.

## Mission urgency, recovery, and scoring

Each objective may define `urgency` from 0 to 1 and an optional positive integer `deadline` turn. Assignment utility includes the urgency and deadline-pressure bonuses described in the assignment section. Urgency and deadlines affect which feasible objective is preferred; they do not override ability, route, cargo, or energy feasibility checks.

Robot state is derived from health and the `destroyed` flag: `active` means full health, `damaged` means positive but reduced health, `disabled` means zero health and recoverable, and `destroyed` means permanently lost. Ordinary hostile damage or a `damage_robot` event can disable a unit but cannot destroy it. A scheduled `destroy_robot` event explicitly marks permanent destruction. A living teammate with the `repair` ability can restore up to 25 health to one damaged or disabled robot in the same room at the start of a turn, at a cost of 1 energy. This revives a disabled robot from zero health; it does not recover destroyed hardware. Scenario fields `repair_amount` and `repair_energy` can change the repair defaults. Repairs are local and require a capable teammate and enough energy. The console reports each robot's current state and separately counts disable and destruction events.

The final score follows the project brief's categories. Since the brief does not prescribe numeric weights, the implementation defines transparent defaults that can be overridden with a `scoring` object in scenario JSON:

```text
score = 1.0 * mission rewards
      + 0.25 * newly discovered rooms
      + 10 * surviving robot fraction
      - 0.1 * energy consumed
      - 25 * disabled robots
      - 10 * incomplete objectives
      - 0.1 * (search states / 1,000)
```

Scenario overrides use the keys `mission_reward_multiplier`, `exploration_per_room`, `survival_per_robot`, `energy_per_unit`, `robot_loss`, `mission_failure`, and `search_state_per_1000` under `scoring`. Objective fields are `urgency` and `deadline`.

Mission rewards use objective and irreversible-action reward values. A robot recovered above zero health is not counted as a loss. Search-state cost combines expanded navigation nodes, minimax states, and irreversible-planning states; runtime and memory remain reported measurements rather than machine-dependent score terms. `score_breakdown` exposes every component, and the terminal summary prints them separately. The score is a current mission-state score until the simulation stops.

## Irreversible action evaluation

`src/decision_planning.py` evaluates permanent actions before execution. An action can open or close existing connections and has a room, required ability, energy cost, and immediate reward. The evaluator estimates the robot's travel and action cost, then compares the best current objective-assignment utility with utility after moving the robot, deducting that cost, and applying the action's effects to a cloned world. If charging stations exist, it rejects actions that leave the robot without enough energy to reach one. It recommends the action only when its immediate value plus the projected change in remaining mission utility is positive. In a live simulation, actions in the same `choice_group` are evaluated when a capable robot is already at their room, and the best positive-value option is executed once. The original evaluation stays side-effect free; execution happens only inside `World.step`.

Run the irreversible-action example with:

    python benchmarks/irreversible_decision_demo.py

The example prints a recommendation, immediate reward, projected future mission value, and estimated total benefit for each option. It contrasts a modest reward that opens a shorter route with a larger immediate reward that seals the only route to a valuable objective. The standalone example evaluates each option independently from the same starting state. During a live simulation, the planner searches up to five compatible action groups ahead, accounting for map changes, robot position, and energy. A capable robot is assigned to travel to the room for the first positive-value action and executes it only after arrival; route, action, and return-to-charger energy are reserved. The search is capped at 10,000 states per planning turn and replans after the action is complete. It remains a bounded lookahead, not a guarantee over the entire mission horizon.

The planner tracks the map, robot resources and locations, objective status, cargo/equipment, hostile positions, and discovered rooms in its state key. A small benchmark for repeated action choices measures duplicate/dominance pruning:

    python benchmarks/combined_state_space_benchmark.py

This measures the irreversible-action planning subproblem, not the entire production mission state space.

## Hostile machine behavior

Scenario JSON can include hostile machines with a starting room, patrol waypoints, detection range, attack range, damage, and a strategy. `pursuit` follows patrol waypoints until a living robot is detected, then follows a shortest-hop route to the nearest detected robot. `minimax` uses a cached, two-round zero-sum distance search: the robot maximizes separation and the hostile minimizes it. `probabilistic` samples between pursuit and patrol using an adaptive pursuit chance. Each hostile begins with `pursuit_probability` and `learning_rate`; when a robot moves closer or farther while inside the hostile's detection range, a smoothed approach/retreat estimate adjusts that chance. The update is deterministic, bounded, and reported in the mission log. Sampling remains reproducible from the scenario `seed`, turn, and hostile ID for the same observed history. For route safety, the planner includes both possible next moves and nearby follow-up rooms, even though the simulation executes only the sampled behavior. Hostiles attack robots that end a turn within attack range. Reports count minimax states, sampled choices, learned movement observations, encounters, attacks, health, and losses.

Run the probabilistic hostile example with `python main.py data/probabilistic_hostile_scenario.json`. Its learned policy is intentionally small and interpretable: it updates one pursuit probability from observed approach/retreat behavior; it is not a learned world model or reinforcement-learning agent. MCTS and combat/equipment choices are not implemented.

Run the small hostile-response example with:

    python main.py data/hostile_scenario.json

The default sample mission remains available with `python main.py`.

## Coverage and measured limits

Current coverage includes BFS/DFS baselines, Dijkstra/A* comparison, incremental LPA* replanning after edge changes, Hungarian/greedy task assignment with urgency and deadlines, bounded CBS in live movement coordination with a prioritized fallback, energy/recharging/cargo constraints, dynamic-programming and branch-and-bound equipment allocation with a greedy baseline, in-mission energy/equipment recovery, partial-map exploration comparison, bounded irreversible-action lookahead, local robot repair, the full weighted mission-score categories, dynamic route replanning, private map exploration and reconciliation during communication outages, robot-specific sensor range and movement speed, seeded movement/scan reliability, and shallow minimax plus adaptive seeded probabilistic hostile behavior. Benchmark CSVs and report charts are generated separately from the live simulation.

The end-to-end controller benchmark compares the combined hybrid setup (optimal matching, information-gain exploration, bounded joint planning, and CBS) against a simple baseline (greedy assignment, nearest-frontier exploration, no joint lookahead, and fixed-priority coordination) on the same seeded mission variants. It records completion, score, energy, collisions, blocked moves, runtime, search effort, and optionally peak Python memory. Runtime is measured in an untraced pass; `--measure-memory` adds a separate pass that starts tracing before `World` construction. The peak therefore includes the world graph and simulation allocations, but excludes the prebuilt scenario input and Python interpreter baseline. Run `python benchmarks/hybrid_controller_benchmark.py --measure-memory`; use `--scenarios 40` for a larger paired sample. Results are written to `benchmarks/results/hybrid_controller.csv`. This is a controlled end-to-end comparison, not proof that the hybrid configuration wins on every map or a substitute for isolated algorithm comparisons.

The checked-in run uses 20 paired seeds (`20261208`–`20261227`), with a 30-turn cap. The hybrid profile completed all objectives in 55% of missions and completed 77% of objectives on average; the simple profile reached 40% and 71%. Mean score was 37.96 versus 31.23. Mean simulation time was 573.5 ms versus 6.3 ms on the machine used for this run, reflecting the additional planning effort. Mean peak Python memory was 1.05 MiB versus 0.03 MiB, measured from `World` construction through mission completion. Both profiles recorded zero physical collisions; the hybrid profile had 30.9 blocked moves per run versus 38.5 for the baseline. This is evidence from a small generated scenario family, not a universal performance guarantee. Joint-state counts and results per seed are included in the CSV.

The chart generator also creates four hybrid-controller figures for mission quality, runtime, peak memory, and search effort. It requires the hybrid CSV to contain memory measurements, so run the benchmark with `--measure-memory` before refreshing all figures with `python benchmarks/create_result_charts.py`.

The remaining scope is narrower than the full brief in these areas:

- Live joint mission planning is a bounded five-turn search with beam, state, and action limits; it forecasts scheduled map/resource/communication events and tracks cargo ownership. It plans only the four highest-priority active robots, uses a conservative pursuit threat model, and does not include future reassignment or every stochastic hostile outcome. The `--full-extreme` benchmark validates a completed 100-robot/2,000-objective mission on 1,000 rooms and a separate one-turn production measurement on 100,000 rooms and 500,000 links at that team/objective load; a completed mission at all three maximum dimensions remains unmeasured.
- Hostile minimax is limited to two rounds. Probabilistic hostiles adapt one pursuit chance from observed approach/retreat steps; this simple online estimate does not learn a full policy, and MCTS is not implemented.
- Equipment is allocated at setup and reallocated when a recoverable equipment cache is collected. Recovered equipment is added to a shared inventory; private equipment inventories and handoff time are not modeled.
- Dynamic events now include door changes, permanent corridor collapse, added hazards, reactor shutdown, blocked extraction points, room revelation, robot damage/destruction, communication outages/restoration, and hostile behavior changes. Offline robots use private maps and cached tasks, plan their own routes, and wait locally for immediate safety; connected robots use centralized conflict coordination. Objectives are reconciled centrally after reconnection.
- `sensor_range` is measured in graph hops, `movement_speed` in corridor links per turn, and `reliability` applies to movement and scanning only. Reliability uses a reproducible seeded draw; component wear, action-specific failure rates, and reliability learning are not modeled.
- Objective urgency/deadlines, local repair recovery, and all categories in the brief's scoring formula are modeled. Scoring weights are explicit defaults because the brief leaves them to the team; repair requires an active co-located robot with the repair ability.
- A* versus Dijkstra measures path-search expansions. Live joint search reports bounded workload reduction from raw joint actions to unique feasible successor states. This empirical percentage is scoped to the explored depth and limits; the theoretical full production mission state space is still too large to enumerate exactly.

Run the bounded joint mission-state experiment with:

    python benchmarks/mission_state_search_benchmark.py

It explores a two-robot example containing energy, health, task completion, visited rooms, and a hostile. Its percentage compares raw joint-action combinations with feasible and unique states; it is a controlled demonstration, not a reduction metric for the live controller.

The basic simulation runs in the terminal. The brief says a basic 2D visualization is sufficient, but the required algorithmic work and experimental evidence take priority over a visual interface.

## Conflict-Based Search comparison

The multi-agent planner in `src/multi_agent.py` implements Conflict-Based Search (CBS) and a fixed-priority space-time baseline. The production simulation also uses this CBS solver for live coordination within the map/team bounds described above; the benchmark compares it against the baseline. Both plan discrete one-room-per-turn routes with wait actions. CBS detects the earliest shared-room or opposite-direction passage conflict, branches by adding an agent-specific constraint, and replans only the constrained agent. It minimizes the sum of arrival times within the configured horizon. The solver itself does not optimize energy or risk and assumes identical one-room-per-turn movement; the live controller checks energy feasibility after planning. It returns status, paths, arrival times, high-level expansions, low-level searches, expanded low-level states, and detected conflicts.

Example for planning already-assigned robot goals:

    from src.multi_agent import conflict_based_search

    starts = {robot.id: robot.position for robot in world.robots}
    goals = {"R1": "E", "R2": "D", "R3": "F"}
    result = conflict_based_search(world.graph, starts, goals)
    if result.status == "solved":
        print(result.paths)

Run the comparison benchmark:

    python benchmarks/multi_agent_benchmark.py

The benchmark writes to benchmarks/results/multi_agent.csv. Its priority-trap case shows CBS reducing the sum of arrival times from 4 to 3; the 4x4 crossing case gives both solvers a score of 18, while CBS expands three high-level nodes. Runtime depends on the computer and Python version. These are small controlled cases, not evidence that CBS scales to the 100-robot extreme dataset.

The CBS high-level search can grow exponentially with the number of conflicts. The implementation bounds both time horizon and high-level node count; a successful result is optimal for sum of arrival times within the horizon, while high_level_limit means optimality was not established before the resource bound. A low-level BFS takes O(H(V + E)) time and O(HV) space for horizon H. With L expanded CBS nodes and A agents, the bounded worst-case work is O(L A H(V + E)); high-level memory is O(L A H). Fixed-priority planning takes O(A H(V + E)) time but can return a worse solution or fail under an unlucky order.
