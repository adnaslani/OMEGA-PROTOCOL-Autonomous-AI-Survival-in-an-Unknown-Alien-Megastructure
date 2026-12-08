# OMEGA PROTOCOL

OMEGA PROTOCOL is a Python simulation of a team of autonomous robots exploring an unknown alien megastructure. The robots discover rooms, complete objectives, recover resources and artifacts, avoid hostile machines, respond to changing conditions, and try to evacuate safely. The environment is represented as a graph: rooms are nodes and passages are edges.

The project explores how navigation, task assignment, robot coordination, resource management, and planning can work together in a changing environment.

## Tools and technologies

- **Python 3.10 or newer** for the simulator, algorithms, benchmarks, and tests.
- **JSON** files to define mission scenarios.
- Python's built-in **`unittest`** module for automated tests; no third-party packages are required.
- **CSV** files for benchmark results and **SVG** files for generated charts.
- Algorithms implemented in the project include BFS, DFS, Dijkstra, A*, LPA*, Hungarian assignment, greedy assignment, Conflict-Based Search (CBS), dynamic programming, branch-and-bound, minimax, and bounded joint mission planning.

## Run the simulation

Open PowerShell in the project folder and run the default mission:

```powershell
python main.py
```

Run a particular scenario by passing its JSON file:

```powershell
python main.py data/scenario.json
python main.py data/probabilistic_hostile_scenario.json
python main.py data/communication_outage_scenario.json
```

Other example scenarios are in `data/`, including charging, equipment, recovered resources, hostile behavior, irreversible decisions, and robot rescue.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

## Run benchmarks

Run individual experiments from the project folder. Results are saved under `benchmarks/results/`.

```powershell
# Navigation algorithms
python benchmarks/navigation_benchmark.py

# Robot and task assignment
python benchmarks/task_allocation_benchmark.py

# Multi-robot route coordination: prioritized planning vs CBS
python benchmarks/multi_agent_benchmark.py

# Exploration strategies (the default run may take a while)
python benchmarks/exploration_strategy_benchmark.py --scenarios 3

# End-to-end hybrid controller comparison, including a separate memory pass
python benchmarks/hybrid_controller_benchmark.py --measure-memory

# Compare greedy and optimal task assignment in full missions
python benchmarks/mission_strategy_benchmark.py

# Compare irreversible-action strategies
python benchmarks/irreversible_strategy_benchmark.py
```

Scalability runs can take substantially longer. Start with the standard profiles; run the maximum map separately when needed:

```powershell
python benchmarks/mission_scalability_benchmark.py --target-scales
python benchmarks/mission_scalability_benchmark.py --maximum-only
```

The maximum-map run measures a **single production simulation turn**, not a completed mission. Full extreme runs are available, but can take several minutes:

```powershell
python benchmarks/mission_scalability_benchmark.py --full-extreme
```

The maximum-map benchmark measures one simulation turn. Each CSV records the workload used for its results.

## Create charts

Generate or refresh the SVG charts from the benchmark CSV files:

```powershell
python benchmarks/create_result_charts.py
```

Charts are saved under `reports/figures/`. This command uses existing CSV results; it does not rerun benchmarks.

## Project files

- `main.py` — command-line entry point.
- `data/` — example mission scenarios in JSON.
- `src/` — simulator and algorithm implementations.
- `tests/` — automated tests.
- `benchmarks/` — benchmark programs and saved CSV results.
- `reports/figures/` — generated SVG charts.

## Scope and limitations

CBS and joint mission planning use bounded searches and may fall back to simpler planning when their limits are reached. Hostile minimax searches only a few turns ahead, while probabilistic hostiles adapt their pursuit chance from observed robot movements. A complete mission at the maximum map and team sizes has not been measured; the 100,000-room, 500,000-link result covers one simulation turn.
