# OMEGA PROTOCOL — starter base

A small, dependency-free Python simulation for autonomous exploration of an unknown megastructure.

## Run

Python 3.10 or newer is required. From this directory, run:

```powershell
python main.py
```

## Included

- A graph of rooms and connections with travel cost, energy cost, risk, and connection status.
- Robots with roles, positions, energy, and abilities.
- Objectives with rewards and required abilities.
- Dijkstra pathfinding over known, open connections, with risk included in route cost.
- Greedy objective assignment based on reward-to-travel-energy ratio.
- Simulation turns that move robots, consume energy, and record completed objectives.
- An example scenario in `data/scenario.json`.

## Project structure

- `main.py` — runs the example
- `src/omega.py` — world model, navigation, assignment, and simulation
- `data/scenario.json` — initial map, robots, and objectives

## Suggested next steps

1. Add tests for shortest paths, unreachable objectives, and energy consumption.
2. Compare Dijkstra with A* on larger generated maps.
3. Prevent collisions and reserve connections for robots by turn.
4. Add unknown rooms and a scouting action that reveals neighboring rooms.
5. Add dynamic events (closed doors, damage, hostile machines) and replanning.
6. Track metrics: objective success, energy, time, explored nodes, and planning time.

## Current limitations

This is a learning scaffold, not a complete system. Assignment is greedy, multiple robots can enter the same room, and there is no combat, damage, or recharging. Add reverse connections explicitly when a corridor should be traversable in both directions.
