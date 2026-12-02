from pathlib import Path
from src.omega import load_world

world = load_world(Path(__file__).parent / "data" / "scenario.json")
print("OMEGA PROTOCOL - starter simulation")
print(world.summary())
for _ in range(12):
    events = world.step()
    if events:
        print(f"\nTurn {world.turn}")
        print("\n".join("  " + event for event in events))
    if all(o.complete for o in world.objectives):
        break
print("\nFinal state")
print(world.summary())
print("Discovered rooms:", ", ".join(sorted(world.discovered)))
print(
    "Pathfinding metrics:",
    f"{world.search_metrics['calls']} searches,",
    f"{world.search_metrics['expanded_nodes']} expanded nodes,",
    f"{world.search_metrics['frontier_pushes']} frontier pushes",
)
