from __future__ import annotations

"""Create report-ready SVG figures from the saved benchmark CSV files."""

import argparse
import csv
import html
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
COLORS = ("#137C8B", "#E27D60", "#5064A8", "#79A64A")
INK = "#172B3A"
GRID = "#DCE4E8"
MUTED = "#5E707D"


def read_rows(filename: str) -> list[dict[str, str]]:
    path = RESULTS / filename
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(rows: list[dict[str, str]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return statistics.mean(values) if values else 0.0


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def grouped_bar_chart(
    output: Path,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    ylabel: str,
    *,
    note: str = "",
    percent: bool = False,
) -> None:
    width, height = 1400, 820
    left, right, top, bottom = 140, 70, 175, 155
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max((value for _, values in series for value in values), default=1.0)
    y_max = 100.0 if percent else max(1.0, maximum * 1.2)
    if not percent:
        magnitude = 10 ** max(0, len(str(int(y_max))) - 1)
        y_max = ((int(y_max / magnitude) + 1) * magnitude) if y_max >= 10 else round(y_max, 1)
    ticks = 5
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{left}" y="66" fill="{INK}" font-size="38" font-weight="700" font-family="Segoe UI, Arial, sans-serif">{esc(title)}</text>',
        f'<text x="{left}" y="108" fill="{MUTED}" font-size="21" font-family="Segoe UI, Arial, sans-serif">{esc(subtitle)}</text>',
    ]
    for tick in range(ticks + 1):
        value = y_max * tick / ticks
        y = top + plot_h - plot_h * tick / ticks
        label = f"{value:.0f}%" if percent else f"{value:,.0f}" if y_max >= 10 else f"{value:.1f}"
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        pieces.append(f'<text x="{left - 18}" y="{y + 7:.1f}" text-anchor="end" fill="{MUTED}" font-size="17" font-family="Segoe UI, Arial, sans-serif">{label}</text>')
    pieces.append(f'<text x="34" y="{top + plot_h / 2:.1f}" transform="rotate(-90 34 {top + plot_h / 2:.1f})" text-anchor="middle" fill="{INK}" font-size="19" font-family="Segoe UI, Arial, sans-serif">{esc(ylabel)}</text>')
    group_w = plot_w / max(1, len(categories))
    slot_w = group_w * 0.72 / max(1, len(series))
    bar_w = slot_w * 0.72
    for category_index, category in enumerate(categories):
        group_left = left + category_index * group_w + group_w * 0.14
        for series_index, (series_name, values) in enumerate(series):
            value = values[category_index]
            bar_h = max(0, plot_h * value / y_max)
            x = group_left + series_index * slot_w + (slot_w - bar_w) / 2
            y = top + plot_h - bar_h
            color = COLORS[series_index % len(COLORS)]
            pieces.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="7" fill="{color}"/>')
            label = f"{value:.1f}%" if percent else f"{value:,.1f}" if value < 100 else f"{value:,.0f}"
            pieces.append(f'<text x="{x + bar_w / 2:.1f}" y="{max(top + 17, y - 10):.1f}" text-anchor="middle" fill="{INK}" font-size="16" font-weight="600" font-family="Segoe UI, Arial, sans-serif">{label}</text>')
        pieces.append(f'<text x="{left + (category_index + 0.5) * group_w:.1f}" y="{top + plot_h + 38}" text-anchor="middle" fill="{INK}" font-size="18" font-family="Segoe UI, Arial, sans-serif">{esc(category)}</text>')
    legend_y = height - 65
    total_legend_w = len(series) * 245
    legend_x = (width - total_legend_w) / 2
    for index, (name, _) in enumerate(series):
        x = legend_x + index * 245
        pieces.append(f'<rect x="{x:.1f}" y="{legend_y}" width="22" height="22" rx="4" fill="{COLORS[index % len(COLORS)]}"/>')
        pieces.append(f'<text x="{x + 33:.1f}" y="{legend_y + 18}" fill="{INK}" font-size="17" font-family="Segoe UI, Arial, sans-serif">{esc(name)}</text>')
    if note:
        pieces.append(f'<text x="{left}" y="{height - 21}" fill="{MUTED}" font-size="14" font-family="Segoe UI, Arial, sans-serif">{esc(note)}</text>')
    pieces.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(pieces), encoding="utf-8")


def line_chart(output: Path, title: str, subtitle: str, labels: list[str], values: list[float], ylabel: str) -> None:
    width, height = 1400, 820
    left, right, top, bottom = 140, 80, 175, 150
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max(values, default=1)
    y_max = min(100, max(10, ((int(maximum / 10) + 1) * 10)))
    coordinates = []
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{left}" y="66" fill="{INK}" font-size="38" font-weight="700" font-family="Segoe UI, Arial, sans-serif">{esc(title)}</text>',
        f'<text x="{left}" y="108" fill="{MUTED}" font-size="21" font-family="Segoe UI, Arial, sans-serif">{esc(subtitle)}</text>',
    ]
    for tick in range(6):
        value = y_max * tick / 5
        y = top + plot_h - plot_h * tick / 5
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1.5"/>')
        pieces.append(f'<text x="{left - 18}" y="{y + 7:.1f}" text-anchor="end" fill="{MUTED}" font-size="17" font-family="Segoe UI, Arial, sans-serif">{value:.0f}%</text>')
    for index, value in enumerate(values):
        x = left + (plot_w * index / max(1, len(values) - 1))
        y = top + plot_h - plot_h * value / y_max
        coordinates.append((x, y))
        pieces.append(f'<text x="{x:.1f}" y="{top + plot_h + 38}" text-anchor="middle" fill="{INK}" font-size="18" font-family="Segoe UI, Arial, sans-serif">{esc(labels[index])}</text>')
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)
    pieces.append(f'<polyline points="{polyline}" fill="none" stroke="{COLORS[0]}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
    for (x, y), value in zip(coordinates, values):
        pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{COLORS[0]}" stroke="#FFFFFF" stroke-width="3"/>')
        pieces.append(f'<text x="{x:.1f}" y="{y - 18:.1f}" text-anchor="middle" fill="{INK}" font-size="17" font-weight="600" font-family="Segoe UI, Arial, sans-serif">{value:.1f}%</text>')
    pieces.append(f'<text x="34" y="{top + plot_h / 2:.1f}" transform="rotate(-90 34 {top + plot_h / 2:.1f})" text-anchor="middle" fill="{INK}" font-size="19" font-family="Segoe UI, Arial, sans-serif">{esc(ylabel)}</text>')
    pieces.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(pieces), encoding="utf-8")


def create_charts(output_dir: Path) -> list[Path]:
    created = []
    nav = read_rows("navigation.csv")
    sizes = sorted({int(row["nodes"]) for row in nav})
    created.append(output_dir / "navigation_expansions.svg")
    grouped_bar_chart(
        created[-1], "Navigation search effort", "BFS, DFS, Dijkstra, and A* on identical weighted maps",
        [f"{size:,} rooms" for size in sizes],
        [(algorithm.upper() if algorithm == "astar" else algorithm.title(), [float(next(row["expanded_nodes"] for row in nav if int(row["nodes"]) == size and row["algorithm"] == algorithm)) for size in sizes]) for algorithm in ("bfs", "dfs", "dijkstra", "astar")],
        "Expanded rooms", note="Expansion counts share the same maps. BFS minimizes hops and DFS is not optimal; Dijkstra and A* return equal-cost weighted routes.",
    )
    incremental = [row for row in nav if row["algorithm"] == "lpa*"]
    if incremental and "dijkstra_replan_expanded_nodes" in incremental[0]:
        incremental_sizes = sorted({int(row["nodes"]) for row in incremental})
        created.append(output_dir / "navigation_incremental_updates.svg")
        grouped_bar_chart(
            created[-1], "Incremental replanning effort", "One initial route plus three edge-cost updates",
            [f"{size:,} rooms" for size in incremental_sizes],
            [
                ("LPA* incremental", [float(next(row["expanded_nodes"] for row in incremental if int(row["nodes"]) == size)) for size in incremental_sizes]),
                ("Fresh Dijkstra each time", [float(next(row["dijkstra_replan_expanded_nodes"] for row in incremental if int(row["nodes"]) == size)) for size in incremental_sizes]),
            ],
            "Total expanded rooms across four route queries",
            note="Every LPA* result is checked against a fresh Dijkstra route after each update; fewer expansions are workload-dependent.",
        )
        created.append(output_dir / "navigation_incremental_runtime.svg")
        grouped_bar_chart(
            created[-1], "Incremental replanning runtime", "LPA* updates versus four fresh Dijkstra searches",
            [f"{size:,} rooms" for size in incremental_sizes],
            [
                ("LPA* incremental", [float(next(row["median_runtime_ms"] for row in incremental if int(row["nodes"]) == size)) for size in incremental_sizes]),
                ("Fresh Dijkstra each time", [float(next(row["dijkstra_replan_median_ms"] for row in incremental if int(row["nodes"]) == size)) for size in incremental_sizes]),
            ],
            "Total time across four route queries (ms)",
            note="State reuse does not guarantee lower runtime; setup and search measurement scopes are documented in the CSV.",
        )

    assignment = read_rows("task_allocation.csv")
    datasets = [name for name in ("small", "medium", "large", "extreme") if any(row["dataset"] == name for row in assignment)]
    created.append(output_dir / "task_allocation_utility.svg")
    grouped_bar_chart(
        created[-1], "Task allocation quality", "Total utility across increasing team and task sizes",
        [name.title() for name in datasets],
        [(method.title(), [float(next(row["total_utility"] for row in assignment if row["dataset"] == name and row["method"] == method)) for name in datasets]) for method in ("greedy", "hungarian")],
        "Total assigned utility", note="Synthetic assignment benchmark; methods receive the same utility matrix.",
    )

    exploration = read_rows("exploration_strategy.csv")
    policies = ("nearest", "information_gain")
    created.append(output_dir / "exploration_energy.svg")
    grouped_bar_chart(
        created[-1], "Exploration energy use", "Mean energy consumed over paired unseen-map scenarios",
        ["100-room maps"],
        [(policy.replace("_", " ").title(), [mean([row for row in exploration if row["strategy"] == policy], "energy_consumed")]) for policy in policies],
        "Mean energy", note="Both policies mapped all rooms and links in the saved benchmark runs.",
    )

    mission = read_rows("mission_strategy.csv")
    strategies = ("greedy", "optimal")
    created.append(output_dir / "mission_quality.svg")
    grouped_bar_chart(
        created[-1], "Full mission outcomes", "Mean success and objective completion over seeded scenarios",
        ["Missions completed", "Objectives completed"],
        [(strategy.title(), [100 * mean([row for row in mission if row["strategy"] == strategy], key) for key in ("mission_success", "objective_completion_rate")]) for strategy in strategies],
        "Completion rate", percent=True,
        note="Percentages are averaged across the 20 paired scenario variants in the CSV.",
    )

    hybrid = read_rows("hybrid_controller.csv")
    if not hybrid or any(row.get("memory_measured") != "1" for row in hybrid):
        raise ValueError(
            "Hybrid-controller memory is missing. Run "
            "python benchmarks/hybrid_controller_benchmark.py --measure-memory first."
        )
    profiles = ("hybrid", "baseline")
    profile_rows = {
        profile: [row for row in hybrid if row["profile"] == profile]
        for profile in profiles
    }
    profile_labels = (("hybrid", "Hybrid"), ("baseline", "Simple baseline"))

    created.append(output_dir / "hybrid_controller_quality.svg")
    grouped_bar_chart(
        created[-1], "Hybrid controller mission quality", "Paired end-to-end mission outcomes",
        ["Missions completed", "Objectives completed"],
        [
            (label, [
                100 * mean(profile_rows[profile], "mission_success"),
                100 * mean(profile_rows[profile], "objective_completion_rate"),
            ])
            for profile, label in profile_labels
        ],
        "Completion rate", percent=True,
        note=f"Averages from {len({row['seed'] for row in hybrid})} paired, seeded maps; each mission is capped at 30 turns.",
    )

    created.append(output_dir / "hybrid_controller_runtime.svg")
    grouped_bar_chart(
        created[-1], "Hybrid controller runtime", "Mean full-simulation runtime per paired mission",
        ["Mission runtime"],
        [(label, [mean(profile_rows[profile], "elapsed_ms")]) for profile, label in profile_labels],
        "Runtime (ms)",
        note="Runtime is measured without memory tracing; results depend on the machine and Python version.",
    )

    created.append(output_dir / "hybrid_controller_memory.svg")
    grouped_bar_chart(
        created[-1], "Hybrid controller memory", "Peak traced Python memory per mission",
        ["Mission memory"],
        [
            (label, [mean(profile_rows[profile], "peak_python_memory_bytes") / (1024 * 1024)])
            for profile, label in profile_labels
        ],
        "Peak Python memory (MiB)",
        note="Includes World construction and the simulation; excludes the prebuilt scenario input and interpreter baseline.",
    )

    created.append(output_dir / "hybrid_controller_search.svg")
    grouped_bar_chart(
        created[-1], "Hybrid controller search effort", "Mean states expanded by planning components",
        ["Joint mission states", "Navigation search nodes"],
        [
            (label, [
                mean(profile_rows[profile], "joint_expanded_states"),
                mean(profile_rows[profile], "path_search_expanded_nodes"),
            ])
            for profile, label in profile_labels
        ],
        "Expanded states / nodes",
        note="The baseline disables joint-state lookahead; its navigation-search work is still counted.",
    )

    multi = read_rows("multi_agent.csv")
    scenarios = list(dict.fromkeys(row["scenario"] for row in multi))
    created.append(output_dir / "multi_agent_cost.svg")
    grouped_bar_chart(
        created[-1], "Multi-agent route cost", "CBS compared with prioritized planning",
        [name.replace("_", " ").title() for name in scenarios],
        [(solver.upper() if solver == "cbs" else solver.title(), [float(next(row["sum_of_costs"] for row in multi if row["scenario"] == name and row["solver"] == solver)) for name in scenarios]) for solver in ("prioritized", "cbs")],
        "Sum of arrival times", note="CBS improves the priority-trap case and matches the baseline on the crossing grid.",
    )

    equipment = read_rows("equipment_allocation.csv")
    created.append(output_dir / "equipment_value.svg")
    grouped_bar_chart(
        created[-1], "Equipment allocation value", "Dynamic programming, branch-and-bound, and greedy",
        ["Seeded item pool"],
        [(row["strategy"].replace("_", " ").title(), [float(row["total_value"])]) for row in equipment],
        "Total equipment value", note="Small seeded loadout; DP and completed branch-and-bound searches are exact.",
    )

    states = read_rows("mission_state_search.csv")
    states.sort(key=lambda row: int(row["horizon"]))
    created.append(output_dir / "mission_state_reduction.svg")
    line_chart(
        created[-1], "Joint mission state pruning", "Raw joint actions reduced by constraints and duplicate-state elimination",
        [f"{row['horizon']} turn" if int(row["horizon"]) == 1 else f"{row['horizon']} turns" for row in states],
        [float(row["search_space_reduction_pct"]) for row in states],
        "Search-space reduction",
    )

    scale = read_rows("mission_scalability.csv")
    scale.sort(key=lambda row: int(row["rooms"]))

    def scale_label(row: dict[str, str]) -> str:
        profile = {
            "scaled_tree": "scaled",
            "small_target": "small target",
            "medium_target": "medium target",
            "large_target": "large target",
        }.get(row.get("scale_profile", ""), row.get("scale_profile", "scale"))

        def short_count(value: str) -> str:
            number = int(value)
            return f"{number // 1_000}k" if number >= 1_000 and number % 1_000 == 0 else f"{number:,}"

        return (
            f"{profile} {short_count(row['rooms'])} rooms / "
            f"{short_count(row['edges'])} links"
        )

    scale_labels = [
        scale_label(row)
        for row in scale
    ]
    created.append(output_dir / "mission_scalability_runtime.svg")
    grouped_bar_chart(
        created[-1], "Integrated planning runtime", "One complete simulation turn on generated connected maps",
        scale_labels,
        [("One-turn mission", [float(row["elapsed_ms"]) for row in scale])],
        "Runtime (ms)",
        note="Untraced runtime; separate memory replay. Each profile uses a different team/objective workload.",
    )

    measured_memory = [row for row in scale if row.get("peak_memory_bytes")]
    created.append(output_dir / "mission_scalability_memory.svg")
    grouped_bar_chart(
        created[-1], "Integrated planning memory", "Peak traced memory during one full simulation turn",
        [scale_label(row) for row in measured_memory],
        [("One-turn mission", [float(row["peak_memory_bytes"]) / (1024 * 1024) for row in measured_memory])],
        "Peak memory (MiB)",
        note="Separate traced World.step replay; graph/world baseline is excluded. Large target skips tracing.",
    )
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Create SVG charts from existing OMEGA benchmark CSV files.")
    parser.add_argument("--output", type=Path, default=Path("reports/figures"), help="chart output folder")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    charts = create_charts(output)
    print(f"Created {len(charts)} SVG charts:")
    for chart in charts:
        print(f"  {chart.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
