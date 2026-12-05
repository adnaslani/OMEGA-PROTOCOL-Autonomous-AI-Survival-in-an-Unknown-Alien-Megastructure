from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def print_title(title: str, subtitle: str | None = None) -> None:
    print("OMEGA PROTOCOL")
    print(title)
    print("=" * max(15, len(title)))
    if subtitle:
        print(subtitle)


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def print_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    rendered_rows = [[str(value) for value in row] for row in rows]
    if not rendered_rows:
        return
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rendered_rows))
        for index in range(len(headers))
    ]
    print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rendered_rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def print_facts(rows: Iterable[tuple[str, object]]) -> None:
    rendered_rows = [(str(label), str(value)) for label, value in rows]
    label_width = max((len(label) for label, _ in rendered_rows), default=0)
    for label, value in rendered_rows:
        print(f"{label.ljust(label_width)}  {value}")


def format_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)
