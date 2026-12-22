"""Printing helpers, so every subcommand prints aligned, labelled tables."""
from __future__ import annotations


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def table(headers: list[str], rows: list[list]) -> None:
    cells = [headers] + [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for index, row in enumerate(cells):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if index == 0:
            print("  ".join("-" * w for w in widths))


SHARED = "8 logical CPUs that share physical cores with other work"


def load_average() -> float:
    with open("/proc/loadavg") as handle:
        return float(handle.read().split()[0])
