"""Portable text and offline HTML renderers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path

from .report import Report


def as_list(reports: Report | Iterable[Report]) -> list[Report]:
    values = [reports] if isinstance(reports, Report) else list(reports)
    if not values or any(not report.cases for report in values):
        raise ValueError("at least one report with a case is required")
    return values


def to_json(reports: Report | Iterable[Report]) -> str:
    """Always emit an array, even for one report."""
    return (
        json.dumps([r.to_dict() for r in as_list(reports)], indent=2, allow_nan=False) + "\n"
    )


def to_html(reports: Report | Iterable[Report]) -> str:
    """Build a standalone HTML file. Never interpret a report's text as markup."""
    data = (
        to_json(reports)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    template = files("lossroute").joinpath("viewer.html").read_text(encoding="utf-8")
    return template.replace("__LOSSROUTE_DATA__", data)


def write_html(path: str | Path, reports: Report | Iterable[Report]) -> None:
    Path(path).write_text(to_html(reports), encoding="utf-8")


def _number(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.6g}"


def to_text(reports: Report | Iterable[Report]) -> str:
    lines = []
    for r in as_list(reports):
        lines.append(f"{r.status.upper()}  {r.name}  [{r.objective}, {r.method}]")
        for c in r.cases:
            findings = ", ".join(c.findings) or "pass"
            lines.append(f"  {c.label}  {findings}" + (f" ({c.detail})" if c.detail else ""))
            if c.observed is None:
                continue
            moved = "n/a" if c.moved_share is None else f"{100 * c.moved_share:.4g}%"
            lines.append(f"    scale {_number(c.scale)}  moved {moved}")
            if c.batch.shape[0] * c.batch.shape[1] <= 24:
                lines.append("    expected -> measured")
                for exp, obs in zip(c.expected, c.observed, strict=True):
                    lines.append(
                        "    "
                        + "  ".join(map(_number, exp))
                        + " -> "
                        + "  ".join(map(_number, obs))
                    )
            if c.witness is not None:
                w = c.witness
                points = ", ".join(f"({i},{j})" for i, j in w.active[:6]) or "none"
                if len(w.active) > 6:
                    points += f" and {len(w.active) - 6} more"
                measured = (
                    f"predicted {_number(w.predicted)}"
                    if w.replayed is None
                    else f"replayed {_number(w.replayed)}"
                )
                lines.append(
                    f"    ones at {points}  expected {_number(w.expected)}  {measured}"
                )
    return "\n".join(lines)
