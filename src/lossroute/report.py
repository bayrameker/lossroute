"""Check both the amount of weight and its distribution across targets."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from .reference import Batch, Grid, Objective, coefficients, number

Status = Literal["pass", "mismatch", "inconclusive"]


def total(grid: Grid) -> float:
    return math.fsum(v for row in grid for v in row)


@dataclass(frozen=True)
class Tolerance:
    atol: float
    rtol: float

    def __post_init__(self) -> None:
        if number(self.atol, "atol") < 0 or number(self.rtol, "rtol") < 0:
            raise ValueError("tolerances must be nonnegative")

    def close(self, actual: float, expected: float) -> bool:
        return abs(actual - expected) <= self.atol + self.rtol * abs(expected)


@dataclass(frozen=True)
class Witness:
    """A binary grid exposing the largest absolute gap under the inferred maps."""

    active: tuple[tuple[int, int], ...]
    expected: float
    predicted: float
    replayed: float | None = None

    def grid(self, batch: Batch) -> Grid:
        active = set(self.active)
        n, m = batch.shape
        return tuple(tuple(float((i, j) in active) for j in range(m)) for i in range(n))

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": [list(x) for x in self.active],
            "expected": self.expected,
            "predicted": self.predicted,
            "replayed": self.replayed,
        }


def _witness(expected: Grid, observed: Grid, offset: float) -> Witness:
    # A linear objective on a box attains its extremes at vertices. Only two
    # candidates are needed, even for thousands of target positions.
    def side(sign: int) -> Witness:
        coords = tuple(
            (i, j)
            for i, row in enumerate(expected)
            for j, v in enumerate(row)
            if sign * (observed[i][j] - v) > 0
        )
        return Witness(
            coords,
            math.fsum(expected[i][j] for i, j in coords),
            number(offset + math.fsum(observed[i][j] for i, j in coords), "prediction"),
        )

    return max(
        (side(1), side(-1)), key=lambda w: (abs(w.predicted - w.expected), -len(w.active))
    )


@dataclass(frozen=True)
class Case:
    label: str
    batch: Batch
    status: Status
    findings: tuple[str, ...]
    expected: Grid
    observed: Grid | None = None
    scale: float | None = None
    moved_share: float | None = None
    offset: float | None = None
    detail: str = ""
    witness: Witness | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "status": self.status,
            "findings": list(self.findings),
            "detail": self.detail,
            "weights": list(self.batch.weights),
            "mask": [list(r) for r in self.batch.mask],
            "expected": [list(r) for r in self.expected],
            "observed": None if self.observed is None else [list(r) for r in self.observed],
            "expected_total": total(self.expected),
            "observed_total": None if self.observed is None else total(self.observed),
            "scale": self.scale,
            "moved_share": self.moved_share,
            "offset": self.offset,
            "witness": None if self.witness is None else self.witness.to_dict(),
        }


@dataclass(frozen=True)
class Report:
    name: str
    objective: Objective
    method: str
    cases: tuple[Case, ...]
    tolerance: Tolerance
    calls: int

    @property
    def status(self) -> Status:
        if any(c.status == "inconclusive" for c in self.cases):
            return "inconclusive"
        if any(c.status == "mismatch" for c in self.cases):
            return "mismatch"
        return "pass"

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def assert_ok(self) -> None:
        if not self.ok:
            failures = [
                f"{c.label}: {', '.join(c.findings)} {c.detail}".strip()
                for c in self.cases
                if c.status != "pass"
            ]
            raise AssertionError(f"{self.name} ({self.objective}) — " + " / ".join(failures))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lossroute.report/v1",
            "name": self.name,
            "status": self.status,
            "objective": self.objective,
            "method": self.method,
            "atol": self.tolerance.atol,
            "rtol": self.tolerance.rtol,
            "calls": self.calls,
            "cases": [c.to_dict() for c in self.cases],
        }


def assess(
    batch: Batch,
    label: str,
    expected: Grid,
    observed: Grid,
    tol: Tolerance,
    offset: float | None,
) -> Case:
    """Total variation is only defined here for two nonnegative, nonempty maps."""
    e, o = total(expected), total(observed)
    pairs = [
        (ex, ob)
        for erow, orow in zip(expected, observed, strict=True)
        for ex, ob in zip(erow, orow, strict=True)
    ]
    scale = o / e if e > 0 else None
    if scale is not None and not math.isfinite(scale):
        scale = None
    moved = None
    signed = any(ob < 0 for _, ob in pairs)
    if e > 0 and o > 0 and not signed:
        moved = min(1.0, math.fsum(abs(ex / e - ob / o) for ex, ob in pairs) / 2)
    findings = []
    if offset is not None and not tol.close(offset, 0):
        findings.append("offset")
    if any(ob < -tol.atol for _, ob in pairs):
        findings.append("negative")
    if any(
        not valid and not tol.close(observed[i][j], 0)
        for i, row in enumerate(batch.mask)
        for j, valid in enumerate(row)
    ):
        findings.append("padding")
    if any(
        w == 0 and any(not tol.close(v, 0) for v in observed[i])
        for i, w in enumerate(batch.weights)
    ):
        findings.append("zero_weight")
    if not tol.close(o, e):
        findings.append("scale")
    # Compare like-for-like units after factoring out a uniform rescale.
    if e > 0 and o > 0 and any(not tol.close(ob / o * e, ex) for ex, ob in pairs):
        findings.append("distribution")
    if not findings and any(not tol.close(ob, ex) for ex, ob in pairs):
        findings.append("coefficient")
    # Errors below each cell's absolute tolerance can add up on a large grid,
    # even with the same total. Bound the worst binary contrast at batch scale.
    if not findings:
        positive = math.fsum(ob - ex for ex, ob in pairs if ob > ex)
        negative = math.fsum(ob - ex for ex, ob in pairs if ob < ex)
        gap = max(abs((offset or 0) + v) for v in (positive, negative))
        if gap > tol.atol + tol.rtol * e:
            findings.append("aggregate")
    return Case(
        label,
        batch,
        "mismatch" if findings else "pass",
        tuple(findings),
        expected,
        observed,
        scale,
        moved,
        offset,
        witness=_witness(expected, observed, offset or 0.0) if findings else None,
    )


def compare(
    observed: Iterable[Iterable[float]],
    batch: Batch,
    objective: Objective,
    *,
    name: str = "Measured coefficients",
    atol: float = 1e-7,
    rtol: float = 1e-5,
) -> Report:
    """Compare an externally measured map. No claim about linearity or offsets."""
    tol = Tolerance(atol, rtol)
    grid = tuple(tuple(number(x, "coefficient") for x in row) for row in observed)
    if len(grid) != batch.shape[0] or any(len(row) != batch.shape[1] for row in grid):
        raise ValueError(f"observed must have shape {batch.shape}")
    case = assess(batch, "given", coefficients(batch, objective), grid, tol, None)
    return Report(name, objective, "external", (case,), tol, 0)
