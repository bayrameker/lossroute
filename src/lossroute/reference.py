"""Declared objectives on a small rectangular grid of unreduced losses."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Grid = tuple[tuple[float, ...], ...]
Reducer = Callable[[Grid, "Batch"], float]
Objective = Literal["sum", "mean", "weighted_mean", "sequence_mean", "weighted_sequence_mean"]
OBJECTIVES: tuple[Objective, ...] = (
    "sum",
    "mean",
    "weighted_mean",
    "sequence_mean",
    "weighted_sequence_mean",
)


def number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a finite number")
    try:
        x = float(value)
    except OverflowError as e:
        raise ValueError(f"{name} is too large") from e
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def positive(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, init=False)
class Batch:
    """One nonnegative weight per row and a Boolean mask. True includes a position."""

    weights: tuple[float, ...]
    mask: tuple[tuple[bool, ...], ...]

    def __init__(self, *, weights: Iterable[float], mask: Iterable[Iterable[bool]]) -> None:
        w = tuple(number(v, "weight") for v in weights)
        m = tuple(tuple(row) for row in mask)
        if not w or any(x < 0 for x in w):
            raise ValueError("provide at least one row with nonnegative weights")
        if len(w) != len(m) or not m[0] or any(len(row) != len(m[0]) for row in m):
            raise ValueError("mask must be rectangular, one nonempty row per weight")
        if any(not isinstance(x, bool) for row in m for x in row):
            raise ValueError("mask entries must be booleans")
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "mask", m)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.weights), len(self.mask[0])

    @classmethod
    def dense(cls, weights: Sequence[float], steps: int) -> Batch:
        positive(steps, "steps")
        return cls(weights=weights, mask=((True,) * steps for _ in weights))

    @classmethod
    def from_lengths(
        cls,
        lengths: Sequence[int],
        *,
        weights: Sequence[float] | None = None,
        steps: int | None = None,
    ) -> Batch:
        if not lengths or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in lengths
        ):
            raise ValueError("lengths must be nonempty and contain nonnegative integers")
        width = max(1, max(lengths)) if steps is None else steps
        positive(width, "steps")
        if max(lengths) > width:
            raise ValueError("a length exceeds steps")
        return cls(
            weights=[1.0] * len(lengths) if weights is None else weights,
            mask=(tuple(j < n for j in range(width)) for n in lengths),
        )

    def with_weights(self, weights: Iterable[float]) -> Batch:
        return Batch(weights=weights, mask=self.mask)

    def select(self, rows: Sequence[int]) -> Batch:
        return Batch(
            weights=[self.weights[i] for i in rows], mask=[self.mask[i] for i in rows]
        )


def denominator(batch: Batch, objective: Objective) -> float:
    """The normalization mass of a batch, before the zero-mass convention."""
    sizes = [sum(row) for row in batch.mask]
    if objective == "sum":
        return 1.0
    if objective == "mean":
        return float(sum(sizes))
    if objective == "sequence_mean":
        return float(sum(n > 0 for n in sizes))
    if objective not in ("weighted_mean", "weighted_sequence_mean"):
        raise ValueError(f"unknown objective {objective!r}")
    total = math.fsum(
        w * (n if objective == "weighted_mean" else 1)
        for w, n in zip(batch.weights, sizes, strict=True)
        if n
    )
    return number(total, "normalization mass")


def coefficients(batch: Batch, objective: Objective) -> Grid:
    """Return coefficient of each cell, using zero for an empty denominator."""
    d = denominator(batch, objective)
    rows: list[tuple[float, ...]] = []
    for weight, mask in zip(batch.weights, batch.mask, strict=True):
        count = sum(mask) if objective in ("sequence_mean", "weighted_sequence_mean") else 1
        value = weight / d / count if d and count else 0.0
        rows.append(tuple(value if valid else 0.0 for valid in mask))
    return tuple(rows)


def partition(
    reducer: Reducer,
    groups: Sequence[Sequence[int]],
    *,
    combine: Literal["mean", "sum", "by_mass"],
    objective: Objective | None = None,
) -> Reducer:
    """Run a local reducer on disjoint row groups, then combine the local scalars.

    This models a specified aggregation rule. It does not initialize a process group.
    Local reducers must implement the specified objective including zero-mass batches.
    """
    parts = tuple(tuple(g) for g in groups)
    if not parts or not all(parts):
        raise ValueError("provide nonempty groups")
    if combine not in ("mean", "sum", "by_mass"):
        raise ValueError("combine must be mean, sum or by_mass")
    if combine == "by_mass" and objective not in OBJECTIVES:
        raise ValueError("by_mass requires a declared objective")

    def reduce_groups(values: Grid, batch: Batch) -> float:
        rows = [i for group in parts for i in group]
        if any(type(i) is not int for i in rows) or sorted(rows) != list(
            range(batch.shape[0])
        ):
            raise ValueError("each row must belong to exactly one group")
        total = denominator(batch, objective) if combine == "by_mass" and objective else 1.0
        terms = []
        for g in parts:
            sub = batch.select(g)
            y = float(reducer(tuple(values[i] for i in g), sub))
            if combine == "mean":
                y /= len(parts)
            elif combine == "by_mass":
                assert objective is not None
                y *= denominator(sub, objective) / total if total else 0.0
            terms.append(y)
        return math.fsum(terms)

    return reduce_groups
