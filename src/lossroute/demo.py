"""Small independent reducers with known outcomes for offline demonstrations."""

from __future__ import annotations

import math

from .audit import audit
from .reference import Batch, Grid, partition
from .report import Report


def _wrong_axis(x: Grid, b: Batch) -> float:
    return sum(v * b.weights[j] for row in x for j, v in enumerate(row)) / 4


def _wrong_divisor(x: Grid, b: Batch) -> float:
    return sum(w * sum(row) for row, w in zip(x, b.weights, strict=True)) / sum(b.weights)


def _mean(x: Grid, b: Batch) -> float:
    terms = [
        v * b.weights[i] for i, row in enumerate(x) for j, v in enumerate(row) if b.mask[i][j]
    ]
    return math.fsum(terms) / len(terms) if terms else 0.0


def demo() -> list[Report]:
    """Synthetic examples, independent of any installed framework."""
    square = Batch.dense([0, 2], 2)
    ragged = Batch.from_lengths([1, 3])
    groups = [[0], [1]]
    return [
        audit(_wrong_axis, square, "mean", isolate=True, name="Weights on the wrong axis"),
        audit(
            _wrong_divisor,
            Batch.dense([1, 2], 3),
            "weighted_mean",
            name="A divisor that ignores sequence length",
        ),
        audit(
            partition(_mean, groups, combine="mean"),
            ragged,
            "mean",
            name="Unequal microbatches",
        ),
        audit(
            partition(_mean, groups, combine="by_mass", objective="mean"),
            ragged,
            "mean",
            name="Control · combine by target count",
        ),
        audit(_mean, square, "mean", isolate=True, name="Control · per-sample weights"),
    ]
