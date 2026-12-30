"""Optional Keras adapter that measures public MSE loss reductions."""

from __future__ import annotations

from typing import Any, Literal

from .audit import audit
from .reference import Batch, Grid
from .report import Report


def audit_keras(
    batch: Batch,
    *,
    layout: Literal["flat", "column", "tiled"] = "flat",
    reduction: Literal[
        "sum", "sum_over_batch_size", "mean_with_sample_weight"
    ] = "sum_over_batch_size",
    isolate: bool = False,
    max_calls: int = 4096,
) -> Report:
    """Use one output channel so a residual sqrt(x) generates MSE x.

    This fixture isolates sample-weight semantics without an implicit Keras
    mask. Padded datasets should use the general audit() callback instead.
    """
    import keras
    import numpy as np

    if layout not in ("flat", "column", "tiled"):
        raise ValueError("layout must be flat, column or tiled")
    if not all(all(row) for row in batch.mask):
        raise ValueError("audit_keras requires a dense batch")
    if reduction == "sum":
        objective: Literal["sum", "mean", "weighted_mean"] = "sum"
    elif reduction == "sum_over_batch_size":
        objective = "mean"
    elif reduction == "mean_with_sample_weight":
        objective = "weighted_mean"
    else:
        raise ValueError("unsupported Keras reduction")
    loss = keras.losses.MeanSquaredError(reduction=reduction)
    labels: Any = np.zeros((*batch.shape, 1), dtype="float32")

    def evaluate(x: Grid, b: Batch) -> float:
        w = np.array(b.weights, dtype="float32")
        if layout == "column":
            w = w[:, None]
        elif layout == "tiled":
            w = np.tile(w[:, None], (1, b.shape[1]))
        pred = np.sqrt(np.array(x, dtype="float32"))[..., None]
        return float(loss(labels, pred, sample_weight=w))

    name = f"Keras {keras.__version__} / {keras.backend.backend()} / {layout} / {reduction}"
    return audit(
        evaluate, batch, objective, name=name, isolate=isolate, atol=1e-6, max_calls=max_calls
    )
