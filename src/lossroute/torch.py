"""Optional PyTorch adapter. Core imports never load PyTorch."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .audit import Evaluation, Inconclusive, challenges, checked, grid, run, verify
from .reference import Batch, Grid, Objective, positive
from .report import Report, Tolerance


def _measure(
    fn: Evaluation[tuple[float, Grid]], b: Batch, tol: Tolerance
) -> tuple[Grid, float]:
    zero = grid(b, lambda _: 0.0)
    offset, observed = fn(zero, b)
    for name, x in challenges(b):
        y, gradient = fn(x, b)
        if any(
            not tol.close(a, g)
            for r, s in zip(observed, gradient, strict=True)
            for a, g in zip(r, s, strict=True)
        ):
            raise Inconclusive(
                "varying_gradient", f"The gradient changed on the {name} control."
            )
        verify(name, x, y, observed, offset, tol)
    repeated, grad = fn(zero, b)
    if not tol.close(repeated, offset) or any(
        not tol.close(a, g)
        for r, s in zip(observed, grad, strict=True)
        for a, g in zip(r, s, strict=True)
    ):
        raise Inconclusive("unstable", "Repeating the zero input changed the result.")
    return observed, offset


def audit_torch(
    reducer: Callable[[Any, Any, Any], Any],
    batch: Batch,
    objective: Objective,
    *,
    name: str = "PyTorch reduction",
    isolate: bool = False,
    dtype: Any = None,
    device: str = "cpu",
    atol: float = 1e-7,
    rtol: float = 1e-5,
    max_cells: int = 262144,
) -> Report:
    """Differentiate the scalar reducer(values, weights, valid) w.r.t. values.

    Inputs have shapes [B,T], [B], [B,T]. True marks valid targets.
    Each case uses five forward and reverse passes, plus one on a mismatch. Does not call backward()
    or touch the .grad fields of model parameters.
    """
    import torch

    positive(max_cells, "max_cells")
    cases = 1 + len(batch.weights) if isolate else 1
    if math.prod(batch.shape) * cases > max_cells:
        raise ValueError(f"probe grids exceed max_cells={max_cells}")
    if dtype is None:
        dtype = torch.float64

    def evaluate(x: Grid, b: Batch) -> tuple[float, Grid]:
        with torch.enable_grad():
            values = torch.tensor(x, dtype=dtype, device=device, requires_grad=True)
            weights = torch.tensor(b.weights, dtype=dtype, device=device)
            mask = torch.tensor(b.mask, dtype=torch.bool, device=device)
            scalar = reducer(values, weights, mask)
            if not isinstance(scalar, torch.Tensor) or scalar.ndim != 0:
                raise Inconclusive("not_scalar", "Return a scalar tensor.")
            value = checked(scalar.detach().item())
            if not scalar.requires_grad:
                raise Inconclusive("detached", "The output does not require gradients.")
            (grad,) = torch.autograd.grad(scalar, (values,), allow_unused=True)
            if grad is None:
                raise Inconclusive("detached", "No gradient reaches the input grid.")
            return value, tuple(
                tuple(checked(v) for v in row) for row in grad.detach().cpu().tolist()
            )

    return run(
        evaluate,
        batch,
        objective,
        name=name,
        isolate=isolate,
        tol=Tolerance(atol, rtol),
        measure=_measure,
        value_of=lambda result: result[0],
        method="autograd",
        calls_per_case=6,
        max_calls=6 * cases,
    )
