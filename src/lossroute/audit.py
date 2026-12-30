"""Impulse experiments for scalar reducers with no framework dependency."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import TypeVar

from .reference import Batch, Grid, Objective, Reducer, coefficients, positive
from .report import Case, Report, Tolerance, assess, total


class Inconclusive(Exception):
    """A stable linear map could not be established for the controls."""

    def __init__(self, kind: str, detail: str):
        self.kind = kind
        self.detail = detail
        super().__init__(detail)


def grid(batch: Batch, value: Callable[[int], float]) -> Grid:
    n, m = batch.shape
    return tuple(tuple(value(i * m + j) for j in range(m)) for i in range(n))


def checked(value: float) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise Inconclusive("nonfinite", "A probe returned a nonfinite number.")
    return x


def challenges(batch: Batch) -> Iterator[tuple[str, Grid]]:
    yield "ones", grid(batch, lambda _: 1.0)
    d = math.prod(batch.shape) + 1
    yield "ramp", grid(batch, lambda k: (k + 1) / d)
    yield "mixed", grid(batch, lambda k: (2.0, 0.125, 0.0, 1.5, 0.75)[k % 5])


def verify(
    name: str, x: Grid, y: float, observed: Grid, offset: float, tol: Tolerance
) -> None:
    predicted = checked(
        offset
        + math.fsum(
            v * a
            for row, coeff in zip(x, observed, strict=True)
            for v, a in zip(row, coeff, strict=True)
        )
    )
    if not tol.close(y, predicted):
        raise Inconclusive(
            "nonlinear", f"The {name} control disagreed with the inferred map."
        )


def _basis(fn: Reducer, batch: Batch, tol: Tolerance) -> tuple[Grid, float]:
    zero = grid(batch, lambda _: 0.0)
    baseline = checked(fn(zero, batch))
    if not tol.close(checked(fn(zero, batch)), baseline):
        raise Inconclusive("unstable", "Repeating the zero input changed the result.")

    def coefficient(k: int) -> float:
        impulse = grid(batch, lambda j: float(k == j))
        return checked(checked(fn(impulse, batch)) - baseline)

    observed = grid(batch, coefficient)
    for name, x in challenges(batch):
        verify(name, x, checked(fn(x, batch)), observed, baseline, tol)
    if not tol.close(checked(fn(zero, batch)), baseline):
        raise Inconclusive("unstable", "The baseline changed during probing.")
    return observed, baseline


def _batches(batch: Batch, isolate: bool) -> Iterator[tuple[str, Batch]]:
    yield "given", batch
    if isolate:
        for i in range(len(batch.weights)):
            yield (
                f"row {i} only",
                batch.with_weights(float(i == j) for j in range(len(batch.weights))),
            )


T = TypeVar("T")
Evaluation = Callable[[Grid, Batch], T]
Measure = Callable[[Evaluation[T], Batch, Tolerance], tuple[Grid, float]]


def run(
    reducer: Evaluation[T],
    batch: Batch,
    objective: Objective,
    *,
    name: str,
    isolate: bool,
    tol: Tolerance,
    measure: Measure[T],
    value_of: Callable[[T], float],
    method: str,
    calls_per_case: int,
    max_calls: int,
) -> Report:
    positive(max_calls, "max_calls")
    bound = calls_per_case * (1 + len(batch.weights) if isolate else 1)
    if bound > max_calls:
        raise ValueError(
            f"{bound} calls exceed max_calls={max_calls}. Use a smaller fixture or raise max_calls."
        )
    calls = 0

    def counted(x: Grid, b: Batch) -> T:
        nonlocal calls
        calls += 1
        return reducer(x, b)

    cases = []
    for label, probe_batch in _batches(batch, isolate):
        expected = coefficients(probe_batch, objective)
        # Reject unrepresentable totals before calling user code.
        total(expected)
        try:
            observed, baseline = measure(counted, probe_batch, tol)
            case = assess(probe_batch, label, expected, observed, tol, baseline)
            if case.witness is not None:
                witness = case.witness
                actual = checked(value_of(counted(witness.grid(probe_batch), probe_batch)))
                if not tol.close(actual, witness.predicted):
                    raise Inconclusive(
                        "replay_failed", "The binary witness contradicted the inferred map."
                    )
                case = replace(case, witness=replace(witness, replayed=actual))
        except Inconclusive as e:
            case = Case(
                label, probe_batch, "inconclusive", (e.kind,), expected, detail=e.detail
            )
        except Exception as exc:
            # Callback messages can contain private batch values or paths.
            case = Case(
                label,
                probe_batch,
                "inconclusive",
                ("callback_error",),
                expected,
                detail=type(exc).__name__,
            )
        cases.append(case)
    return Report(name, objective, method, tuple(cases), tol, calls)


def audit(
    reducer: Reducer,
    batch: Batch,
    objective: Objective,
    *,
    name: str = "Loss reduction",
    isolate: bool = False,
    atol: float = 1e-7,
    rtol: float = 1e-5,
    max_calls: int = 4096,
) -> Report:
    """Recover a coefficient grid with one zero-baseline impulse per cell.

    Supply a deterministic scalar function of a loss grid and a batch. For each
    weight setting, B*T + 6 calls include controls for drift and nonlinearity.
    One extra call checks the strongest binary contrast on a mismatch.
    With isolate=True the function is also run with each row weighted alone.
    """
    return run(
        reducer,
        batch,
        objective,
        name=name,
        isolate=isolate,
        tol=Tolerance(atol, rtol),
        measure=_basis,
        value_of=float,
        method="basis",
        calls_per_case=math.prod(batch.shape) + 7,
        max_calls=max_calls,
    )
