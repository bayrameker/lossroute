"""Small fixtures that distinguish common loss reductions and axis mistakes."""

from __future__ import annotations

from collections.abc import Iterable

from .reference import OBJECTIVES, Batch, Objective, coefficients
from .report import Report, assess


def diagnostic_batches() -> dict[str, Batch]:
    """A fixed battery for reducers that take a mask and one weight per row."""
    return {
        "Equal weights": Batch.dense([1, 1], 2),
        "Square with a zero-weight row": Batch.dense([0, 2], 2),
        "Single timestep": Batch.dense([1, 3], 1),
        "Non-square, dense": Batch.dense([1, 2], 3),
        "Unequal lengths": Batch.from_lengths([1, 3], weights=[3, 1]),
        "Interior mask": Batch(
            weights=[1, 2, 0.5],
            mask=[[True, False, True], [False, True, False], [True, True, True]],
        ),
        "Empty row": Batch.from_lengths([0, 2, 1], weights=[2, 0, 1]),
    }


def matching_objectives(reports: Iterable[Report]) -> tuple[Objective, ...] | None:
    """Return objectives consistent with every measured grid, without new calls.

    None means at least one experiment was inconclusive. An empty tuple means
    that all measurements were available and none of the five objectives fit.
    Results only describe the supplied fixtures.
    """
    trials = tuple(reports)
    if not trials or any(not r.cases for r in trials):
        raise ValueError("supply at least one report with a case")
    if any(c.observed is None for r in trials for c in r.cases):
        return None

    def matches(objective: Objective) -> bool:
        for report in trials:
            for case in report.cases:
                assert case.observed is not None
                expected = coefficients(case.batch, objective)
                check = assess(
                    case.batch,
                    case.label,
                    expected,
                    case.observed,
                    report.tolerance,
                    case.offset,
                )
                if check.status != "pass":
                    return False
        return True

    return tuple(obj for obj in OBJECTIVES if matches(obj))
