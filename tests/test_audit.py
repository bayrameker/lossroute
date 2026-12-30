import json
import math

import pytest

from lossroute import Batch, audit, compare, partition

SQUARE = Batch.dense([0, 2], 2)


def misplaced(x, b):
    return sum(v * b.weights[j] for row in x for j, v in enumerate(row)) / 4


def mean(x, b):
    pairs = [
        (value, b.weights[i])
        for i, row in enumerate(x)
        for value, valid in zip(row, b.mask[i], strict=True)
        if valid
    ]
    return sum(v * w for v, w in pairs) / max(1, len(pairs))


def test_equal_scalar_and_norm_can_move_half_the_mass():
    report = audit(misplaced, SQUARE, "mean")
    assert report.status == "mismatch"
    assert not report.ok
    run = report.cases[0]
    assert run.expected == ((0, 0), (0.5, 0.5))
    assert run.observed == ((0, 0.5), (0, 0.5))
    assert run.scale == 1
    assert run.moved_share == 0.5
    assert "zero_weight" in run.findings
    assert "distribution" in run.findings
    with pytest.raises(AssertionError, match="zero_weight"):
        report.assert_ok()
    json.dumps(report.to_dict(), allow_nan=False)


def test_one_hot_rows_expose_equal_weight_bug():
    uniform = Batch.dense([1, 1], 2)
    assert audit(misplaced, uniform, "mean").ok
    full = audit(misplaced, uniform, "mean", isolate=True)
    assert [r.status for r in full.cases] == ["pass", "mismatch", "mismatch"]
    assert full.cases[1].batch.weights == (1, 0)


def test_scale_error_without_redistribution():
    result = audit(mean, Batch.dense([1, 3], 2), "weighted_mean")
    run = result.cases[0]
    assert run.moved_share == 0 and run.scale == 2
    assert run.findings == ("scale",)


def test_mixed_length_accumulation():
    batch = Batch.from_lengths([1, 3])
    bad = partition(mean, [[0], [1]], combine="mean")
    good = partition(mean, [[0], [1]], combine="by_mass", objective="mean")
    assert audit(bad, batch, "mean").cases[0].moved_share == 0.25
    audit(good, batch, "mean", isolate=True).assert_ok()


@pytest.mark.parametrize(
    "func,reason",
    [
        (lambda x, b: x[0][0] ** 2, "nonlinear"),
        (lambda x, b: sum(map(sum, x)) + x[0][1] * x[1][0], "nonlinear"),
        (lambda x, b: max(map(max, x)), "nonlinear"),
        (lambda x, b: math.inf, "nonfinite"),
        (lambda x, b: math.nan, "nonfinite"),
        (lambda x, b: [1, 2], "callback_error"),
        (lambda x, b: 0 / 0, "callback_error"),
    ],
)
def test_bad_probes_are_inconclusive(func, reason):
    report = audit(func, SQUARE, "mean")
    assert report.status == "inconclusive"
    assert report.cases[0].findings == (reason,)
    json.dumps(report.to_dict(), allow_nan=False)


def test_repeated_input_must_give_the_same_result():
    counter = iter(range(50))
    report = audit(lambda x, b: next(counter), SQUARE, "mean")
    assert "unstable" in report.cases[0].findings


def test_observed_external_gradient_and_mask():
    b = Batch.from_lengths([1, 2])
    report = compare([[0.25, 0.25], [0.25, 0.25]], b, "mean")
    assert report.cases[0].moved_share == pytest.approx(0.25)
    assert "padding" in report.cases[0].findings
    assert report.method == "external"


def test_invalid_measurements_and_budgets():
    with pytest.raises(ValueError):
        compare([[1, 2]], SQUARE, "sum")
    with pytest.raises(ValueError):
        compare([[1, 2], [3, math.nan]], SQUARE, "mean")
    with pytest.raises(ValueError):
        audit(mean, SQUARE, "mean", atol=-1)
    with pytest.raises(ValueError, match="calls"):
        audit(mean, SQUARE, "mean", isolate=True, max_calls=20)
