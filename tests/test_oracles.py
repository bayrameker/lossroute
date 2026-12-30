"""Small independent oracles. No reference coefficient used to compute a target."""

from fractions import Fraction
from itertools import product

import pytest

from lossroute import (
    Batch,
    audit,
    coefficients,
    compare,
    diagnostic_batches,
    matching_objectives,
    partition,
)

MODES = ["sum", "mean", "weighted_mean", "sequence_mean", "weighted_sequence_mean"]


def exact_reducer(mode):
    # First form samples (or sequences) and then average, in rational arithmetic.
    def reduce(x, b):
        terms = []
        for i, mask in enumerate(b.mask):
            values = [Fraction(x[i][j]) for j, valid in enumerate(mask) if valid]
            if values and "sequence" in mode:
                values = [sum(values) / len(values)]
            terms.extend((v, Fraction(b.weights[i])) for v in values)
        numerator = sum(v * w for v, w in terms)
        if mode == "sum":
            return float(numerator)
        denom = sum(w for _, w in terms) if mode.startswith("weighted") else len(terms)
        return float(numerator / denom) if denom else 0.0

    return reduce


@pytest.mark.parametrize("mode", MODES)
def test_all_two_by_two_masks_and_weights(mode):
    fn = exact_reducer(mode)
    x = ((1, 7), (3, 5))
    by_mass = partition(fn, [[1], [0]], combine="by_mass", objective=mode)
    for bits in product([False, True], repeat=4):
        for weights in product([0, 1, 3], repeat=2):
            b = Batch(weights=weights, mask=[bits[:2], bits[2:]])
            c = coefficients(b, mode)
            expected = fn(x, b)
            assert sum(
                x[i][j] * c[i][j] for i, j in product(range(2), repeat=2)
            ) == pytest.approx(expected)
            assert by_mass(x, b) == pytest.approx(expected)
            audit(fn, b, mode).assert_ok()


@pytest.mark.parametrize("mode", MODES)
def test_irregular_noncontiguous_partitions(mode):
    fn = exact_reducer(mode)
    batch = Batch.from_lengths([3, 0, 1, 4, 2], weights=[0.25, 4, 0, 1, 1.5])
    by_mass = partition(fn, [[4, 2], [1], [3, 0]], combine="by_mass", objective=mode)
    audit(by_mass, batch, mode, isolate=True).assert_ok()


def test_accumulation_of_subtolerance_errors():
    batch = Batch.dense([1], 400)
    row = [1 / 400 + sign * 8e-8 for sign in (-1, 1) for _ in range(200)]
    case = compare([row], batch, "mean").cases[0]
    assert case.findings == ("aggregate",)
    assert case.scale == pytest.approx(1)
    assert abs(case.witness.predicted - case.witness.expected) == pytest.approx(1.6e-5)


def test_late_drift_rejects_all_estimates():
    def measurements():
        yield from [0.0, 0.0, 1.0, 1.0, 0.5, 2.0, 0.1]

    series = measurements()
    r = audit(lambda x, b: next(series), Batch.dense([1], 1), "mean")
    assert r.cases[0].findings == ("unstable",)
    assert r.cases[0].observed is None


def test_nonfinite_ratio_is_unavailable():
    case = compare([[2.0]], Batch.dense([1e-310], 1), "sum").cases[0]
    assert case.status == "mismatch" and case.scale is None


def test_too_large_weight_has_a_readable_error():
    with pytest.raises(ValueError, match="too large"):
        Batch.dense([10**400], 1)


def test_relative_cell_and_total_limits_are_independent():
    batch = Batch.dense([1], 2)
    case = compare([[1.011, 0.999]], batch, "sum", atol=0, rtol=0.01).cases[0]
    assert case.findings == ("coefficient",)


@pytest.mark.parametrize(
    ("groups", "combine"),
    [([], "mean"), ([[]], "sum"), ([[1]], "median"), ([[0]], "by_mass")],
)
def test_invalid_partition_parameters(groups, combine):
    with pytest.raises(ValueError):
        partition(exact_reducer("mean"), groups, combine=combine)


@pytest.mark.parametrize("mode", MODES)
def test_diagnostics_distinguish_all_objectives(mode):
    trials = [audit(exact_reducer(mode), b, "sum") for b in diagnostic_batches().values()]
    assert len(trials) == 7
    assert matching_objectives(trials) == (mode,)


def test_diagnostics_do_not_overinterpret_ambiguous_evidence():
    r = compare([[1]], Batch.dense([1], 1), "mean")
    assert set(matching_objectives([r])) == set(MODES)
    bad = audit(lambda x, b: float("nan"), Batch.dense([1], 1), "mean")
    assert matching_objectives([r, bad]) is None
    shifted = audit(lambda x, b: 1 + x[0][0], Batch.dense([1], 1), "mean")
    assert matching_objectives([shifted]) == ()
    with pytest.raises(ValueError):
        matching_objectives([])
