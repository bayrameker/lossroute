from itertools import product

import pytest

from lossroute import Batch, audit, compare


def test_swapped_axis_exposes_wrong_row_with_one_nonzero_input():
    b = Batch.dense([0, 2], 2)
    result = audit(lambda x, b: (x[0][1] + x[1][1]) / 2, b, "mean")
    w = result.cases[0].witness
    assert w.active == ((0, 1),)
    assert w.expected == 0 and w.predicted == w.replayed == 0.5
    assert result.calls == 11


@pytest.mark.parametrize("offset", [-3, -0.5, 0, 1, 7])
def test_witness_is_extreme_over_all_binary_inputs(offset):
    b = Batch.dense([1, 2], 3)

    def reducer(x, b):
        return offset + x[0][2] * 3 - x[1][0] + x[1][2] * 0.75

    w = audit(reducer, b, "sum").cases[0].witness
    diffs = []
    for values in product([0.0, 1.0], repeat=6):
        x = (values[:3], values[3:])
        diffs.append(abs(reducer(x, b) - sum(x[0]) - 2 * sum(x[1])))
    assert abs(w.predicted - w.expected) == max(diffs)
    assert w.predicted == w.replayed


def test_a_non_linear_witness_invalidates_the_explanation():
    def reducer(x, b):
        # Behaves linearly on the basic controls, except at the extremal input.
        return 2 * sum(x[0]) + int(x == ((1.0, 1.0), (0.0, 0.0)))

    r = audit(reducer, Batch.dense([1, 1], 2), "sum")
    assert r.status == "inconclusive"
    assert r.cases[0].findings == ("replay_failed",)


def test_external_gradient_has_a_predicted_contrast_only():
    case = compare([[1, 0]], Batch.dense([1], 2), "mean").cases[0]
    assert case.witness.replayed is None
    assert case.witness.expected == 0.5
    assert case.witness.predicted == 1


def test_no_witness_for_a_match():
    assert compare([[1, 1]], Batch.dense([1], 2), "sum").cases[0].witness is None
