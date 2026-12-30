import math

import pytest

from lossroute import Batch, coefficients, partition


def test_holes_are_not_a_right_padding_assumption():
    b = Batch(mask=[[True, False, True], [True, False, False]], weights=[1, 2])
    assert b.shape == (2, 3)
    assert coefficients(b, "sum") == ((1, 0, 1), (2, 0, 0))
    assert coefficients(b, "mean") == ((1 / 3, 0, 1 / 3), (2 / 3, 0, 0))
    assert coefficients(b, "weighted_mean") == ((0.25, 0, 0.25), (0.5, 0, 0))
    assert coefficients(b, "sequence_mean") == ((0.25, 0, 0.25), (1, 0, 0))
    assert coefficients(b, "weighted_sequence_mean") == ((1 / 6, 0, 1 / 6), (2 / 3, 0, 0))


@pytest.mark.parametrize(
    "objective", ["sum", "mean", "weighted_mean", "sequence_mean", "weighted_sequence_mean"]
)
def test_empty_rows_and_zero_mass(objective):
    batch = Batch.from_lengths([0, 1], weights=[0, 0])
    assert coefficients(batch, objective) == ((0,), (0,))
    batch = Batch.from_lengths([0, 0], steps=2)
    assert coefficients(batch, objective) == ((0, 0), (0, 0))


def test_padding_and_zero_weight_are_distinct():
    assert coefficients(Batch.from_lengths([0, 1]), "sequence_mean") == ((0,), (1,))
    assert coefficients(Batch.dense([0, 1], 1), "sequence_mean") == ((0,), (0.5,))


@pytest.mark.parametrize("weights", [[], [float("nan")], [float("inf")], [-1], [True], ["1"]])
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        Batch.dense(weights, 2)


@pytest.mark.parametrize("lengths", [[], [-1], [1, 3], [0.5], [True]])
def test_bad_lengths(lengths):
    with pytest.raises(ValueError):
        Batch.from_lengths(lengths, steps=2)


def test_validate_shape_and_objective():
    with pytest.raises(ValueError):
        Batch(weights=[1], mask=[[1, 1]])
    with pytest.raises(ValueError):
        Batch(weights=[1], mask=[[True], [False]])
    with pytest.raises(ValueError):
        Batch(weights=[1, 1], mask=[[True], [True, True]])
    with pytest.raises(ValueError):
        Batch.dense([1], 0)
    with pytest.raises(ValueError):
        coefficients(Batch.dense([1], 1), "median")


def test_partition_is_a_disjoint_cover():
    b = Batch.from_lengths([1, 2, 1])
    x = ((1, 2), (3, 4), (5, 6))

    def reducer(values, batch):
        return math.fsum(v for row in values for v in row)

    with pytest.raises(ValueError):
        partition(reducer, [[0, 0], [1, 2]], combine="sum")(x, b)
    with pytest.raises(ValueError):
        partition(reducer, [[0], [2]], combine="mean")(x, b)
    assert partition(reducer, [[2, 0], [1]], combine="sum")(x, b) == 21
