"""Exercise the published measurement without importing any training library."""

import json
from pathlib import Path

import pytest

from lossroute import Batch, audit, partition
from lossroute.cli import main

CAPTURE = Path(__file__).resolve().parents[1] / "examples" / "field" / "observed.json"


def test_validation_capture_selects_one_target(capsys):
    assert main(["check", str(CAPTURE), "--json", "-"]) == 1
    (report,) = json.loads(capsys.readouterr().out)
    (case,) = report["cases"]
    assert case["findings"] == ["distribution"]
    assert case["scale"] == 1
    assert case["moved_share"] == pytest.approx(1 / 6)
    assert case["witness"] == {
        "active": [[0, 0]],
        "expected": pytest.approx(1 / 3),
        "predicted": 0.5,
        "replayed": None,
    }


def test_grouping_explains_the_ranking_change():
    capture = json.loads(CAPTURE.read_text(encoding="utf-8"))
    batch = Batch(weights=capture["weights"], mask=capture["mask"])

    def local_mean(values, part):
        observed = [
            x
            for row, mask in zip(values, part.mask, strict=True)
            for x, valid in zip(row, mask, strict=True)
            if valid
        ]
        return sum(observed) / len(observed) if observed else 0.0

    groups = [[0], [1]]
    equal = partition(local_mean, groups, combine="mean")
    by_count = partition(local_mean, groups, combine="by_mass", objective="mean")
    measured = audit(equal, batch, "mean").cases[0]
    assert measured.to_dict()["observed"] == capture["observed"]
    audit(by_count, batch, "mean").assert_ok()

    # Absolute errors for two constant forecasts on [1, missing] and [5, 5].
    errors = [((1, 0), (5, 5)), ((6, 0), (2, 2))]
    assert [equal(x, batch) for x in errors] == [3, 4]
    assert [by_count(x, batch) for x in errors] == pytest.approx([11 / 3, 10 / 3])
