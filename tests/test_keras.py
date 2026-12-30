import pytest

from lossroute import Batch
from lossroute.keras import audit_keras

keras = pytest.importorskip("keras", exc_type=ImportError)
pytestmark = pytest.mark.integration


@pytest.mark.parametrize("mode", ["sum", "sum_over_batch_size", "mean_with_sample_weight"])
def test_tiled_control(mode):
    r = audit_keras(Batch.dense([1, 2], 3), layout="tiled", reduction=mode, isolate=True)
    r.assert_ok()
    assert len(r.cases) == 3


def test_known_release_and_future_correct_behavior():
    sample = Batch.dense([0, 2], 2)
    report = audit_keras(sample)
    if keras.__version__ == "3.16.0":
        assert report.status == "mismatch"
        assert report.cases[0].moved_share == pytest.approx(0.5)
    else:
        assert report.cases[0].observed in (((0, 0.5), (0, 0.5)), ((0, 0), (0.5, 0.5)))


def test_explicit_mask_requires_custom_probe():
    with pytest.raises(ValueError, match="dense"):
        audit_keras(Batch.from_lengths([1, 2]))


def test_weighted_denominator():
    report = audit_keras(
        Batch.dense([1, 2], 3), layout="column", reduction="mean_with_sample_weight"
    )
    assert report.cases[0].moved_share == pytest.approx(0, abs=1e-6)
    if keras.__version__ == "3.16.0":
        assert report.cases[0].scale == pytest.approx(3.0)


@pytest.mark.parametrize("kwargs", [{"layout": "diagonal"}, {"reduction": "median"}])
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        audit_keras(Batch.dense([1], 1), **kwargs)
