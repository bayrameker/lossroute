import pytest

from lossroute import Batch, audit
from lossroute.torch import audit_torch

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.integration


def masked(x, w, valid):
    return (x * w[:, None] * valid).sum() / valid.sum().clamp_min(1)


def test_torch_agrees_with_impulses_for_a_ragged_batch():
    b = Batch.from_lengths([1, 0, 3], weights=[0.1, 2.4, 1.1])

    def fn(x, batch):
        return masked(
            torch.tensor(x, dtype=torch.float64),
            torch.tensor(batch.weights, dtype=torch.float64),
            torch.tensor(batch.mask),
        ).item()

    a = audit(fn, b, "mean", isolate=True)
    t = audit_torch(masked, b, "mean", isolate=True)
    assert a.ok and t.ok
    assert a.calls == 60 and t.calls == 20
    assert [r.observed for r in a.cases] == [r.observed for r in t.cases]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_one_batch_axis_swap(dtype):
    b = Batch.dense([0, 2], 2)
    result = audit_torch(lambda x, w, m: (x * w).mean(), b, "mean", dtype=dtype)
    assert result.cases[0].observed == ((0, 0.5), (0, 0.5))
    assert result.cases[0].moved_share == 0.5


@pytest.mark.parametrize(
    "func,reason",
    [
        (lambda x, w, m: x.detach().sum(), "detached"),
        (lambda x, w, m: torch.tensor(1.0, requires_grad=True), "detached"),
        (lambda x, w, m: x.sum() + x.detach().mean(), "nonlinear"),
        (lambda x, w, m: x.square().sum(), "varying_gradient"),
        (lambda x, w, m: x, "not_scalar"),
        (lambda x, w, m: x.mean() / 0, "nonfinite"),
        (lambda x, w, m: x.sqrt().sum(), "nonfinite"),
    ],
)
def test_unsupported_cases_never_pass(func, reason):
    report = audit_torch(func, Batch.dense([1, 1], 2), "mean")
    assert report.status == "inconclusive"
    assert report.cases[0].findings == (reason,)


def test_does_not_accumulate_existing_parameter_gradients():
    p = torch.nn.Parameter(torch.tensor(1.0))
    p.grad = torch.tensor(7.0)
    with torch.no_grad():
        audit_torch(
            lambda x, w, m: p * masked(x, w, m), Batch.dense([1, 1], 2), "mean"
        ).assert_ok()
    assert p.grad.item() == 7


def test_autograd_budget_counts_all_isolations():
    with pytest.raises(ValueError, match="max_cells"):
        audit_torch(masked, Batch.dense([1, 2], 3), "mean", max_cells=17, isolate=True)


def test_empty_local_loss_control():
    assert audit_torch(masked, Batch.from_lengths([0, 0]), "mean").ok


def test_repeated_baseline_requires_the_same_gradient():
    calls = iter([1.0, 1.0, 1.0, 1.0, 2.0])
    r = audit_torch(lambda x, w, m: x.sum() * next(calls), Batch.dense([1], 1), "mean")
    assert r.cases[0].findings == ("unstable",)
