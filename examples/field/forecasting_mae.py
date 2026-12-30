"""Probe PyTorch Forecasting's MAE denominator and its FP16 numerator independently."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import torch
from pytorch_forecasting.metrics import MAE

from lossroute import Batch, audit, to_json, to_text, write_html
from lossroute.torch import audit_torch


def row_weights():
    def mae(values, batch):
        x = torch.tensor(values, dtype=torch.float64)
        weights = torch.tensor(batch.weights, dtype=x.dtype)
        return MAE()(x, (torch.zeros_like(x), weights)).item()

    return audit(
        mae,
        Batch.dense([1, 0], 2),
        "weighted_mean",
        name="MAE / drop the second series",
    )


def grouped_mae(dtype):
    # Four probe cells, each repeated 16,384 times in the physical batch.
    # Stay on the positive branch of abs() so the zero probe has a derivative.
    def reduce(x, weights, valid):
        pred = (x + 0.125).repeat(512, 32)
        target = torch.zeros_like(pred)
        w = (weights[:, None] * valid).repeat(512, 32)
        return MAE()(pred, (target, w)) - 0.125

    return audit_torch(
        reduce,
        Batch.dense([1, 1], 2),
        "weighted_mean",
        dtype=dtype,
        name=f"MAE / 1024 x 64 in four groups / {dtype}",
        atol=5e-4 if dtype == torch.float16 else 1e-6,
    )


def direct(error, dtype):
    prediction = torch.full((1024, 64), error, dtype=dtype, requires_grad=True)
    truth = torch.zeros_like(prediction)
    value = MAE()(prediction, (truth, torch.ones_like(truth)))
    print(dtype, error, "->", value.item(), "grad", value.requires_grad)
    if value.requires_grad:
        (gradient,) = torch.autograd.grad(value, prediction)
        torch.testing.assert_close(
            gradient, torch.full_like(prediction, 1 / 65536), rtol=0, atol=0
        )
    return value.item() == error and value.requires_grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="directory for the report")
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        ok = [
            direct(error, dtype)
            for dtype in (torch.float32, torch.float16)
            for error in (0.125, 1.0)
        ]
        reports = [
            row_weights(),
            grouped_mae(torch.float32),
            grouped_mae(torch.float16),
        ]
    print(to_text(reports))
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "mae.json").write_text(to_json(reports), encoding="utf-8")
        write_html(args.out / "mae.html", reports)
    for reason in sorted({str(w.message) for w in caught}):
        print("Warning", reason)
    return int(not (all(ok) and all(r.ok for r in reports)))


if __name__ == "__main__":
    raise SystemExit(main())
