"""Audit a fixed seasonal forecast on the naturally incomplete Mauna Loa series.

Source and attribution
https://www.statsmodels.org/stable/datasets/generated/co2.html
C. D. Keeling and T. P. Whorf (2004), distributed with statsmodels 0.15.0.

One 52-week lookback, followed by consecutive four-week windows. No fitting.
Requires the NeuralForecast environment in the guide plus statsmodels==0.15.0.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from neuralforecast.models import MLP
from statsmodels.datasets import co2

from lossroute import Batch, to_json, write_html
from lossroute.torch import audit_torch

LAG = 52
H = 4
SIZES = (1, 8, 32, -1)


def model_for(size, length, *, seasonal):
    model = (
        MLP(
            h=H,
            input_size=LAG,
            step_size=H,
            num_layers=1,
            hidden_size=H,
            inference_windows_batch_size=size,
            scaler_type="identity",
            accelerator="cpu",
            max_steps=1,
            logger=False,
            enable_progress_bar=False,
        )
        .double()
        .eval()
    )
    model.val_size, model.test_size = length - LAG, 0
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        if seasonal:
            # Positive concentrations pass through ReLU unchanged.
            # The first four lags are exactly 52 weeks before each target.
            model.mlp[0].weight[:, :H].copy_(torch.eye(H))
            model.out.weight.copy_(torch.eye(H))
    return model


def score(model, series, available):
    frame = {
        "temporal": torch.stack([series, available.to(series.dtype)]).unsqueeze(0),
        "temporal_cols": pd.Index(["y", "available_mask"]),
        "y_idx": 0,
    }
    value = model.validation_step(frame, 0)
    model.validation_step_outputs.clear()
    return value


def probe(size, available):
    model = model_for(size, len(available), seasonal=False)
    mask = available[LAG:].reshape(-1, H)
    batch = Batch(weights=[1] * len(mask), mask=mask.tolist())
    # Inject a strictly positive residual so abs has a defined derivative.
    # Subtract the actual baseline, including groups with no valid target.
    with torch.no_grad():
        base = score(model, torch.ones_like(available, dtype=torch.float64), available)

    def reduce(x, _weights, _valid):
        prefix = torch.ones(LAG, dtype=x.dtype)
        return score(model, torch.cat([prefix, x.flatten() + 1]), available) - base

    return audit_torch(
        reduce,
        batch,
        "mean",
        name=f"Weekly CO2 / 4-week windows / group size {size}",
        dtype=torch.float64,
        atol=1e-10,
        rtol=1e-8,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weekly = co2.load_pandas().data["co2"]
    assert weekly.index.inferred_freq == "W-SAT"
    assert len(weekly) == 2284 and weekly.isna().sum() == 59
    available = torch.tensor(weekly.notna().to_numpy())
    # A missing historical input uses only the last earlier measurement.
    # A missing validation target remains excluded by the original mask.
    values = torch.tensor(weekly.ffill().to_numpy(), dtype=torch.float64)
    assert torch.isfinite(values).all() and (values > 0).all()
    target_mask = available[LAG:].reshape(-1, H)
    errors = (values[LAG:] - values[:-LAG]).abs().reshape(-1, H)
    expected = errors[target_mask].mean().item()
    summary = {
        "source": "statsmodels.datasets.co2, 0.15.0",
        "first_target": str(weekly.index[LAG].date()),
        "last_target": str(weekly.index[-1].date()),
        "weeks": len(weekly),
        "missing": int((~available).sum()),
        "lag": LAG,
        "horizon": H,
        "windows": len(target_mask),
        "empty_windows": int((~target_mask.any(1)).sum()),
        "observed_targets": int(target_mask.sum()),
        "missing_targets": int((~target_mask).sum()),
        "reference_mae": expected,
        "scores": {},
    }
    reports = []
    for size in SIZES:
        model = model_for(size, len(values), seasonal=True)
        predictions = []
        handle = model.register_forward_hook(
            lambda m, args, y, captured=predictions: captured.append(y.flatten())
        )
        with torch.no_grad():
            actual = score(model, values, available).item()
        handle.remove()
        torch.testing.assert_close(torch.cat(predictions), values[:-LAG], atol=0, rtol=0)
        report = probe(size, available)
        reports.append(report)
        case = report.cases[0]
        if case.observed is None:
            raise RuntimeError(case.detail)
        reweighted = (torch.tensor(case.observed, dtype=errors.dtype) * errors).sum().item()
        assert math.isclose(actual, reweighted, rel_tol=1e-9, abs_tol=1e-9)
        summary["scores"][str(size)] = {
            "measured_mae": actual,
            "reconstructed_mae": reweighted,
            "scale": case.scale,
            "moved_share": case.moved_share,
            "status": case.status,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    details = json.dumps(summary, indent=2, allow_nan=False)
    print(details)
    (args.out / "summary.json").write_text(details + "\n", encoding="utf-8")
    (args.out / "coefficients.json").write_text(to_json(reports), encoding="utf-8")
    write_html(args.out / "coefficients.html", reports)
    return int(any(not r.ok for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
