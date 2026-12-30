"""Compare validation weights and rankings when only the window batch size changes.

Use from a checkout with LossRoute and NeuralForecast installed. This exercise
uses a single CPU, three observed targets and one masked target. No model or
dataset is downloaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from neuralforecast.models import MLP
from neuralforecast.tsdataset import TimeSeriesDataset

from lossroute import Batch, audit, matching_objectives, to_json, to_text, write_html


def fixed_model(size, prediction):
    model = MLP(
        h=2,
        input_size=2,
        step_size=2,
        scaler_type="identity",
        inference_windows_batch_size=size,
        accelerator="cpu",
        num_layers=1,
        hidden_size=4,
        max_steps=1,
        learning_rate=0.0,
        num_lr_decays=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        val_check_steps=1,
    )
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    torch.nn.init.constant_(model.out.bias, prediction)
    return model


def coefficients(size, mask):
    model = fixed_model(size, 0)
    model.eval()
    model.val_size, model.test_size = 4, 0

    @torch.no_grad()
    def measure(x, batch):
        # Four initial observations followed by two disjoint validation windows.
        y = [2.0] * 4 + [value for row in x for value in row]
        available = [1.0] * 4 + [float(v) for row in batch.mask for v in row]
        data = {
            "temporal": torch.tensor([[y, available]]),
            "temporal_cols": pd.Index(["y", "available_mask"]),
            "y_idx": 0,
        }
        loss = model.validation_step(data, 0)
        model.validation_step_outputs.clear()
        return loss.item()

    return audit(
        measure,
        Batch(weights=[1, 1], mask=mask),
        "mean",
        name=f"Validation MAE / group size {size} / {sum(map(sum, mask))} observed",
    )


def ranking(size):
    df = pd.DataFrame(
        {
            "unique_id": ["s"] * 8,
            "ds": range(8),
            "y": [2.0, 2.0, 2.0, 2.0, 1.0, 0.0, 5.0, 5.0],
            "available_mask": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    data = TimeSeriesDataset.from_df(df)[0]
    scores = []
    for prediction in (0.0, 7.0):
        model = fixed_model(size, prediction)
        model.fit(data, val_size=4)
        scores.append(model.valid_trajectories[-1][1])
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="directory for the report")
    args = parser.parse_args()
    masked = [[True, False], [True, True]]
    dense = [[True, True], [True, True]]
    reports = [coefficients(size, mask) for mask in [masked, dense] for size in [1, 2, -1]]
    print(to_text(reports))
    print("Matching objectives at size 1", matching_objectives([reports[0]]))
    scores = {size: ranking(size) for size in [1, 2, -1]}
    for size, pair in scores.items():
        print("Window batch", size, "MAE at forecasts 0 and 7", pair)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "validation.json").write_text(to_json(reports), encoding="utf-8")
        write_html(args.out / "validation.html", reports)
        (args.out / "scores.json").write_text(
            json.dumps(scores, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        # Minimal input for the standard-library CLI, without a training stack.
        first = reports[0]
        case = first.cases[0]
        if case.observed is not None:
            snapshot = {
                "name": first.name,
                "objective": first.objective,
                "weights": case.batch.weights,
                "mask": case.batch.mask,
                "observed": case.observed,
            }
            (args.out / "observed.json").write_text(
                json.dumps(snapshot, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
    # The observed targets are 1, 5 and 5. The missing target must have no weight.
    expected = torch.tensor([11 / 3, 10 / 3])
    return int(
        any(not r.ok for r in reports)
        or any(not torch.allclose(torch.tensor(v), expected) for v in scores.values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
