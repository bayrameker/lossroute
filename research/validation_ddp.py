"""Compare both Lightning validation metrics across two real CPU ranks."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
from neuralforecast.models import MLP
from neuralforecast.tsdataset import TimeSeriesDataset


class Capture(pl.Callback):
    def __init__(self, path):
        self.path = path

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            metrics = {
                k: float(trainer.callback_metrics[k]) for k in ("valid_loss", "ptl/val_loss")
            }
            (self.path / f"{trainer.global_rank}.json").write_text(json.dumps(metrics))


def main():
    df = pd.DataFrame(
        {
            "unique_id": ["a"] * 6 + ["b"] * 6,
            "ds": list(range(6)) * 2,
            "y": [2.0, 2.0, 2.0, 2.0, 1.0, 0.0, 2.0, 2.0, 2.0, 2.0, 5.0, 5.0],
            "available_mask": [
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
        }
    )
    ds = TimeSeriesDataset.from_df(df)[0]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        m = MLP(
            h=2,
            input_size=2,
            step_size=2,
            scaler_type="identity",
            batch_size=1,
            valid_batch_size=1,
            inference_windows_batch_size=1,
            accelerator="cpu",
            devices=2,
            strategy="ddp_spawn",
            num_layers=1,
            hidden_size=4,
            max_steps=1,
            learning_rate=0.0,
            num_lr_decays=1,
            callbacks=[Capture(path)],
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            val_check_steps=1,
        )
        for p in m.parameters():
            torch.nn.init.zeros_(p)
        m.fit(ds, val_size=2)
        results = [json.loads((path / f"{r}.json").read_text()) for r in range(2)]
        print("Gathered", results, flush=True)
        return int(not all(abs(x - 11 / 3) < 1e-6 for rec in results for x in rec.values()))


if __name__ == "__main__":
    raise SystemExit(main())
