"""Verify MAE and MSE against 64 masks, three weighting rules and five batch layouts."""

from itertools import product
from math import isclose

import pandas as pd
import torch
from neuralforecast.losses.pytorch import MAE, MSE
from neuralforecast.models import MLP


def compute(model, targets, flags, size):
    model.val_size = len(targets)
    model.inference_windows_batch_size = size
    prefix = [1.0, 1.0]
    data = {
        "temporal": torch.tensor([[prefix + list(targets), prefix + list(flags)]]),
        "temporal_cols": pd.Index(["y", "available_mask"]),
        "y_idx": 0,
    }
    return float(model.validation_step(data, 0))


def main():
    trials = 0
    for cls, power in [(MAE, 1), (MSE, 2)]:
        for hw in [None, [1.0, 0.0], [0.125, 0.5]]:
            loss = cls(horizon_weight=None if hw is None else torch.tensor(hw))
            model = MLP(
                h=2,
                input_size=2,
                step_size=2,
                num_layers=1,
                hidden_size=5,
                valid_loss=loss,
                max_steps=1,
            )
            model.test_size = 0
            model.eval()
            for p in model.parameters():
                torch.nn.init.zeros_(p)
            recorded = {}

            def capture(name, value, *args, metrics=recorded, **kwargs):
                metrics[name] = value

            model.log = capture
            model.all_gather = lambda x: x
            targets = (1.0, 7.0, 3.0, 5.0, 8.0, 0.0)
            for flags in product([0.0, 1.0], repeat=6):
                w = [a * (hw[i % 2] if hw else 1.0) for i, a in enumerate(flags)]
                denom = sum(w)
                want = (
                    sum((v**power) * wt for wt, v in zip(w, targets, strict=True)) / denom
                    if denom
                    else 0.0
                )
                for size in [1, 2, 3, -1]:
                    with torch.no_grad():
                        value = compute(model, targets, flags, size)
                        model.on_validation_epoch_end()
                    for actual in [value, recorded["ptl/val_loss"], recorded["valid_loss"]]:
                        assert isclose(actual, want, rel_tol=1e-6, abs_tol=1e-6), (
                            actual,
                            want,
                            size,
                            cls.__name__,
                            hw,
                            flags,
                        )
                    trials += 1
                with torch.no_grad():
                    for i, j in [(0, 2), (2, 6)]:
                        compute(model, targets[i:j], flags[i:j], 1)
                    model.on_validation_epoch_end()
                    assert isclose(recorded["ptl/val_loss"], want, rel_tol=1e-6, abs_tol=1e-6)
                    trials += 1
    print(trials, "checks passed")


if __name__ == "__main__":
    main()
