# Field checks

Three small CPU experiments show how validation groups, floating-point precision and padding can affect a loss. Each uses synthetic inputs and a real library call.

The [field downloads](https://github.com/bayrameker/lossroute/releases/tag/field-checks-2026-12-30) include a standalone [CSV comparison](../../docs/forecast-check.md), an [offline gallery](https://github.com/bayrameker/lossroute/releases/download/field-checks-2026-12-30/LossRoute-Maps.html) and the [measurement data](https://github.com/bayrameker/lossroute/releases/download/field-checks-2026-12-30/lossroute-measurements.json).

## Read the first measurement offline

Download [lossroute.pyz](https://github.com/bayrameker/lossroute/releases/download/v0.1.0/lossroute.pyz) and [observed.json](observed.json) into the same directory. With Python 3.10 or later, run

```sh
python lossroute.pyz check observed.json --html observed.html
```

Exit code 1 is expected. Open `observed.html` and choose **Show largest gap**. Three targets should each receive one third of the weight. The first gets half, even though the total is still 1. The file contains coefficients captured from NeuralForecast 3.4.1. The offline check predicts the gap. The live script below also replays the input through the library.

## Run the live checks

Use a fresh virtual environment for each library, with LossRoute installed from the repository root (`python -m pip install .`). Run the commands from that root. The versions below describe the tested Linux CPU setup with Python 3.12.13. No model or dataset download is needed.

Each script writes a JSON report and an offline HTML viewer under `--out`. Run checks individually. They exit 0 when all controls and the stated objective agree, and 1 when a check fails. Inspect the individual results before interpreting a failure. The linked revisions are snapshots. A later checkout may give different answers.

### NeuralForecast · equal weight for each observed target

[neuralforecast_validation.py](neuralforecast_validation.py) sets every MLP weight to zero, sets the output bias to 0 or 7, and freezes learning with a zero learning rate. The validation windows are `[1, missing]` and `[5, 5]`. Only `inference_windows_batch_size` varies between runs of the same model.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install neuralforecast==3.4.1 pytorch-lightning==2.6.6 pandas==2.3.3 torchmetrics==1.8.2 numpy==2.3.2
python examples/field/neuralforecast_validation.py --out reports/nf
```

| Windows per group | MAE at 0 | MAE at 7 | Lower error |
| --- | ---: | ---: | ---: |
| 1 | 3 | 4 | 0 |
| 2 or all (`-1`) | 11/3 | 10/3 | 7 |
| Weighted by observed targets, any size | 11/3 | 10/3 | 7 |

With one window per group, averaging the two local means gives `(1 + 5) / 2 = 3`. Weighting them by observed counts gives `(1 + 2 × 5) / 3 = 11/3`. The all-observed control passes at every size. The script measures coefficients with `validation_step` and independently reads validation scores from six `fit` calls. The keys in `scores.json` are the group sizes. Each pair lists the scores for predictions 0 and 7 in that order. `observed.json` is the first masked measurement.

I reproduced this on [3.4.1](https://pypi.org/project/neuralforecast/3.4.1/), [8930db1](https://github.com/Nixtla/neuralforecast/blob/8930db1d986a5591ff3e02a51fb423f26bd87bee/neuralforecast/common/_base_model.py#L2702-L2736) and [fbc5d2e](https://github.com/Nixtla/neuralforecast/tree/fbc5d2e0c7dab69904617ce921fe657eed1fb921). [The proposed change](https://github.com/Nixtla/neuralforecast/pull/1892) combines error sums and effective weights across groups. It fixed the ranking in local tests for built-in MAE. [The same check on weekly CO₂ observations](../../docs/forecast-check.md) held 2,232 predictions fixed. MSE needs the same weights on squared errors. Nonlinear metrics such as RMSE require their own aggregation rules.

For a quick comparison, try `-1` when all windows in a loader batch fit in memory. That keeps this example together. Separate loader batches and distributed workers still need correct aggregation.

### PyTorch Forecasting · the numerator can overflow too

[forecasting_mae.py](forecasting_mae.py) uses 1,024 rows of 64 steps with unit weights. First it tests MAE directly. Then it repeats four probe cells to fill the batch and checks gradients with `audit_torch`.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python -m pip install lightning==2.6.6 torchmetrics==1.9.0
python -m pip install 'pytorch-forecasting @ git+https://github.com/sktime/pytorch-forecasting.git@7fd1d90e1ed7ab06f51745c28be706f45a51ec67'
python examples/field/forecasting_mae.py --out reports/mae
```

| Input error | FP32 MAE | FP16 MAE | FP16 gradient |
| --- | ---: | ---: | --- |
| 0.125 | 0.125 | 0.125 | 1/65,536 per cell |
| 1 | 1 | 15,258.7890625 | detached |

The test in [#2604](https://github.com/sktime/pytorch-forecasting/pull/2604) covers a large denominator. Raising the error to 1 also makes the numerator 65,536, outside the finite FP16 range. The fallback substitutes a constant 1e9 before division. LossRoute reports **inconclusive** for the detached gradient. The direct call establishes the wrong scalar independently.

I saw the overflow on [dbea3a5](https://github.com/sktime/pytorch-forecasting/tree/dbea3a5dcd48678c3630888045c4e64efb54db6a) and the PR revision above. [Accumulating the sum in the promoted metric dtype](https://github.com/sktime/pytorch-forecasting/pull/2604#issuecomment-8223914839) restored MAE 1 locally and a gradient of 1/65,536 at every position with the default FP32 metric state. The separate zero-weight row check passes on that PR. It uses a weighted-mean objective.

### TorchRL · padding in overlapping action chunks

[torchrl_act.py](torchrl_act.py) uses `ActionChunkTransform(3)` to create chunks of lengths 3, 2 and 1. The specified objective gives each chunk equal weight and averages its valid steps. The probe adds known residuals to the actions and checks L1 reconstruction with a zero KL term.

Point `RL` at a local source tree of [8ea5ad0](https://github.com/pytorch/rl/tree/8ea5ad0e40cd3a9391a7ee4c2d814f5a3bf31384) from [#5032](https://github.com/pytorch/rl/pull/5032). The probe runs from Python source without building the optional C++ extension.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
python -m pip install tensordict==0.16.2 pyvers==0.2.3 hoptorch==0.1.4 cloudpickle packaging
RL=/path/to/rl
PYTHONPATH="$RL" python examples/field/torchrl_act.py --out reports/default
PYTHONPATH="$RL" python examples/field/torchrl_act.py --masked --out reports/masked
```

Putting the residual only on the three padded positions gives **1/3** under the default on [d29556f](https://github.com/pytorch/rl/tree/d29556fb40160118c0d5f56aaab4c665bd43689b) and on the PR. With `criterion.set_keys(pad_mask="action_is_pad")` on the PR, it gives **0**. All measured coefficients then match the intended per-chunk means for 1, 2 and 7 action coordinates. The test covers reconstruction only. It makes no claim about encoder masking or downstream policy quality.

[How to test your own reducer](../../docs/recipes.md) · [Reading a report](../../docs/method.md)
