# Does batching change which forecast wins?

[Download the CSV tool](https://github.com/bayrameker/lossroute/releases/download/field-checks-2026-12-30/lossroute-forecast.pyz) · [Example CSV](https://github.com/bayrameker/lossroute/releases/download/field-checks-2026-12-30/two-windows.csv) · [Source](../examples/field/forecast_check.py) · [All field checks](https://github.com/bayrameker/lossroute/releases/tag/field-checks-2026-12-30)

Two fixed forecasts can trade places when the same errors are averaged in groups. The CSV tool compares those scores on your own data. It runs locally on Python 3.10 or later using the LossRoute core and the standard library.

## Try two windows

```sh
python lossroute-forecast.pyz --demo
```

| Forecast | Mean over observed targets | Mean of the two window scores |
| --- | ---: | ---: |
| A · always 0 | 3.6667 | **3** |
| B · always 7 | **3.3333** | 4 |

The first window has one observation and the second has two. Giving both windows equal weight gives the first observation half of the total. The command prints `Ranking changed   YES` and exits 1 to flag the weight mismatch. Pool the windows and both methods select B.

```sh
python lossroute-forecast.pyz --demo --group-size -1
```

## Check a CSV

Save one row for each target position in evaluation order. Keep a row for each missing target and leave its `actual` cell empty. Predictions are required for every observed target. To score one model, omit the `forecast_b` column. Use UTF-8, commas and decimal points.

```csv
actual,forecast_a,forecast_b
1,0,7
,0,7
5,0,7
5,0,7
```

```sh
python lossroute-forecast.pyz --csv two-windows.csv --horizon 2 --group-size 1 --html weights.html
python lossroute-forecast.pyz --csv two-windows.csv --horizon 2 --group-size -1 --metric mse --json
```

`--horizon` is the number of rows per window. `--group-size` counts windows in a group. The last group can be shorter. The metric defaults to MAE. MSE squares each error before averaging.

- **Per target** divides the total error by the number of observed targets.
- **By group** scores each group separately, then weights its mean by the group's share of all windows. A group with no targets contributes zero and still counts toward the number of windows.
- **Ranking changed** compares the winners under those rules. Ties use absolute and relative tolerances of 10⁻¹². The JSON value is `null` with one forecast.
- **Weight check** compares per-target coefficients. Exit 0 means the coefficients agree, 1 means they differ and 2 means invalid input. Scores can coincide even when the weights differ.

`--json` prints a summary. `--html` creates a new file containing the simulated coefficients and missing positions. It leaves out raw target and forecast values. The viewer labels the simulated map as external. A saved file cannot be overwritten by this command.

The simulator assumes one ordered stream of equal-width windows, uniform weights and a binary mask. Each position counts separately, including repeated timestamps in overlapping windows. To measure a library directly, use the [live CPU checks](../examples/field/). Check sampling, distribution across workers and any horizon or example weights separately.

## Check against weekly CO₂ observations

I tested the two rules on [weekly Mauna Loa CO₂ observations](https://www.statsmodels.org/stable/datasets/generated/co2.html) from C. D. Keeling and T. P. Whorf, distributed with statsmodels 0.15.0. I used the first 52 weeks as history. Each prediction copied the value 52 weeks earlier. Missing historical inputs used only the last available observation at that time. The 42 missing evaluation targets stayed masked.

The [script](../research/co2_seasonal.py) checks that the fixed MLP emits identical predictions for all four group sizes. It then measures the validation weights independently with PyTorch autograd through `validation_step`. Applying these coefficients to the forecast errors recovers each measured score.

| Windows per group | NeuralForecast 3.4.1 MAE (ppm) | [Proposed change](https://github.com/Nixtla/neuralforecast/pull/1892) MAE (ppm) |
| --- | ---: | ---: |
| 1 | 1.31513 | 1.32895 |
| 8 | 1.32144 | 1.32895 |
| 32 | 1.32289 | 1.32895 |
| All | 1.32895 | 1.32895 |

The mean over all 2,190 observed targets was 1.32895 ppm. Four of the 558 four-week windows were entirely missing. With one window per group, the original score was 1.04% below the reference. The CSV calculation agreed with the live score at each size within 10⁻¹² ppm. This checks how a fixed forecast is scored. It gives no estimate of the quality of a trained model.

[Recorded measurements](../research/results/co2.json) · [Upstream reproduction](https://github.com/Nixtla/neuralforecast/issues/1891) · [Tested change](https://github.com/bayrameker/neuralforecast/commit/7480f1137de8696176c184e6e624978e1f8502ef)

## Reproduce the checks

Use the [NeuralForecast environment](../examples/field/README.md) with LossRoute installed. Run each command separately from the repository root. The CO₂ check exits 1 on 3.4.1 and 0 with the proposed change. To compare the patch, run again with the [tested source tree](https://github.com/bayrameker/neuralforecast/tree/7480f1137de8696176c184e6e624978e1f8502ef) first on `PYTHONPATH` and a fresh output directory.

```sh
python -m pip install statsmodels==0.15.0
python research/co2_seasonal.py --out reports/co2
```

The following two additional checks target the proposed change. The first runs 64 masks across three horizon weight settings, two losses and five ways of splitting the data. The second runs two CPU processes and compares both validation metrics with 11/3.

```sh
python research/validation_grid.py
python research/validation_ddp.py
```

To build the CSV tool from this checkout, run `python tools/build_zipapp.py --forecast`. The result is `dist/lossroute-forecast.pyz`. The standard `python tools/build_zipapp.py` command still builds `dist/lossroute.pyz`.
