# LossRoute

**Which training targets actually affect the loss?**

Give LossRoute the part of your training code that turns a grid of losses into one number. It measures the weight of each cell, compares the result with your intended objective and, on a mismatch, runs a concrete counterexample through your function.

[Download the offline report](https://github.com/bayrameker/lossroute/releases/download/v0.1.0/lossroute-gallery.html) · [Single-file CLI](https://github.com/bayrameker/lossroute/releases/download/v0.1.0/lossroute.pyz) · [Experiments](docs/evidence.md) · [Method](docs/method.md)

## A loss of 1 can hide a mistake

Two samples, two steps, sample weights `[0, 2]`. Fill every cell with 1. Both reductions below return **1**, and both have the same gradient norm. Yet one gives half of the total weight to a sample that should have no effect.

```text
                  intended          measured
               step 0  step 1    step 0  step 1
sample 0          0       0         0      0.5
sample 1         0.5     0.5        0      0.5
```

Set just `(sample 0, step 1)` to 1. The intended result is **0**. The measured result is **0.5**. [Keras 3.16.0 produced these numbers](docs/evidence.md#keras) with a flat weight vector.

![LossRoute showing a zero-weight row receiving half of the weight and a one-cell input confirmed by replay](docs/report.png)

## Try it in a minute

Python 3.10 or later. The core uses only the standard library. With the [downloaded CLI](https://github.com/bayrameker/lossroute/releases/download/v0.1.0/lossroute.pyz), run this offline.

```sh
python lossroute.pyz demo --html demo.html --json demo.json
```

Open `demo.html` and switch between **All ones** and **Show largest gap**. The demo has three deliberate failures and two passing controls. The [gallery](https://github.com/bayrameker/lossroute/releases/download/v0.1.0/lossroute-gallery.html) contains 14 measurements from Keras, two CPU workers running PyTorch DDP and a small TRL trainer.

To use the Python API, install from a checkout in a virtual environment.

```sh
git clone https://github.com/bayrameker/lossroute.git
cd lossroute
python -m pip install .
python -m lossroute sweep examples.reducers:weighted --objective weighted_mean
```

## Checks against training libraries

Changing the validation group size flipped which of two fixed forecasts had the lower error in NeuralForecast 3.4.1. [Inspect the measured weights](examples/field/#read-the-first-measurement-offline) with the single-file CLI, or [run the three CPU checks](examples/field/) for masked validation, FP16 accumulation in PyTorch Forecasting and padded action chunks in TorchRL.

## Test your own reduction

A callback receives a grid of unreduced losses and a batch. Weights belong to rows. A true mask entry includes the position. This example tests a mean over valid targets.

```python
from lossroute import Batch, audit, write_html

def reduce_loss(values, batch):
    terms = [
        value * batch.weights[i]
        for i, row in enumerate(values)
        for j, value in enumerate(row)
        if batch.mask[i][j]
    ]
    return sum(terms) / max(1, len(terms))

batch = Batch.from_lengths([1, 3], weights=[0.5, 2])
report = audit(reduce_loss, batch, "mean", isolate=True)
write_html("audit.html", report)
report.assert_ok()
```

`isolate=True` repeats the experiment with each row weighted alone. To check for mistakes that only appear at particular shapes, `sweep` runs seven fixtures and lists the objectives compatible with every measurement. It executes the supplied Python callback, so use trusted modules.

| Task | Command from the checkout |
| --- | --- |
| Check coefficients captured in another runtime | `python -m lossroute check examples/observed.json` |
| Inspect a zero-weight row | `python -m lossroute run examples.reducers:weighted --objective weighted_mean --weights 0,2 --steps 2 --isolate` |
| Differentiate a tensor reduction | `python -m lossroute sweep examples.reducers:torch_mean --torch --objective mean` |
| Inspect the installed Keras MSE | `python -m lossroute keras --weights 0,2 --steps 2 --layout flat --html keras.html` |

Add `--json -` for machine-readable output. Checks exit **0** on agreement, **1** on a mismatch and **2** on invalid input or an inconclusive trial. The demo exits 0 when its known failures and controls behave as expected.

## What the numbers mean

- **Scale** compares total measured weight with total intended weight. A wrong divisor can change scale while preserving every relative weight.
- **Moved** measures how much of the normalized weight would have to move between cells to match the objective. Zero or signed mass can make this undefined.
- **Replay** verifies the largest predicted gap for inputs in `[0, 1]` under the measured affine map. External gradients only support a prediction.

Use a deterministic reducer with fixed weights and masks. The controls catch many nonlinear and unstable callbacks. Finite probes cannot prove linearity. The tool measures the reduction stage and makes no prediction about model quality.

[Adapter and CI recipes](docs/recipes.md) · [How the five objectives differ](docs/method.md) · [Evidence and limitations](docs/evidence.md) · [Contributing](CONTRIBUTING.md)

[AGPL-3.0-only](LICENSE) · Bayram Eker
