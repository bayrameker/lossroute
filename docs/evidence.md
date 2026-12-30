# Measurements and controls

The examples use synthetic data. Each result here describes a specific version, fixture and comparison rule. Newer releases may behave differently. See the [package versions](../research/results/versions.json) and [raw results](../research/results).

## Why measure a reduction?

[PyTorch gradcheck](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.gradcheck.gradcheck.html) compares analytical derivatives with finite differences. A differentiable function can pass that check while putting weights on the wrong axis. [Per-sample gradients](https://docs.pytorch.org/tutorials/intermediate/per_sample_grads.html) describe how examples affect model parameters. [BatchMargin](https://pypi.org/project/batchmargin/0.25.0/) can check whether gradient accumulation preserves full-batch gradients.

A different question comes up while debugging a loss. *Which position received the weight, and what small input would show the difference?* LossRoute compares coefficients at the unreduced loss boundary with an explicit objective. For a stable affine reducer this also gives a [directly testable example](method.md#constructing-a-counterexample). No full model or optimizer is required for that experiment.

## Keras

[Keras #24431](https://github.com/keras-team/keras/issues/24431) describes a shape error with flat sample weights. [PR #24489](https://github.com/keras-team/keras/pull/24489) implements the per-sample reshape. The [training API](https://keras.io/api/models/model_training_apis/) describes the meaning of a flat vector and the [regression loss documentation](https://keras.io/api/losses/regression_losses/) lists the reduction options. We test the contract that a row weight repeated across its positions should agree with explicit per-position weights. This contract makes the normalization convention explicit.

### When batch size equals sequence length

Two samples, two steps, one output channel. Use mean squared error (MSE), zero labels and weights `[0, 2]`. On Keras 3.16.0 a flat vector produces `[[0, .5], [0, .5]]` under the default reduction. Tiling the same weights across each row produces `[[0, 0], [.5, .5]]`. At predictions of all ones the scalar is 1 and the norm of the gradient with respect to the predictions is √2 for both. Two of four entries differ. A single residual at row 0, step 1 gives **0.5** with the vector and **0** with the explicit weights. See the [forward probes](../research/results/keras.json).

### Same numerator, different divisors

On [the PR revision tested](https://github.com/keras-team/keras/pull/24489/commits/5835026f74e3c1e4333aff79fe596092af21d6f0), use three steps, per-step squared errors 1 and 4, and row weights `[1, 2]`. All layouts produce the same weighted sum, 27. For `mean_with_sample_weight` we get the following results with no mask.

| Weights | Denominator | Result |
| --- | ---: | ---: |
| Flat, shape (2,) | 3 | 9 |
| Column, shape (2, 1) | 3 | 9 |
| Tiled, shape (2, 3) | 9 | 3 |

An all-true mask gives 3 in each case. The [test note posted upstream](https://github.com/keras-team/keras/pull/24489#issuecomment-8221877043) includes the example. The local variant sums `ops.ones_like(values) * sample_weight` in the weighted-mean denominator. It also matches explicit ragged weights on a TensorFlow example with lengths 1 and 3. The extra computation has not been benchmarked on large tensors. This variant is a local experiment and carries no claim of upstream acceptance.

### Comparison grid

We tested steps 1, 2 and 3, three layouts, and three reductions on each of Torch 2.16.0+cpu, TensorFlow 2.22.1, JAX 0.12.2 and NumPy 2.4.6. Each revision has 108 measurements. The fixture uses `[0, 2]` for two steps and `[1, 2]` elsewhere. [Raw CSV](../research/results/keras-matrix.csv) · [Probe script](../research/keras_matrix.py)

| Keras revision | Match | Mismatch | Inconclusive |
| --- | ---: | ---: | ---: |
| 3.16.0 | 76 | 20 | 12 |
| [56da88a8](https://github.com/keras-team/keras/commit/56da88a8abd1bf0fda352b376ce17c91761f04b3) | 76 | 20 | 12 |
| 5835026f, upstream PR | 92 | 16 | 0 |
| 5835026f plus local denominator experiment | 108 | 0 | 0 |

All inconclusive cases here involve a flat weight vector and three steps. The callback raised an error, so no coefficients were inferred. The 16 remaining mismatches on the PR revision involve the weighted mean and a non-tiled layout with more than one step. The 108 cases are a bounded comparison grid. They do not establish correctness for all Keras losses.

To measure a checkout in a compatible environment with LossRoute installed, run the script from this repository and put that checkout first on `PYTHONPATH`. Replace the label and backend for each run.

```sh
KERAS_BACKEND=torch PYTHONPATH=/path/to/keras python research/keras_matrix.py --label local > matrix.csv
```

## Two CPU workers

[DDP example](../examples/ddp_cpu.py) · [Measurements](../research/results/ddp.json) · [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html)

A small table has one independent parameter per position. Each of two Gloo workers uses one row. The table starts at ones, so the averaged gradient directly measures the effective coefficients. We compare two **training-loop choices** under ordinary gradient averaging. Both give a loss of 1 for lengths `[1, 3]`.

| Local scalar before gradient averaging | First target | Each of the other three | Moved |
| --- | ---: | ---: | ---: |
| Local sum / local valid count | 1/2 | 1/6 | 25% |
| World size × local sum / global valid count | 1/4 | 1/4 | 0% |

For lengths `[2, 2]` both rules agree. For `[0, 3]` the local-mean rule halves the total weight. For `[0, 0]` all coefficients are zero and the normalized share is undefined. Empty local means here contribute zero. This demonstrates a choice of normalization under a specified gradient synchronization rule. Related background appears in [Hugging Face’s discussion of gradient accumulation](https://huggingface.co/blog/gradient_accumulation).

## TRL

[Trainer example](../examples/trl_pairs.py) · [Measurements](../research/results/trl.json) · [Upstream issue #9117](https://github.com/huggingface/trl/issues/9117)

With TRL 1.21.0, use a random single-layer model, two synthetic preference pairs and one completion token per sequence. The trainer uses `loss_type=["sft"]`. Measure the derivative of the returned loss with respect to each chosen negative log probability. Compare a two-pair call with half the coefficient from each singleton call. Reversing the pair order and restoring the original indices is an additional control.

| `use_weighting` | Half of each singleton | Joint call | Moved |
| --- | --- | --- | ---: |
| False | 0.500000, 0.500000 | 0.500000, 0.500000 | 0% |
| True | 0.624383, 0.401700 | 0.513041, 0.513041 | 10.8511% |

The weighted case changes how influence is distributed while almost preserving the sum. This tests grouping invariance for a particular loss, seed and input length. It says nothing about training quality or all preference objectives. The DDP and TRL examples supply measured gradients to `compare`, so their binary examples are predictions only.

## Regenerate the gallery

Use a fresh Python 3.12 environment on Linux. Installation needs access to package indexes. The experiments themselves use CPU and local data. The TRL example relies on the pinned trainer output structure. Thread counts, package versions and hardware can affect last digits.

```sh
python -m pip install .
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/requirements.txt
export KERAS_BACKEND=torch HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo
python -m research.collect --out reports
```

The script writes `reports/gallery.html`, three JSON files and `versions.json`. It uses a temporary rendezvous file and loopback networking between the two DDP workers. It checks passing controls and preserves measured differences. The separate Keras comparison grid requires its own checkouts and backends.
