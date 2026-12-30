# Adapters and regression tests

Install `python -m pip install .` in a virtual environment from the repository root. Run the module from the root for the `examples.reducers` imports below. The package has no mandatory dependencies. Install your chosen framework separately if you use it.

## Bring a reducer

`audit` accepts a function of `(values, batch)`. The values and mask are rectangular tuples. Rows have the same physical width. Use the mask to express padding or holes. The callback must return one finite number. Keep model parameters, randomness, masks and row weights fixed for the duration of a case.

The [example reducer](../examples/reducers.py) computes a weighted mean. Try the seven diagnostic batches and a shape of your own.

```sh
python -m lossroute sweep examples.reducers:weighted --objective weighted_mean
python -m lossroute run examples.reducers:weighted --objective weighted_mean --weights 3,1 --steps 3 --lengths 1,3 --isolate
```

`run` and `sweep` import Python code. Only use modules you trust. To try other objectives without repeating a measurement, filter reports in Python.

```python
from examples.reducers import weighted
from lossroute import audit, diagnostic_batches, matching_objectives

reports = [
    audit(weighted, batch, "mean", name=name)
    for name, batch in diagnostic_batches().items()
]
assert matching_objectives(reports) == ("weighted_mean",)
```

## Inspect PyTorch autograd

Use your existing PyTorch install or `python -m pip install '.[torch]'`. The callback takes tensors of shape `[B,T]`, `[B]` and `[B,T]` and returns a scalar tensor. A 1-D weight multiplied directly into a 2-D grid aligns with the trailing dimension. Reshape the vector to make the sample dimension explicit.

```python
from lossroute import Batch
from lossroute.torch import audit_torch

def row_mean(x, weights, valid):
    return (x * weights[:, None] * valid).sum() / valid.sum().clamp_min(1)

report = audit_torch(row_mean, Batch.from_lengths([1, 3]), "mean", isolate=True)
report.assert_ok()
```

Use `device=` and `dtype=` in Python to select another execution mode. A detached scalar or a changing gradient makes the result inconclusive. The [two-process CPU example](../examples/ddp_cpu.py) is a separate measurement using actual distributed gradients.

## Check the installed Keras

Install Keras and its configured backend. For a Torch environment, `python -m pip install '.[keras,torch]'` installs both. Set `KERAS_BACKEND` before importing Keras. Test a flat vector and the explicit control on the same shape.

```sh
export KERAS_BACKEND=torch
python -m lossroute keras --weights 0,2 --steps 2 --layout flat --html flat.html
python -m lossroute keras --weights 0,2 --steps 2 --layout tiled --html tiled.html
python -m lossroute keras --weights 1,2 --steps 3 --layout column --reduction mean_with_sample_weight
```

The first and third commands exit 1 on the [tested 3.16.0 setup](evidence.md#keras). Run each separately in a shell that stops on nonzero exits. The adapter uses one output channel and an MSE residual of `sqrt(x)` to generate each nonnegative loss value. Its input is dense. Test custom losses, ragged tensors or implicit masks with a dedicated `audit` callback. We use `mean` for `sum_over_batch_size` and `weighted_mean` for `mean_with_sample_weight` in these dense fixtures.

## Check unequal microbatches

Use `partition` to separate a local reduction from the policy for combining per-group scalars. Each row must appear exactly once. This simulates the specified grouping. It does not launch workers.

```python
from examples.reducers import weighted
from lossroute import Batch, audit, partition

b = Batch.from_lengths([1, 3])
groups = [[0], [1]]
even = partition(weighted, groups, combine="mean")
by_mass = partition(weighted, groups, combine="by_mass", objective="weighted_mean")
assert audit(even, b, "weighted_mean").cases[0].moved_share == 0.25
audit(by_mass, b, "weighted_mean").assert_ok()
```

`combine="by_mass"` multiplies each local value by its local denominator divided by the global denominator. It expects the local reducer to use the declared objective and handle zero mass. For `sum` the factor is one. Plain `sum` and `mean` aggregation are also available. Check the averaging semantics of the actual trainer before applying a correction.

## Import gradients from another runtime

Use derivatives with respect to the unreduced loss cells, in original row order and at a known scale. Undo any loss scaling first. Parameter gradients are generally shaped differently and include the model Jacobian. The [DDP fixture](../examples/ddp_cpu.py) uses a parameter table with an identity mapping on valid cells.

```json
{
  "name": "Captured coefficients",
  "weights": [1, 1],
  "mask": [[true, false], [true, true]],
  "objective": "mean",
  "observed": [[0.5, 0], [0.25, 0.25]]
}
```

`name` is optional. Weights must be finite and nonnegative. `mask` and `observed` have the same nonempty rectangular shape, with one row per weight. Use JSON booleans. The `check` command reads this input as data. It has no module import field. Try `python -m lossroute check examples/observed.json --json -`. This fixture has a known mismatch.

## Use it in a test suite

```python
from examples.reducers import weighted
from lossroute import audit, diagnostic_batches

def test_loss_semantics():
    for name, b in diagnostic_batches().items():
        audit(weighted, b, "weighted_mean", name=name).assert_ok()
```

Use `--json PATH` for a machine-readable artifact and `--html PATH` for an offline viewer. Use different paths from the input. JSON output is an array of `lossroute.report/v1` objects. It contains the objective, method, tolerances, call count and one or more cases. Each case carries the mask, weights, expected and measured coefficients, findings and a possible witness. Coordinates are zero-based. `null` means unavailable or undefined. `--json -` sends JSON alone to stdout for built-in commands. User callbacks should keep their own logs off stdout.

A result with a failing callback carries the exception type. Run your function independently to see its error message. HTML and JSON include labels, masks and numerical values. Inspect them before sharing, especially when using real batches.
