# What does a loss weight?

A batch has `B` rows and `T` positions per row. Let `x[i,j]` be the unreduced loss at a position, `w[i]` the finite nonnegative row weight and `m[i,j]` the Boolean mask. The reducer is a scalar function `F(x)` with the weights and mask held fixed. This is the point **after** individual losses are computed and **before** they are aggregated.

A useful distinction is the variable being differentiated. For a fixed linear reduction, the coefficient of a token is the derivative with respect to its *loss*. Its effect on any model parameter also depends on the token’s own derivative with respect to that parameter.

## Five explicit objectives

Let `n[i]` count valid positions in row `i`. Let `s[i]` sum the losses at those positions. Empty rows contribute zero. For sequence means, omit empty rows before dividing. A zero denominator gives a zero grid by convention.

| Objective | Numerator | Denominator |
| --- | --- | --- |
| `sum` | Σ w[i] s[i] | 1 |
| `mean` | Σ w[i] s[i] | Σ n[i] |
| `weighted_mean` | Σ w[i] s[i] | Σ w[i] n[i] |
| `sequence_mean` | Σ w[i] s[i] / n[i] | count of nonempty rows |
| `weighted_sequence_mean` | Σ w[i] s[i] / n[i] | Σ w[i] over nonempty rows |

Each term in the last two numerators is divided by its own length. Valid cells of a zero-weight row still count in `mean`. Use a mask to exclude positions from that denominator.

For lengths `[1, 3]` and weights `[3, 1]`, the first row receives a coefficient of `3/4` under `mean`, `1/2` under `weighted_mean`, `3/2` under `sequence_mean` and `3/4` under `weighted_sequence_mean`. The last row distinguishes the two `3/4` cases. A single uniform batch rarely identifies the intended rule.

## Three measurements

### Forward probes

1. Measure `b = F(0)` twice. Require a consistent baseline.
2. Place one unit at a time in each cell, including padding. Measure `a[i,j] = F(e[i,j]) − b`.
3. Check `b + Σ a[i,j] x[i,j]` against the callback on an all-ones input, a ramp and a mixed grid that includes values above 1. Check the baseline once more.
4. Compare `a` with the intended coefficients `c`. On a mismatch, run the binary input described below and require its output to agree with the inferred map.

For `N = B × T` there are `N + 6` calls, plus one for a mismatch. Each call processes a grid, so total work can grow quadratically in `N`. The default budget of 4,096 calls is checked before invoking the reducer. `isolate=True` adds `B` complete runs, using each row’s one-hot weight vector. It leaves the mask unchanged.

### Automatic differentiation

The [PyTorch adapter](../src/lossroute/torch.py) differentiates with respect to the input grid at zero, checks both the value and gradient at the three controls, then repeats the baseline. This costs five forward and reverse passes per setting, plus one on a mismatch. Its default budget is 262,144 cells summed across all settings. CPU float64 is the default. It uses `torch.autograd.grad` so ordinary parameter gradient buffers are left alone. User callbacks can still have side effects.

### Supplied coefficients

`compare` takes an externally measured map in the original sample order. A supplied gradient can describe a single point of a nonlinear function. Its absolute offset is unknown. The reported contrast is a linear prediction through the origin. No direct replay is claimed.

## Constructing a counterexample

Write `d[i,j] = a[i,j] − c[i,j]`. Under the inferred affine model the signed discrepancy is

```text
D(x) = b + Σ d[i,j] x[i,j]       0 ≤ x[i,j] ≤ 1
```

Each positive term is largest at 1 and smallest at 0. Each negative term is largest at 0 and smallest at 1. Thus two inputs suffice. Activate all positive differences for the maximum and all negative differences for the minimum. Choose the larger absolute discrepancy, preferring fewer active cells on a tie. This is linear in the grid size. A pure offset can yield an empty active set.

The result maximizes the absolute gap **for the inferred maps on this box**. The mixed control can still reveal nonlinear effects outside that box. A direct replay that contradicts the prediction makes the case inconclusive. The HTML editor evaluates the maps locally. Only the original verified input has a measured replay value.

## Reading the comparison

- **Scale** is `sum(a) / sum(c)` when the reference total is positive and the ratio is finite.
- **Moved** is `½ Σ |a / sum(a) − c / sum(c)|` for nonnegative maps with positive totals. A uniform multiplier changes scale alone. The value 0.25 means one quarter of normalized weight would have to move between cells.
- **Offset** captures a constant baseline. If the callback also adds an unrelated regularizer, test the reduction separately.

The default close test is `|actual − expected| ≤ atol + rtol |expected|` with `atol=1e-7` and `rtol=1e-5`. The Keras adapter uses `atol=1e-6` for its float32 inputs. The comparison checks the total, misplaced weight on padding or zero-weight rows, negative coefficients and differences after equalizing total weight. It also checks raw coefficients. If those pass, the largest aggregate binary gap must still fit `atol + rtol × sum(c)`. Many tiny errors can accumulate on a large grid.

A report is `inconclusive` if any case cannot be measured reliably. Otherwise any mismatch takes precedence over passing cases. Inspect individual cases when both occur.

## What this leaves open

Controls are finite. A nonlinear or stateful function can coincide with a linear one on all tested grids. Weights learned from the grid itself, hard mining, clipping, top-k routing and regularizers may require a different experiment. Forward probes lose precision when subtracting a large constant baseline. Avoid extreme magnitudes, probe at the precision used by the reducer and compare several shapes.

`matching_objectives` filters the five candidate rules using all measured maps and known offsets. Multiple matches are possible, especially with uniform weights. An empty tuple means no candidate fits the measurements. `None` means that at least one map is missing. No test can decide which objective a training run *should* implement.
