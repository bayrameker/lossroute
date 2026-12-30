"""Compare a mean over observed targets with an average of group means.

The latter weights each group by its number of windows, including windows
with no targets. This simulates the point forecast aggregation in the
NeuralForecast field check. It never loads a model or runs training code.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import TextIO

from lossroute import Batch, compare, to_html

DEMO = """actual,forecast_a,forecast_b
1,0,7
,0,7
5,0,7
5,0,7
"""


def read_errors(stream: TextIO, metric: str):
    reader = csv.reader(stream, strict=True)
    names = [s.strip() for s in next(reader, [])]
    if names not in (["actual", "forecast_a"], ["actual", "forecast_a", "forecast_b"]):
        raise ValueError("use actual,forecast_a or actual,forecast_a,forecast_b")
    valid = []
    errors = {key: [] for key in names[1:]}
    for line, row in enumerate(reader, 2):
        fields = [v.strip() for v in row]
        if len(fields) != len(names):
            raise ValueError(f"row {line} needs {len(names)} columns")
        keep = fields[0] != ""
        valid.append(keep)
        if not keep:
            for column in errors.values():
                column.append(0.0)
            continue
        try:
            actual, *predictions = map(float, fields)
        except ValueError:
            raise ValueError(f"row {line} requires numeric forecasts and target") from None
        for key, prediction in zip(errors, predictions, strict=True):
            residual = abs(prediction - actual)
            loss = residual if metric == "mae" else residual * residual
            if not math.isfinite(loss):
                raise ValueError(f"row {line} gives a non-finite error")
            errors[key].append(loss)
    if not any(valid):
        raise ValueError("at least one observed target is required")
    return valid, errors


def winner(scores):
    if len(scores) != 2:
        return None
    a, b = scores.values()
    if math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        return "tie"
    return min(scores, key=scores.get)


def evaluate(stream: TextIO, horizon: int, group_size: int, metric: str):
    if horizon <= 0 or (group_size <= 0 and group_size != -1):
        raise ValueError("horizon must be positive, group size must be positive or -1")
    if metric not in ("mae", "mse"):
        raise ValueError("metric must be mae or mse")
    valid, errors = read_errors(stream, metric)
    if len(valid) % horizon:
        raise ValueError("incomplete window, keep a row with an empty target for every gap")
    n = len(valid) // horizon
    size = n if group_size == -1 else group_size
    rows = [valid[j : j + horizon] for j in range(0, len(valid), horizon)]
    batch = Batch(weights=[1] * n, mask=rows)
    weights = []
    grouped = {k: [] for k in errors}
    empty = 0
    for start in range(0, n, size):
        stop = min(start + size, n)
        share = (stop - start) / n
        lo, hi = start * horizon, stop * horizon
        count = sum(valid[lo:hi])
        if count == 0:
            empty += 1
        for k, column in errors.items():
            local = math.fsum(column[lo:hi]) / count if count else 0.0
            grouped[k].append(share * local)
        weight = share / count if count else 0.0
        weights.extend([[weight if v else 0.0 for v in row] for row in rows[start:stop]])
    report = compare(
        weights,
        batch,
        "mean",
        name=f"Simulated {metric.upper()} / {size} windows per group",
        atol=1e-15,
        rtol=1e-12,
    )
    by_target = {k: math.fsum(column) / sum(valid) for k, column in errors.items()}
    by_group = {k: math.fsum(parts) for k, parts in grouped.items()}
    case = report.cases[0]
    target_winner, group_winner = winner(by_target), winner(by_group)
    summary = {
        "metric": metric,
        "windows": n,
        "horizon": horizon,
        "group_size": group_size,
        "empty_groups": empty,
        "observed_targets": sum(valid),
        "masked": len(valid) - sum(valid),
        "target_mean": by_target,
        "window_aggregation": by_group,
        "winner_by_target": target_winner,
        "winner_by_group": group_winner,
        "ranking_changed": target_winner != group_winner if len(errors) == 2 else None,
        "weight_check": report.status,
        "scale": case.scale,
        "moved_share": case.moved_share,
    }
    return summary, report


def display(s):
    label = s["metric"].upper()
    print(f"{s['windows']} windows / {s['observed_targets']} targets / {s['masked']} masked")
    print(f"{label:<14}{'Per target':>15}{'By group':>15}")
    for key, value in s["target_mean"].items():
        print(f"{key:<14}{value:>15.9g}{s['window_aggregation'][key]:>15.9g}")
    if s["ranking_changed"] is not None:
        print("Winner per target", s["winner_by_target"])
        print("Winner by group  ", s["winner_by_group"])
        print("Ranking changed  ", "YES" if s["ranking_changed"] else "no")
    print("Simulated weight check", s["weight_check"])
    if s["moved_share"] is not None:
        print(f"Weight moved {s['moved_share']:.2%} / scale {s['scale']:.8g}")


def main(argv=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="run the two-window example")
    source.add_argument(
        "--csv", type=Path, help="UTF-8 CSV with actual,forecast_a[,forecast_b]"
    )
    cmd.add_argument("--horizon", type=int, help="rows per window, required for CSV")
    cmd.add_argument(
        "--group-size", type=int, default=1, help="windows per group, -1 pools all"
    )
    cmd.add_argument("--metric", choices=["mae", "mse"], default="mae")
    cmd.add_argument("--json", action="store_true", help="write only the summary to stdout")
    cmd.add_argument("--html", type=Path, help="create a new offline coefficient report")
    args = cmd.parse_args(argv)
    if args.demo and args.horizon is not None:
        cmd.error("the demo has horizon 2, omit --horizon")
    if args.csv and args.horizon is None:
        cmd.error("specify --horizon for CSV")
    try:
        stream = (
            io.StringIO(DEMO)
            if args.demo
            else args.csv.open(encoding="utf-8-sig", newline="")
        )
        with stream:
            summary, report = evaluate(
                stream, 2 if args.demo else args.horizon, args.group_size, args.metric
            )
        if args.html:
            page = to_html(report)
            with args.html.open("x", encoding="utf-8") as f:
                f.write(page)
    except (ValueError, OSError, csv.Error, ArithmeticError) as exc:
        cmd.error(str(exc))
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        display(summary)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
