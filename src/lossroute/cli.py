"""Command-line entry point. JSON files are data, never import instructions."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .audit import audit
from .demo import demo
from .reference import OBJECTIVES, Batch
from .render import to_json, to_text, write_html
from .report import Report, compare
from .sweep import diagnostic_batches, matching_objectives


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lossroute", description="Measure the weight of each training target."
    )
    parser.add_argument("--version", action="version", version=f"lossroute {__version__}")
    commands = parser.add_subparsers(dest="action", required=True)
    outputs = argparse.ArgumentParser(add_help=False)
    outputs.add_argument(
        "--json", metavar="PATH", help="save results as JSON, or - for stdout"
    )
    outputs.add_argument("--html", type=Path, help="write a standalone interactive report")
    commands.add_parser(
        "demo", parents=[outputs], help="run three examples and two passing controls"
    )
    check = commands.add_parser(
        "check", parents=[outputs], help="compare an external coefficient matrix"
    )
    check.add_argument(
        "file", type=Path, help="JSON input with weights, mask, objective and observed"
    )
    grid = argparse.ArgumentParser(add_help=False)
    grid.add_argument("--weights", required=True, help="row weights separated by commas")
    grid.add_argument("--steps", type=int, required=True, help="number of positions per row")
    grid.add_argument(
        "--isolate", action="store_true", help="also give each row the only nonzero weight"
    )
    keras = commands.add_parser(
        "keras", parents=[grid, outputs], help="measure the installed Keras MSE reduction"
    )
    keras.add_argument("--layout", choices=["flat", "column", "tiled"], default="flat")
    keras.add_argument(
        "--reduction",
        choices=["sum", "sum_over_batch_size", "mean_with_sample_weight"],
        default="sum_over_batch_size",
    )
    callback = argparse.ArgumentParser(add_help=False)
    callback.add_argument("reducer", help="trusted importable_module:function")
    callback.add_argument("--objective", required=True, choices=OBJECTIVES)
    callback.add_argument(
        "--torch", action="store_true", help="differentiate reducer(values, weights, valid)"
    )
    run = commands.add_parser(
        "run", parents=[callback, grid, outputs], help="run a trusted Python reducer"
    )
    run.add_argument("--lengths", help="optional valid prefix lengths separated by commas")
    commands.add_parser(
        "sweep",
        parents=[callback, outputs],
        help="check a trusted reducer on seven small batches",
    )
    return parser


def _load(path: Path) -> Report:
    item = json.loads(path.read_text(encoding="utf-8"))
    required = {"weights", "mask", "objective", "observed"}
    if (
        not isinstance(item, dict)
        or not required <= item.keys()
        or item.keys() - (required | {"name"})
    ):
        raise ValueError("use weights, mask, objective, observed and an optional name")
    name = item.get("name", "External coefficients")
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("name must be printable text")
    if not isinstance(item["weights"], list):
        raise ValueError("weights must be an array")
    for key in ["mask", "observed"]:
        if not isinstance(item[key], list) or not all(
            isinstance(row, list) for row in item[key]
        ):
            raise ValueError(f"{key} must be a matrix")
    b = Batch(mask=item["mask"], weights=item["weights"])
    return compare(item["observed"], b, item["objective"], name=name)


def _batch(args: argparse.Namespace) -> Batch:
    weights = [float(w) for w in args.weights.split(",")]
    cells = args.steps * len(weights) * (1 + len(weights) if args.isolate else 1)
    if cells > (262144 if getattr(args, "torch", False) else 4096):
        raise ValueError("batch exceeds the command-line probe budget")
    if getattr(args, "lengths", None) is not None:
        lengths = [int(n) for n in args.lengths.split(",")]
        return Batch.from_lengths(lengths, weights=weights, steps=args.steps)
    return Batch.dense(weights, args.steps)


def _execute(args: argparse.Namespace) -> list[Report]:
    if args.action == "demo":
        return demo()
    if args.action == "check":
        return [_load(args.file)]
    if args.action == "keras":
        batch = _batch(args)
        from .keras import audit_keras

        return [
            audit_keras(
                batch, layout=args.layout, reduction=args.reduction, isolate=args.isolate
            )
        ]
    module, _, attr = args.reducer.partition(":")
    if not all(s.isidentifier() for s in module.split(".")) or not attr.isidentifier():
        raise ValueError("specify a trusted reducer as module:function")
    fn: Any = getattr(importlib.import_module(module), attr, None)
    if not callable(fn):
        raise ValueError("the reducer is missing or not callable")
    trials = (
        {f"{args.reducer} / {label}": b for label, b in diagnostic_batches().items()}
        if args.action == "sweep"
        else {args.reducer: _batch(args)}
    )
    isolate = getattr(args, "isolate", False)
    if args.torch:
        from .torch import audit_torch

        return [
            audit_torch(fn, b, args.objective, name=name, isolate=isolate)
            for name, b in trials.items()
        ]
    return [
        audit(fn, b, args.objective, name=name, isolate=isolate) for name, b in trials.items()
    ]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        paths = [
            Path(v).resolve()
            for v in (getattr(args, "file", None), args.html, args.json)
            if v and v != "-"
        ]
        if len(set(paths)) != len(paths):
            raise ValueError("input and output paths must be different")
        reports = _execute(args)
        if args.html:
            write_html(args.html, reports)
        if args.json == "-":
            print(to_json(reports), end="")
        else:
            if args.json:
                Path(args.json).write_text(to_json(reports), encoding="utf-8")
            print(to_text(reports))
            if args.action == "sweep":
                matches = matching_objectives(reports)
                summary = "inconclusive" if matches is None else ", ".join(matches) or "none"
                print(f"Consistent across tested batches: {summary}")
    except (
        ValueError,
        TypeError,
        ImportError,
        OSError,
        OverflowError,
        RecursionError,
    ) as exc:
        print(f"lossroute: {exc}", file=sys.stderr)
        return 2
    if any(r.status == "inconclusive" for r in reports):
        return 2
    if args.action == "demo":
        return 0 if [r.ok for r in reports] == [False, False, False, True, True] else 1
    return 0 if all(r.ok for r in reports) else 1
