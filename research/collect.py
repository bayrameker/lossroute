"""Regenerate the offline gallery on a CPU. Run as python -m research.collect."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from lossroute import Batch, to_json, write_html
from lossroute.keras import audit_keras


def keras_reports():
    # Keep controls beside each measurement. No particular failure is required.
    axis = Batch.dense([0, 2], 2)
    divisor = Batch.dense([1, 2], 3)
    reports = [
        audit_keras(axis),
        audit_keras(axis, layout="tiled"),
        audit_keras(divisor, layout="column", reduction="mean_with_sample_weight"),
        audit_keras(divisor, layout="tiled", reduction="mean_with_sample_weight"),
    ]
    reports[1].assert_ok()
    reports[3].assert_ok()
    return reports


def collect(directory):
    from examples.ddp_cpu import run as distributed

    ddp = distributed()

    from examples.trl_pairs import run as trainer

    trl = [trainer(False), trainer(True)]
    trl[0].assert_ok()
    keras = keras_reports()
    groups = {"keras": keras, "ddp": ddp, "trl": trl}
    packages = (
        "torch",
        "keras",
        "numpy",
        "trl",
        "transformers",
        "datasets",
        "accelerate",
        "tokenizers",
    )
    environment = {"python": platform.python_version(), **{p: version(p) for p in packages}}
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "versions.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
    all_reports = []
    for label, reports in groups.items():
        (directory / f"{label}.json").write_text(to_json(reports), encoding="utf-8")
        all_reports.extend(reports)
    write_html(directory / "gallery.html", all_reports)
    print("Measurements:", len(all_reports))
    for r in all_reports:
        print(r.status, r.name)
    if any(r.status == "inconclusive" for r in all_reports):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    collect(parser.parse_args().out)
