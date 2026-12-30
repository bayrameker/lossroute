"""Print a CSV of dense Keras measurements for the imported checkout."""

import argparse
import csv
import sys
from itertools import product

import keras

from lossroute import Batch
from lossroute.keras import audit_keras


def rows(label):
    for steps, mode, layout in product(
        [1, 2, 3],
        ["sum", "sum_over_batch_size", "mean_with_sample_weight"],
        ["flat", "column", "tiled"],
    ):
        weights = [0, 2] if steps == 2 else [1, 2]
        report = audit_keras(Batch.dense(weights, steps), reduction=mode, layout=layout)
        case = report.cases[0]
        if layout == "tiled":
            report.assert_ok()
        yield [
            label,
            keras.__version__,
            keras.backend.backend(),
            steps,
            mode,
            layout,
            case.status,
            "|".join(case.findings),
            case.detail,
            "" if case.scale is None else format(case.scale, ".6g"),
            "" if case.moved_share is None else format(case.moved_share, ".6g"),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="release or checkout identifier")
    label = parser.parse_args().label
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "revision",
            "version",
            "backend",
            "steps",
            "reduction",
            "layout",
            "status",
            "findings",
            "detail",
            "scale",
            "moved_share",
        ]
    )
    writer.writerows(rows(label))
