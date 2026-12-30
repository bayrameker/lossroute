"""Measure the effective target weights of an actual two-process CPU DDP step.

Run directly with Python. Each entry in the unit-valued table is an independent
parameter, so the averaged parameter gradient gives the coefficient at that cell.
No dataset, launcher, accelerator or rendezvous server is needed.
"""

import argparse
import json
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from lossroute import Batch, compare, to_json, write_html


class Table(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.values = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float64))

    def forward(self, rank, length):
        return self.values[rank, :length].sum()


def worker(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
        init_method=(folder / "sync").as_uri(),
    )
    try:
        table = DistributedDataParallel(Table())
        records = []
        for lengths in [(1, 3), (2, 2), (0, 3), (0, 0)]:
            local = lengths[rank]
            total = torch.tensor(local)
            dist.all_reduce(total)
            for rule in ["local mean", "global count"]:
                table.zero_grad(set_to_none=True)
                numerator = table(rank, local)
                if rule == "local mean":
                    scalar = numerator / max(1, local)
                else:
                    scalar = dist.get_world_size() * numerator / total.clamp_min(1)
                scalar.backward()
                average = scalar.detach().clone()
                dist.all_reduce(average)
                average /= dist.get_world_size()
                observed = table.module.values.grad.tolist()
                if rank == 0:
                    records.append([lengths, rule, average.item(), observed])
        if rank == 0:
            (folder / "ddp.json").write_text(
                json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    finally:
        dist.destroy_process_group()


def run():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        mp.spawn(worker, args=(folder,), nprocs=2, join=True)
        records = json.loads((folder / "ddp.json").read_text(encoding="utf-8"))
    reports = []
    for lengths, rule, scalar, observed in records:
        report = compare(
            observed,
            Batch.from_lengths(lengths, steps=3),
            "mean",
            name=f"CPU DDP / {rule} / lengths {tuple(lengths)}",
        )
        expected_scalar = (
            float(bool(sum(lengths)))
            if rule == "global count"
            else sum(bool(n) for n in lengths) / 2
        )
        if abs(scalar - expected_scalar) > 1e-10:
            raise AssertionError(f"Unexpected scalar on all ones: {scalar}")
        if rule == "global count" or lengths[0] == lengths[1]:
            report.assert_ok()
        elif report.ok:
            raise AssertionError("Unequal local normalization went undetected")
        print(
            report.name,
            "loss",
            scalar,
            report.status,
            "scale",
            report.cases[0].scale,
            "moved",
            report.cases[0].moved_share,
        )
        reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    reports = run()
    if args.out:
        args.out.write_text(to_json(reports), encoding="utf-8")
    if args.html:
        write_html(args.html, reports)


if __name__ == "__main__":
    main()
