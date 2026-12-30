"""The offline examples should remain usable with just the core package."""

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from lossroute import Batch, compare, to_json
from lossroute.demo import demo

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"


@pytest.mark.parametrize(("label", "count"), [("ddp", 8), ("trl", 2), ("keras", 4)])
def test_archived_coefficients_match_the_reported_findings(label, count):
    results = json.loads((RESULTS / f"{label}.json").read_text(encoding="utf-8"))
    assert len(results) == count
    for report in results:
        assert report["schema"] == "lossroute.report/v1"
        for c in report["cases"]:
            b = Batch(weights=c["weights"], mask=c["mask"])
            checked = compare(
                c["observed"],
                b,
                report["objective"],
                atol=report["atol"],
                rtol=report["rtol"],
            ).cases[0]
            assert checked.status == c["status"]
            assert list(checked.findings) == c["findings"]
            assert checked.to_dict()["expected"] == c["expected"]
            assert checked.moved_share == pytest.approx(c["moved_share"])
            assert checked.scale == pytest.approx(c["scale"])
            if c["witness"]:
                w = c["witness"]
                assert w["active"] == checked.witness.to_dict()["active"]
                assert w["expected"] == pytest.approx(checked.witness.expected)
                assert w["predicted"] == pytest.approx(checked.witness.predicted)
                if report["method"] == "external":
                    assert w["replayed"] is None
                else:
                    assert w["replayed"] == pytest.approx(w["predicted"], abs=report["atol"])


def test_matrix_includes_every_control_once():
    with (RESULTS / "keras-matrix.csv").open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 432
    fields = ("revision", "backend", "steps", "reduction", "layout")
    assert len({tuple(row[k] for k in fields) for row in data}) == len(data)
    assert set(Counter((r["revision"], r["backend"]) for r in data).values()) == {27}
    assert all(r["status"] == "pass" for r in data if r["layout"] == "tiled")


def test_offline_archive_contains_source_license_and_viewer(tmp_path):
    archive = tmp_path / "lossroute.pyz"
    build = [
        sys.executable,
        "-I",
        str(ROOT / "tools" / "build_zipapp.py"),
        "--out",
        str(archive),
    ]
    subprocess.run(build, check=True, cwd=tmp_path)
    original = archive.read_bytes()
    subprocess.run(build, check=True, cwd=tmp_path)
    assert original == archive.read_bytes()
    with ZipFile(archive) as z:
        assert z.read("LICENSE") == (ROOT / "LICENSE").read_bytes()
        assert z.read("lossroute/viewer.html")
    args = [sys.executable, "-I", str(archive)]
    result = subprocess.run(
        [*args, "demo", "--html", "demo.html", "--json", "-"],
        check=True,
        capture_output=True,
        cwd=tmp_path,
    )
    assert json.loads(result.stdout) == json.loads(to_json(demo()))
    assert "LossRoute" in (tmp_path / "demo.html").read_text(encoding="utf-8")
    mismatch = subprocess.run(
        [*args, "check", str(ROOT / "examples" / "observed.json")],
        check=False,
        cwd=tmp_path,
    )
    assert mismatch.returncode == 1
