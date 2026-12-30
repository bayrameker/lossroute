import json
import runpy
import sys
from pathlib import Path

import pytest

from lossroute import Batch, compare, to_html, to_json, to_text
from lossroute.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
GRID = ["--weights", "0,2", "--steps", "2"]
RUN = ["--objective", "weighted_mean", *GRID]


def test_demo_produces_two_consistent_exports(tmp_path, capsys):
    html = tmp_path / "demo.html"
    raw = tmp_path / "demo.json"
    assert main(["demo", "--json", str(raw), "--html", str(html)]) == 0
    stdout = capsys.readouterr().out
    assert "replayed 0.5" in stdout
    assert "moved 25%" in stdout
    assert "PASS" in stdout
    data = raw.read_text(encoding="utf-8")
    page = html.read_text(encoding="utf-8")
    assert data in page
    assert "__LOSSROUTE_DATA__" not in page
    result = json.loads(data)
    assert [r["status"] for r in result] == ["mismatch"] * 3 + ["pass"] * 2
    assert all(r["schema"] == "lossroute.report/v1" for r in result)
    assert result[0]["cases"][0]["witness"]["replayed"] == 0.5


def test_main_module(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lossroute", "demo", "--json", "-"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("lossroute", run_name="__main__")
    assert e.value.code == 0
    assert len(json.loads(capsys.readouterr().out)) == 5


def test_check_external_map(capsys):
    assert main(["check", str(EXAMPLES / "observed.json"), "--json", "-"]) == 1
    (r,) = json.loads(capsys.readouterr().out)
    assert r["cases"][0]["moved_share"] == pytest.approx(0.25)
    assert r["cases"][0]["witness"]["replayed"] is None
    assert r["calls"] == 0


def test_check_pass(tmp_path, capsys):
    data = tmp_path / "map.json"
    data.write_text('{"weights":[1],"mask":[[true]],"objective":"sum","observed":[[1]]}')
    assert main(["check", str(data)]) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"name": "new\nline"},
        {"reducer": "anything:main"},
        {"objective": "something_else"},
        {"weights": 2},
        {"weights": [False, 1]},
        {"mask": [True, False]},
        {"observed": [None]},
        {"observed": [[0], [1]]},
    ],
)
def test_invalid_input_is_usage_error(tmp_path, change, capsys):
    data = tmp_path / "bad.json"
    item = json.loads((EXAMPLES / "observed.json").read_text())
    data.write_text(json.dumps({**item, **change}))
    assert main(["check", str(data)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("lossroute:") and "Traceback" not in err


def test_output_cannot_replace_input(tmp_path):
    data = tmp_path / "raw.json"
    data.write_text("original data")
    assert main(["check", str(data), "--html", str(data)]) == 2
    assert main(["demo", "--json", str(data), "--html", str(data)]) == 2
    assert data.read_text() == "original data"


def test_trusted_callback_with_holes_and_isolation(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    assert main(["run", "reducers:weighted", *RUN, "--lengths", "1,2", "--isolate"]) == 0
    assert "row 1 only" in capsys.readouterr().out


@pytest.mark.parametrize(
    "module",
    ["not a module", "sys:platform", "sys:no_such_function", "unknown_package_here:main"],
)
def test_invalid_callback(module, capsys):
    assert main(["run", module, *RUN]) == 2
    assert "lossroute:" in capsys.readouterr().err


def test_handles_inconclusive_results(capsys):
    assert main(["run", "math:sqrt", *RUN]) == 2
    assert "INCONCLUSIVE" in capsys.readouterr().out


def test_large_fixture_is_rejected_before_backend_import(capsys):
    assert main(["keras", "--weights", "1,2", "--steps", "1000000000"]) == 2
    assert "budget" in capsys.readouterr().err


def test_render_handles_sensitive_label_as_text():
    label = '</script><img src="local"> & <em>user label</em>'
    r = compare([[2.0]], Batch.dense([1], 1), "mean", name=label)
    html = to_html(r)
    assert label not in html
    assert r"\u003c/script\u003e" in html
    assert json.loads(to_json(r))[0]["name"] == label
    with pytest.raises(ValueError):
        to_html([])


def test_text_limits_coordinates():
    r = compare([[0.5] * 40], Batch.dense([1], 40), "sum")
    text = to_text(r)
    assert "and 34 more" in text
    assert "predicted 20" in text


@pytest.mark.integration
def test_torch_cli(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(EXAMPLES))
    assert main(["run", "reducers:torch_mean", "--objective", "mean", "--torch", *GRID]) == 0


@pytest.mark.integration
def test_keras_cli(capsys):
    pytest.importorskip("keras", exc_type=ImportError)
    assert main(["keras", *GRID, "--layout", "tiled"]) == 0
    assert "Keras" in capsys.readouterr().out


def test_sweep_has_a_useful_answer_for_a_different_objective(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    assert main(["sweep", "reducers:weighted", "--objective", "mean"]) == 1
    assert "Consistent across tested batches: weighted_mean" in capsys.readouterr().out
    assert (
        main(["sweep", "reducers:weighted", "--objective", "weighted_mean", "--json", "-"])
        == 0
    )
    assert len(json.loads(capsys.readouterr().out)) == 7


def test_sweep_cannot_guess_with_missing_evidence(capsys):
    assert main(["sweep", "math:sqrt", "--objective", "mean"]) == 2
    assert "Consistent across tested batches: inconclusive" in capsys.readouterr().out
