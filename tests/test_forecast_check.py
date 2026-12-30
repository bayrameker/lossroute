"""Cross-check the CSV tool against explicit group averages and the offline example."""

import io
import json
from itertools import product

import pytest

from examples.field.forecast_check import DEMO, evaluate, main


def test_reversal():
    result, report = evaluate(io.StringIO(DEMO), 2, 1, "mae")
    assert result["ranking_changed"] and not report.ok
    assert list(result["target_mean"].values()) == pytest.approx([11 / 3, 10 / 3])
    assert list(result["window_aggregation"].values()) == [3, 4]
    assert result["winner_by_target"] == "forecast_b"
    assert result["winner_by_group"] == "forecast_a"
    assert result["moved_share"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("size", [1, 2, 3, 4, -1])
@pytest.mark.parametrize("metric", ["mae", "mse"])
def test_inputs_with_every_nonempty_mask(size, metric):
    for bits in product([False, True], repeat=6):
        if not any(bits):
            continue
        lines = ["actual,forecast_a"]
        target = []
        for i, keep in enumerate(bits):
            lines.append(f"{i if keep else ''},-1")
            target.append((i + 1) ** (1 if metric == "mae" else 2) if keep else 0)
        s, report = evaluate(io.StringIO("\n".join(lines)), 2, size, metric)
        assert s["target_mean"]["forecast_a"] == pytest.approx(sum(target) / sum(bits))
        approx = 0
        width = 2 * size if size > 0 else 6
        for start in range(0, 6, width):
            mask = bits[start : start + width]
            values = target[start : start + width]
            if any(mask):
                approx += sum(values) / sum(mask) * len(mask) / 6
        assert s["window_aggregation"]["forecast_a"] == pytest.approx(approx)
        assert s["ranking_changed"] is None
        if size in (3, 4, -1):
            report.assert_ok()


def test_empty_group_zeroes_mass():
    data = "actual,forecast_a\n,\n,\n3,0\n5,0\n"
    s, r = evaluate(io.StringIO(data), 2, 1, "mae")
    assert s["empty_groups"] == 1 and s["scale"] == 0.5
    assert s["window_aggregation"]["forecast_a"] == 2
    assert s["target_mean"]["forecast_a"] == 4
    assert not r.ok


def test_same_error_can_hide_changed_weights():
    s, r = evaluate(
        io.StringIO("actual,forecast_a,forecast_b\n1,0,2\n,,\n1,0,2\n1,0,2"),
        2,
        1,
        "mae",
    )
    assert not s["ranking_changed"]
    assert s["winner_by_group"] == s["winner_by_target"] == "tie"
    assert not r.ok


@pytest.mark.parametrize(
    "data",
    [
        "",
        "a,b\n1,2",
        "actual,forecast_a\n,\n,",
        "actual,forecast_a\n1,2",
        "actual,forecast_a\n1,\n2,3",
        "actual,forecast_a\n1,inf\n2,3",
        "actual,forecast_a\n1,a\n2,3",
        "actual,forecast_a\n1,2,3\n2,3",
        "actual,forecast_a\nnan,5\n2,3",
        "actual,forecast_a\n1e308,-1e308\n2,3",
    ],
)
def test_bad_csv(data):
    with pytest.raises(ValueError):
        evaluate(io.StringIO(data), 2, 1, "mae")


@pytest.mark.parametrize("h,s", [(0, 1), (2, 0), (-1, 3), (4, -4)])
def test_bad_sizes(h, s):
    with pytest.raises(ValueError):
        evaluate(io.StringIO(DEMO), h, s, "mae")


def test_csv_command(tmp_path, capsys):
    f = tmp_path / "values.csv"
    f.write_text(DEMO, encoding="utf-8-sig")
    out = tmp_path / "table.html"
    assert main(["--csv", str(f), "--horizon", "2", "--json", "--html", str(out)]) == 1
    assert json.loads(capsys.readouterr().out)["ranking_changed"] is True
    assert "Simulated MAE" in out.read_text(encoding="utf-8")
    assert main(["--demo", "--group-size", "-1"]) == 0
    assert "Ranking changed   no" in capsys.readouterr().out
    for target in [f, out]:
        previous = target.read_bytes()
        with pytest.raises(SystemExit) as exc:
            main(["--demo", "--html", str(target)])
        assert exc.value.code == 2 and previous == target.read_bytes()
