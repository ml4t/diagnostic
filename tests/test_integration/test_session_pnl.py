"""Inspect the currency evidence emitted by a session-based backtest."""

import json
import sys

import polars as pl
import pytest

from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.inspect import main


def ledger():
    return pl.DataFrame(
        {
            "session": ["2025-01-02", "2025-01-03", "2025-01-07", "2025-01-08"],
            "net": [-9, None, 13, -3],
            "idle": [False, True, False, False],
            "gross": [-7, None, 12, -1],
            "cost": [2, None, -1, 2],
        }
    )


def test_cli_keeps_first_loss_idle_and_gap_without_charging_twice(tmp_path, monkeypatch, capsys):
    file = tmp_path / "daily.csv"
    ledger().write_csv(file)
    site = tmp_path / "site"
    monkeypatch.setattr(
        sys, "argv", ["inspect", str(file), "--pnl-currency", "USD", "--output-dir", str(site)]
    )
    main()
    (path,) = site.glob("run-*.html")
    output = capsys.readouterr().out
    assert path.as_uri() in output
    assert (site / "index.html").as_uri() in output
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["dates"] == ["2025-01-02", "2025-01-03", "2025-01-07", "2025-01-08"]
    assert data["net"] == [-9, 0, 13, -3]
    assert data["cumulative_pnl"] == [-9, -9, 4, 1]
    assert data["drawdown"] == [-9, -9, 0, -3]
    assert data["cost"] == [2, 0, -1, 2]
    assert data["gross"] == [-7, 0, 12, -1]
    assert data["idle"] == [False, True, False, False]
    assert "growth" not in data and "cagr" not in data
    html = path.read_text(encoding="utf-8")
    assert "USD" in html and "2025-01-02" in html and "2025-01-08" in html
    assert "USD 1.00" in (site / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("column", "values", "error"),
    [
        ("session", ["2025-01-02"] * 4, "increasing"),
        ("session", ["2025-01-02T23:00:00Z"] * 4, "date"),
        ("session", ["2025-01-02", None, "2025-01-07", "2025-01-08"], "date"),
        ("net", [None, None, 13, -3], "net"),
        ("idle", [True, True, False, False], "idle"),
        ("cost", [2, None, 1, 2], "cost"),
        ("net", [float("inf"), None, 13.0, -3.0], "net"),
    ],
)
def test_invalid_observation_never_publishes(tmp_path, column, values, error):
    with pytest.raises(ValueError, match=error):
        inspect_backtest(
            ledger().with_columns(pl.Series(column, values)),
            output_dir=tmp_path,
            pnl_currency="USD",
        )
    assert not list(tmp_path.iterdir())


def test_no_implicit_currency_or_idle_and_no_percentage_for_net_only(tmp_path):
    frame = ledger().select("session", "net").drop_nulls()
    with pytest.raises(ValueError, match="return"):
        inspect_backtest(frame, output_dir=tmp_path)
    path = inspect_backtest(frame, pnl_currency="EUR", output_dir=tmp_path, title="<Test>")
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["currency"] == "EUR"
    assert "idle" not in data and "cost" not in data
    html = path.read_text(encoding="utf-8")
    assert "&lt;Test&gt;" in html
    assert "Add gross" in html


def test_changed_run_and_units_do_not_collide_in_library(tmp_path):
    paths = set()
    for unit, frame in [
        ("USD", ledger()),
        ("CAD", ledger()),
        ("USD", ledger().drop("gross", "cost")),
    ]:
        paths.add(inspect_backtest(frame, output_dir=tmp_path, pnl_currency=unit))
    assert len(paths) == 3
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(path.name in html for path in paths)


def test_derive_cost_from_gross_and_require_declared_clock(tmp_path):
    file = tmp_path / "sample.parquet"
    frame = ledger().drop("cost")
    frame.write_parquet(file)
    path = inspect_backtest(file, output_dir=tmp_path, pnl_currency="USD")
    assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["cost"] == [
        2,
        0,
        -1,
        2,
    ]
    with pytest.raises(ValueError, match="date"):
        inspect_backtest(
            frame.with_columns(pl.col("session").alias("date")),
            output_dir=tmp_path,
            pnl_currency="USD",
        )


def test_later_observations_cannot_change_earlier_session_results(tmp_path):
    def observed(frame):
        path = inspect_backtest(frame, output_dir=tmp_path, pnl_currency="USD")
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    first = observed(ledger().head(2))
    complete = observed(ledger())
    for key in ("dates", "net", "cumulative_pnl", "drawdown"):
        assert first[key] == complete[key][:2]


def test_repeated_dates_are_not_two_independent_sessions(tmp_path):
    with pytest.raises(ValueError, match="increasing"):
        inspect_backtest(ledger()[[0, 0, 1]], output_dir=tmp_path, pnl_currency="USD")


def test_cost_is_checked_per_session_even_if_totals_reconcile(tmp_path):
    wrong = ledger().with_columns(pl.Series("cost", [-1, None, 2, 2]))
    with pytest.raises(ValueError, match="cost"):
        inspect_backtest(wrong, output_dir=tmp_path, pnl_currency="USD")
