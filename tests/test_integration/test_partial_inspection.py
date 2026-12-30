"""User-facing reports must survive missing inputs and failed refreshes."""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.inspect import main


def _returns():
    return pl.DataFrame(
        {
            "date": [date(2025, 2, 3) + timedelta(days=i) for i in range(40)],
            "daily_return": [0.01, -0.02] * 20,
        }
    )


def test_absent_requested_signal_keeps_available_weights(tmp_path):
    pytest.importorskip("ml4t.backtest")
    _returns().rename({"date": "timestamp", "daily_return": "weight"}).with_columns(
        pl.lit("A").alias("asset")
    ).write_parquet(tmp_path / "weights.parquet")
    path = inspect_backtest(
        tmp_path, signals_path=tmp_path / "other.signals.parquet", output_dir=tmp_path / "out"
    )
    text = path.read_text(encoding="utf-8")
    assert "other.signals.parquet" in text
    assert "Signals" in text
    assert "weights" in text
    assert not json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["dates"]


def test_missing_explicit_predictions_preserve_retained_rows(tmp_path):
    pytest.importorskip("ml4t.backtest")
    _returns().rename({"date": "timestamp", "daily_return": "score"}).with_columns(
        pl.lit("A").alias("asset")
    ).write_parquet(tmp_path / "predictions.parquet")
    path = inspect_backtest(
        tmp_path, predictions_path=tmp_path / "future.parquet", output_dir=tmp_path / "out"
    )
    text = path.read_text(encoding="utf-8")
    assert "future.parquet" in text
    assert "Predictions (40 rows" in text


def _ledger():
    return pl.DataFrame({"session": ["2025-01-02", "2025-01-03"], "net": [4, -3], "cost": [1, 2]})


def test_index_denial_preserves_report_and_observations(tmp_path, monkeypatch):
    source = tmp_path / "ledger.csv"
    site = tmp_path / "out"
    original = _ledger()
    original.write_csv(source)
    page = inspect_backtest(source, output_dir=site, pnl_currency="USD")
    published = {p: p.read_bytes() for p in (page, page.with_suffix(".json"), site / "index.html")}
    original.with_columns(pl.col("net") * 2).write_csv(source)
    completed = source.read_bytes()
    real = Path.replace

    def deny_index(self, target):
        if Path(target) == site / "index.html":
            raise PermissionError("index in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", deny_index)
    with pytest.raises(PermissionError, match="index in use"):
        inspect_backtest(source, output_dir=site, pnl_currency="USD")
    assert source.read_bytes() == completed
    assert all(p.read_bytes() == v for p, v in published.items())


def test_invalid_run_does_not_suppress_later_valid_run(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.csv"
    good = tmp_path / "good.csv"
    _ledger().reverse().write_csv(bad)
    _ledger().write_csv(good)
    site = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["inspect", str(bad), str(good), "--pnl-currency", "USD", "--output-dir", str(site)],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    message = capsys.readouterr().out
    assert "increasing" in message and "index.html" in message
    outcomes = [
        json.loads(f.read_text(encoding="utf-8")) for f in (site / "outcomes").glob("*.json")
    ]
    assert {row["status"] for row in outcomes} == {"failed", "complete"}
    assert len({row["run_id"] for row in outcomes}) == 2
    for row in outcomes:
        if row["status"] == "failed":
            assert "increasing" in row["error"]
            assert row["report"] is None
        else:
            assert (site / row["report"]).is_file()


def test_partial_report_explains_what_costs_would_unlock(tmp_path):
    report = inspect_backtest(_ledger().drop("cost"), output_dir=tmp_path, pnl_currency="USD")
    record = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["status"] == "partial"
    assert "cost" in " ".join(record["notes"])
    assert "cost" not in record


def test_requested_file_loss_does_not_replace_previous_success(tmp_path, monkeypatch):
    source = tmp_path / "ledger.csv"
    site = tmp_path / "site"
    _ledger().write_csv(source)
    monkeypatch.setattr(
        sys, "argv", ["inspect", str(source), "--pnl-currency", "USD", "--output-dir", str(site)]
    )
    main()
    (report,) = site.glob("run-*.html")
    before = report.read_bytes()
    source.rename(tmp_path / "away.csv")
    with pytest.raises(SystemExit):
        main()
    (result,) = (site / "outcomes").glob("*.json")
    assert json.loads(result.read_text(encoding="utf-8"))["status"] == "failed"
    assert report.read_bytes() == before


def test_concurrent_refresh_cannot_drop_the_previous_index(tmp_path):
    report = inspect_backtest(_ledger(), output_dir=tmp_path, pnl_currency="USD")
    old = (tmp_path / "index.html").read_bytes()
    (tmp_path / ".report-update").mkdir()
    with pytest.raises(BlockingIOError):
        inspect_backtest(_ledger(), output_dir=tmp_path, pnl_currency="CAD")
    assert (tmp_path / "index.html").read_bytes() == old
    assert list(tmp_path.glob("run-*.html")) == [report]


def test_failed_first_index_install_does_not_leave_unlisted_report(tmp_path, monkeypatch):
    original = Path.replace

    def fail_install(self, target):
        if Path(target) == tmp_path / "index.html":
            raise OSError("destination unavailable")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", fail_install)
    with pytest.raises(OSError, match="unavailable"):
        inspect_backtest(_ledger(), output_dir=tmp_path, pnl_currency="USD")
    assert not list(tmp_path.iterdir())


def test_corrupt_only_artifact_cannot_replace_the_last_verified_run(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "sessions.parquet"
    site = tmp_path / "out"
    _ledger().write_parquet(source)
    monkeypatch.setattr(
        sys, "argv", ["inspect", str(source), "--pnl-currency", "USD", "--output-dir", str(site)]
    )
    main()
    (outcome,) = (site / "outcomes").glob("*.json")
    current = json.loads(outcome.read_text(encoding="utf-8"))
    assert current["status"] == "complete"
    report = site / current["report"]
    assert current["run_id"] == report.stem
    protected = (report, report.with_suffix(".json"), site / "index.html")
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    source.write_bytes(source.read_bytes()[:16])
    with pytest.raises(SystemExit):
        main()
    failed = json.loads(outcome.read_text(encoding="utf-8"))
    assert failed["status"] == "failed" and failed["run_id"] == report.stem
    assert "Cannot read" in failed["error"]
    assert before == [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]


def test_missing_return_path_still_reports_execution_without_valuation(tmp_path):
    pytest.importorskip("ml4t.backtest")
    pl.DataFrame(
        {
            "timestamp": [date(2025, 1, 2)],
            "asset": ["A"],
            "side": ["buy"],
            "quantity": [1],
            "price": [95.0],
        }
    ).write_parquet(tmp_path / "fills.parquet")
    page = inspect_backtest(tmp_path, output_dir=tmp_path / "out")
    record = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["status"] == "partial" and record["dates"] == []
    assert any("daily_returns.parquet" in n for n in record["notes"])
    assert "Recorded fills" in page.read_text(encoding="utf-8")
