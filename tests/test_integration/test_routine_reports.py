"""Reconcile producer completions with the reports actually available to readers."""

import json
import runpy
import sys
from pathlib import Path

import polars as pl
import pytest

import ml4t.diagnostic as diagnostic
from ml4t.diagnostic.report_delivery import report_summary

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "backtest_portfolio_inputs.py"


def _finish(folder, key, **columns):
    ledger = pl.DataFrame({"session": ["2025-05-06", "2025-05-08"], "net": [-9, 3], **columns})
    return diagnostic.record_backtest_report(
        ledger, pnl_currency="USD", run_key=key, output_dir=folder
    )


def test_completion_records_net_even_when_cost_breakdown_is_missing(tmp_path):
    row = _finish(tmp_path, "daily/14")
    assert row["status"] == "partial"
    assert any("cost" in note for note in row["notes"])
    assert report_summary(tmp_path / row["report"], fields=("net_pnl",)) == {"net_pnl": -6}


def test_inventory_keeps_missing_runs_visible_alongside_written_reports(tmp_path):
    _finish(tmp_path, "a/2")
    coverage = diagnostic.report_coverage(["a/2", "a/1"], output_dir=tmp_path)
    assert coverage["a/1"]["status"] == "missing"
    assert coverage["a/1"]["report"] is None
    assert coverage["a/2"]["status"] == "partial"


def test_reordered_discovery_preserves_both_producers_and_rejects_duplicate_keys(
    tmp_path,
):
    first = _finish(tmp_path, "intraday/4")
    second = _finish(tmp_path, "daily/4", cost=[1, 2])
    coverage = diagnostic.report_coverage(["daily/4", "intraday/4"], output_dir=tmp_path)
    assert coverage["daily/4"]["status"] == "complete"
    assert coverage["intraday/4"]["status"] == "partial"
    assert second["report"] != first["report"]
    with pytest.raises(ValueError, match="Duplicate"):
        diagnostic.report_coverage(["daily/4", "daily/4"], output_dir=tmp_path)


def test_inventory_rejects_report_overwritten_since_producer_completed(tmp_path):
    first = _finish(tmp_path, "daily/14")
    path = diagnostic.inspect_backtest(
        pl.DataFrame({"session": ["2025-05-06"], "net": [99]}),
        pnl_currency="USD",
        run_key="daily/14",
        output_dir=tmp_path,
    )
    assert path.name == first["report"]
    row = diagnostic.report_coverage(["daily/14"], output_dir=tmp_path)["daily/14"]
    assert row["status"] == "failed" and row["report"] is None


def test_invalid_refresh_cannot_claim_previous_success_or_destroy_completed_run(
    tmp_path,
):
    outcome = _finish(tmp_path, "daily/14", cost=[1, 2])
    report = tmp_path / outcome["report"]
    original = report.read_bytes()
    source = tmp_path / "completed.csv"
    producer = "session,net\n2025-05-06,3\n2025-05-06,9\n"
    source.write_text(producer)
    result = diagnostic.record_backtest_report(
        source, run_key="daily/14", output_dir=tmp_path, pnl_currency="USD"
    )
    assert result["status"] == "failed"
    assert source.read_text() == producer and report.read_bytes() == original
    current = diagnostic.report_coverage(["daily/14"], output_dir=tmp_path)["daily/14"]
    assert current["status"] == "failed" and "increasing" in current["error"]
    assert current["report"] is None


def test_inventory_distinguishes_failed_delivery_from_missing_outcome(tmp_path):
    entry = _finish(tmp_path, "daily/14")
    (tmp_path / entry["report"]).unlink()
    current = diagnostic.report_coverage(["daily/14"], output_dir=tmp_path)["daily/14"]
    assert current["status"] == "failed" and "Missing" in current["error"]


def test_invalid_output_destination_preserves_account_capture(monkeypatch, tmp_path, capsys):
    pytest.importorskip("ml4t.backtest")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "backtest-reports").write_text("occupied")
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE), "--run-engine", "--capture", "account.json"])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert json.loads((tmp_path / "account.json").read_text())["input_data"]["tables"]
    assert (tmp_path / "backtest-reports").read_text() == "occupied"
    assert "Inspection failed" in capsys.readouterr().out


@pytest.mark.native_browser
def test_replay_emits_dated_holdings_and_transactions_without_a_reporting_flag(
    monkeypatch, tmp_path, page
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE)])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    directory = tmp_path / "backtest-reports"
    (file,) = (directory / "outcomes").glob("*.json")
    report = directory / json.loads(file.read_text())["report"]
    observations = json.loads(report.with_suffix(".json").read_text())
    assert observations["returns"] == pytest.approx([0, 0, 0.02])
    assert observations["periods_per_year"] == 252 * 390
    assert observations["dates"][-1] == "2025-07-07T14:02:00+00:00"
    page.goto(report.as_uri())
    for tab, trace, values in (
        ("Holdings", "Account cash", [1.0, 0.8, 800 / 1020]),
        ("Transactions", "Gross actual notional", [0, 200, 0]),
    ):
        page.get_by_role("button", name=tab, exact=True).click()
        actual = page.locator(".workspace-panel.is-active").evaluate(
            """(panel, name) => Array.from([...panel.querySelectorAll(".js-plotly-plot")]
               .flatMap(chart => chart.data).find(line => line.name === name).y)""",
            trace,
        )
        assert actual == pytest.approx(values)


def test_engine_completion_is_discoverable_without_a_reporting_flag(monkeypatch, tmp_path):
    pytest.importorskip("ml4t.backtest")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE), "--run-engine"])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    folder = tmp_path / "backtest-reports"
    key = "minute-example/engine"
    outcome = diagnostic.report_coverage([key], output_dir=folder)[key]
    assert outcome["status"] == "partial"
    summary = report_summary(folder / outcome["report"], fields=("total_return", "observations"))
    assert summary == pytest.approx({"total_return": 0.02, "observations": 3})
