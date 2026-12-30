"""Backtest inspection from the files researchers actually retain."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

pytest.importorskip("ml4t.backtest")
from ml4t.diagnostic.integration import (
    generate_tearsheet_from_run_artifacts,
    profile_from_run_artifacts,
)


def observations():
    return pl.DataFrame(
        {
            "timestamp": pd.bdate_range("2020-01-01", periods=100),
            "daily_return": np.random.default_rng(14).normal(0.001, 0.01, 100),
        }
    )


def test_returns_only_retains_first_observation_and_explains_missing_trades(tmp_path):
    frame = observations()
    frame.write_parquet(tmp_path / "daily_returns.parquet")
    profile = profile_from_run_artifacts(tmp_path)
    np.testing.assert_allclose(profile.daily_returns, frame["daily_return"])
    report = generate_tearsheet_from_run_artifacts(tmp_path)
    assert "trades.parquet" in report
    assert "fills.parquet" in report


def test_missing_trades_cannot_turn_futures_fills_into_zero_return(tmp_path):
    from ml4t.diagnostic import inspect_backtest

    pl.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-03-14"]),
            "asset": ["ES"],
            "side": ["buy"],
            "price": [5450.0],
            "quantity": [2],
        }
    ).write_parquet(tmp_path / "fills.parquet")
    report = inspect_backtest(tmp_path, output_dir=tmp_path / "out").read_text(encoding="utf-8")
    assert "Recorded fills" in report and "contract multipliers" in report
    assert 'data-section="executive_summary"' not in report
    assert "<td>ES</td>" in report


def test_native_capture_survives_missing_files_but_rejects_corruption(tmp_path):
    import json

    from ml4t.backtest import BacktestConfig, DataFeed, Engine, Strategy

    from ml4t.diagnostic import inspect_backtest

    class Buy(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if not getattr(self, "bought", False):
                broker.submit_order("A", 2)
                self.bought = True

    prices = (
        observations()
        .select("timestamp")
        .head(8)
        .with_columns(
            pl.lit("A").alias("asset"),
            pl.lit(10000.0).alias("volume"),
            *[
                pl.Series(key, [100.0, 100.0, 108.0, 95.0, 104.0, 98.0, 99.0, 106.0])
                for key in ("open", "high", "low", "close")
            ],
        )
    )
    result = Engine(
        DataFeed(prices_df=prices),
        Buy(),
        BacktestConfig(initial_cash=1000),
        holdings_sampling="bar",
    ).run()
    export = tmp_path / "export"
    site = tmp_path / "site"
    result.to_parquet(export)
    live = inspect_backtest(result, output_dir=site)
    assert ">Holdings</button>" in live.read_text(encoding="utf-8")
    expected = json.loads(live.with_suffix(".json").read_text(encoding="utf-8"))
    for missing in (
        "trades.parquet",
        "equity.parquet",
        "manifest.json",
        "holdings.parquet",
        "portfolio_state.parquet",
    ):
        file = export / missing
        file.rename(tmp_path / missing)
        try:
            saved = inspect_backtest(export, output_dir=site)
            record = json.loads(saved.with_suffix(".json").read_text(encoding="utf-8"))
            np.testing.assert_allclose(expected["growth"], record["growth"])
            assert record["max_drawdown"] == pytest.approx(expected["max_drawdown"])
        finally:
            (tmp_path / missing).rename(file)
    (export / "trades.parquet").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="trades.parquet"):
        inspect_backtest(export, output_dir=site)


def test_course_without_period_file_uses_recorded_account_and_discloses_missing_benchmark(tmp_path):
    import json

    from ml4t.diagnostic import inspect_backtest

    observations().select(
        "timestamp", (100 * (1 + pl.col("daily_return")).cum_prod()).alias("equity")
    ).write_parquet(tmp_path / "07_backtest_equity.parquet")
    page = inspect_backtest(tmp_path, output_dir=tmp_path / "reports", periods_per_year=12)
    record = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(
        record["growth"], (1 + observations()["daily_return"].to_numpy()[1:]).cumprod() - 1
    )
    assert "Missing 07_backtest.parquet" in page.read_text(encoding="utf-8")


def test_course_net_periods_and_missing_optional_file(tmp_path):
    import json

    from ml4t.diagnostic import inspect_backtest

    observations().rename({"daily_return": "net_return"}).with_columns(
        pl.lit(0.3).alias("gross_return"), (pl.col("net_return") / 2).alias("benchmark_return")
    ).write_parquet(tmp_path / "07_backtest.parquet")
    page = inspect_backtest(
        tmp_path,
        output_dir=tmp_path / "reports",
        predictions_path=tmp_path / "absent.parquet",
        periods_per_year=12,
    )
    assert "absent.parquet" in page.read_text(encoding="utf-8")
    record = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(
        record["growth"], (1 + observations()["daily_return"].to_numpy()).cumprod() - 1
    )
    assert record["periods_per_year"] == 12


@pytest.mark.native_browser
def test_offline_search_comparison_and_linked_window(tmp_path):
    import shutil

    from choreographer.browsers.chromium import Chromium
    from playwright.sync_api import sync_playwright

    from ml4t.diagnostic import inspect_backtest

    frame = observations()
    first = inspect_backtest(frame, title="Small <cap>", output_dir=tmp_path)
    inspect_backtest(
        frame.with_columns(pl.col("daily_return") / 2), title="Large", output_dir=tmp_path
    )
    errors = []
    with sync_playwright() as runtime:
        chrome = Chromium.find_browser(skip_local=False) or shutil.which("chromium")
        browser = runtime.chromium.launch(
            executable_path=chrome or runtime.chromium.executable_path
        )
        page = browser.new_page(offline=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((tmp_path / "index.html").as_uri())
        query = page.get_by_role("searchbox")
        query.fill("small")
        assert page.locator("tbody tr:visible").count() == 1
        query.fill("")
        for box in page.get_by_role("checkbox").all():
            box.check()
        page.wait_for_function("document.getElementById('chart').data.length === 2")
        page.get_by_text("Small <cap>", exact=True).first.click()
        page.wait_for_url(first.as_uri())
        page.locator('[data-preset="1M"]').click()
        page.locator('[data-target="performance"]').click()
        page.wait_for_function("""() => {
            const axes=[...document.querySelectorAll('.js-plotly-plot')].map(p=>p._fullLayout.xaxis).filter(a=>a?.type==='date');
            return axes.length>=2 && axes.every(a=>a.range[0]===document.getElementById('start-date').value);
        }""")
        with page.expect_download() as download:
            page.get_by_text("Download HTML").click()
        copy = tmp_path / "copy.html"
        download.value.save_as(copy)
        page.goto(copy.as_uri())
        page.locator('[data-target="performance"]').click()
        page.wait_for_selector(".workspace-panel.is-active .scatterlayer")
        ledger = pl.DataFrame(
            {
                "session": ["2025-01-02", "2025-01-03", "2025-01-07"],
                "net": [-9, None, 13],
                "gross": [-7, None, 12],
                "idle": [False, True, False],
            }
        )
        inspect_backtest(ledger, pnl_currency="USD", title="Dollars", output_dir=tmp_path)
        page.goto((tmp_path / "index.html").as_uri())
        page.get_by_text("Dollars", exact=True).click()
        page.wait_for_selector("#daily .barlayer")
        assert page.locator("#daily").evaluate("plot => plot.data[0].y") == [-9, 0, 13]
        assert page.locator("#dd").evaluate("plot => plot.data[0].y") == [-9, -9, 0]
        assert page.locator("#session-rows td").all_text_contents() == [
            "Dollars",
            "-9.00",
            "-7.00",
            "2.00",
            "Active",
        ]
        page.get_by_role("button", name="Next", exact=True).click()
        assert page.locator("#session-rows td").last.inner_text() == "Idle"
        assert "positions" in page.locator("#missing").inner_text()
        browser.close()
    assert not errors


def test_prediction_one_nanosecond_after_entry_is_never_backdated(tmp_path):
    pl.DataFrame(
        {
            "symbol": ["A"],
            "entry_time": [pd.Timestamp("2025-02-03 14:00:00")],
            "exit_time": [pd.Timestamp("2025-02-03 14:02:00")],
            "entry_price": [1.0],
            "exit_price": [2.0],
            "quantity": [1.0],
            "pnl": [1.0],
            "pnl_percent": [1.0],
            "bars_held": [2],
        }
    ).write_parquet(tmp_path / "trades.parquet")
    instant = pd.Timestamp("2025-02-03 14:00:00", tz="UTC").value
    pl.DataFrame(
        {"asset": ["A", "A"], "score": [1.0, 7.0], "timestamp": [instant - 1, instant + 1]}
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ns", "UTC"))).write_parquet(
        tmp_path / "predictions.parquet"
    )
    trades = profile_from_run_artifacts(tmp_path).prediction_enriched_trades_df
    assert trades["entry_prediction_value"].to_list() == [1.0]
    assert trades["exit_prediction_value"].to_list() == [7.0]
