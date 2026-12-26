"""Keep supplied signal evidence distinct from observed account performance."""

import json

import numpy as np
import pandas as pd
import pytest

from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.compat.alphalens.performance import factor_information_coefficient
from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio
from tests.test_compat.test_alphalens_plotting import _panel

pytestmark = pytest.mark.native_browser


def _returns(year=2025):
    return pd.Series(
        np.random.default_rng(5).normal(0.001, 0.01, 60),
        index=pd.bdate_range(f"{year}-01-02", periods=60, tz="UTC"),
    )


def check_signal_rows(browser, path, panel, shared_days):
    coverage = json.loads(path.with_suffix(".json").read_text())["signal_coverage"]
    assert coverage == {
        "observations": 24,
        "signal_days": 6,
        "account_days_in_common": shared_days,
        "horizons": {"1D": 24, "2D": 24},
    }
    browser.goto(path.as_uri())
    browser.get_by_role("button", name="Signals", exact=True).click()
    active = browser.locator(".workspace-panel.is-active")
    assert "24 observations on 6 dates" in active.inner_text()
    assert f"{shared_days} in common" in active.inner_text()
    plots = active.locator(".js-plotly-plot")
    assert plots.evaluate_all(
        "ps=>ps.every(p=>p.data.length && p.clientWidth>150 && p.clientHeight>80)"
    )
    assert set(plots.evaluate_all("ps=>ps.map(p=>p.layout.meta.report_component)")) == {
        "returns",
        "information",
        "turnover",
    }
    expected = factor_information_coefficient(panel)
    actual = plots.evaluate_all("""ps=>ps.filter(p=>p.data[0].name==='Observed IC')
         .map(p=>[p.layout.title.text,p.data[0].y])""")
    assert len(actual) == 2
    for (label, y), horizon in zip(actual, ["1D", "2D"], strict=True):
        assert horizon in label
        np.testing.assert_allclose(y, expected[horizon])


def test_visible_signal_sample_and_actual_single_strategy_score(page, tmp_path):
    panel = _panel()
    ret = _returns()
    path = inspect_backtest(ret, signal_panel=panel, periods_per_year=250, output_dir=tmp_path)
    check_signal_rows(page, path, panel, 6)
    page.get_by_role("button", name="Validation", exact=True).click()
    tab = page.locator(".workspace-panel.is-active").inner_text()
    assert "Probabilistic Sharpe Ratio" in tab
    assert "250 periods per year" in tab and "No adjustment for repeated trials" in tab
    result = deflated_sharpe_ratio(ret.to_numpy(), periods_per_year=250)
    assert f"{result.probability:.1%}" in tab


def test_disjoint_signal_sample_cannot_describe_a_different_account_year(page, tmp_path):
    report = inspect_backtest(_returns(2022), signal_panel=_panel(), output_dir=tmp_path)
    page.goto(report.as_uri())
    assert page.get_by_role("button", name="Signals", exact=True).count() == 0
    assert "No shared calendar dates" in page.locator("details").first.text_content()
    data = json.loads(report.with_suffix(".json").read_text())
    assert data["signal_coverage"]["account_days_in_common"] == 0
    assert data["status"] == "partial"
    page.get_by_role("button", name="Performance", exact=True).click()
    page.wait_for_selector(".workspace-panel.is-active .js-plotly-plot")


def test_currency_report_shows_prepared_signals_without_inventing_returns(page, tmp_path):
    panel = _panel()
    frame = pd.DataFrame({"session": panel.index.levels[0].date[:5], "net": [1, 3, -8, 4, 5]})
    path = inspect_backtest(frame, pnl_currency="USD", signal_panel=panel, output_dir=tmp_path)
    check_signal_rows(page, path, panel, 5)
    assert page.get_by_role("button", name="Validation", exact=True).count() == 0
    page.get_by_role("button", name="Performance", exact=True).click()
    assert page.locator("#session-rows td").last.inner_text() == "-8.00"


def test_precomputed_score_not_mislabelled_as_automatic_inference(page, tmp_path):
    ret = _returns()
    cohort = pd.concat([ret, _returns().shift(1, fill_value=0), -ret], axis=1)
    probability = deflated_sharpe_ratio(cohort.to_numpy(), periods_per_year=252).probability
    path = inspect_backtest(ret, metrics={"dsr_probability": probability}, output_dir=tmp_path)
    page.goto(path.as_uri())
    page.get_by_role("button", name="Validation", exact=True).click()
    tab = page.locator(".workspace-panel.is-active").inner_text()
    assert "Supplied score" in tab and "Deflated Sharpe Ratio" in tab
    assert f"{probability:.1%}" in tab
