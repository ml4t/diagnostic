"""Reconcile the report with dated portfolio observations."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet


def test_months_and_single_strategy_are_identified():
    r = np.random.default_rng(12).normal(0.015, 0.04, 60)
    dates = pd.date_range("2019-01-31", periods=60, freq="ME")
    frame = pl.DataFrame({"timestamp": dates, "equity": (1 + r).cumprod()})
    metrics = {}
    html = generate_backtest_tearsheet(
        returns=r,
        equity_curve=frame,
        periods_per_year=12,
        metrics=metrics,
        template="full",
        benchmark_returns=pd.Series(r / 2, index=dates)[::-1],
    )
    assert metrics["beta"] == pytest.approx(2)
    assert "5.0 years" in html
    assert "Probabilistic Sharpe" in html
    assert "Trading Days" not in html
    assert 'src="https://cdn.plot.ly' not in html


def test_constant_account_has_no_inference():
    html = generate_backtest_tearsheet(returns=np.zeros(300), template="full")
    assert "constant returns" in html
    assert "0.00%" in html
