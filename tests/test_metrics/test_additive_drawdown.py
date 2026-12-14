import numpy as np
import polars as pl
import pytest

from ml4t.diagnostic.metrics import additive_drawdown, additive_drawdown_expr


def test_first_loss_and_wealth_recovery_in_currency():
    increments = np.array([-50, 30, -10, 100, -20])
    capital = 200
    wealth = 1 + increments.cumsum() / capital
    peaks = np.maximum.accumulate(np.r_[1, wealth])[1:]
    expected = capital * (wealth - peaks)
    for values, cumulative in [(increments, False), (increments.cumsum(), True)]:
        path, minimum = additive_drawdown(values, cumulative=cumulative)
        np.testing.assert_allclose(path, expected)
        np.testing.assert_array_equal(path[:3], [-50, -20, -30])
        assert minimum == -50


def test_interleaved_sessions_start_at_separate_zero_peaks():
    frame = pl.DataFrame({"session": [1, 2, 1, 2], "pnl": [-8, 20, 2, -3]})
    result = frame.select(additive_drawdown_expr(pl.col("pnl")).over("session"))
    assert result.to_series().to_list() == [-8, 0, -6, -3]


@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf])
def test_missing_or_infinite_profit_cannot_disappear_from_the_path(bad):
    series = pl.Series("pnl", [1.0, bad])
    with pytest.raises(ValueError, match="finite"):
        additive_drawdown(series)
    with pytest.raises((ValueError, pl.exceptions.ComputeError), match="finite"):
        series.to_frame().select(additive_drawdown_expr(pl.col("pnl")))
