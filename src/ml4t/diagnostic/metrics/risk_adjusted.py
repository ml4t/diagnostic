"""Risk-adjusted performance metrics: Sharpe, Sortino, Maximum Drawdown.

This module provides standard risk-adjusted return metrics used in portfolio
and strategy evaluation.
"""

from typing import TYPE_CHECKING, Any, Union

import numpy as np
import pandas as pd
import polars as pl

from ml4t.diagnostic.backends.adapter import DataFrameAdapter

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def _clean_returns(returns: Union[pl.Series, pd.Series, "NDArray[Any]"]) -> "NDArray[Any]":
    """Convert returns to a flat numpy array and drop NaNs."""
    ret_array = DataFrameAdapter.to_numpy(returns).flatten()
    return ret_array[~np.isnan(ret_array)]


def _periodic_risk_free_rate(annual_risk_free_rate: float, periods_per_year: int) -> float:
    """Convert an annual risk-free rate to a per-period rate."""
    return float((1 + annual_risk_free_rate) ** (1 / periods_per_year) - 1)


def _sample_standard_deviation(returns: np.ndarray) -> np.floating[Any] | float:
    """Omit NaNs and center on an observation before reducing sample dispersion."""
    values = np.asarray(returns)
    if values.dtype.kind not in "fc":
        values = values.astype(float)
    known = values[~np.isnan(values)]
    if known.size < 2:
        return np.nan
    return np.std(known - known[0], ddof=1)


def _sample_moments_of_difference(
    returns: np.ndarray, baseline: float | np.ndarray
) -> tuple[np.floating[Any] | float, np.floating[Any] | float]:
    """Retain subtraction roundoff before reducing paired mean and sample deviation."""
    values, rates = np.broadcast_arrays(returns, baseline)
    dtype = np.result_type(values.dtype, rates.dtype, np.float64)
    values, rates = values.astype(dtype, copy=False), rates.astype(dtype, copy=False)
    high = values - rates
    paired = ~np.isnan(high)
    values, rates, high = values[paired], rates[paired], high[paired]
    if len(values) < 2 or np.isinf(high).any():
        return np.nan, np.nan
    # TwoDiff keeps the low residual even when the rounded excess looks constant.
    virtual_rate = values - high
    low = (values - (high + virtual_rate)) + (virtual_rate - rates)
    centered = (high - high[0]) + (low - low[0])
    return np.mean(high) + np.mean(low), _sample_standard_deviation(centered)


def _periodic_sharpe_from_samples(
    returns: np.ndarray,
    rates: float | np.ndarray,
    annualization_factor: float | None = None,
) -> float:
    """Reduce aligned raw observations using the existing Sharpe conventions."""
    mean_excess, std_excess = _sample_moments_of_difference(returns, rates)
    if std_excess == 0:
        if mean_excess > 0:
            return np.inf
        if mean_excess < 0:
            return -np.inf
        return np.nan
    sharpe = mean_excess / std_excess
    if annualization_factor is not None and not np.isinf(sharpe) and not np.isnan(sharpe):
        sharpe *= np.sqrt(annualization_factor)
    return float(sharpe)


def _running_peak(values: np.ndarray, initial: float) -> np.ndarray:
    return np.maximum.accumulate(np.maximum(values, initial))


def _pnl_drawdown_path(pnl: "ArrayLike", cumulative: bool) -> np.ndarray:
    values = np.asarray(pnl, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("P&L must be a finite one-dimensional series")
    with np.errstate(over="raise", invalid="raise"):
        levels = values if cumulative else np.cumsum(values)
        return levels - _running_peak(levels, 0.0)


def additive_drawdown(pnl: "ArrayLike", *, cumulative: bool = False) -> tuple[np.ndarray, float]:
    """Return the drawdown path and deepest loss in P&L units, starting flat.

    Supply increments in observation order, or levels with cumulative=True.
    An empty path has no maximum drawdown and returns NaN for its depth.
    """
    path = _pnl_drawdown_path(pnl, cumulative)
    return path, float(path.min()) if path.size else np.nan


def additive_drawdown_expr(pnl: pl.Expr, *, cumulative: bool = False) -> pl.Expr:
    """Return a currency drawdown expression. Use .over(group) to reset the peak per group."""
    return pnl.map_batches(
        lambda series: pl.Series(_pnl_drawdown_path(series.to_numpy(), cumulative)),
        return_dtype=pl.Float64,
    )


def _drawdown_from_wealth(wealth: np.ndarray) -> np.ndarray:
    """Return declines from a high-water mark seeded by initial unit wealth."""
    high_water = _running_peak(wealth, 1.0)
    return wealth / high_water - 1.0


def sharpe_ratio(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    confidence_intervals: bool = False,
    alpha: float = 0.05,
    bootstrap_samples: int = 1000,
    random_state: int | None = None,
) -> float | dict[str, float]:
    """Calculate annualized Sharpe ratio.

    The Sharpe Ratio measures risk-adjusted returns by dividing excess returns
    by return volatility. Higher values indicate better risk-adjusted performance.

    Parameters
    ----------
    returns : Union[pl.Series, pd.Series, np.ndarray]
        Time series of periodic returns
    risk_free_rate : float, default 0.0
        Annual risk-free rate
    periods_per_year : int, default 252
        Number of return periods per year
    confidence_intervals : bool, default False
        Whether to compute bootstrap confidence intervals
    alpha : float, default 0.05
        Significance level for confidence intervals
    bootstrap_samples : int, default 1000
        Number of bootstrap samples for confidence intervals
    random_state : Optional[int], default None
        Random seed for reproducible bootstrap samples

    Returns
    -------
    Union[float, dict]
        If confidence_intervals=False: Sharpe ratio value
        If confidence_intervals=True: dict with 'sharpe', 'lower_ci', 'upper_ci'

    Examples
    --------
    >>> returns = np.array([0.01, 0.02, -0.01, 0.03, 0.00])
    >>> sharpe = sharpe_ratio(returns, periods_per_year=252)
    >>> print(f"Sharpe Ratio: {sharpe:.3f}")

    >>> # With confidence intervals
    >>> result = sharpe_ratio(returns, confidence_intervals=True, random_state=42)
    >>> print(f"Sharpe: {result['sharpe']:.3f}")
    """
    if confidence_intervals:
        return sharpe_ratio_with_ci(
            returns,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
            alpha=alpha,
            bootstrap_samples=bootstrap_samples,
            random_state=random_state,
        )
    return periodic_sharpe_ratio(
        returns,
        periodic_risk_free_rate=_periodic_risk_free_rate(risk_free_rate, periods_per_year),
        annualization_factor=periods_per_year,
    )


def periodic_sharpe_ratio(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    periodic_risk_free_rate: float = 0.0,
    annualization_factor: float | None = None,
) -> float:
    """Calculate Sharpe ratio from same-frequency returns and risk-free rate.

    Parameters
    ----------
    returns : Union[pl.Series, pd.Series, np.ndarray]
        Time series of periodic returns
    periodic_risk_free_rate : float, default 0.0
        Risk-free rate (same frequency as returns)
    annualization_factor : Optional[float], default None
        Factor to annualize the ratio

    Returns
    -------
    float
        Sharpe ratio value
    """
    return _periodic_sharpe_from_samples(
        _clean_returns(returns), periodic_risk_free_rate, annualization_factor
    )


def sharpe_ratio_with_ci(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    alpha: float = 0.05,
    bootstrap_samples: int = 1000,
    random_state: int | None = None,
) -> dict[str, float]:
    """Calculate annualized Sharpe ratio with bootstrap confidence intervals.

    Parameters
    ----------
    returns : Union[pl.Series, pd.Series, np.ndarray]
        Time series of periodic returns
    risk_free_rate : float, default 0.0
        Annual risk-free rate
    periods_per_year : int, default 252
        Number of return periods per year
    alpha : float, default 0.05
        Significance level for confidence intervals
    bootstrap_samples : int, default 1000
        Number of bootstrap samples for confidence intervals
    random_state : Optional[int], default None
        Random seed for reproducible bootstrap samples

    Returns
    -------
    dict[str, float]
        Dict with 'sharpe', 'lower_ci', 'upper_ci' keys
    """
    periodic_rf = _periodic_risk_free_rate(risk_free_rate, periods_per_year)
    sharpe = periodic_sharpe_ratio(
        returns,
        periodic_risk_free_rate=periodic_rf,
        annualization_factor=periods_per_year,
    )

    if np.isnan(sharpe) or np.isinf(sharpe):
        return {"sharpe": sharpe, "lower_ci": np.nan, "upper_ci": np.nan}

    ret_clean = _clean_returns(returns)

    if len(ret_clean) < 10:
        return {"sharpe": sharpe, "lower_ci": np.nan, "upper_ci": np.nan}

    if random_state is not None:
        np.random.seed(random_state)

    bootstrap_sharpes = []
    for _ in range(bootstrap_samples):
        bootstrap_sample = np.random.choice(ret_clean, size=len(ret_clean), replace=True)
        bootstrap_mean, bootstrap_std = _sample_moments_of_difference(bootstrap_sample, periodic_rf)

        if bootstrap_std > 0:
            bs_sharpe = bootstrap_mean / bootstrap_std
            bs_sharpe *= np.sqrt(periods_per_year)
            bootstrap_sharpes.append(bs_sharpe)

    if len(bootstrap_sharpes) == 0:
        return {"sharpe": sharpe, "lower_ci": np.nan, "upper_ci": np.nan}

    lower_ci = np.percentile(bootstrap_sharpes, (alpha / 2) * 100)
    upper_ci = np.percentile(bootstrap_sharpes, (1 - alpha / 2) * 100)

    return {"sharpe": sharpe, "lower_ci": float(lower_ci), "upper_ci": float(upper_ci)}


def maximum_drawdown(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    cumulative: bool = False,
) -> dict[str, float]:
    """Calculate Maximum Drawdown and related statistics.

    Maximum Drawdown measures the largest peak-to-trough decline in cumulative
    returns. It represents the worst-case loss an investor would experience.

    Parameters
    ----------
    returns : Union[pl.Series, pd.Series, np.ndarray]
        Time series of returns (or cumulative returns if cumulative=True)
    cumulative : bool, default False
        Whether input is already cumulative returns

    Returns
    -------
    dict
        Dictionary with 'max_drawdown', 'max_drawdown_duration', 'peak_date', 'trough_date'

    Examples
    --------
    >>> returns = np.array([0.10, -0.05, 0.08, -0.12, 0.03])
    >>> dd = maximum_drawdown(returns)
    >>> print(f"Max Drawdown: {dd['max_drawdown']:.3f}")
    Max Drawdown: -0.120
    """
    # Import here to avoid circular dependency
    from ml4t.diagnostic.core.numba_utils import calculate_drawdown_numba

    # Convert to numpy array
    ret_array = DataFrameAdapter.to_numpy(returns).flatten()

    # Remove NaN values
    ret_clean = ret_array[~np.isnan(ret_array)]

    if len(ret_clean) == 0:
        return {
            "max_drawdown": np.nan,
            "max_drawdown_duration": np.nan,
            "peak_date": np.nan,
            "trough_date": np.nan,
        }

    # Calculate cumulative returns if needed
    if cumulative:
        cum_returns = ret_clean
    else:
        cum_returns = np.cumprod(1 + ret_clean) - 1  # Compound returns

    # Use Numba-optimized function
    max_drawdown_val, dd_duration, peak_idx, trough_idx = calculate_drawdown_numba(cum_returns)

    # Handle case where no drawdown was found
    if max_drawdown_val == 0:
        return {
            "max_drawdown": 0.0,
            "max_drawdown_duration": 0,
            "peak_date": 0,
            "trough_date": 0,
        }

    return {
        "max_drawdown": float(max_drawdown_val),
        "max_drawdown_duration": int(dd_duration),
        "peak_date": int(peak_idx),
        "trough_date": int(trough_idx),
    }


def sortino_ratio(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    target_return: float = 0.0,
) -> float:
    """Calculate annualized Sortino ratio.

    The Sortino Ratio is similar to Sharpe ratio but only penalizes downside
    volatility, making it more appropriate for asymmetric return distributions.

    Parameters
    ----------
    returns : Union[pl.Series, pd.Series, np.ndarray]
        Time series of periodic returns
    risk_free_rate : float, default 0.0
        Annual risk-free rate
    periods_per_year : int, default 252
        Number of return periods per year
    target_return : float, default 0.0
        Periodic target threshold after subtracting the risk-free rate

    Returns
    -------
    float
        Sortino ratio value

    Examples
    --------
    >>> returns = np.array([0.01, 0.02, -0.01, 0.03, -0.02])
    >>> sortino = sortino_ratio(returns, periods_per_year=252)
    >>> print(f"Sortino Ratio: {sortino:.3f}")
    Sortino Ratio: 9.525
    """
    return periodic_sortino_ratio(
        returns,
        periodic_risk_free_rate=_periodic_risk_free_rate(risk_free_rate, periods_per_year),
        annualization_factor=periods_per_year,
        target_return=target_return,
    )


def periodic_sortino_ratio(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    periodic_risk_free_rate: float = 0.0,
    annualization_factor: float | None = None,
    target_return: float = 0.0,
) -> float:
    """Calculate Sortino ratio from same-frequency returns and risk-free rate."""
    ret_clean = _clean_returns(returns)

    if len(ret_clean) < 2:
        return np.nan

    excess_returns = ret_clean - periodic_risk_free_rate - target_return
    return _sortino_from_excess(excess_returns, annualization_factor)


def periodic_downside_risk(
    returns: Union[pl.Series, pd.Series, "NDArray[Any]"],
    *,
    target_return: float = 0.0,
    annualization_factor: float | None = None,
) -> float:
    """RMS negative periodic excess returns over all defined observations."""
    clean = _clean_returns(returns) - target_return
    clean = clean[~np.isnan(clean)]
    if len(clean) == 0:
        return float("nan")
    deviation = np.sqrt(np.mean(np.minimum(clean, 0.0) ** 2))
    if annualization_factor is not None:
        deviation *= np.sqrt(annualization_factor)
    return float(deviation)


def _sortino_from_excess(
    excess_returns: "NDArray[Any]",
    annualization_factor: float | None = None,
    downside_deviation: float | None = None,
) -> float:
    if len(excess_returns) == 0:
        return float("nan")
    deviation = (
        periodic_downside_risk(excess_returns) if downside_deviation is None else downside_deviation
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        sortino = np.divide(np.mean(excess_returns), deviation)

    if annualization_factor is not None:
        sortino *= np.sqrt(annualization_factor)

    return float(sortino)
