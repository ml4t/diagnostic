"""Helpers for analyzing ml4t-backtest results from ml4t-diagnostic."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from ml4t.specs import UNSET_CALENDAR, CalendarUnset

from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.evaluation.portfolio_analysis.inputs import positive_integer
from ml4t.diagnostic.integration._calendar import resolve_result_calendar
from ml4t.diagnostic.integration.backtest_profile import (
    BacktestProfile,
)
from ml4t.diagnostic.integration.backtest_profile import (
    analyze_backtest_result as _analyze_backtest_result,
)
from ml4t.diagnostic.integration.report_metadata import BacktestReportMetadata

if TYPE_CHECKING:
    from ml4t.backtest import BacktestConfig, BacktestResult
    from ml4t.backtest.analytics.annualization import get_annualization_factor
    from ml4t.backtest.types import Fill, OrderSide, Trade

    from ml4t.diagnostic.evaluation.trade_shap.models import TradeShapResult
else:
    try:
        from ml4t.backtest import BacktestConfig, BacktestResult
        from ml4t.backtest.analytics.annualization import get_annualization_factor
        from ml4t.backtest.types import Fill, OrderSide, Trade
    except ImportError as exc:
        raise ImportError(
            "ml4t-backtest integration requires the optional 'ml4t-backtest' package. "
            "Install with: pip install 'ml4t-diagnostic[backtest]'"
        ) from exc


def _resolve_calendar(result: BacktestResult, calendar: str | CalendarUnset | None) -> str | None:
    return resolve_result_calendar(result, calendar)


def _compact_rate(value: float | None) -> str | None:
    if value is None:
        return None
    if abs(value) >= 0.01:
        return f"{value:.2%}"
    if abs(value) >= 0.0001:
        return f"{value:.3%}"
    return f"{value:.6f}"


def _summarize_config_execution(result: BacktestResult) -> tuple[str | None, str | None]:
    config = result.config
    if config is None:
        return None, None

    account_summary = (
        f"{config.get_effective_account_type()} account, {config.share_type.value} shares"
    )
    execution_summary = (
        f"{config.execution_mode.value}/{config.execution_price.value}, "
        f"{config.rebalance_mode.value} rebalance, {config.fill_ordering.value} fills"
    )
    if config.preset_name:
        execution_summary = f"{config.preset_name}: {execution_summary}"

    commission_summary = config.commission_type.value
    commission_rate = None
    if config.commission_type.value == "percentage":
        commission_rate = _compact_rate(config.commission_rate)
    elif config.commission_type.value == "per_share":
        commission_rate = f"${config.commission_per_share:.4f}/share"
    elif config.commission_type.value == "per_trade":
        commission_rate = f"${config.commission_per_trade:.2f}/trade"
    if commission_rate:
        commission_summary = f"{commission_summary} {commission_rate}"

    slippage_summary = config.slippage_type.value
    slippage_rate = None
    if config.slippage_type.value == "percentage":
        slippage_rate = _compact_rate(config.slippage_rate)
    elif config.slippage_type.value == "fixed":
        slippage_rate = f"${config.slippage_fixed:.4f}/share"
    if slippage_rate:
        slippage_summary = f"{slippage_summary} {slippage_rate}"

    return (
        f"{account_summary}; {execution_summary}",
        f"commission {commission_summary}; slippage {slippage_summary}",
    )


def _format_evaluation_window(result: BacktestResult) -> str | None:
    if not result.equity_curve:
        return None
    start = result.equity_curve[0][0]
    end = result.equity_curve[-1][0]
    if start.date() == end.date():
        return start.date().isoformat()
    return f"{start.date().isoformat()} -> {end.date().isoformat()}"


def _build_data_summary(profile: BacktestProfile) -> str | None:
    surface_names = {
        "trades": "trades",
        "fills": "fills",
        "equity": "equity",
        "portfolio_state": "portfolio_state",
        "predictions": "predictions",
        "signals": "signals",
    }
    available = [
        label
        for key, label in surface_names.items()
        if profile.availability.surfaces[key].status.value == "available"
    ]
    summary_parts: list[str] = []
    if available:
        summary_parts.append("surfaces: " + ", ".join(available))

    execution_info = profile.availability.metrics["execution_audit"]
    if execution_info.coverage is not None:
        summary_parts.append(f"quote coverage {execution_info.coverage:.1%}")

    reconstructed = [
        f"{key}={source}"
        for key, source in sorted(profile.data_sources.items())
        if source and source != "artifact"
    ]
    if reconstructed:
        summary_parts.append("reconstructed: " + "; ".join(reconstructed))

    return " | ".join(summary_parts) if summary_parts else None


def _build_ml_summary(profile: BacktestProfile) -> str | None:
    ml = profile.ml
    if not ml.get("available"):
        return None
    metrics = ml.get("metrics", {})
    summary_parts: list[str] = []
    if metrics.get("n_predictions"):
        summary_parts.append(f"{int(metrics['n_predictions'])} predictions")
    if metrics.get("n_signals"):
        summary_parts.append(f"{int(metrics['n_signals'])} signals")
    if "translation_ready" in metrics:
        state = "ready" if metrics["translation_ready"] else "partial"
        summary_parts.append(f"translation {state}")
    if metrics.get("trade_prediction_coverage") is not None:
        summary_parts.append(f"trade coverage {float(metrics['trade_prediction_coverage']):.1%}")
    return " | ".join(summary_parts) if summary_parts else None


def _build_report_metadata_from_result(
    result: BacktestResult,
    profile: BacktestProfile,
    benchmark_name: str,
) -> BacktestReportMetadata:
    strategy_metadata = profile.strategy_metadata
    spec_dict: dict[str, Any] = {}
    to_spec_dict = getattr(result, "to_spec_dict", None)
    if callable(to_spec_dict):
        try:
            maybe_spec = to_spec_dict()
            if isinstance(maybe_spec, dict):
                spec_dict = maybe_spec
        except Exception:
            spec_dict = {}

    execution_summary, cost_summary = _summarize_config_execution(result)
    return BacktestReportMetadata(
        strategy_name=(
            str(strategy_metadata.get("strategy_name"))
            if strategy_metadata.get("strategy_name")
            else None
        ),
        strategy_id=(
            str(strategy_metadata.get("strategy_id"))
            if strategy_metadata.get("strategy_id")
            else None
        ),
        universe=(
            str(strategy_metadata.get("universe")) if strategy_metadata.get("universe") else None
        ),
        benchmark_name=benchmark_name,
        evaluation_window=_format_evaluation_window(result),
        run_id=(
            str(result.config.metadata.get("run_id"))
            if result.config is not None and result.config.metadata.get("run_id") is not None
            else None
        ),
        library_version=(
            str(spec_dict.get("library_version"))
            if spec_dict.get("library_version") is not None
            else None
        ),
        calendar=profile.resolved_calendar,
        execution_summary=execution_summary,
        cost_summary=cost_summary,
        data_summary=_build_data_summary(profile),
        ml_summary=_build_ml_summary(profile),
    )


def _extract_daily_frame(result: BacktestResult, calendar: str | None) -> pl.DataFrame:
    resolved_calendar = _resolve_calendar(result, calendar)
    if resolved_calendar is None:
        equity = result.to_equity_dataframe()
        return equity.select(pl.col("timestamp").alias("date")).with_columns(
            result.to_returns_series().alias("return_pct"),
        )
    session_aligned = result._auto_session_aligned(resolved_calendar)
    return result.to_daily_pnl(session_aligned=session_aligned)


def _normalize_tearsheet_metrics(
    result: BacktestResult,
    calendar: str | None,
) -> dict[str, Any]:
    metrics = dict(result.metrics)

    if "sharpe_ratio" not in metrics and "sharpe" in metrics:
        metrics["sharpe_ratio"] = metrics["sharpe"]
    if "sharpe" not in metrics and "sharpe_ratio" in metrics:
        metrics["sharpe"] = metrics["sharpe_ratio"]

    if "sortino_ratio" not in metrics and "sortino" in metrics:
        metrics["sortino_ratio"] = metrics["sortino"]
    if "sortino" not in metrics and "sortino_ratio" in metrics:
        metrics["sortino"] = metrics["sortino_ratio"]

    if "calmar_ratio" not in metrics and "calmar" in metrics:
        metrics["calmar_ratio"] = metrics["calmar"]
    if "calmar" not in metrics and "calmar_ratio" in metrics:
        metrics["calmar"] = metrics["calmar_ratio"]

    if "total_return" not in metrics and "total_return_pct" in metrics:
        metrics["total_return"] = metrics["total_return_pct"] / 100.0

    if "n_trades" not in metrics and "num_trades" in metrics:
        metrics["n_trades"] = metrics["num_trades"]
    if "num_trades" not in metrics and "n_trades" in metrics:
        metrics["num_trades"] = metrics["n_trades"]

    computed = compute_metrics_from_result(result, calendar=calendar)
    for key, value in computed.items():
        unavailable_profit_factor = (
            key == "profit_factor" and isinstance(value, float) and math.isnan(value)
        )
        if key in ("avg_turnover", "max_turnover") or unavailable_profit_factor:
            metrics[key] = value
        else:
            metrics.setdefault(key, value)

    if "sharpe" not in metrics and "sharpe_ratio" in metrics:
        metrics["sharpe"] = metrics["sharpe_ratio"]
    if "sortino" not in metrics and "sortino_ratio" in metrics:
        metrics["sortino"] = metrics["sortino_ratio"]
    if "calmar" not in metrics and "calmar_ratio" in metrics:
        metrics["calmar"] = metrics["calmar_ratio"]
    if "n_trades" not in metrics and "num_trades" in metrics:
        metrics["n_trades"] = metrics["num_trades"]
    if "total_commission" not in metrics and "total_fees" in metrics:
        metrics["total_commission"] = metrics["total_fees"]

    if "max_drawdown" in metrics:
        metrics["max_drawdown"] = abs(float(metrics["max_drawdown"]))

    return metrics


def portfolio_analysis_from_result(
    result: BacktestResult,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    benchmark: Any = None,
    *,
    periods_per_year: int | None = None,
) -> PortfolioAnalysis:
    """Create a PortfolioAnalysis from a BacktestResult."""
    resolved_calendar = _resolve_calendar(result, calendar)
    if periods_per_year is None:
        if resolved_calendar is None:
            raise ValueError(
                "periods_per_year is required when calendar=None retains observation returns"
            )
        periods_per_year = get_annualization_factor(resolved_calendar)
    else:
        periods_per_year = positive_integer(periods_per_year, "periods_per_year")
    daily_df = _extract_daily_frame(result, resolved_calendar)

    if daily_df.is_empty():
        import numpy as np

        return PortfolioAnalysis(returns=np.array([]), periods_per_year=periods_per_year)

    date_col = "date" if "date" in daily_df.columns else "session_date"
    observations = daily_df.select(
        pl.col(date_col).alias("date"), pl.col("return_pct").alias("return")
    )
    state = _preserve_export_instants(
        result.to_portfolio_state_dataframe(), [row[0] for row in result.portfolio_state]
    )
    valuations = (
        state.select(pl.col("timestamp").alias("date"), "equity", "cash")
        if not state.is_empty()
        else result.to_equity_dataframe().select(pl.col("timestamp").alias("date"), "equity")
    )
    positions = None
    complete = False
    if (
        resolved_calendar is None
        and getattr(result, "holdings_sampling", None) == "bar"
        and getattr(result, "holdings", None) is not None
    ):
        captured = result.to_holdings_dataframe()
        if not state["holdings_complete"].all():
            raise ValueError("bar holdings must declare every account observation complete")
        books = {}
        for observation_id, asset, value in captured.select(
            "observation_id", "asset", "liquidation_value"
        ).iter_rows():
            book = books.setdefault(observation_id, {})
            if asset in book:
                raise ValueError("captured holdings repeat an asset in one observation")
            book[asset] = value
        identifiers = state["observation_id"].to_list()
        if set(books).difference(identifiers):
            raise ValueError("captured holdings refer to unknown account observations")
        if any(
            len(books.get(identifier, {})) != count
            for identifier, count in state.select("observation_id", "open_positions").iter_rows()
        ):
            raise ValueError("complete captured holdings must match observed open-position counts")
        assets = sorted({asset for book in books.values() for asset in book})
        if assets:
            if (
                captured["signed_notional"].null_count()
                or not captured["signed_notional"].is_finite().all()
            ):
                raise ValueError("captured holdings require finite reported signed notional")
            grid = state.select(pl.col("timestamp").alias("date"), "observation_id").join(
                captured.select("asset").unique(), how="cross"
            )
            positions = grid.join(
                captured.drop("timestamp"), on=["observation_id", "asset"], how="left"
            ).with_columns(
                pl.col("signed_notional").fill_null(0.0).alias("value"),
                pl.col("quantity").fill_null(0.0),
            )
        else:
            positions = state.select(pl.col("timestamp").alias("date"))
        complete = True
    config = getattr(result, "config", None)
    analysis = PortfolioAnalysis.from_frames(
        observations,
        return_col="return",
        benchmark=benchmark,
        valuations=valuations,
        transactions=_preserve_export_instants(
            result.to_fills_dataframe(), [fill.timestamp for fill in result.fills]
        ),
        positions=positions,
        complete_snapshots=complete,
        feed_spec=getattr(config, "resolved_feed_spec", None),
        timestamp_col="date",
        entity_col="asset",
        transaction_timestamp_col="timestamp",
        calendar=resolved_calendar,
        periods_per_year=periods_per_year,
        initial_nav=getattr(result, "initial_capital", None),
    )
    inputs = analysis.input_data
    assert inputs is not None
    metadata = inputs.metadata
    metadata["source"] = {
        "format": "BacktestResult public DataFrame exports",
        "holdings_sampling": getattr(result, "holdings_sampling", "unavailable"),
        "positions_selected": complete,
        "positions_value": "reported signed_notional exposure; liquidation_value and original quantities/marks/multipliers retained separately",
        "positions_reason": "complete observed bar capture"
        if complete
        else "not supplied or not converted to aggregated return clock; no positions inferred",
        "account_method": getattr(result, "account_method", None),
        "returns_include_commissions": getattr(result, "returns_include_commissions", None),
    }
    capital_export = getattr(result, "to_capital_flows_dataframe", None)
    if callable(capital_export):
        metadata["source"]["capital_flows"] = json.loads(capital_export().write_json())
    analysis._input_data = replace(inputs, _metadata=json.dumps(metadata, allow_nan=False))
    return analysis


def _preserve_export_instants(frame: pl.DataFrame, recorded: list[Any]) -> pl.DataFrame:
    """Recover legacy export timezone loss only from actual public source records."""
    import pandas as pd

    if frame.is_empty() or not isinstance(frame["timestamp"].dtype, pl.Datetime):
        return frame
    original = pd.DatetimeIndex(recorded)
    if original.tz is None or frame["timestamp"].dtype.time_zone is not None:
        return frame
    if (
        len(original) != frame.height
        or not (
            original.tz_convert("UTC").tz_localize(None)
            == pd.DatetimeIndex(frame["timestamp"].to_pandas())
        ).all()
    ):
        raise ValueError("legacy exported timestamps disagree with recorded source instants")
    return frame.with_columns(pl.from_pandas(original).rename("timestamp"))


def compute_metrics_from_result(
    result: BacktestResult,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    confidence_intervals: bool = False,
    *,
    periods_per_year: int | None = None,
) -> dict[str, Any]:
    """Compute portfolio and trade metrics from a BacktestResult.

    Undefined native trade profit factor remains unavailable rather than
    inheriting a legacy producer's zero-valued missing-sample convention.
    An empty producer trade sample is also unavailable when native fallback
    metrics include marked positions but the producer selects closed trades.
    """
    profile = analyze_backtest_result(
        result=result,
        calendar=calendar,
        confidence_intervals=confidence_intervals,
        periods_per_year=periods_per_year,
    )
    metrics = dict(profile.summary)
    if result.trade_analyzer is not None:
        ta = result.trade_analyzer
        metrics["num_trades"] = ta.num_trades
        metrics["win_rate"] = ta.win_rate
        if ta.num_trades == 0:
            metrics["profit_factor"] = math.nan
        elif not math.isnan(metrics["profit_factor"]):
            metrics["profit_factor"] = ta.profit_factor
        metrics["total_fees"] = ta.total_fees
        metrics["total_commission"] = ta.total_fees

    return metrics


def analyze_backtest_result(
    result: BacktestResult,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    benchmark: Any = None,
    confidence_intervals: bool = False,
    *,
    periods_per_year: int | None = None,
) -> BacktestProfile:
    """Create a lazy BacktestProfile from a BacktestResult."""
    return _analyze_backtest_result(
        result=result,
        calendar=calendar,
        benchmark=benchmark,
        confidence_intervals=confidence_intervals,
        periods_per_year=periods_per_year,
    )


def profile_from_run_artifacts(
    backtest_dir: str | Path,
    *,
    predictions_path: str | Path | None = None,
    signals_path: str | Path | None = None,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    benchmark: Any = None,
    confidence_intervals: bool = False,
    periods_per_year: int | None = None,
) -> BacktestProfile:
    """Build a BacktestProfile from backtest run artifacts."""
    artifact_dir = Path(backtest_dir)
    if not artifact_dir.is_dir():
        raise FileNotFoundError(artifact_dir)
    missing: dict[str, str] = {}
    if predictions_path is not None and not Path(predictions_path).is_file():
        missing["requested_predictions"] = (
            f"Missing predictions file {Path(predictions_path).name}. Using retained predictions if available."
        )
        predictions_path = None
    if signals_path is not None and not Path(signals_path).is_file():
        missing["requested_signals"] = (
            f"Missing signals file {Path(signals_path).name}. Using retained signals or weights if available."
        )
        signals_path = None
    if any(
        (artifact_dir / name).exists()
        for name in ("manifest.json", "spec.yaml", "daily_pnl.parquet")
    ):
        # A holdings ledger cannot be decoded without its clock and observation keys.
        # Expose the independently retained daily series only, explicitly unverified.
        if (
            (artifact_dir / "holdings.parquet").is_file()
            and not all(
                (artifact_dir / name).is_file()
                for name in ("portfolio_state.parquet", "manifest.json")
            )
            and (artifact_dir / "daily_pnl.parquet").is_file()
        ):
            daily = pl.read_parquet(artifact_dir / "daily_pnl.parquet")
            return BacktestProfile(
                result=BacktestResult(
                    trades=[],
                    fills=[],
                    metrics={},
                    equity_curve=_equity_curve_from_daily_returns(
                        daily.select("date", "return_pct"), {}
                    ),
                ),
                calendar=calendar,
                benchmark=benchmark,
                annualization_factor=periods_per_year,
                returns_override=daily["return_pct"],
                data_sources={
                    **missing,
                    "daily_pnl": "Only unverified daily returns are shown. Restore manifest.json and portfolio_state.parquet for full holdings verification.",
                },
            )
        result = BacktestResult.from_parquet(artifact_dir, recovery=True)
        sources = missing.copy()
        override = None
        manifest_missing = any(d.code == "manifest_missing" for d in result.artifact_diagnostics)
        for diagnostic in result.artifact_diagnostics:
            if (
                manifest_missing
                and diagnostic.code == "component_inconsistent"
                and diagnostic.component == "daily_pnl"
                and result.config is not None
                and result.initial_capital is None
            ):
                # Older manifest-free recovery loses the initial account value.
                candidate = replace(result, initial_capital=result.config.initial_cash)
                if pl.read_parquet(artifact_dir / "daily_pnl.parquet").equals(
                    candidate.to_daily_pnl()
                ):
                    result = candidate
                    sources["daily_pnl"] = "Daily P&L verified with initial cash from config."
                    continue
            if diagnostic.code not in {
                "component_missing",
                "component_missing_file",
                "component_unverified",
                "component_unavailable",
                "manifest_missing",
                "manifest_incomplete",
            }:
                raise ValueError(diagnostic.message)
            sources[diagnostic.component] = diagnostic.message
            if diagnostic.code == "component_unverified" and diagnostic.component == "daily_pnl":
                daily = pl.read_parquet(artifact_dir / "daily_pnl.parquet")
                override = daily["return_pct"]
                result = replace(
                    result,
                    equity_curve=_equity_curve_from_daily_returns(
                        daily.select("date", "return_pct"), {}
                    ),
                )
                sources["equity"] = "reconstructed from unverified daily_pnl.parquet"
        if not (
            result.equity_curve
            or result.trades
            or result.fills
            or result.portfolio_state
            or getattr(result, "holdings", None) is not None
            or (artifact_dir / "predictions.parquet").exists()
            or (artifact_dir / "signals.parquet").exists()
        ):
            raise ValueError("No usable observations in the retained Backtest export")
        return BacktestProfile(
            result=result,
            calendar=calendar,
            benchmark=benchmark,
            confidence_intervals=confidence_intervals,
            annualization_factor=periods_per_year,
            data_sources=sources,
            returns_override=override,
            predictions_override=_read_optional_frame(
                Path(predictions_path) if predictions_path else artifact_dir / "predictions.parquet"
            ),
            signals_override=_read_optional_frame(
                Path(signals_path) if signals_path else artifact_dir / "signals.parquet"
            ),
        )
    # A course export can retain the account and executions without the period table.
    components = ("equity.parquet", "trades.parquet", "fills.parquet", "portfolio_state.parquet")
    course = not (artifact_dir / "daily_returns.parquet").exists() and (
        (artifact_dir / "07_backtest.parquet").is_file()
        or (
            any((artifact_dir / f"07_backtest_{name}").is_file() for name in components)
            and not any((artifact_dir / name).is_file() for name in components)
        )
    )
    prefix = "07_backtest_" if course else ""
    trades_path = artifact_dir / f"{prefix}trades.parquet"
    trades_df = _read_optional_frame(trades_path)
    daily_returns_df = _read_optional_frame(
        artifact_dir / ("07_backtest.parquet" if course else "daily_returns.parquet")
    )

    weights_df = _read_optional_frame(_default_signals_artifact_path(artifact_dir))
    spec = _load_artifact_spec(artifact_dir)
    config = _load_artifact_config(spec)
    feed_spec = config.resolved_feed_spec if config is not None else None
    weights_df = _normalize_surface_from_feed_spec(weights_df, feed_spec)

    active_start = _infer_active_start_timestamp(
        daily_returns_df=daily_returns_df,
        trades_df=trades_df,
        weights_df=weights_df,
    )
    if course or daily_returns_df.is_empty() or (trades_df.is_empty() and weights_df.is_empty()):
        active_start = None
    if active_start is not None:
        daily_returns_df = _trim_dataframe_from_timestamp(
            daily_returns_df,
            timestamp_col=_first_present_column(daily_returns_df, ("timestamp", "date")),
            start=active_start,
        )
        trades_df = _trim_dataframe_from_timestamp(
            trades_df,
            timestamp_col=_first_present_column(trades_df, ("entry_time", "timestamp")),
            start=active_start,
        )
        weights_df = _trim_dataframe_from_timestamp(
            weights_df,
            timestamp_col=_first_present_column(weights_df, ("timestamp", "date")),
            start=active_start,
        )

    # Prefer real artifacts when available; fall back to reconstruction.
    # Track provenance so the tearsheet can show data-source footnotes.
    data_sources = missing.copy()
    if not trades_path.is_file():
        data_sources["trades"] = "unavailable (no trades.parquet)"
    override = None

    initial_capital = None
    if course and daily_returns_df.is_empty():
        data_sources["periods"] = (
            "Missing 07_backtest.parquet with net period returns and the course benchmark. "
            "Account performance requires at least two recorded equity values."
        )
    equity_path = artifact_dir / f"{prefix}equity.parquet"
    if equity_path.is_file() and (not course or daily_returns_df.is_empty()):
        equity_curve = _equity_curve_from_parquet(equity_path)
        if course and equity_curve:
            # The first value is a baseline, not an observed zero-return period.
            initial_capital = equity_curve[0][1]
            equity_curve = equity_curve[1:]
        data_sources["equity"] = "artifact"
    else:
        if not daily_returns_df.is_empty():
            value = _first_present_column(
                daily_returns_df, ("daily_return", "return", "return_pct", "net_return")
            )
            date = _first_present_column(daily_returns_df, ("timestamp", "date", "session_date"))
            if value is None or date is None:
                raise ValueError("Expected a dated decimal return column in daily_returns.parquet")
            if benchmark is None and "benchmark_return" in daily_returns_df:
                benchmark = daily_returns_df["benchmark_return"]
            daily_returns_df = daily_returns_df.select(date, value)
            override = daily_returns_df[value].cast(pl.Float64)
            if override.null_count() or not override.is_finite().all():
                raise ValueError("Expected finite daily returns")
            data_sources["equity"] = "reconstructed from daily returns"
        else:
            data_sources["equity"] = "unavailable (no daily_returns.parquet or equity.parquet)"
        equity_curve = _equity_curve_from_daily_returns(daily_returns_df, spec)

    portfolio_state_path = artifact_dir / f"{prefix}portfolio_state.parquet"
    if portfolio_state_path.exists():
        portfolio_state = _portfolio_state_from_parquet(portfolio_state_path)
        data_sources["portfolio_state"] = "artifact"
    else:
        portfolio_state = []
        data_sources["portfolio_state"] = "unavailable (no account-state artifact)"

    fills_path = artifact_dir / f"{prefix}fills.parquet"
    unpriced_fills = None
    if fills_path.exists():
        frame = pl.read_parquet(fills_path)
        if (
            not frame.is_empty()
            and trades_df.is_empty()
            and ("multiplier" not in frame.columns or frame["multiplier"].null_count())
        ):
            unpriced_fills = frame
            fills = []
            data_sources["fills"] = (
                "Recorded fills lack contract multipliers. Add trades.parquet or fill multipliers for monetary analysis."
            )
        else:
            fills = _fills_from_frame(frame)
            data_sources["fills"] = "artifact"
    else:
        fills = []
        data_sources["fills"] = "unavailable (no execution artifact)"

    result = BacktestResult(
        trades=_trades_from_dataframe(trades_df),
        initial_capital=initial_capital,
        equity_curve=equity_curve,
        fills=fills,
        metrics={},
        config=config,
        portfolio_state=portfolio_state,
    )

    resolved_predictions_path = (
        Path(predictions_path)
        if predictions_path is not None
        else _resolve_prediction_artifact_path(artifact_dir, spec)
    )
    if resolved_predictions_path is None:
        resolved_predictions_path = artifact_dir / "predictions.parquet"
    if signals_path is not None:
        weights_df = _normalize_surface_from_feed_spec(
            _read_optional_frame(Path(signals_path)),
            feed_spec,
        )

    predictions_df = (
        _normalize_surface_from_feed_spec(pl.read_parquet(resolved_predictions_path), feed_spec)
        if resolved_predictions_path is not None and resolved_predictions_path.exists()
        else None
    )
    if active_start is not None and predictions_df is not None:
        predictions_df = _trim_dataframe_from_timestamp(
            predictions_df,
            timestamp_col=_first_present_column(
                predictions_df, ("timestamp", "date", "session_date")
            ),
            start=active_start,
        )
    signals_df = _load_weights_as_signal_surface_from_dataframe(weights_df)
    if signals_df.is_empty() and signals_path is None:
        signals_df = _read_optional_frame(artifact_dir / "signals.parquet")
    if not signals_df.is_empty() and "signal_value" in signals_df.columns:
        data_sources["signals"] = "derived from portfolio weights (not model signals)"

    if not (
        equity_curve
        or result.trades
        or fills
        or unpriced_fills is not None
        or portfolio_state
        or not signals_df.is_empty()
        or (predictions_df is not None and not predictions_df.is_empty())
    ):
        raise ValueError(
            "No usable backtest observations. Supply dated returns, equity, trades, fills, positions, signals or predictions."
        )
    return BacktestProfile(
        result=result,
        calendar=calendar,
        benchmark=benchmark,
        confidence_intervals=confidence_intervals,
        predictions_override=predictions_df,
        signals_override=signals_df,
        strategy_metadata_override=_build_strategy_metadata(spec, predictions_df, artifact_dir),
        data_sources=data_sources,
        returns_override=override,
        unpriced_fills=unpriced_fills,
        annualization_factor=periods_per_year,
    )


def generate_tearsheet_from_result(
    result: BacktestResult,
    template: Literal["quant_trader", "hedge_fund", "risk_manager", "full"] = "full",
    theme: Literal["default", "dark", "print", "presentation"] = "default",
    title: str | None = None,
    output_path: str | Path | None = None,
    include_statistical: bool = True,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    benchmark: Any = None,
    benchmark_name: str = "Benchmark",
    report_metadata: BacktestReportMetadata | None = None,
    *,
    periods_per_year: int | None = None,
    shap_result: TradeShapResult | None = None,
) -> str:
    """Generate an HTML tearsheet, optionally excluding statistical inference.

    ``shap_result`` adds the SHAP worst-trade and error-pattern sections.
    """
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    profile = analyze_backtest_result(
        result, calendar=calendar, benchmark=benchmark, periods_per_year=periods_per_year
    )
    if (
        report_metadata is not None
        and report_metadata.calendar is not None
        and report_metadata.calendar != profile.resolved_calendar
    ):
        raise ValueError("report metadata calendar conflicts with the resolved analysis calendar")
    effective_metadata = _build_report_metadata_from_result(
        result,
        profile,
        benchmark_name,
    )
    if report_metadata is not None:
        effective_metadata = report_metadata.merged_with(effective_metadata)
    effective_metadata = replace(effective_metadata, calendar=profile.resolved_calendar)
    trades_df = result.to_trades_dataframe()
    returns = profile.daily_returns.to_numpy()
    tearsheet_metrics = (
        _normalize_tearsheet_metrics(result, calendar=calendar) if periods_per_year is None else {}
    )

    if "total_pnl" not in tearsheet_metrics and result.trades:
        tearsheet_metrics["total_pnl"] = sum(trade.pnl for trade in result.trades)

    equity_df = result.to_equity_dataframe() if result.equity_curve else None

    html = generate_backtest_tearsheet(
        profile=profile,
        metrics=tearsheet_metrics,
        trades=trades_df if len(trades_df) > 0 else None,
        returns=returns if len(returns) > 0 else None,
        equity_curve=equity_df,
        template=template,
        theme=theme,
        title=title,
        benchmark_returns=benchmark,
        benchmark_name=benchmark_name,
        report_metadata=effective_metadata,
        periods_per_year=periods_per_year,
        include_statistical=include_statistical,
        shap_result=shap_result,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")

    return html


def generate_tearsheet_from_run_artifacts(
    backtest_dir: str | Path,
    *,
    predictions_path: str | Path | None = None,
    signals_path: str | Path | None = None,
    template: Literal["quant_trader", "hedge_fund", "risk_manager", "full"] = "full",
    theme: Literal["default", "dark", "print", "presentation"] = "default",
    output_path: str | Path | None = None,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    benchmark: Any = None,
    benchmark_name: str = "Benchmark",
    report_metadata: BacktestReportMetadata | None = None,
    periods_per_year: int | None = None,
) -> str:
    """Generate a tearsheet directly from backtest run artifacts."""
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    profile = profile_from_run_artifacts(
        backtest_dir=backtest_dir,
        predictions_path=predictions_path,
        signals_path=signals_path,
        calendar=calendar,
        benchmark=benchmark,
        periods_per_year=periods_per_year,
    )
    if (
        report_metadata is not None
        and report_metadata.calendar is not None
        and report_metadata.calendar != profile.resolved_calendar
    ):
        raise ValueError("report metadata calendar conflicts with the resolved analysis calendar")
    effective_metadata = _build_report_metadata_from_result(
        profile.result,
        profile,
        benchmark_name,
    )
    effective_metadata = _build_report_metadata_from_artifacts(
        Path(backtest_dir),
        profile.strategy_metadata,
    ).merged_with(effective_metadata)
    if report_metadata is not None:
        effective_metadata = report_metadata.merged_with(effective_metadata)
    effective_metadata = replace(effective_metadata, calendar=profile.resolved_calendar)

    html = generate_backtest_tearsheet(
        profile=profile,
        template=template,
        theme=theme,
        benchmark_returns=profile.benchmark,
        benchmark_name=benchmark_name,
        report_metadata=effective_metadata,
        output_path=output_path,
        periods_per_year=periods_per_year,
    )
    return html


def _load_artifact_spec(backtest_dir: Path) -> dict[str, Any]:
    spec_path = backtest_dir / "spec.json"
    if not spec_path.exists():
        return {}
    return json.loads(spec_path.read_text(encoding="utf-8"))


def _load_artifact_config(spec: dict[str, Any]) -> BacktestConfig | None:
    config_data = spec.get("backtest_config")
    if not isinstance(config_data, dict):
        return None
    try:
        return BacktestConfig.from_dict(config_data)
    except Exception as exc:
        import warnings

        warnings.warn(
            f"BacktestConfig parsing failed: {exc}. "
            "Initial capital, calendar, and trading hours will use defaults.",
            stacklevel=2,
        )
        return None


def _default_signals_artifact_path(backtest_dir: Path) -> Path | None:
    weights_path = backtest_dir / "weights.parquet"
    return weights_path if weights_path.exists() else None


def _read_optional_frame(weights_path: Path | None) -> pl.DataFrame:
    if weights_path is None or not weights_path.exists():
        return pl.DataFrame()
    return pl.read_parquet(weights_path)


def _resolve_prediction_artifact_path(backtest_dir: Path, spec: dict[str, Any]) -> Path | None:
    prediction_hash = spec.get("backtest_config", {}).get("metadata", {}).get("prediction_hash")
    run_log_dir = backtest_dir.parent.parent if backtest_dir.parent.name == "backtest" else None
    if prediction_hash and run_log_dir is not None:
        candidate = run_log_dir / "predictions" / prediction_hash / "predictions.parquet"
        if candidate.exists():
            return candidate

    registry_path = run_log_dir / "registry.db" if run_log_dir is not None else None
    if registry_path is not None and registry_path.exists():
        try:
            with sqlite3.connect(registry_path) as conn:
                row = conn.execute(
                    "SELECT prediction_hash FROM backtest_runs WHERE backtest_hash = ?",
                    (backtest_dir.name,),
                ).fetchone()
            if row and row[0] and run_log_dir is not None:
                candidate = run_log_dir / "predictions" / row[0] / "predictions.parquet"
                if candidate.exists():
                    return candidate
        except sqlite3.Error as exc:
            import warnings

            warnings.warn(
                f"Registry lookup for prediction_hash failed: {exc}. "
                "Predictions may be unavailable.",
                stacklevel=2,
            )
            return None
    return None


def _trades_from_dataframe(trades_df: pl.DataFrame) -> list[Trade]:
    trades: list[Trade] = []
    for row in trades_df.to_dicts():
        trades.append(
            Trade(
                symbol=str(row["symbol"]),
                entry_time=_to_datetime(row["entry_time"]),
                exit_time=_to_datetime(row["exit_time"]),
                entry_price=float(row["entry_price"]),
                exit_price=float(row["exit_price"]),
                quantity=float(row["quantity"]),
                pnl=float(row["pnl"]),
                pnl_percent=float(row["pnl_percent"]),
                bars_held=int(row["bars_held"]),
                fees=float(row.get("fees", 0.0) or 0.0),
                exit_slippage=float(row.get("exit_slippage", 0.0) or 0.0),
                exit_reason=str(row.get("exit_reason", "signal") or "signal"),
                status=str(row.get("status", "closed") or "closed"),
                mfe=float(row.get("mfe", 0.0) or 0.0),
                mae=float(row.get("mae", 0.0) or 0.0),
                entry_slippage=float(row.get("entry_slippage", 0.0) or 0.0),
                multiplier=float(row.get("multiplier", 1.0) or 1.0),
                entry_quote_mid_price=_optional_float(row.get("entry_quote_mid_price")),
                entry_bid_price=_optional_float(row.get("entry_bid_price")),
                entry_ask_price=_optional_float(row.get("entry_ask_price")),
                entry_spread=_optional_float(row.get("entry_spread")),
                entry_available_size=_optional_float(row.get("entry_available_size")),
                exit_quote_mid_price=_optional_float(row.get("exit_quote_mid_price")),
                exit_bid_price=_optional_float(row.get("exit_bid_price")),
                exit_ask_price=_optional_float(row.get("exit_ask_price")),
                exit_spread=_optional_float(row.get("exit_spread")),
                exit_available_size=_optional_float(row.get("exit_available_size")),
            )
        )
    return trades


def _equity_curve_from_parquet(path: Path) -> list[tuple[datetime, float]]:
    """Load equity curve from a real equity.parquet artifact."""
    df = pl.read_parquet(path)
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    eq_col = "equity" if "equity" in df.columns else df.columns[1]
    return [
        (_to_datetime(row[ts_col]), float(row[eq_col]))
        for row in df.select([ts_col, eq_col]).iter_rows(named=True)
    ]


def _portfolio_state_from_parquet(
    path: Path,
) -> list[tuple[datetime, float, float, float, float, int]]:
    """Load portfolio state from a real portfolio_state.parquet artifact."""
    df = pl.read_parquet(path)
    rows: list[tuple[datetime, float, float, float, float, int]] = []
    for row in df.iter_rows(named=True):
        rows.append(
            (
                _to_datetime(row["timestamp"]),
                float(row.get("equity", 0.0) or 0.0),
                float(row.get("cash", 0.0) or 0.0),
                float(row.get("gross_exposure", 0.0) or 0.0),
                float(row.get("net_exposure", 0.0) or 0.0),
                int(row.get("open_positions", 0) or 0),
            )
        )
    return rows


def _fills_from_frame(df: pl.DataFrame) -> list[Fill]:
    fills: list[Fill] = []
    for row in df.iter_rows(named=True):
        side_val = row.get("side", "buy")
        side = OrderSide.BUY if side_val == "buy" else OrderSide.SELL
        fills.append(
            Fill(
                order_id=str(row.get("order_id", "")),
                multiplier=_optional_float(row.get("multiplier")),
                asset=str(row.get("asset", row.get("symbol", ""))),
                side=side,
                quantity=float(row.get("quantity", 0.0) or 0.0),
                price=float(row.get("price", 0.0) or 0.0),
                timestamp=_to_datetime(row["timestamp"]),
                rebalance_id=row.get("rebalance_id"),
                commission=float(row.get("commission", 0.0) or 0.0),
                slippage=float(row.get("slippage", 0.0) or 0.0),
                order_type=str(row.get("order_type", "") or ""),
                limit_price=_optional_float(row.get("limit_price")),
                stop_price=_optional_float(row.get("stop_price")),
                price_source=str(row.get("price_source", "") or ""),
                reference_price=_optional_float(row.get("reference_price")),
                quote_mid_price=_optional_float(row.get("quote_mid_price")),
                bid_price=_optional_float(row.get("bid_price")),
                ask_price=_optional_float(row.get("ask_price")),
                spread=_optional_float(row.get("spread")),
                bid_size=_optional_float(row.get("bid_size")),
                ask_size=_optional_float(row.get("ask_size")),
                available_size=_optional_float(row.get("available_size")),
            )
        )
    return fills


def _equity_curve_from_daily_returns(
    daily_returns_df: pl.DataFrame,
    spec: dict[str, Any],
) -> list[tuple[datetime, float]]:
    if daily_returns_df.is_empty():
        return []
    timestamp_col = (
        "timestamp" if "timestamp" in daily_returns_df.columns else daily_returns_df.columns[0]
    )
    return_col = (
        "daily_return"
        if "daily_return" in daily_returns_df.columns
        else daily_returns_df.columns[1]
    )
    initial_cash = spec.get("backtest_config", {}).get("cash", {}).get("initial", 100_000.0)
    equity = float(initial_cash)
    curve: list[tuple[datetime, float]] = []
    for row in daily_returns_df.select([timestamp_col, return_col]).iter_rows(named=True):
        equity *= 1.0 + float(row[return_col] or 0.0)
        curve.append((_to_datetime(row[timestamp_col]), equity))
    return curve


def _load_weights_as_signal_surface_from_dataframe(weights_df: pl.DataFrame) -> pl.DataFrame:
    if weights_df.is_empty():
        return pl.DataFrame()
    rename_map: dict[str, str] = {}
    if "symbol" in weights_df.columns and "asset" not in weights_df.columns:
        rename_map["symbol"] = "asset"
    if "weight" in weights_df.columns:
        rename_map["weight"] = "signal_value"
    if rename_map:
        weights_df = weights_df.rename(rename_map)
    if "selected" not in weights_df.columns and "signal_value" in weights_df.columns:
        weights_df = weights_df.with_columns(
            (pl.col("signal_value").abs() > 1e-9).alias("selected")
        )
    return weights_df


def _normalize_surface_from_feed_spec(
    surface: pl.DataFrame,
    feed_spec: Any | None,
) -> pl.DataFrame:
    if surface.is_empty() or feed_spec is None:
        return surface

    rename_map: dict[str, str] = {}
    timestamp_col = getattr(feed_spec, "timestamp_col", None)
    if (
        isinstance(timestamp_col, str)
        and timestamp_col
        and timestamp_col != "timestamp"
        and timestamp_col in surface.columns
        and "timestamp" not in surface.columns
    ):
        rename_map[timestamp_col] = "timestamp"

    entity_col = _feed_entity_col(feed_spec)
    if (
        entity_col is not None
        and entity_col != "asset"
        and entity_col in surface.columns
        and "asset" not in surface.columns
    ):
        rename_map[entity_col] = "asset"

    return surface.rename(rename_map) if rename_map else surface


def _feed_entity_col(feed_spec: Any | None) -> str | None:
    if feed_spec is None:
        return None
    entity_col = getattr(feed_spec, "entity_col", None)
    if entity_col is None:
        return None
    if isinstance(entity_col, str):
        return entity_col
    entity_values = [str(value) for value in entity_col]
    if len(entity_values) != 1:
        return None
    return entity_values[0]


def _load_weights_as_signal_surface(weights_path: Path) -> pl.DataFrame:
    return _load_weights_as_signal_surface_from_dataframe(_read_optional_frame(weights_path))


def _infer_active_start_timestamp(
    *,
    daily_returns_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    weights_df: pl.DataFrame,
) -> datetime | None:
    candidates: list[datetime] = []

    returns_ts_col = _first_present_column(daily_returns_df, ("timestamp", "date"))
    returns_col = _first_present_column(daily_returns_df, ("daily_return", "return", "return_pct"))
    if returns_ts_col is not None and returns_col is not None and not daily_returns_df.is_empty():
        active_returns = daily_returns_df.filter(pl.col(returns_col).abs() > 1e-12)
        if not active_returns.is_empty():
            candidates.append(_to_datetime(active_returns[returns_ts_col].min()))

    if not trades_df.is_empty():
        trade_ts_col = _first_present_column(trades_df, ("entry_time", "timestamp"))
        if trade_ts_col is not None:
            candidates.append(_to_datetime(trades_df[trade_ts_col].min()))

    if not weights_df.is_empty():
        weight_ts_col = _first_present_column(weights_df, ("timestamp", "date"))
        weight_col = _first_present_column(weights_df, ("weight", "signal_value"))
        if weight_ts_col is not None and weight_col is not None:
            active_weights = weights_df.filter(pl.col(weight_col).abs() > 1e-9)
            if not active_weights.is_empty():
                candidates.append(_to_datetime(active_weights[weight_ts_col].min()))

    if len({value.tzinfo is None for value in candidates}) > 1:
        # Session/date labels and event instants have no common undeclared zone.
        # Retain observations rather than guessing a trimming boundary.
        return None
    return min(candidates) if candidates else None


def _trim_dataframe_from_timestamp(
    df: pl.DataFrame,
    *,
    timestamp_col: str | None,
    start: datetime,
) -> pl.DataFrame:
    if df.is_empty() or timestamp_col is None:
        return df
    if isinstance(df[timestamp_col].dtype, pl.String):
        df = df.with_columns(
            pl.coalesce(
                [
                    pl.col(timestamp_col).str.to_datetime(strict=False),
                    pl.col(timestamp_col).str.to_date(strict=False).cast(pl.Datetime),
                ]
            ).alias(timestamp_col)
        )
    dtype = df[timestamp_col].dtype
    if isinstance(dtype, pl.String):
        return df
    literal = _align_literal_for_series(start, dtype)
    return df.filter(pl.col(timestamp_col) >= pl.lit(literal, dtype=dtype))


def _align_literal_for_series(timestamp: datetime, dtype: pl.DataType) -> datetime | date:
    if isinstance(dtype, pl.Date):
        return timestamp.date()
    return timestamp.replace(tzinfo=None)


def _first_present_column(df: pl.DataFrame, candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def _build_strategy_metadata(
    spec: dict[str, Any],
    predictions_df: pl.DataFrame | None,
    backtest_dir: Path,
) -> dict[str, Any]:
    strategy_spec = spec.get("strategy", {})
    signal_spec = strategy_spec.get("signal", {})
    allocation_spec = strategy_spec.get("allocation", {})
    config_name = None
    if (
        predictions_df is not None
        and "config_name" in predictions_df.columns
        and predictions_df.height > 0
    ):
        config_name = predictions_df["config_name"][0]

    metadata = {
        "strategy_name": config_name or spec.get("preset_id") or backtest_dir.name,
        "strategy_type": "ml",
        "is_ml_strategy": True,
        "mapping_name": signal_spec.get("method"),
        "signal_type": "weight",
        "prediction_type": "score",
    }
    if allocation_spec.get("method"):
        metadata["allocation_method"] = allocation_spec["method"]
    if signal_spec.get("top_k") is not None:
        metadata["selection_description"] = f"top_k={signal_spec['top_k']}"
    return {key: value for key, value in metadata.items() if value is not None}


def _build_report_metadata_from_artifacts(
    backtest_dir: Path,
    strategy_metadata: dict[str, Any],
) -> BacktestReportMetadata:
    strategy_name = str(strategy_metadata.get("strategy_name") or backtest_dir.name)
    subtitle_parts = []
    if strategy_metadata.get("mapping_name"):
        subtitle_parts.append(str(strategy_metadata["mapping_name"]))
    if strategy_metadata.get("allocation_method"):
        subtitle_parts.append(str(strategy_metadata["allocation_method"]))
    return BacktestReportMetadata(
        strategy_name=strategy_name,
        subtitle=" | ".join(subtitle_parts),
        run_id=backtest_dir.name,
    )


def _to_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time())
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return parsed if isinstance(parsed, datetime) else datetime.combine(parsed, time())
    raise TypeError(f"Cannot coerce {value!r} to datetime")


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


__all__ = [
    "BacktestProfile",
    "analyze_backtest_result",
    "compute_metrics_from_result",
    "generate_tearsheet_from_result",
    "generate_tearsheet_from_run_artifacts",
    "portfolio_analysis_from_result",
    "profile_from_run_artifacts",
]
