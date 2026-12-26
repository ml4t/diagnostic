"""Inspect a run in a portable, offline backtest library."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
from ml4t.specs import UNSET_CALENDAR, CalendarUnset

if TYPE_CHECKING:
    from ml4t.backtest import BacktestResult

    from ml4t.diagnostic.evaluation.factor.data import FactorData
    from ml4t.diagnostic.evaluation.portfolio_analysis import PortfolioAnalysis
    from ml4t.diagnostic.integration.backtest_profile import BacktestProfile


def _observations(frame: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    date = next((key for key in ("timestamp", "date", "session_date") if key in frame), None)
    value = next(
        (
            key
            for key in ("net_return", "daily_return", "return", "return_pct", "returns")
            if key in frame
        ),
        None,
    )
    if not date or not value:
        raise ValueError("Supply a date or timestamp and a decimal return column")
    return frame[date], frame[value]


def _panel_coverage(panel: pd.DataFrame, dates: list[str]) -> tuple[dict[str, Any], str]:
    from ml4t.diagnostic.utils.legacy_time import get_forward_returns_columns

    if not isinstance(panel.index, pd.MultiIndex) or "date" not in panel.index.names:
        raise ValueError("Use a prepared date and asset panel")
    clock = panel.index.get_level_values("date")
    if not isinstance(clock, pd.DatetimeIndex) or clock.hasnans:
        raise ValueError("Signal dates require a nonmissing datetime index")
    labels = clock.unique()
    days = set(labels.strftime("%Y-%m-%d"))
    shared = len(days.intersection(d[:10] for d in dates))
    horizons = get_forward_returns_columns(panel.columns)
    coverage = {
        "observations": len(panel),
        "signal_days": len(days),
        "account_days_in_common": shared,
        "horizons": {key: int(panel[key].notna().sum()) for key in horizons},
    }
    if not shared:
        return (
            coverage,
            "No shared calendar dates with the supplied signal panel. Check sample and time zones. Signal charts omitted.",
        )
    details = ", ".join(f"{k} ({n} outcomes)" for k, n in coverage["horizons"].items())
    return coverage, (
        f"Signals use the full supplied panel of {len(panel):,} observations on {len(days):,} dates, "
        f"{shared:,} in common with the account by displayed calendar date. Horizons: {details}. "
        "These are factor outcomes, independent of account fills."
    )


def _extra_charts(
    profile: BacktestProfile | None,
    panel: pd.DataFrame | None,
    scale: int | None,
    record: dict[str, Any],
    captured: PortfolioAnalysis | None = None,
) -> dict[str, list[Any]]:
    charts = {}
    if panel is not None:
        from ml4t.diagnostic.compat.alphalens.tears import create_full_tear_sheet

        coverage, note = _panel_coverage(panel, record["dates"])
        record["signal_coverage"] = coverage
        if coverage["account_days_in_common"]:
            figures = create_full_tear_sheet(panel, return_fig=True, set_context=False)
            if figures:
                figures[0].update_layout(
                    meta={**(figures[0].layout.meta or {}), "workspace_note": note}
                )
                charts["Signals"] = figures
            else:
                record["notes"].append(
                    "No signal charts available. Check factor and horizon coverage."
                )
        else:
            record["notes"].append(note)
    if (
        profile is not None
        and scale is not None
        and getattr(profile.result, "holdings_sampling", None) == "bar"
        and getattr(profile.result, "holdings", None) is not None
        and profile.result.portfolio_state
        and profile.result.equity_curve
        and profile.returns_override is None
    ):
        from ml4t.diagnostic.integration import portfolio_analysis_from_result

        # Holdings remain on their own captured bar clock, including intraday snapshots.
        captured = portfolio_analysis_from_result(
            profile.result, calendar=None, periods_per_year=scale
        )
    if captured is not None and captured.has_positions:
        from ml4t.diagnostic.visualization.portfolio.holdings_plots import (
            _holdings_figures,
        )

        if captured.input_data and captured.input_data.metadata.get("complete_snapshots"):
            figures, _ = _holdings_figures(
                captured.compute_holdings_analysis(), "default", 360, None
            )
            charts["Holdings"] = list(figures.values())
        else:
            record["notes"].append("Supply complete position snapshots for holdings analysis.")
    if profile is None and captured is not None and captured.has_transactions:
        from ml4t.diagnostic.visualization.portfolio.transaction_plots import (
            _transaction_figures,
        )

        figures, _ = _transaction_figures(
            captured.compute_transaction_analysis(), "default", 360, None
        )
        charts["Transactions"] = list(figures.values())
    return charts


def _prepared_benchmark(profile: BacktestProfile, dates: pl.Series, notes: list[str]) -> Any:
    if profile.benchmark is not None:
        return profile.benchmark
    if getattr(profile.result, "benchmark", None) is None:
        return None
    # Backtest validates the physical period ends against the account clock.
    benchmark = profile.result.to_benchmark_dataframe()
    if len(benchmark) == len(dates) and profile.returns_override is None:
        return benchmark["benchmark_return"]
    notes.append(
        "Benchmark periods differ from the report clock. Supply benchmark returns aligned to the report dates."
    )
    return None


def _save(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _run_id(identity: str) -> str:
    return "run-" + hashlib.sha256(identity.encode()).hexdigest()[:24]


def _file_identity(path: Path, currency: str | None, title: str | None) -> str:
    unit = f"|{currency}" if currency is not None else ""
    return str(path.resolve()) + unit + "|" + (title or "")


def _producer_identity(run_key: str) -> str:
    if not run_key.strip():
        raise ValueError("Use a nonempty producer and run identifier")
    return "producer:" + run_key


def _source_identity(
    run_key: str | None, path: Path | None, currency: str | None, title: str | None
) -> str | None:
    if run_key is not None:
        return _producer_identity(run_key)
    return _file_identity(path, currency, title) if path is not None else None


def inspect_backtest(
    source: BacktestResult
    | PortfolioAnalysis
    | Path
    | str
    | pl.DataFrame
    | pd.DataFrame
    | pd.Series,
    *,
    output_dir: str | Path = "backtest-reports",
    title: str | None = None,
    run_key: str | None = None,
    pnl_currency: str | None = None,
    calendar: str | CalendarUnset | None = UNSET_CALENDAR,
    periods_per_year: int | None = None,
    benchmark: Any = None,
    benchmark_name: str = "Benchmark",
    predictions_path: str | Path | None = None,
    signals_path: str | Path | None = None,
    signal_panel: pd.DataFrame | None = None,
    factor_data: FactorData | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Write a standalone report, refresh index.html and return the report path.

    Pass a live result, export directory, research run, return parquet, dated
    pandas Series or a frame with timestamp/date and decimal return. Supply
    periods_per_year for non-daily returns. A missing component limits only
    dependent panels. An invalid present input remains an error.
    Set run_key to a stable producer/run/strategy identifier for a completed
    run so refreshes use the same entry even if the input path changes.

    For signed session amounts pass pnl_currency (for example "USD") and
    a frame or CSV/Parquet file with session and net columns. Optional gross,
    cost and boolean idle columns describe the same sessions. Use positions,
    orders and filled_orders for per-session counts. This mode never
    annualizes amounts or infers a return series.

    signal_panel accepts a prepared Alphalens panel. factor_data supplies
    benchmark factors on the exact return clock. Use metrics for a trial-cohort
    DSR or prepared holdings attribution. Keep output_dir private.
    """
    from ml4t.diagnostic.evaluation.portfolio_analysis import PortfolioAnalysis
    from ml4t.diagnostic.evaluation.portfolio_analysis.inputs import date_index
    from ml4t.diagnostic.evaluation.portfolio_analysis.metrics import _safe_cumprod
    from ml4t.diagnostic.visualization.backtest.library import publish_local
    from ml4t.diagnostic.visualization.backtest.tearsheet import (
        _build_portfolio_analysis,
        _compute_portfolio_summary_metrics,
        _data_notes,
        generate_backtest_tearsheet,
    )

    path = Path(source).expanduser() if isinstance(source, (str, Path)) else None
    identity = _source_identity(run_key, path, pnl_currency, title)
    if pnl_currency is not None:
        from ml4t.diagnostic.session_pnl import session_record
        from ml4t.diagnostic.visualization.backtest.session_report import session_report

        if (
            any(
                value is not None
                for value in (
                    periods_per_year,
                    benchmark,
                    signals_path,
                    predictions_path,
                    factor_data,
                    metrics,
                )
            )
            or calendar is not UNSET_CALENDAR
        ):
            raise ValueError(
                "Currency inspection accepts observed sessions only. Omit return options."
            )
        record = session_record(source, pnl_currency, path, title)
        record["notes"] = (
            [] if "cost" in record else ["Add gross or cost to investigate execution costs."]
        )
        charts = _extra_charts(None, signal_panel, None, record)
        if identity is None:
            identity = json.dumps(record, allow_nan=False, sort_keys=True)
        return publish_local(
            Path(output_dir).expanduser().resolve(),
            identity,
            session_report(record, charts),
            record,
        )
    if path is not None and path.is_file():
        source = pl.read_parquet(path)
    profile = None
    notes: list[str] = []
    dates = pl.Series("date", [], dtype=pl.Date)
    captured = None
    if isinstance(source, PortfolioAnalysis):
        captured = source
        inputs = captured.input_data
        if inputs is None:
            raise ValueError("Use PortfolioAnalysis.from_frames or supply dated returns")
        scale = inputs.metadata["periods_per_year"]
        if (
            periods_per_year is not None and periods_per_year != scale
        ) or calendar is not UNSET_CALENDAR:
            raise ValueError("Use the calendar and annualization captured by from_frames")
        if predictions_path is not None or signals_path is not None:
            raise ValueError("Signal and prediction files require a run directory")
        dates = captured.dates
        returns = pl.Series("return", captured.returns)
        equity = pl.DataFrame({"timestamp": dates})
        if benchmark is None and captured.has_benchmark:
            benchmark = pl.Series("benchmark_return", captured.benchmark)
        if inputs.metadata.get("risk_free_annual"):
            notes.append(
                "Report performance uses zero risk-free return. The captured analysis used a different rate."
            )
        label = "Captured account"
    elif isinstance(source, (pd.Series, pd.DataFrame, pl.DataFrame)):
        if isinstance(source, pd.Series):
            source = source.rename("return").rename_axis("date").reset_index()
        if isinstance(source, pd.DataFrame):
            if isinstance(source.index, pd.DatetimeIndex) and not {
                "timestamp",
                "date",
            }.intersection(source.columns):
                source = source.rename_axis("date").reset_index()
            source = pl.from_pandas(source)
        dates, returns = _observations(source)
        if benchmark is None and "benchmark_return" in source:
            benchmark = source["benchmark_return"]
        scale = 252 if periods_per_year is None else periods_per_year
        equity = pl.DataFrame({"timestamp": dates})
        notes.append(
            "Return observations only. Supply a run directory for trades, execution costs and exposure."
        )
        label = "Dated returns"
    else:
        from ml4t.diagnostic.integration import (
            analyze_backtest_result,
            profile_from_run_artifacts,
        )

        if path is not None:
            profile = profile_from_run_artifacts(
                path,
                calendar=calendar,
                periods_per_year=periods_per_year,
                benchmark=benchmark,
                predictions_path=predictions_path,
                signals_path=signals_path,
            )
        else:
            profile = analyze_backtest_result(
                source,
                calendar=calendar,
                periods_per_year=periods_per_year,
                benchmark=benchmark,
            )
        label = "Backtest result"
        scale = profile.periods_per_year
        returns = profile.daily_returns
        equity = profile.equity_df
        if len(returns):
            dates = _build_portfolio_analysis(
                returns, profile=profile, equity_curve=equity, periods_per_year=scale
            ).dates
            benchmark = _prepared_benchmark(profile, dates, notes)
    if path is not None:
        label = path.name
    if not len(returns) and profile is None:
        raise ValueError("Supply at least one dated return")
    if len(returns) and not dates.dtype.is_temporal():
        raise ValueError("Return observations need actual dates")
    if factor_data is not None and not date_index(dates).equals(
        date_index(factor_data.returns["timestamp"])
    ):
        raise ValueError("Factor dates must match the strategy return dates in order")
    if (
        path is not None
        and path.is_dir()
        and factor_data is None
        and (path / "factors.parquet").is_file()
    ):
        from ml4t.diagnostic.evaluation.factor.data import FactorData

        frame = pl.read_parquet(path / "factors.parquet")
        if len(returns) and date_index(dates).equals(date_index(frame["timestamp"])):
            factor_data = FactorData.from_dataframe(
                frame, rf_column="RF" if "RF" in frame else None
            )
        else:
            notes.append(
                "factors.parquet needs one row per strategy return date in the same order."
            )
    if benchmark is None and len(returns):
        notes.append("Add dated benchmark returns for relative performance.")
    if factor_data is None and len(returns):
        notes.append("Add aligned factor returns for factor attribution.")
    summary = _compute_portfolio_summary_metrics(returns, periods_per_year=scale)
    growth = _safe_cumprod(1 + returns.to_numpy()) - 1 if len(returns) else np.array([])
    record = {
        "title": title or label,
        "source": label,
        "dates": [d.isoformat() for d in dates],
        "growth": growth.tolist(),
        "returns": returns.to_list(),
        "notes": notes + (_data_notes(profile) if profile is not None else []),
        "periods_per_year": scale,
    }
    for key in ("total_return", "cagr", "sharpe_ratio", "max_drawdown"):
        value = summary.get(key)
        record[key] = value if value is not None and math.isfinite(value) else None

    prior_notes = len(record["notes"])
    charts = _extra_charts(profile, signal_panel, scale, record, captured)
    notes.extend(record["notes"][prior_notes:])
    html = generate_backtest_tearsheet(
        profile=profile,
        returns=returns if len(returns) else None,
        equity_curve=equity,
        metrics=dict(metrics or {}),
        title=title or label,
        template="full",
        periods_per_year=scale,
        benchmark_returns=benchmark,
        benchmark_name=benchmark_name,
        factor_data=factor_data,
        input_notes=tuple(notes),
        workspaces=charts,
    )
    if identity is None:
        identity = hashlib.sha256(
            returns.to_numpy().tobytes() + str(record["dates"]).encode()
        ).hexdigest()
    return publish_local(
        Path(output_dir).expanduser().resolve(),
        identity,
        html,
        record,
    )


def record_backtest_report(
    source: BacktestResult
    | PortfolioAnalysis
    | Path
    | str
    | pl.DataFrame
    | pd.DataFrame
    | pd.Series,
    *,
    run_key: str | None = None,
    output_dir: str | Path = "backtest-reports",
    **options: Any,
) -> dict[str, Any]:
    """Record a report outcome after the producer has committed its run.

    Supply the same run_key on refresh. A file input defaults to its path,
    currency and title. Rendering and output failures return a failed outcome
    so callers can flag it independently of the completed backtest.
    """
    from ml4t.diagnostic.report_delivery import _entry

    path = Path(source).expanduser() if isinstance(source, (str, Path)) else None
    identity = _source_identity(run_key, path, options.get("pnl_currency"), options.get("title"))
    if identity is None:
        raise ValueError("Supply run_key for a completed in-memory backtest")
    key = _run_id(identity)
    directory = Path(output_dir).expanduser().resolve()
    result: dict[str, Any] = {"run_id": key}
    try:
        report = inspect_backtest(source, run_key=run_key, output_dir=directory, **options)
        record = _entry(report)
        if record["run_id"] != key:
            raise ValueError("Inspection returned an unrelated run")
        result.update(
            status=record["status"],
            report=report.name,
            notes=record["notes"],
            html_sha256=record["html_sha256"],
        )
    except Exception as exc:
        result.update(status="failed", report=None, error=f"{type(exc).__name__}: {exc}")
    try:
        outcomes = directory / "outcomes"
        outcomes.mkdir(exist_ok=True, parents=True)
        _save(outcomes / (key + ".json"), json.dumps(result, allow_nan=False))
    except OSError as exc:
        result = {
            "run_id": key,
            "status": "failed",
            "report": None,
            "error": f"Cannot record outcome: {exc}",
        }
    return result


def report_coverage(
    run_keys: list[str], *, output_dir: str | Path = "backtest-reports"
) -> dict[str, dict[str, Any]]:
    """Reconcile the producer's completed run keys against the latest local outcomes."""
    from ml4t.diagnostic.report_delivery import _catalog_entries, _entry

    entries = None
    directory = Path(output_dir).expanduser().resolve()
    results = {}
    for run_key in run_keys:
        if run_key in results:
            raise ValueError("Duplicate producer run key")
        key = _run_id(_producer_identity(run_key))
        path = directory / "outcomes" / (key + ".json")
        try:
            if not path.is_file():
                results[run_key] = {"run_id": key, "status": "missing", "report": None}
                continue
            outcome = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(outcome, dict) or outcome.get("run_id") != key:
                raise ValueError("Inconsistent outcome identity")
            if outcome.get("status") != "failed":
                if outcome.get("report") != key + ".html":
                    raise ValueError("Inconsistent report path")
                if entries is None:
                    entries = _catalog_entries(directory)
                entry = _entry(directory / (key + ".html"), entries)
                if (
                    entry["status"] != outcome["status"]
                    or entry["html_sha256"] != outcome["html_sha256"]
                ):
                    raise ValueError("Report has changed since the last completed inspection")
            results[run_key] = outcome
        except (OSError, KeyError, ValueError) as exc:
            results[run_key] = {
                "run_id": key,
                "status": "failed",
                "report": None,
                "error": str(exc),
            }
    return results
