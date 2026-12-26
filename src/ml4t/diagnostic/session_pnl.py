"""Normalize an explicitly denominated ledger for retrospective inspection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ml4t.diagnostic.metrics.risk_adjusted import additive_drawdown


def _session_dates(frame: pl.DataFrame) -> pl.Series:
    clocks = set(frame.columns).intersection({"session", "date", "session_date", "timestamp"})
    if len(clocks) != 1 or frame.is_empty():
        raise ValueError("Provide one session date column and at least one observation")
    dates = frame[clocks.pop()]
    if dates.dtype == pl.String:
        dates = dates.str.to_date("%Y-%m-%d", strict=False)
    elif isinstance(dates.dtype, pl.Datetime) and dates.dtype.time_zone is None:
        if (dates == dates.dt.truncate("1d")).all():
            dates = dates.cast(pl.Date)
    if dates.dtype != pl.Date or dates.null_count():
        raise ValueError("Supply session dates as YYYY-MM-DD, without times or missing values")
    if not dates.is_sorted() or dates.is_duplicated().any():
        raise ValueError("Session dates must be strictly increasing")
    return dates


def _amount(frame: pl.DataFrame, key: str, idle: pl.Series) -> np.ndarray:
    column = frame[key]
    if not column.dtype.is_numeric() and column.null_count() != len(column):
        raise ValueError(f"Expected numeric {key} amounts")
    amounts = column.cast(pl.Float64).to_numpy()
    if np.any(idle.to_numpy() & np.isfinite(amounts) & (amounts != 0)):
        raise ValueError(f"Nonzero {key} on an idle session")
    amounts = np.where(idle.to_numpy() & column.is_null().to_numpy(), 0.0, amounts)
    if not np.isfinite(amounts).all():
        raise ValueError(f"Missing or non-finite {key} on a reported session")
    return amounts


def session_record(
    source: object, currency: str, path: Path | None, title: str | None
) -> dict[str, Any]:
    """Prepare an observed session path without inferring capital or a calendar."""
    if not re.fullmatch("[A-Z]{3}", currency):
        raise ValueError("Use a three-letter uppercase currency code such as USD")
    if path is not None:
        if not path.is_file():
            raise ValueError("Specify a session P&L CSV or Parquet file")
        try:
            source = (
                pl.read_csv(path, infer_schema_length=None)
                if path.suffix.lower() == ".csv"
                else pl.read_parquet(path)
            )
        except pl.exceptions.PolarsError as exc:
            raise ValueError(f"Cannot read session file {path.name}") from exc
    if isinstance(source, pd.DataFrame):
        source = pl.from_pandas(source, include_index=isinstance(source.index, pd.DatetimeIndex))
    if not isinstance(source, pl.DataFrame) or "net" not in source:
        raise ValueError("Provide a dated frame with net session P&L")
    dates = _session_dates(source)
    idle = source["idle"] if "idle" in source else pl.repeat(False, source.height, eager=True)
    if idle.dtype != pl.Boolean or idle.null_count():
        raise ValueError("idle must be true or false for every session")
    amounts = {key: _amount(source, key, idle) for key in ("net", "gross", "cost") if key in source}
    net = amounts["net"]
    if "gross" in amounts:
        implied = amounts["gross"] - net
        if "cost" in amounts and not np.allclose(implied, amounts["cost"], atol=1e-8, rtol=0):
            raise ValueError("Expected gross minus cost to equal net for every session")
        amounts.setdefault("cost", implied)
    drawdown, depth = additive_drawdown(net)
    label = path.name if path else "Session P&L"
    record: dict[str, Any] = {
        "currency": currency,
        "title": title or label,
        "source": label,
        "dates": dates.dt.to_string("%Y-%m-%d").to_list(),
        **{key: values.tolist() for key, values in amounts.items()},
        "cumulative_pnl": np.cumsum(net).tolist(),
        "drawdown": drawdown.tolist(),
        "max_drawdown": depth,
    }
    for key in ("positions", "orders", "filled_orders"):
        if key in source:
            counts = source[key]
            if (
                not counts.dtype.is_numeric()
                or counts.null_count()
                or not (counts.is_finite() & (counts >= 0) & (counts == counts.floor())).all()
            ):
                raise ValueError(f"Expected nonnegative integer counts for {key}")
            record[key] = counts.cast(pl.Int64).to_list()
    if (
        "filled_orders" in source
        and "orders" in source
        and (source["filled_orders"] > source["orders"]).any()
    ):
        raise ValueError("filled_orders cannot exceed orders")
    if "idle" in source:
        record["idle"] = idle.to_list()
    return record
