"""Unified backtest tearsheet generation.

The main entry point for generating comprehensive backtest reports.
Combines all visualization modules into a single, publication-quality
HTML document.

This is the primary interface users should use:
    from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

    html = generate_backtest_tearsheet(
        backtest_result,
        template="full",
        theme="default",
        output_path="report.html",
    )
"""

from __future__ import annotations

import html as html_mod
import json
import logging
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from ml4t.diagnostic.integration.report_metadata import BacktestReportMetadata
from ml4t.diagnostic.visualization._colors import COLORS, SERIES_COLORS

from .dashboard_model import (
    BacktestDashboardModel,
    BacktestSectionContent,
    BacktestWorkspaceContent,
    BacktestWorkspaceSpec,
)
from .presets import BacktestDashboardPreset, get_dashboard_preset
from .template_system import (
    HTML_TEMPLATE,
    TEARSHEET_CSS,
    TearsheetSection,
    TearsheetTemplate,
    get_template,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from ml4t.diagnostic.evaluation.factor.data import FactorData
    from ml4t.diagnostic.evaluation.trade_shap.models import TradeShapResult
    from ml4t.diagnostic.integration.backtest_profile import BacktestProfile


def _decode_bdata(obj: Any) -> Any:
    """Walk a Plotly JSON dict and decode bdata-encoded arrays to plain lists.

    Plotly.py 6.x encodes numpy arrays as base64 binary (``bdata``) in its
    JSON output.  This encoding requires Plotly.js >= 2.35 to decode, but
    the tearsheet CDN loads Plotly.js 2.27.  Converting bdata back to plain
    JSON arrays ensures compatibility with any Plotly.js version.
    """
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            import base64

            raw = base64.b64decode(obj["bdata"])
            arr = np.frombuffer(raw, dtype=np.dtype(obj["dtype"]))
            shape = obj.get("shape")
            if shape:
                if isinstance(shape, str):
                    dims = [int(s) for s in shape.split(",") if s.strip()]
                else:
                    dims = [int(s) for s in shape]
                if len(dims) > 1:
                    arr = arr.reshape(dims)
            return arr.tolist()
        return {k: _decode_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_bdata(v) for v in obj]
    return obj


def _figure_to_clean_html(fig: go.Figure, config: dict[str, Any] | None = None) -> str:
    """Serialize a Plotly figure to an HTML div with plain JSON data.

    Replaces ``fig.to_html()`` to avoid bdata encoding that older
    Plotly.js CDN builds cannot decode.
    """
    import uuid

    from plotly.utils import PlotlyJSONEncoder

    # Plain ndarray.tolist() turns datetime64[ns] axes into integer nanoseconds.
    fig_dict = _decode_bdata(fig.to_plotly_json())
    div_id = str(uuid.uuid4())
    cfg = json.dumps(config or {"responsive": True, "displayModeBar": False})
    data_json = json.dumps(fig_dict.get("data", []), cls=PlotlyJSONEncoder)
    layout_json = json.dumps(fig_dict.get("layout", {}), cls=PlotlyJSONEncoder)

    data_json = data_json.replace("<", r"\u003c")
    layout_json = layout_json.replace("<", r"\u003c")
    return (
        f'<div id="{div_id}"></div>'
        f"<script>"
        f'Plotly.newPlot("{div_id}",{data_json},{layout_json},{cfg})'
        f"</script>"
    )


def _normalize_profile_metrics(profile: BacktestProfile) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if not profile.equity_df.is_empty():
        metrics.update(profile.performance["metrics"])
        metrics.update(profile.drawdown["metrics"])
    if not profile.trades_df.is_empty():
        metrics.update(profile.edge["metrics"])
    if not profile.fills_df.is_empty():
        metrics.update(profile.activity["metrics"])
    if not profile.portfolio_state_df.is_empty():
        metrics.update(profile.occupancy["metrics"])
    if "num_trades" in metrics and "n_trades" not in metrics:
        metrics["n_trades"] = metrics["num_trades"]
    if "annualized_volatility" in metrics and "volatility" not in metrics:
        metrics["volatility"] = metrics["annualized_volatility"]
    if "total_implementation_cost" in metrics and "num_trades" in metrics:
        if "total_commission" not in metrics:
            metrics["total_commission"] = metrics.get("total_fees", 0.0)
        if "total_slippage" not in metrics:
            metrics["total_slippage"] = metrics.get("total_slippage", 0.0)
        metrics.setdefault(
            "gross_pnl",
            float(metrics.get("avg_trade", 0.0) * metrics.get("num_trades", 0))
            + float(metrics.get("total_commission", 0.0))
            + float(metrics.get("total_slippage", 0.0)),
        )
        metrics.setdefault(
            "total_pnl",
            float(metrics.get("avg_trade", 0.0) * metrics.get("num_trades", 0)),
        )
    return metrics


_STATISTICAL_SECTIONS = frozenset(
    {"validity_card", "confidence_intervals", "min_trl", "sharpe_bootstrap", "credibility_box"}
)

_WORKSPACE_SPECS: dict[str, BacktestWorkspaceSpec] = {
    "overview": BacktestWorkspaceSpec(
        id="overview",
        title="Overview",
        description="Core strategy summary and triage.",
    ),
    "performance": BacktestWorkspaceSpec(
        id="performance",
        title="Performance",
        description="Return quality, drawdowns, and attribution.",
    ),
    "trading": BacktestWorkspaceSpec(
        id="trading",
        title="Trading",
        description="Implementation, exposure, costs, and trade behavior.",
    ),
    "validation": BacktestWorkspaceSpec(
        id="validation",
        title="Validation",
        description="Credibility, statistical validity, and fragility checks.",
    ),
    "factors": BacktestWorkspaceSpec(
        id="factors",
        title="Factors",
        description="Factor exposure, attribution, and risk decomposition.",
    ),
    "ml": BacktestWorkspaceSpec(
        id="ml",
        title="ML",
        description="Prediction translation and model-error diagnostics.",
    ),
    "methodology": BacktestWorkspaceSpec(
        id="methodology",
        title="Methodology",
        description="Data sources, computation methods, and fallback documentation.",
    ),
}

_SECTION_WORKSPACE_MAP: dict[str, str] = {
    # Overview (per layout-spec.md)
    "executive_summary": "overview",
    "overview_snapshot": "overview",
    "metrics_sidebar": "overview",
    "credibility_box": "overview",
    "cost_summary_line": "overview",
    "top_contributors": "overview",
    "monthly_heatmap_overview": "overview",
    # Performance
    "equity_curve": "performance",
    "top_drawdowns_table": "performance",
    "drawdowns": "performance",
    "rolling_metrics": "performance",
    "annual_returns": "performance",
    "distribution": "performance",
    "stock_attribution": "performance",
    # Trading
    "activity_strip": "trading",
    "activity_overview": "trading",
    "occupancy_overview": "trading",
    "rebalance_timeline": "trading",
    "cost_waterfall": "trading",
    "cost_sensitivity": "trading",
    "execution_quality": "trading",
    "attribution_overview": "trading",
    "mfe_mae": "trading",
    "duration": "trading",
    "worst_trades_table": "trading",
    "trade_waterfall": "trading",
    "exit_reasons": "trading",
    # Validation
    "validity_card": "validation",
    "confidence_intervals": "validation",
    "min_trl": "validation",
    "sharpe_bootstrap": "validation",
    "drawdown_anatomy": "validation",
    # Factors
    "holdings_factor_exposures": "factors",
    "holdings_factor_attribution": "factors",
    "holdings_factor_coverage": "factors",
    "factor_exposure": "factors",
    "factor_legend": "factors",
    "factor_regression_table": "factors",
    "factor_attribution": "factors",
    "factor_risk": "factors",
    # ML
    "ml_summary_strip": "ml",
    "signal_diagnostics": "ml",
    "ic_time_series": "ml",
    "quintile_returns": "ml",
    "prediction_trade_alignment": "ml",
    "shap_worst_trades": "ml",
    "shap_errors": "ml",
    # Methodology
    "methodology_notes": "methodology",
}

_WORKSPACE_SECTION_ORDER: dict[str, tuple[str, ...]] = {
    "overview": (
        "executive_summary",
        "overview_snapshot",  # equity+DD chart (paired with sidebar)
        "metrics_sidebar",  # metrics sidebar (paired with snapshot)
        "credibility_box",  # credibility strip (paired with cost)
        "cost_summary_line",  # cost summary (paired with credibility)
        "top_contributors",  # contributors + detractors
        "monthly_heatmap_overview",
    ),
    "performance": (
        "equity_curve",
        "top_drawdowns_table",
        "drawdowns",  # underwater curve
        "rolling_metrics",
        "annual_returns",  # paired with distribution
        "distribution",
        "stock_attribution",  # per-symbol P&L table
    ),
    "trading": (
        "activity_strip",
        "activity_overview",
        "occupancy_overview",  # exposure timeline
        "rebalance_timeline",  # rebalance events bar chart
        "cost_waterfall",  # paired with cost_sensitivity
        "cost_sensitivity",
        "execution_quality",  # per-trade implementation shortfall
        "attribution_overview",
        "mfe_mae",  # paired with duration
        "duration",
        "worst_trades_table",
        "trade_waterfall",
        "exit_reasons",
    ),
    "validation": (
        "validity_card",
        "confidence_intervals",  # paired with min_trl
        "min_trl",
        "sharpe_bootstrap",  # bootstrap distribution
        "drawdown_anatomy",
    ),
    "factors": (
        "holdings_factor_exposures",
        "holdings_factor_attribution",
        "holdings_factor_coverage",
        "factor_exposure",
        "factor_legend",
        "factor_regression_table",
        "factor_attribution",
        "factor_risk",
    ),
    "ml": (
        "ml_summary_strip",
        "ic_time_series",
        "quintile_returns",
        "prediction_trade_alignment",
        "shap_worst_trades",
        "shap_errors",
    ),
    "methodology": ("methodology_notes",),
}

# Side-by-side pairs (50/50 split)
_PAIRED_SECTIONS: dict[str, str] = {
    "credibility_box": "cost_summary_line",  # Overview row 3
    "annual_returns": "distribution",  # Performance row 5
    "cost_waterfall": "cost_sensitivity",  # Trading row 3
    "mfe_mae": "duration",  # Trading row 5
    "confidence_intervals": "min_trl",  # Validation row 2
    "quintile_returns": "prediction_trade_alignment",  # ML row 2 (decile returns + scatter)
}

# Wide+narrow sidebar pairs (66/34 split)
_SIDEBAR_SECTIONS: dict[str, str] = {
    "overview_snapshot": "metrics_sidebar",  # Overview row 2
    "factor_exposure": "factor_legend",  # Factors row 1
}

_COLLAPSIBLE_SECTIONS: set[str] = {
    "drawdown_anatomy",
    "trade_waterfall",
    "shap_errors",
}

#: Sections that render a TradeShapResult; enabled whenever one is supplied.
_SHAP_SECTIONS: tuple[str, ...] = ("shap_worst_trades", "shap_errors")


def _enable_shap_sections(tmpl: TearsheetTemplate, shap_result: TradeShapResult | None) -> None:
    """Enable the template's SHAP sections when a Trade-SHAP result is supplied."""
    if shap_result is None:
        return
    for section in tmpl.sections:
        if section.name in _SHAP_SECTIONS:
            section.enabled = True


# Interpretive footnotes — brief guidance for complex charts
_SECTION_FOOTNOTES: dict[str, str] = {
    "attribution_overview": (
        "<strong>Reading:</strong> Bars rank signed cash P&amp;L. Shares divide by signed net "
        "P&amp;L and are unavailable when the denominator is zero. "
        "Scroll this panel horizontally on narrow screens."
    ),
    "rolling_metrics": (
        "<strong>Reading:</strong> Rolling windows smooth noise. "
        "A Sharpe consistently above the dashed zero line suggests persistent edge, "
        "not a single lucky period."
    ),
    "confidence_intervals": (
        "<strong>Reading:</strong> Wider intervals mean more uncertainty. "
        "If the CI for Sharpe includes zero, the strategy may not have a statistically "
        "significant edge."
    ),
    "sharpe_bootstrap": (
        "<strong>Reading:</strong> This histogram shows the distribution of Sharpe ratios "
        "from 5,000 block-bootstrap replications. The amber line marks the observed Sharpe. "
        "P(SR\u22640) is the probability the true Sharpe is zero or negative."
    ),
    "mfe_mae": (
        "<strong>Reading:</strong> Points near the diagonal captured most of their "
        "favorable excursion. Clusters far below suggest exits are too early; "
        "clusters far right suggest stops are too loose."
    ),
    "cost_sensitivity": (
        "<strong>Reading:</strong> Each point scales the commission and slippage the "
        "backtest paid. Zero is the return before costs; Current is the backtest as run. "
        "The breakeven point shows how much costs can rise before the Sharpe ratio "
        "reaches zero; a narrow margin suggests fragility to execution costs."
    ),
    "factor_attribution": (
        "<strong>Reading:</strong> Additive attribution: \u03b2 \u00d7 factor return. "
        "Alpha is the residual manager skill after accounting for factor exposures. "
        "Total may differ slightly from compound return."
    ),
    "factor_risk": (
        "<strong>Reading:</strong> Market risk typically dominates. "
        "A large idiosyncratic slice means the strategy has meaningful "
        "stock-specific bets beyond factor tilts."
    ),
    "signal_diagnostics": (
        "<strong>Reading:</strong> IC (Information Coefficient) measures rank correlation "
        "between predictions and outcomes. IC > 0.02 with t-stat > 2 suggests "
        "a meaningful signal."
    ),
    "ic_time_series": (
        "<strong>Reading:</strong> IC (Information Coefficient) measures rank correlation "
        "between predictions and outcomes. IC > 0.02 with t-stat > 2 suggests "
        "a meaningful signal."
    ),
    "quintile_returns": (
        "<strong>Reading:</strong> Bars should increase monotonically from D1 to D10. "
        "A strong signal means high-prediction assets outperform low-prediction assets. "
        "Returns are mean realized forward returns per prediction decile."
    ),
    "stock_attribution": (
        "<strong>Reading:</strong> Concentration risk: if top 3 symbols account for most P&amp;L, "
        "the strategy may be a few lucky bets rather than a diversified edge."
    ),
    "rebalance_timeline": (
        "<strong>Reading:</strong> Each bar is one rebalance event. "
        "Taller bars indicate more notional traded. Frequent small rebalances "
        "suggest a responsive strategy; infrequent large ones suggest periodic rebalancing."
    ),
    "execution_quality": (
        "<strong>Reading:</strong> Implementation shortfall measures total execution cost "
        "as a fraction of trade notional. Values near zero indicate efficient execution. "
        "A long right tail suggests occasional high-impact trades."
    ),
}


# Map sections to the data sources they depend on.
# If a source is reconstructed (not "artifact"), a provenance footnote is shown.
_SECTION_DATA_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    # Fills-dependent (costs, turnover, rebalancing)
    "activity_strip": ("fills",),
    "activity_overview": ("fills",),
    "rebalance_timeline": ("fills",),
    "cost_waterfall": ("fills",),
    "cost_sensitivity": ("fills",),
    "execution_quality": ("fills",),
    "attribution_overview": ("fills",),
    # Portfolio-state-dependent (exposure, occupancy)
    "occupancy_overview": ("portfolio_state",),
    # Equity-dependent (performance, drawdown)
    "overview_snapshot": ("equity",),
    "equity_curve": ("equity",),
    "drawdowns": ("equity",),
    "drawdown_anatomy": ("equity",),
}


def _build_provenance_warning(
    section_name: str,
    data_sources: dict[str, str],
) -> str:
    """Build an HTML warning if any dependency uses reconstructed data."""
    deps = _SECTION_DATA_DEPENDENCIES.get(section_name)
    if not deps or not data_sources:
        return ""
    warnings = []
    for dep in deps:
        source = data_sources.get(dep, "")
        if source and source != "artifact":
            warnings.append(source)
    if not warnings:
        return ""
    msg = "; ".join(warnings)
    return (
        f'<div class="section-provenance" style="font-size:11px;color:#94a3b8;'
        f'margin-top:4px;font-style:italic;">'
        f"\u26a0 Data source: {msg}</div>"
    )


def _section_workspace_name(section_name: str) -> str:
    return _SECTION_WORKSPACE_MAP.get(section_name, "validation")


def _profile_selected_metrics(
    profile: BacktestProfile,
    preset: BacktestDashboardPreset,
) -> list[str]:
    available = [metric for metric in preset.hero_metrics if metric in profile.summary]
    return available or list(preset.hero_metrics)


def _plotly_js_tag(include_plotlyjs: bool) -> str:
    if not include_plotlyjs:
        return ""
    from plotly.offline import get_plotlyjs

    return f"<script>{get_plotlyjs()}</script>"


def _resolve_report_metadata(
    report_metadata: BacktestReportMetadata | None,
    title: str | None,
    subtitle: str | None,
    benchmark_name: str,
) -> tuple[str, str, str, str]:
    resolved_title = (title if title is not None else None) or (
        report_metadata.resolve_title() if report_metadata is not None else ""
    )
    resolved_subtitle = (subtitle if subtitle is not None else None) or (
        report_metadata.resolve_subtitle() if report_metadata is not None else ""
    )
    resolved_benchmark = (
        report_metadata.resolve_benchmark_name(benchmark_name)
        if report_metadata is not None
        else benchmark_name
    )
    document_title = resolved_title or "Backtest Report"
    return document_title, resolved_title, resolved_subtitle, resolved_benchmark


def _resolve_periods_per_year(
    periods_per_year: int | None, profile: BacktestProfile | None = None
) -> int:
    value = periods_per_year
    if value is None:
        value = profile.periods_per_year if profile is not None else 252
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("periods_per_year must be a positive integer")
    return int(value)


def _with_annualization_metadata(html: str, periods_per_year: int) -> str:
    return html.replace(
        "</head>",
        f'<meta name="ml4t-periods-per-year" content="{periods_per_year}"></head>',
        1,
    )


def _enrich_benchmark_metrics(
    returns: pl.Series | np.ndarray,
    benchmark_returns: pl.Series | np.ndarray,
    metrics: dict[str, Any],
    periods_per_year: int = 252,
) -> None:
    """Compute benchmark-relative metrics: Alpha, Beta, Info Ratio, Tracking Error."""
    ret = returns if isinstance(returns, np.ndarray) else returns.to_numpy()
    bench = (
        benchmark_returns
        if isinstance(benchmark_returns, np.ndarray)
        else benchmark_returns.to_numpy()
    )
    if len(ret) < 60:
        return

    # Beta and Alpha (CAPM regression)
    cov_matrix = np.cov(ret, bench)
    bench_var = cov_matrix[1, 1]
    if bench_var > 0:
        beta = float(cov_matrix[0, 1] / bench_var)
        alpha = float((np.mean(ret) - beta * np.mean(bench)) * periods_per_year)
        metrics.setdefault("beta", beta)
        metrics.setdefault("alpha", alpha)

    # Tracking Error and Information Ratio
    excess = ret - bench
    te = float(np.std(excess, ddof=1) * np.sqrt(periods_per_year))
    if te > 0:
        ir = float(np.mean(excess) * periods_per_year / te)
        metrics.setdefault("tracking_error", te)
        metrics.setdefault("information_ratio", ir)

    # Capture ratio (up/down)
    up_mask = bench > 0
    down_mask = bench < 0
    if up_mask.sum() > 0:
        metrics.setdefault("up_capture", float(np.mean(ret[up_mask]) / np.mean(bench[up_mask])))
    if down_mask.sum() > 0:
        metrics.setdefault(
            "down_capture", float(np.mean(ret[down_mask]) / np.mean(bench[down_mask]))
        )


def _enrich_from_trades(trades: pl.DataFrame, metrics: dict[str, Any]) -> None:
    """Add trade-level summary stats to the metrics dict."""
    if trades.is_empty():
        return
    if "pnl" in trades.columns:
        pnl = trades["pnl"]
        metrics.setdefault("best_trade", float(pnl.max()))
        metrics.setdefault("worst_trade", float(pnl.min()))
        metrics.setdefault("avg_trade", float(pnl.mean()))
        winners = pnl.filter(pnl > 0)
        losers = pnl.filter(pnl <= 0)
        if winners.len() > 0 and losers.len() > 0:
            avg_win = float(winners.mean())
            avg_loss = abs(float(losers.mean()))
            if avg_loss > 0:
                metrics.setdefault("avg_win_loss_ratio", avg_win / avg_loss)
    if "bars_held" in trades.columns:
        metrics.setdefault("avg_bars_held", float(trades["bars_held"].mean()))
        metrics.setdefault("median_bars_held", float(trades["bars_held"].median()))
    if "pnl_percent" in trades.columns:
        pnl_pct = trades["pnl_percent"]
        metrics.setdefault("best_trade_pct", float(pnl_pct.max()))
        metrics.setdefault("worst_trade_pct", float(pnl_pct.min()))
    n_symbols = trades["symbol"].n_unique() if "symbol" in trades.columns else None
    if n_symbols is not None:
        metrics.setdefault("n_symbols", n_symbols)


def _compute_portfolio_summary_metrics(
    returns: pl.Series | np.ndarray | None,
    *,
    periods_per_year: int,
) -> dict[str, float]:
    if returns is None or len(returns) == 0:
        return {}

    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    series = returns if isinstance(returns, pl.Series) else pl.Series("returns", returns)
    summary = (
        PortfolioAnalysis(series, periods_per_year=periods_per_year)
        .compute_summary_stats()
        .to_dict()
    )

    metrics: dict[str, float] = {
        key: float(value)
        for key, value in summary.items()
        if value is not None and not np.isnan(float(value))
    }
    if "annual_return" in metrics:
        metrics.setdefault("cagr", metrics["annual_return"])
    if "annual_volatility" in metrics:
        metrics.setdefault("volatility", metrics["annual_volatility"])
    if "max_drawdown" in metrics:
        metrics["max_drawdown"] = abs(metrics["max_drawdown"])
    return metrics


def _find_first_column(df: pl.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def _format_timestamp_span(df: pl.DataFrame) -> str:
    timestamp_col = _find_first_column(df, ("timestamp", "date", "session_date"))
    if timestamp_col is None or df.is_empty():
        return "N/A"
    start = df[timestamp_col].min()
    end = df[timestamp_col].max()
    return f"{start} -> {end}"


def _format_optional_ratio(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return html_mod.escape(str(value))
    if np.isnan(numeric):
        return "N/A"
    return f"{numeric:.1%}"


def _render_report_shell(
    template: TearsheetTemplate,
    rendered_sections: list[tuple[TearsheetSection, str]],
    *,
    workspace_name: str | None = None,
) -> str:
    """Render sections as a flat vertical flow with optional side-by-side pairs."""
    parts: list[str] = []
    skip_next = False
    for i, (section, section_html) in enumerate(rendered_sections):
        if skip_next:
            skip_next = False
            continue

        # Check for wide+narrow sidebar pair (66/34 split)
        sidebar_partner = _SIDEBAR_SECTIONS.get(section.name)
        if sidebar_partner and i + 1 < len(rendered_sections):
            next_section, next_html = rendered_sections[i + 1]
            if next_section.name == sidebar_partner:
                parts.append(f'<div class="report-section-sidebar">{section_html}{next_html}</div>')
                skip_next = True
                continue

        # Check for 50/50 pair
        partner_name = _PAIRED_SECTIONS.get(section.name)
        if partner_name and i + 1 < len(rendered_sections):
            next_section, next_html = rendered_sections[i + 1]
            if next_section.name == partner_name:
                parts.append(f'<div class="report-section-pair">{section_html}{next_html}</div>')
                skip_next = True
                continue
        parts.append(section_html)
    return "\n".join(parts)


def _build_dashboard_model(
    template: TearsheetTemplate,
    preset: BacktestDashboardPreset,
    rendered_sections: list[tuple[TearsheetSection, str]],
) -> BacktestDashboardModel:
    """Build a typed dashboard model from rendered tearsheet sections."""
    workspaces = {
        workspace_name: BacktestWorkspaceContent(spec=_WORKSPACE_SPECS[workspace_name])
        for workspace_name in preset.workspace_order
    }

    for section, section_html in rendered_sections:
        workspace_name = _section_workspace_name(section.name)
        if workspace_name not in workspaces:
            continue
        workspaces[workspace_name].sections.append(
            BacktestSectionContent(section=section, html=section_html)
        )

    for workspace in workspaces.values():
        preferred_order = {
            section_name: idx
            for idx, section_name in enumerate(_WORKSPACE_SECTION_ORDER.get(workspace.spec.id, ()))
        }
        workspace.sections.sort(
            key=lambda item: (
                preferred_order.get(item.section.name, 10_000),
                item.section.priority,
                item.section.title,
            )
        )

    ordered = [workspaces[name] for name in preset.workspace_order if name in workspaces]
    return BacktestDashboardModel(workspaces=ordered)


def _render_dashboard_shell(
    template: TearsheetTemplate,
    dashboard: BacktestDashboardModel,
) -> str:
    """Render the tabbed dashboard shell for visible workspaces."""
    visible_workspaces = dashboard.visible_workspaces()
    if not visible_workspaces:
        return ""

    tab_buttons = []
    workspace_panels = []
    for index, workspace in enumerate(visible_workspaces):
        is_active = "true" if index == 0 else "false"
        active_class = " is-active" if index == 0 else ""
        tab_buttons.append(
            f'<button class="workspace-tab{active_class}" type="button"'
            f' data-target="{workspace.spec.id}"'
            f' aria-selected="{is_active}">'
            f"{html_mod.escape(workspace.spec.title)}</button>"
        )
        rendered = _render_report_shell(
            template,
            [(item.section, item.html) for item in workspace.sections],
            workspace_name=workspace.spec.id,
        )
        workspace_panels.append(
            f'<section id="workspace-{workspace.spec.id}"'
            f' class="workspace-panel{active_class}"'
            f' data-workspace="{workspace.spec.id}"'
            f' aria-hidden="{str(index != 0).lower()}">'
            f"{rendered}</section>"
        )

    return f"""
    <section class="workspace-shell">
        <nav class="workspace-tabs" aria-label="Backtest report workspaces">
            {"".join(tab_buttons)}
        </nav>
        <div class="workspace-panels">
            {"".join(workspace_panels)}
        </div>
    </section>
    """


def _record_tables(profile: BacktestProfile) -> str:
    """Keep partial observations usable even when valuations or prices are missing."""
    records = []
    if profile.unpriced_fills is not None:
        records.append(("Recorded fills", profile.unpriced_fills))
    if profile.has_signals:
        records.append(("Signals and weights", profile.signals_df))
    if profile.has_predictions:
        records.append(("Predictions", profile.predictions_df))
    if getattr(profile.result, "holdings", None) is not None:
        records.append(("Captured holdings", profile.result.to_holdings_dataframe()))
    parts = []
    for label, frame in records:
        if frame.is_empty():
            continue
        columns = "".join(f"<th>{html_mod.escape(name)}</th>" for name in frame.columns)
        rows = "".join(
            "<tr>" + "".join(f"<td>{html_mod.escape(str(v))}</td>" for v in row) + "</tr>"
            for row in frame.tail(20).iter_rows()
        )
        parts.append(
            f'<details style="overflow:auto"><summary>{label} ({len(frame):,} rows, last {min(20, len(frame))} shown)</summary><table class="metrics-table"><thead><tr>{columns}</tr></thead><tbody>{rows}</tbody></table></details>'
        )
    return "".join(parts)


def _data_notes(profile: BacktestProfile) -> list[str]:
    suggestions = []
    if profile.equity_df.is_empty():
        suggestions.append("daily_returns.parquet or equity.parquet for portfolio performance")
    if profile.trades_df.is_empty():
        suggestions.append("trades.parquet for closed-trade analysis")
    if profile.fills_df.is_empty() and profile.unpriced_fills is None:
        suggestions.append("fills.parquet for execution costs")
    if profile.portfolio_state_df.is_empty():
        suggestions.append("portfolio_state.parquet for exposure")
    if getattr(profile.result, "holdings", None) is None:
        suggestions.append("bar holdings capture for positions")
    if not profile.has_predictions:
        suggestions.append("predictions.parquet for signal diagnostics")
    elif profile.predictions_df.schema.get("timestamp") == pl.Date and profile.result.trades:
        suggestions.append("prediction timestamps including time of day for trade alignment")
    notes = [
        value
        for key, value in profile.data_sources.items()
        if key in {"manifest", "daily_pnl", "benchmark"}
        or value.startswith("Declared component")
        or "reconstructed" in value
        or value.startswith("Missing ")
    ]
    if profile.unpriced_fills is not None:
        notes.append(profile.data_sources["fills"])
    if suggestions:
        notes.append("More analysis is available with " + ", ".join(suggestions) + ".")
    return notes


def _data_notice(profile: BacktestProfile) -> str:
    return " ".join(html_mod.escape(note) for note in _data_notes(profile))


def generate_backtest_tearsheet(
    profile: BacktestProfile | None = None,
    trades: pl.DataFrame | None = None,
    returns: pl.Series | np.ndarray | None = None,
    equity_curve: pl.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    predictions: pl.DataFrame | None = None,
    output_path: str | Path | None = None,
    template: Literal["quant_trader", "hedge_fund", "risk_manager", "full"] = "full",
    theme: Literal["default", "dark", "print", "presentation"] = "default",
    title: str | None = None,
    subtitle: str | None = None,
    benchmark_returns: pl.Series | np.ndarray | None = None,
    benchmark_name: str = "Benchmark",
    report_metadata: BacktestReportMetadata | None = None,
    n_trials: int | None = None,
    shap_result: TradeShapResult | None = None,
    factor_data: FactorData | None = None,
    interactive: bool = True,
    include_plotlyjs: bool = True,
    *,
    periods_per_year: int | None = None,
    include_statistical: bool = True,
    workspaces: dict[str, list[go.Figure]] | None = None,
    input_notes: tuple[str, ...] = (),
) -> str:
    """Generate a comprehensive backtest tearsheet.

    This is the main entry point for creating publication-quality backtest
    reports. It combines all visualization modules into a single HTML document.

    Parameters
    ----------
    trades : pl.DataFrame, optional
        Trade records with columns like: symbol, entry_time, exit_time,
        pnl, gross_pnl, net_pnl, mfe, mae, exit_reason, duration, size
    returns : pl.Series or np.ndarray, optional
        Daily returns series for portfolio-level analysis
    equity_curve : pl.DataFrame, optional
        Equity curve with date and equity columns
    metrics : dict, optional
        Pre-computed metrics dict with keys like:
        - sharpe, cagr, max_drawdown, win_rate, profit_factor
        - dsr_probability, min_trl, etc. for statistical validity
        - gpd_tail_risk: a supplied GPDTailRiskResult from the same returns;
          displayed beneath the return-distribution chart without refitting
    output_path : str or Path, optional
        If provided, save HTML to this path
    template : {"quant_trader", "hedge_fund", "risk_manager", "full"}
        Template persona to use (determines which sections are shown)
    theme : {"default", "dark", "print", "presentation"}
        Visual theme for the charts
    title : str
        Report title
    subtitle : str
        Report subtitle (e.g., strategy name, date range)
    benchmark_returns : pl.Series or np.ndarray, optional
        Benchmark returns for comparison
    n_trials : int, optional
        Declared search count. A count alone cannot supply cross-trial
        dispersion. Without a precomputed metrics["dsr_probability"], values
        above one warn and automatic validation uses the single-strategy PSR.
    shap_result : TradeShapResult, optional
        Trade SHAP analysis result for error pattern visualization
    factor_data : FactorData, optional
        Factor data for factor exposure/attribution/risk sections.
        When provided, factor sections are automatically enabled.
    interactive : bool
        Whether charts should be interactive (vs static images)
    include_plotlyjs : bool
        Whether to include Plotly.js (set False if already loaded)
    periods_per_year : int, optional
        Positive annualization scale for every computed report metric. Defaults
        to the profile scale, or 252 for raw daily returns, never sample length.
        Precomputed metrics must use the same convention.
    include_statistical : bool, default True
        Compute and show statistical validation. False omits inference enrichment,
        validity/credibility, confidence intervals, track record and bootstrap
        panels and statistical hero KPIs. Descriptive drawdown analysis remains.

    Returns
    -------
    str
        HTML string of the complete tearsheet

    Examples
    --------
    >>> from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet
    >>>
    >>> # From trades DataFrame
    >>> html = generate_backtest_tearsheet(
    ...     trades=my_trades,
    ...     metrics={"sharpe": 1.5, "max_drawdown": -0.15},
    ...     template="quant_trader",
    ...     output_path="strategy_report.html",
    ... )
    >>>
    >>> # From returns series
    >>> html = generate_backtest_tearsheet(
    ...     returns=daily_returns,
    ...     template="risk_manager",
    ... )
    """
    from .html_tables import _supplied_holdings_attribution

    _supplied_holdings_attribution(metrics, returns)
    if metrics is not None and "gpd_tail_risk" in metrics:
        from .html_tables import _gpd_tail_fit

        _gpd_tail_fit(metrics)
    periods_per_year = _resolve_periods_per_year(periods_per_year, profile)
    if profile is not None:
        if periods_per_year != profile.periods_per_year:
            profile = replace(profile, annualization_factor=periods_per_year)
        trades = trades if trades is not None else profile.trades_df
        returns = returns if returns is not None else profile.daily_returns
        if not len(returns):
            returns = None
        equity_curve = equity_curve if equity_curve is not None else profile.equity_df
        if predictions is None and profile.has_predictions:
            predictions = profile.predictions_df
        metrics = dict(metrics or {})
        for key, value in _normalize_profile_metrics(profile).items():
            metrics.setdefault(key, value)

    supplied_holdings = _supplied_holdings_attribution(metrics, returns)
    if returns is not None and len(returns) > 0:
        analysis = _build_portfolio_analysis(
            returns,
            benchmark_returns=benchmark_returns,
            profile=profile,
            equity_curve=equity_curve,
            periods_per_year=periods_per_year,
        )
        benchmark_returns = analysis.benchmark
        if not isinstance(returns, (np.ndarray, pl.Series)):
            returns = analysis.returns
            if equity_curve is None and analysis.has_dates:
                equity_curve = pl.DataFrame({"timestamp": analysis.dates})

    if not interactive:
        warnings.warn(
            "interactive=False has no effect; all output is interactive Plotly HTML. "
            "This parameter will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Get template
    tmpl = get_template(template)
    preset = get_dashboard_preset(template)
    notice = _data_notice(profile) if profile is not None else ""
    notice += " " + " ".join(html_mod.escape(note) for note in input_notes)
    if notice.strip():
        notice = f'<details class="input-notice" style="margin:10px 0;padding:8px 14px;background:#edf6f9;color:#17354d;border-left:3px solid #007580"><summary style="cursor:pointer;font-weight:600">More analysis available with additional data</summary>{notice}</details>'
    if profile is not None and returns is None:
        include_statistical = False
    if (
        include_statistical
        and returns is not None
        and len(returns)
        and np.ptp(np.asarray(returns)) == 0
    ):
        include_statistical = False
        notice += '<p role="status">Sharpe inference unavailable for constant returns.</p>'
    if not include_statistical:
        preset = replace(
            preset,
            hero_metrics=tuple(
                k for k in preset.hero_metrics if k not in {"dsr_probability", "min_trl"}
            ),
        )
    if metrics is None:
        metrics = {}
    benchmark_metrics = _compute_portfolio_summary_metrics(
        benchmark_returns,
        periods_per_year=periods_per_year,
    )
    document_title, report_title, report_subtitle, resolved_benchmark_name = (
        _resolve_report_metadata(
            report_metadata,
            title,
            subtitle,
            benchmark_name,
        )
    )

    # Enrich metrics with portfolio-level stats from returns
    if returns is not None and metrics is not None:
        portfolio_stats = _compute_portfolio_summary_metrics(
            returns, periods_per_year=periods_per_year
        )
        if profile is not None:
            for key, value in portfolio_stats.items():
                if key in {"win_rate", "profit_factor"}:
                    continue
                metrics[key] = value
            for name in ("sortino", "calmar"):
                if name + "_ratio" in portfolio_stats:
                    metrics[name] = portfolio_stats[name + "_ratio"]
            if "sharpe_ratio" in portfolio_stats:
                metrics["sharpe"] = portfolio_stats["sharpe_ratio"]
        else:
            for key, value in portfolio_stats.items():
                metrics.setdefault(key, value)
        # Add common aliases
        if "sharpe_ratio" in metrics and "sharpe" not in metrics:
            metrics["sharpe"] = metrics["sharpe_ratio"]
        if "sharpe" in metrics and "sharpe_ratio" not in metrics:
            metrics["sharpe_ratio"] = metrics["sharpe"]

    # Enrich with benchmark-relative metrics
    if returns is not None and benchmark_returns is not None and metrics is not None:
        _enrich_benchmark_metrics(returns, benchmark_returns, metrics, periods_per_year)

    # Enrich with trade-level stats
    if trades is not None and metrics is not None:
        _enrich_from_trades(trades, metrics)

    # Auto-enable ML sections when predictions are provided
    if predictions is not None and not predictions.is_empty():
        for section in tmpl.sections:
            if section.name in (
                "ml_summary_strip",
                "ic_time_series",
                "quintile_returns",
                "prediction_trade_alignment",
            ):
                section.enabled = True

    _enable_shap_sections(tmpl, shap_result)

    # Auto-enable factor sections when factor_data is provided
    if supplied_holdings is not None:
        for section in tmpl.sections:
            if section.name.startswith("holdings_factor_"):
                section.enabled = True
    if factor_data is not None:
        for section in tmpl.sections:
            if section.name.startswith("factor_"):
                section.enabled = True

    # Generate sections HTML
    sections_html = _generate_sections(
        tmpl,
        preset=preset,
        profile=profile,
        trades=trades,
        returns=returns,
        equity_curve=equity_curve,
        metrics=metrics,
        predictions=predictions,
        benchmark_returns=benchmark_returns,
        benchmark_metrics=benchmark_metrics,
        benchmark_name=resolved_benchmark_name,
        n_trials=n_trials,
        shap_result=shap_result,
        factor_data=factor_data,
        report_metadata=report_metadata,
        theme=theme,
        interactive=interactive,
        periods_per_year=periods_per_year,
        include_statistical=include_statistical,
        workspaces=workspaces,
    )

    if returns is not None and len(returns) > 1 and analysis.has_dates:
        from .interactive_controls import linked_date_range

        dates = analysis.dates
        notice += linked_date_range(dates[0].isoformat()[:10], dates[-1].isoformat()[:10])
    if profile is not None:
        sections_html += _record_tables(profile)
    html = HTML_TEMPLATE.format(
        theme=theme if theme == "dark" else "light",
        document_title=html_mod.escape(document_title),
        title=html_mod.escape(report_title),
        subtitle=html_mod.escape(report_subtitle),
        timestamp=datetime.now().strftime("%Y-%m-%d"),
        css=TEARSHEET_CSS,
        plotly_js=_plotly_js_tag(include_plotlyjs),
        sections_html=notice + sections_html,
    )

    html = _with_annualization_metadata(html, periods_per_year)

    # Save if path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")

    return html


def _enrich_validation_metrics(
    metrics: dict[str, Any],
    returns: pl.Series | np.ndarray | None,
    n_trials: int | None,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Compute DSR, MinTRL, and confidence intervals from returns when absent."""
    if returns is None or len(returns) == 0:
        return metrics

    metrics["periods_per_year"] = periods_per_year
    has_dsr = "dsr_probability" in metrics
    has_min_trl = "min_trl" in metrics
    has_ci = any(k.endswith("_lower_95") for k in metrics)
    if has_dsr and has_min_trl and has_ci:
        return metrics

    ret_arr = returns if isinstance(returns, np.ndarray) else returns.to_numpy()
    n_obs = len(ret_arr)
    if metrics.get("n_periods") is None:
        metrics["n_periods"] = n_obs
    if metrics.get("n_observations") is None:
        metrics["n_observations"] = n_obs
    if n_obs < 5:
        metrics["validation_status"] = "insufficient_data"
        metrics["validation_message"] = (
            "At least 5 return observations are required for statistical validation"
        )
        return metrics

    # Compute DSR / PSR
    if not has_dsr:
        if n_trials is not None and n_trials > 1:
            warnings.warn(
                "n_trials alone does not supply cross-trial dispersion. "
                "Automatic return-only validation uses the single-strategy PSR; "
                "supply metrics['dsr_probability'] from "
                "deflated_sharpe_ratio(actual_trial_returns) for multi-trial DSR.",
                RuntimeWarning,
                stacklevel=2,
            )
        try:
            from ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio import (
                deflated_sharpe_ratio,
            )

            dsr_result = deflated_sharpe_ratio(ret_arr, periods_per_year=periods_per_year)
            metrics["single_strategy_psr"] = True
            metrics["dsr_probability"] = dsr_result.probability
            if metrics.get("sharpe") is None:
                metrics["sharpe"] = dsr_result.sharpe_ratio_annualized
            if dsr_result.expected_max_sharpe is not None:
                metrics["expected_max_sharpe"] = dsr_result.expected_max_sharpe
            if dsr_result.min_trl is not None:
                metrics["_dsr_min_trl"] = dsr_result.min_trl
        except Exception as exc:
            from ml4t.diagnostic.errors import ReportGenerationError

            raise ReportGenerationError(
                "Failed to compute DSR metrics for the tearsheet",
                context={"phase": "validation_metrics", "metric": "dsr"},
                cause=exc,
            ) from exc

    # Compute MinTRL (reuse DSR result if available, else compute separately)
    if not has_min_trl:
        try:
            dsr_min_trl = metrics.get("_dsr_min_trl")
            if dsr_min_trl is not None and dsr_min_trl != float("inf"):
                metrics["min_trl"] = dsr_min_trl
            else:
                from ml4t.diagnostic.evaluation.stats.minimum_track_record import compute_min_trl

                trl_result = compute_min_trl(ret_arr, periods_per_year=periods_per_year)
                if trl_result.min_trl != float("inf"):
                    metrics["min_trl"] = trl_result.min_trl
        except Exception as exc:
            from ml4t.diagnostic.errors import ReportGenerationError

            raise ReportGenerationError(
                "Failed to compute minimum track record length for the tearsheet",
                context={"phase": "validation_metrics", "metric": "min_trl"},
                cause=exc,
            ) from exc
        metrics.pop("_dsr_min_trl", None)

    # Compute normal-approximation intervals at the declared annualization scale.
    if not has_ci:
        try:
            sharpe = metrics.get("sharpe")
            cagr = metrics.get("cagr")
            max_dd = metrics.get("max_drawdown")
            if sharpe is not None:
                # Approximate 95% CI for Sharpe: SE ≈ sqrt((1 + sr²/2) / T)
                sharpe_period = float(sharpe) / np.sqrt(periods_per_year)
                se_sr = float(np.sqrt((1 + sharpe_period**2 / 2) / n_obs))
                se_annual = se_sr * np.sqrt(periods_per_year)
                metrics["sharpe_lower_95"] = float(sharpe) - 1.96 * se_annual
                metrics["sharpe_upper_95"] = float(sharpe) + 1.96 * se_annual
            if cagr is not None:
                vol = metrics.get(
                    "volatility", float(np.std(ret_arr, ddof=1) * np.sqrt(periods_per_year))
                )
                se_cagr = float(vol) / np.sqrt(n_obs / periods_per_year)
                metrics["cagr_lower_95"] = float(cagr) - 1.96 * se_cagr
                metrics["cagr_upper_95"] = float(cagr) + 1.96 * se_cagr
            if max_dd is not None:
                metrics["max_drawdown_lower_95"] = float(max_dd) * 1.5
                metrics["max_drawdown_upper_95"] = float(max_dd) * 0.5
        except Exception as exc:
            from ml4t.diagnostic.errors import ReportGenerationError

            raise ReportGenerationError(
                "Failed to compute confidence intervals for the tearsheet",
                context={"phase": "validation_metrics", "metric": "confidence_intervals"},
                cause=exc,
            ) from exc

    # Compute return statistics for Sharpe validity assessment
    try:
        from ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio import (
            compute_return_statistics,
        )

        # Returns tuple: (sharpe, skewness, kurtosis, autocorrelation, n_obs)
        _sr, skew, kurt, ac, _n = compute_return_statistics(ret_arr)
        metrics.setdefault("return_skewness", float(skew))
        metrics.setdefault("return_kurtosis", float(kurt))
        metrics.setdefault("return_autocorrelation", float(ac))
        # Sharpe SE with non-normality correction (Lo 2002 / Bailey & Lopez de Prado)
        sr = metrics.get("sharpe")
        if sr is not None:
            sr_f = float(sr) / np.sqrt(periods_per_year)
            from scipy.stats import norm

            se_corrected = float(
                np.sqrt(max(0, 1 - skew * sr_f + (kurt - 1) / 4 * sr_f**2) / n_obs)
            ) * np.sqrt(periods_per_year)
            metrics.setdefault("sharpe_se", se_corrected)
            if se_corrected > 0:
                z_stat = float(sr) / se_corrected
                p_value = float(2 * norm.sf(abs(z_stat)))
                metrics.setdefault("sharpe_pvalue", p_value)
    except Exception as exc:
        from ml4t.diagnostic.errors import ReportGenerationError

        raise ReportGenerationError(
            "Failed to compute return statistics for the tearsheet",
            context={"phase": "validation_metrics", "metric": "return_statistics"},
            cause=exc,
        ) from exc

    return metrics


def _generate_sections(
    template: TearsheetTemplate,
    preset: BacktestDashboardPreset,
    profile: BacktestProfile | None = None,
    trades: pl.DataFrame | None = None,
    returns: pl.Series | np.ndarray | None = None,
    equity_curve: pl.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    predictions: pl.DataFrame | None = None,
    benchmark_returns: pl.Series | np.ndarray | None = None,
    benchmark_metrics: dict[str, float] | None = None,
    benchmark_name: str = "Benchmark",
    n_trials: int | None = None,
    shap_result: TradeShapResult | None = None,
    factor_data: FactorData | None = None,
    report_metadata: BacktestReportMetadata | None = None,
    theme: str = "default",
    interactive: bool = True,
    periods_per_year: int = 252,
    include_statistical: bool = True,
    workspaces: dict[str, list[go.Figure]] | None = None,
) -> str:
    """Generate HTML for all enabled sections."""
    # Enrich metrics with computed validation stats when absent
    if metrics is not None and include_statistical:
        metrics = _enrich_validation_metrics(metrics, returns, n_trials, periods_per_year)

    # Pre-build FactorAnalysis to cache models across factor sections
    factor_analysis = None
    if factor_data is not None and returns is not None:
        from ml4t.diagnostic.evaluation.factor.analysis import FactorAnalysis

        ret_arr = returns if isinstance(returns, np.ndarray) else returns.to_numpy()
        factor_analysis = FactorAnalysis(ret_arr, factor_data, periods_per_year=periods_per_year)

    rendered_sections: list[tuple[TearsheetSection, str]] = []

    for section in template.get_enabled_sections():
        if not include_statistical and section.name in _STATISTICAL_SECTIONS:
            continue
        if profile is not None:
            if _section_workspace_name(section.name) == "trading" and not (
                profile.result.trades or profile.result.fills or profile.result.portfolio_state
            ):
                continue
            if returns is None and section.name in {
                "overview_snapshot",
                "executive_summary",
                "metrics_sidebar",
                "drawdown_anatomy",
                "equity_curve",
                "cost_sensitivity",
                "drawdowns",
                "rolling_metrics",
            }:
                continue
            if profile.fills_df.is_empty() and section.name in {
                "activity_strip",
                "activity_overview",
                "rebalance_timeline",
                "cost_waterfall",
                "cost_summary_line",
                "cost_sensitivity",
            }:
                continue
            if (
                profile.portfolio_state_df.is_empty()
                and profile.trades_df.is_empty()
                and section.name == "occupancy_overview"
            ):
                continue
        section_html = _generate_section(
            section,
            preset=preset,
            profile=profile,
            trades=trades,
            returns=returns,
            equity_curve=equity_curve,
            metrics=metrics,
            predictions=predictions,
            benchmark_returns=benchmark_returns,
            benchmark_metrics=benchmark_metrics,
            benchmark_name=benchmark_name,
            n_trials=n_trials,
            shap_result=shap_result,
            factor_data=factor_data,
            factor_analysis=factor_analysis,
            report_metadata=report_metadata,
            theme=theme,
            interactive=interactive,
            periods_per_year=periods_per_year,
            include_statistical=include_statistical,
        )
        if section_html:
            rendered_sections.append((section, section_html))

    dashboard = _build_dashboard_model(template, preset, rendered_sections)
    _add_workspaces(dashboard, workspaces)
    return _render_dashboard_shell(template, dashboard)


def _add_workspaces(
    dashboard: BacktestDashboardModel, workspaces: dict[str, list[go.Figure]] | None
) -> None:
    for i, (name, figures) in enumerate((workspaces or {}).items()):
        workspace = BacktestWorkspaceContent(BacktestWorkspaceSpec(f"analysis-{i}", name))
        for j, figure in enumerate(figures):
            section = TearsheetSection(f"analysis-{i}-{j}", name)
            chart = _figure_to_clean_html(figure)
            meta = figure.layout.meta
            note = meta.get("workspace_note") if isinstance(meta, dict) else None
            caption = (
                f'<p class="workspace-note">{html_mod.escape(note)}</p>'
                if isinstance(note, str)
                else ""
            )
            workspace.sections.append(
                BacktestSectionContent(
                    section, f'{caption}<div class="chart-container">{chart}</div>'
                )
            )
        dashboard.workspaces.append(workspace)


def _generate_section(
    section: TearsheetSection | str,
    preset: BacktestDashboardPreset | None = None,
    section_title: str | None = None,
    profile: BacktestProfile | None = None,
    trades: pl.DataFrame | None = None,
    returns: pl.Series | np.ndarray | None = None,
    equity_curve: pl.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    predictions: pl.DataFrame | None = None,
    benchmark_returns: pl.Series | np.ndarray | None = None,
    benchmark_metrics: dict[str, float] | None = None,
    benchmark_name: str = "Benchmark",
    n_trials: int | None = None,
    shap_result: TradeShapResult | None = None,
    factor_data: FactorData | None = None,
    factor_analysis: Any | None = None,
    report_metadata: BacktestReportMetadata | None = None,
    theme: str = "default",
    interactive: bool = True,
    periods_per_year: int = 252,
    include_statistical: bool = True,
) -> str | None:
    """Generate HTML for a single section."""
    preset = preset or get_dashboard_preset("full")
    if isinstance(section, TearsheetSection):
        section_name = section.name
        section_title = section.title
    else:
        section_name = section
        section_title = section_title or section.replace("_", " ").title()
    try:
        content = _create_section_figure(
            section_name,
            preset=preset,
            profile=profile,
            trades=trades,
            returns=returns,
            equity_curve=equity_curve,
            metrics=metrics,
            predictions=predictions,
            benchmark_returns=benchmark_returns,
            benchmark_metrics=benchmark_metrics,
            benchmark_name=benchmark_name,
            n_trials=n_trials,
            shap_result=shap_result,
            factor_data=factor_data,
            factor_analysis=factor_analysis,
            report_metadata=report_metadata,
            theme=theme,
            periods_per_year=periods_per_year,
            include_statistical=include_statistical,
        )

        if (
            content is None
            or (isinstance(content, str) and not content.strip())
            or (
                not isinstance(content, str) and not content.data and not content.layout.annotations
            )
        ):
            return None

        if isinstance(content, str):
            body_html = content
        else:
            # Strip chart-level title — the section <h3> already provides the heading.
            # This avoids "Cost Sensitivity" section title + "Cost Sensitivity Analysis" chart title.
            # Subplot titles (e.g. "Rolling Return (252d)") are preserved — only the top-level title is cleared.
            content.update_layout(title=None, autosize=True, width=None)
            content.update_yaxes(selector={"tickformat": ".0%"}, tickformat=".3~%")
            if not section_name.startswith("holdings_factor_"):
                content.update_layout(margin={"t": 20, "l": 48, "r": 24, "b": 40})
            body_html = '<div class="chart-container">' + _figure_to_clean_html(content) + "</div>"
        if section_name == "distribution" and metrics is not None:
            from .html_tables import _gpd_tail_fit, create_gpd_tail_summary_html

            fit = _gpd_tail_fit(metrics)
            if fit is not None:
                body_html += create_gpd_tail_summary_html(fit)
        if section_name == "occupancy_overview" and profile is not None:
            coverage = profile.occupancy["coverage"]
            status = html_mod.escape(coverage["status"])
            body_html = (
                f'<p data-exposure-normalization="{status}">Exposure normalization: '
                f"{coverage['n_normalized_observations']} of "
                f"{coverage['n_observations']} snapshots. "
                "Ratios require finite positive equity and finite exposures. "
                "Averages and maxima use defined ratios only; gaps are not zero exposure.</p>"
                + body_html
            )
        elif section_name == "activity_strip" and profile is not None:
            coverage = profile.activity["coverage"]
            status = html_mod.escape(coverage["status"])
            body_html = (
                f'<p data-activity-normalization="{status}">Activity normalization: '
                f"{coverage['n_normalized_observations']} of "
                f"{coverage['n_observations']} observations; "
                f"{coverage['n_normalized_active_observations']} of "
                f"{coverage['n_active_observations']} active observations. "
                "Ratios require finite positive equity. Turnover averages use defined active "
                "observations only; gaps are not zero turnover. Raw fill totals are retained.</p>"
                + body_html
            )
        # Collapsible deep-dive sections
        if section_name in _COLLAPSIBLE_SECTIONS:
            return (
                f'<details class="section-detail" data-section="{section_name}">'
                f'<summary class="section-detail-summary">'
                f"{html_mod.escape(section_title)}</summary>"
                f'<div class="report-section">{body_html}</div>'
                f"</details>"
            )

        # Hide title for hero sections (KPI strip, snapshot) that are self-titled
        hide_title = section_name in {
            "executive_summary",
            "overview_snapshot",
            "metrics_sidebar",
            "credibility_box",
            "top_contributors",
            "cost_summary_line",
            "validity_card",
            "activity_strip",
            "ml_summary_strip",
            "factor_legend",
        }
        title_html = (
            "" if hide_title else f'<h3 class="section-title">{html_mod.escape(section_title)}</h3>'
        )

        footnote = _SECTION_FOOTNOTES.get(section_name, "")
        footnote_html = f'<div class="section-footnote">{footnote}</div>' if footnote else ""

        # Data-provenance warnings for sections using reconstructed data
        data_sources = profile.data_sources if profile is not None else {}
        provenance_html = _build_provenance_warning(section_name, data_sources)

        return (
            f'<div class="report-section" data-section="{section_name}">'
            f"{title_html}{body_html}{footnote_html}{provenance_html}</div>"
        )

    except Exception as exc:
        from ml4t.diagnostic.errors import ReportGenerationError

        raise ReportGenerationError(
            "Failed to render tearsheet section",
            context={"section": section_name},
            cause=exc,
        ) from exc


def _build_portfolio_analysis(
    returns: pl.Series | np.ndarray,
    *,
    benchmark_returns: pl.Series | np.ndarray | None = None,
    profile: BacktestProfile | None = None,
    equity_curve: pl.DataFrame | None = None,
    periods_per_year: int = 252,
) -> Any:
    """Build a PortfolioAnalysis instance with date and benchmark resolution."""
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    ret_series = returns
    analysis_dates = None
    if (
        profile is not None
        and profile.resolved_calendar is not None
        and profile.returns_override is None
    ):
        try:
            daily_frame = profile.result.to_daily_pnl(
                session_aligned=profile.result._auto_session_aligned(profile.resolved_calendar)
            )
            date_col = "session_date" if "session_date" in daily_frame.columns else "date"
            if date_col in daily_frame.columns and daily_frame.height == len(ret_series):
                analysis_dates = daily_frame[date_col]
        except Exception:
            logger.warning(
                "Could not resolve portfolio dates from the backtest profile; "
                "using the equity-curve fallback",
                exc_info=True,
            )

    if analysis_dates is None and equity_curve is not None and not equity_curve.is_empty():
        for _dc in ("timestamp", "date", "session_date"):
            if _dc in equity_curve.columns and equity_curve.height == len(ret_series):
                analysis_dates = equity_curve[_dc]
                break
    if analysis_dates is None and profile is not None:
        profile_equity = profile.equity_df
        if not profile_equity.is_empty() and profile_equity.height == len(ret_series):
            for _dc in ("timestamp", "date", "session_date"):
                if _dc in profile_equity.columns:
                    analysis_dates = profile_equity[_dc]
                    break

    return PortfolioAnalysis(
        ret_series,
        benchmark=benchmark_returns,
        dates=analysis_dates,
        periods_per_year=periods_per_year,
    )


# ---------------------------------------------------------------------------
# Section Registry
# ---------------------------------------------------------------------------
#
# Each renderer receives a SectionContext and returns Figure | str | None.
# Lazy imports are preserved inside each renderer body.
# Unknown or data-missing sections return None (graceful degradation).
# ---------------------------------------------------------------------------

# Chart height grammar — three tiers for consistent visual rhythm.
CHART_HEIGHT_FULL = 400
CHART_HEIGHT_STANDARD = 280
CHART_HEIGHT_COMPACT = 180


class _SectionContext:
    """Immutable context bag passed to every section renderer."""

    __slots__ = (
        "preset",
        "profile",
        "trades",
        "returns",
        "equity_curve",
        "metrics",
        "predictions",
        "benchmark_returns",
        "benchmark_metrics",
        "benchmark_name",
        "n_trials",
        "shap_result",
        "factor_data",
        "factor_analysis",
        "theme",
        "data_sources",
        "report_metadata",
        "periods_per_year",
        "include_statistical",
    )

    def __init__(
        self,
        *,
        preset: BacktestDashboardPreset,
        profile: BacktestProfile | None,
        trades: pl.DataFrame | None,
        returns: pl.Series | np.ndarray | None,
        equity_curve: pl.DataFrame | None,
        metrics: dict[str, Any],
        benchmark_returns: pl.Series | np.ndarray | None,
        benchmark_metrics: dict[str, float] | None,
        benchmark_name: str,
        n_trials: int | None,
        predictions: pl.DataFrame | None,
        shap_result: TradeShapResult | None,
        factor_data: FactorData | None,
        factor_analysis: Any | None,
        report_metadata: BacktestReportMetadata | None,
        theme: str,
        data_sources: dict[str, str] | None = None,
        periods_per_year: int = 252,
        include_statistical: bool = True,
    ):
        self.preset = preset
        self.include_statistical = include_statistical
        self.profile = profile
        self.trades = trades
        self.returns = returns
        self.equity_curve = equity_curve
        self.metrics = metrics
        self.predictions = predictions
        self.benchmark_returns = benchmark_returns
        self.benchmark_metrics = benchmark_metrics
        self.benchmark_name = benchmark_name
        self.n_trials = n_trials
        self.shap_result = shap_result
        self.factor_data = factor_data
        self.factor_analysis = factor_analysis
        self.report_metadata = report_metadata
        self.theme = theme
        self.data_sources = data_sources or {}
        self.periods_per_year = periods_per_year


# --- Executive / Overview renderers ---


def _render_executive_summary(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .executive_summary import create_executive_summary_html

    selected = (
        _profile_selected_metrics(ctx.profile, ctx.preset)
        if ctx.profile is not None
        else list(ctx.preset.hero_metrics)
    )
    return create_executive_summary_html(
        ctx.metrics,
        selected_metrics=selected,
        benchmark_metrics=ctx.benchmark_metrics,
        benchmark_label=ctx.benchmark_name,
    )


def _build_rolling_2x2(ctx: _SectionContext) -> go.Figure | None:
    """Build 2x2 rolling metrics grid from raw returns (no BacktestProfile)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from ml4t.diagnostic.visualization.core import get_theme_config, validate_theme

    ret = ctx.returns
    if ret is None:
        return None
    ret_arr = ret if isinstance(ret, np.ndarray) else ret.to_numpy()
    n = len(ret_arr)
    if n < 252:
        return None

    # Build x-axis
    if (
        ctx.equity_curve is not None
        and "timestamp" in ctx.equity_curve.columns
        and ctx.equity_curve.height == n
    ):
        x = ctx.equity_curve["timestamp"].to_list()
    else:
        x = list(range(n))

    annualization_scale = float(np.sqrt(ctx.periods_per_year))
    window = 252

    # Determine if we can compute rolling beta
    has_benchmark = ctx.benchmark_returns is not None
    bench_arr = None
    if has_benchmark:
        bench_arr = (
            ctx.benchmark_returns
            if isinstance(ctx.benchmark_returns, np.ndarray)
            else ctx.benchmark_returns.to_numpy()
        )
        # Align lengths (benchmark may be shorter)
        if len(bench_arr) != n:
            min_len = min(len(bench_arr), n)
            bench_arr = bench_arr[-min_len:]

    fourth_title = (
        "Rolling Beta (252 observations)" if has_benchmark else "Rolling Sortino (252 observations)"
    )

    # Compute rolling metrics
    roll_ret = np.full(n, np.nan)
    roll_sharpe = np.full(n, np.nan)
    roll_vol = np.full(n, np.nan)
    roll_fourth = np.full(n, np.nan)

    for i in range(window - 1, n):
        w = ret_arr[i - window + 1 : i + 1]
        mu = float(np.mean(w))
        sigma = float(np.std(w, ddof=1))
        roll_ret[i] = mu * ctx.periods_per_year
        roll_vol[i] = sigma * annualization_scale
        if sigma > 0:
            roll_sharpe[i] = mu / sigma * annualization_scale

        if has_benchmark and bench_arr is not None:
            # Rolling beta = cov(r, b) / var(b)
            offset = n - len(bench_arr)
            bi = i - offset
            if bi >= window - 1:
                bw = bench_arr[bi - window + 1 : bi + 1]
                bvar = float(np.var(bw, ddof=1))
                if bvar > 0:
                    roll_fourth[i] = float(np.cov(w, bw)[0, 1]) / bvar
        else:
            downside = np.minimum(w, 0.0)
            ds = float(np.sqrt(np.mean(downside**2)))
            if ds > 0:
                roll_fourth[i] = mu / ds * annualization_scale

    theme = validate_theme(ctx.theme)
    theme_config = get_theme_config(theme)
    colorway = theme_config.get("colorway", ["#2563eb"])
    lc = colorway[0] if colorway else "#2563eb"

    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        subplot_titles=(
            "Annualized Mean Return (252 observations)",
            "Rolling Sharpe (252 observations)",
            "Rolling Volatility (252 observations)",
            fourth_title,
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )
    kw = {"mode": "lines", "showlegend": False, "line": {"width": 1.5, "color": lc}}
    fig.add_trace(
        go.Scatter(x=x, y=roll_ret.tolist(), hovertemplate="%{y:.1%}<extra></extra>", **kw),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=roll_sharpe.tolist(), hovertemplate="%{y:.2f}<extra></extra>", **kw),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=x, y=roll_vol.tolist(), hovertemplate="%{y:.1%}<extra></extra>", **kw),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=roll_fourth.tolist(), hovertemplate="%{y:.2f}<extra></extra>", **kw),
        row=2,
        col=2,
    )

    fig.update_layout(theme_config["layout"])
    fig.update_layout(height=420, margin={"t": 40, "l": 48, "r": 24, "b": 32}, showlegend=False)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=0.5, row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=0.5, row=1, col=2)
    return fig


def _build_equity_drawdown_figure(ctx: _SectionContext) -> go.Figure | None:
    """Build equity + drawdown subplot from raw returns (no BacktestProfile)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from ml4t.diagnostic.metrics.risk_adjusted import _drawdown_from_wealth
    from ml4t.diagnostic.visualization.core import get_theme_config, validate_theme

    ret = ctx.returns
    if ret is None:
        return None

    ret_arr = ret if isinstance(ret, np.ndarray) else ret.to_numpy()
    cum = np.cumprod(1 + ret_arr)
    dd = _drawdown_from_wealth(cum)

    # Build x-axis from equity_curve timestamps or integer index
    if (
        ctx.equity_curve is not None
        and "timestamp" in ctx.equity_curve.columns
        and ctx.equity_curve.height == len(cum)
    ):
        x = ctx.equity_curve["timestamp"].to_list()
    else:
        x = list(range(len(cum)))

    theme = validate_theme(ctx.theme)
    theme_config = get_theme_config(theme)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )
    has_benchmark = ctx.benchmark_returns is not None and len(ctx.benchmark_returns) > 0
    show_legend = has_benchmark

    fig.add_trace(
        go.Scatter(
            x=x,
            y=(cum - 1).tolist(),
            mode="lines",
            name="Strategy",
            line={"color": theme_config["colorway"][0], "width": 2},
            hovertemplate="%{y:.1%}<extra></extra>",
            showlegend=show_legend,
        ),
        row=1,
        col=1,
    )
    # Benchmark overlay
    if has_benchmark:
        bench_arr = (
            ctx.benchmark_returns
            if isinstance(ctx.benchmark_returns, np.ndarray)
            else ctx.benchmark_returns.to_numpy()
        )
        bench_cum = np.cumprod(1 + bench_arr)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=(bench_cum - 1).tolist(),
                mode="lines",
                name=ctx.benchmark_name,
                line={"color": "gray", "width": 1.5, "dash": "dash"},
                hovertemplate="%{y:.1%}<extra></extra>",
                showlegend=True,
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=dd.tolist(),
            fill="tozeroy",
            mode="lines",
            name="Drawdown",
            line={"color": SERIES_COLORS["drawdown_line"], "width": 0.5},
            fillcolor=SERIES_COLORS["drawdown"],
            hovertemplate="%{y:.1%}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.update_layout(theme_config["layout"])
    fig.update_layout(
        title="Cumulative Return",
        height=450,
        margin={"t": 40, "l": 48, "r": 24, "b": 32},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0}
        if show_legend
        else {},
    )
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    return fig


def _build_position_count_from_trades(ctx: _SectionContext) -> go.Figure | None:
    """Build open-position count timeline from trade entry/exit times."""
    import plotly.graph_objects as go

    from ml4t.diagnostic.visualization.core import get_theme_config

    trades = ctx.trades
    entry_col = next((c for c in ("entry_time", "entry_date") if c in trades.columns), None)
    exit_col = next((c for c in ("exit_time", "exit_date") if c in trades.columns), None)
    if entry_col is None or exit_col is None:
        return None

    entries = trades.select(
        pl.col(entry_col).cast(pl.Datetime("us"), strict=False).alias("timestamp")
    ).drop_nulls()
    exits = trades.select(
        pl.col(exit_col).cast(pl.Datetime("us"), strict=False).alias("timestamp")
    ).drop_nulls()
    if entries.is_empty() or exits.is_empty():
        return None

    events = pl.concat(
        [
            entries.with_columns(
                pl.lit(0, dtype=pl.Int8).alias("priority"),
                pl.lit(1, dtype=pl.Int64).alias("delta"),
            ),
            exits.with_columns(
                pl.lit(1, dtype=pl.Int8).alias("priority"),
                pl.lit(-1, dtype=pl.Int64).alias("delta"),
            ),
        ],
        how="vertical",
    ).sort(["timestamp", "priority"])
    events = events.with_columns(pl.col("delta").cum_sum().alias("open_positions"))

    theme_config = get_theme_config(ctx.theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=events["timestamp"].to_list(),
            y=events["open_positions"].to_list(),
            mode="lines",
            line_shape="hv",
            fill="tozeroy",
            line={"color": COLORS["slate"], "width": 1},
            fillcolor="rgba(26,45,74,0.15)",
            hovertemplate="%{y} positions<extra></extra>",
        )
    )
    fig.update_layout(theme_config["layout"])
    fig.update_layout(
        title="Open Positions",
        height=350,
        margin={"t": 40, "l": 48, "r": 24, "b": 32},
        yaxis_title="Count",
    )
    return fig


def _build_drawdown_anatomy_from_returns(ctx: _SectionContext) -> str | None:
    """Compute top 5 drawdown episodes from raw returns and render as HTML table."""
    from ml4t.diagnostic.evaluation.portfolio_analysis import PortfolioAnalysis

    ret = ctx.returns
    ret_arr = ret if isinstance(ret, np.ndarray) else ret.to_numpy()
    pa = PortfolioAnalysis(ret_arr)
    dd_result = pa.compute_drawdown_analysis(top_n=5)
    if not dd_result.top_drawdowns:
        return None

    from .html_tables import create_top_drawdowns_table_html

    return create_top_drawdowns_table_html(dd_result.top_drawdowns)


def _render_overview_snapshot(ctx: _SectionContext) -> go.Figure | None:
    if ctx.profile is not None:
        from .profile_sections import plot_overview_snapshot

        return plot_overview_snapshot(ctx.profile, theme=ctx.theme)
    # Fallback: build equity+drawdown from raw returns
    if ctx.returns is None:
        return None
    return _build_equity_drawdown_figure(ctx)


def _render_occupancy_overview(ctx: _SectionContext) -> go.Figure | None:
    if ctx.profile is not None and not ctx.profile.portfolio_state_df.is_empty():
        from .profile_sections import plot_occupancy_overview

        return plot_occupancy_overview(ctx.profile, theme=ctx.theme)
    # Fallback: build open-position count from trades
    if ctx.trades is None or ctx.trades.is_empty():
        return None
    return _build_position_count_from_trades(ctx)


def _render_rebalance_timeline(ctx: _SectionContext) -> go.Figure | None:
    if ctx.profile is None:
        return None
    from .profile_sections import plot_rebalance_timeline

    return plot_rebalance_timeline(ctx.profile, theme=ctx.theme)


def _render_execution_quality(ctx: _SectionContext) -> go.Figure | None:
    if ctx.trades is None or ctx.trades.is_empty():
        return None
    if "cost_drag" not in ctx.trades.columns:
        return None
    from .trade_plots import plot_execution_quality

    return plot_execution_quality(ctx.trades, theme=ctx.theme)


def _render_attribution_overview(ctx: _SectionContext) -> go.Figure | None:
    if ctx.profile is None:
        return None
    from .profile_sections import plot_attribution_overview

    return plot_attribution_overview(ctx.profile, theme=ctx.theme)


def _render_drawdown_anatomy(ctx: _SectionContext) -> str | None:
    if ctx.profile is not None:
        from .profile_sections import plot_drawdown_anatomy

        return plot_drawdown_anatomy(ctx.profile, theme=ctx.theme)
    # Fallback: compute drawdown episodes from raw returns
    if ctx.returns is None:
        return None
    return _build_drawdown_anatomy_from_returns(ctx)


def _render_sharpe_bootstrap(ctx: _SectionContext) -> go.Figure | None:
    if ctx.returns is None:
        return None
    from .statistical_validity import plot_sharpe_bootstrap

    ret_arr = ctx.returns if isinstance(ctx.returns, np.ndarray) else ctx.returns.to_numpy()
    if len(ret_arr) < 60:
        return None
    observed_sr = ctx.metrics.get("sharpe_ratio", ctx.metrics.get("sharpe"))
    if observed_sr is None:
        vol = float(np.std(ret_arr, ddof=1) * np.sqrt(ctx.periods_per_year))
        observed_sr = float(np.mean(ret_arr) * ctx.periods_per_year / vol) if vol > 0 else 0.0
    return plot_sharpe_bootstrap(
        ret_arr,
        observed_sharpe=float(observed_sr),
        periods_per_year=ctx.periods_per_year,
        theme=ctx.theme,
    )


# --- Trade Analysis renderers ---


def _render_mfe_mae(ctx: _SectionContext) -> go.Figure | None:
    if ctx.trades is None or not {"mfe", "mae"}.issubset(ctx.trades.columns):
        return None
    from .trade_plots import plot_mfe_mae_scatter

    return plot_mfe_mae_scatter(ctx.trades, theme=ctx.theme)


def _render_exit_reasons(ctx: _SectionContext) -> go.Figure | None:
    if ctx.trades is None or not {"exit_reason", "pnl"}.issubset(ctx.trades.columns):
        return None
    # Skip if fewer than 3 distinct exit reasons (not informative)
    n_reasons = ctx.trades["exit_reason"].n_unique()
    if n_reasons < 3:
        return None
    from .trade_plots import plot_exit_reason_breakdown

    return plot_exit_reason_breakdown(ctx.trades, chart_type="bar", theme=ctx.theme)


def _render_trade_waterfall(ctx: _SectionContext) -> go.Figure | None:
    if ctx.trades is None or "pnl" not in ctx.trades.columns:
        return None
    from .trade_plots import plot_trade_waterfall

    return plot_trade_waterfall(ctx.trades, theme=ctx.theme)


def _render_duration(ctx: _SectionContext) -> go.Figure | None:
    if ctx.trades is None or ctx.trades.is_empty() or "bars_held" not in ctx.trades.columns:
        return None
    from .trade_plots import plot_trade_duration_distribution

    return plot_trade_duration_distribution(ctx.trades, theme=ctx.theme)


# --- Cost Attribution renderers ---


def _render_cost_waterfall(ctx: _SectionContext) -> str | None:
    if ctx.profile is not None:
        from .profile_sections import plot_cost_bridge

        fig = plot_cost_bridge(ctx.profile, theme=ctx.theme)
    else:
        gross_pnl = ctx.metrics.get("gross_pnl")
        commission = ctx.metrics.get("total_commission", ctx.metrics.get("commission", 0))
        slippage = ctx.metrics.get("total_slippage", ctx.metrics.get("slippage", 0))
        if gross_pnl is None:
            return None
        from .cost_attribution import plot_cost_waterfall

        fig = plot_cost_waterfall(
            gross_pnl=gross_pnl,
            commission=commission,
            slippage=slippage,
            theme=ctx.theme,
            height=380,
        )
    if fig is None:
        return None
    # Strip chart title (section <h3> provides the heading) and normalize margins
    fig.update_layout(
        title=None, autosize=True, width=None, margin={"t": 20, "l": 48, "r": 24, "b": 40}
    )
    chart_html = _figure_to_clean_html(fig)
    return f'<div class="chart-container">{chart_html}</div>'


def _render_cost_sensitivity(ctx: _SectionContext) -> go.Figure | None:
    # Returns alone do not say whether costs were deducted or what was traded, so
    # the panel needs the profile's fills to scale the costs the run actually paid.
    if ctx.profile is None or ctx.profile.returns_override is not None:
        return None
    costs = ctx.profile.cost_returns
    if costs is None or not float(costs.abs().sum()) > 0:
        return None
    activity = ctx.profile.activity["metrics"]
    notional = activity.get("total_filled_notional") or 0.0
    realized_bps = (
        float(activity.get("total_implementation_cost", 0.0)) / notional * 10_000
        if notional > 0
        else None
    )
    from .cost_attribution import plot_cost_sensitivity

    return plot_cost_sensitivity(
        ctx.profile.daily_returns,
        base_costs_bps=realized_bps,
        realized_costs=costs,
        theme=ctx.theme,
        periods_per_year=ctx.periods_per_year,
    )


# --- Statistical Validity renderers ---


def _render_confidence_intervals(ctx: _SectionContext) -> go.Figure | None:
    ci_labels = {"sharpe": "Sharpe", "cagr": "CAGR", "max_drawdown": "Max Drawdown"}
    ci_metrics: dict[str, dict[str, float]] = {}
    for key in ["sharpe", "cagr", "max_drawdown"]:
        lower = ctx.metrics.get(f"{key}_lower_95")
        upper = ctx.metrics.get(f"{key}_upper_95")
        if key in ctx.metrics and lower is not None and upper is not None:
            ci_metrics[ci_labels[key]] = {
                "point": ctx.metrics[key],
                "lower_95": lower,
                "upper_95": upper,
            }
    if not ci_metrics:
        return None
    from .statistical_validity import plot_confidence_intervals

    return plot_confidence_intervals(ci_metrics, theme=ctx.theme)


def _render_min_trl(ctx: _SectionContext) -> go.Figure | None:
    sharpe = ctx.metrics.get("sharpe")
    periods = ctx.metrics.get("n_periods", ctx.metrics.get("n_observations"))
    if sharpe is None or periods is None:
        return None
    from .statistical_validity import plot_minimum_track_record

    return plot_minimum_track_record(
        observed_sharpe=sharpe,
        current_periods=periods,
        periods_per_year=ctx.periods_per_year,
        theme=ctx.theme,
    )


# --- HTML-native renderers ---


def _render_metrics_sidebar(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .overview_elements import create_metrics_sidebar_html

    return create_metrics_sidebar_html(ctx.metrics)


def _render_validity_card(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .overview_elements import create_validity_card_html

    card = create_validity_card_html(ctx.metrics)
    if not card or ctx.metrics.get("dsr_probability") is None:
        return card
    source = (
        "Estimated from this return series only. No adjustment for repeated trials."
        if ctx.metrics.get("single_strategy_psr")
        else "Supplied score. Check the original trial sample and selection procedure."
    )
    return f"<p>{source} Annualization uses {ctx.periods_per_year} periods per year.</p>{card}"


def _render_activity_strip(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .overview_elements import create_activity_strip_html

    return create_activity_strip_html(ctx.metrics)


def _render_activity_overview(ctx: _SectionContext) -> go.Figure | str | None:
    if ctx.profile is None:
        return None
    from .profile_sections import plot_activity_overview

    return plot_activity_overview(ctx.profile, theme=ctx.theme)


def _render_ml_summary_strip(ctx: _SectionContext) -> str | None:
    """Render ML summary KPI strip from predictions data or pre-computed metrics."""
    ml_metrics: dict[str, Any] = dict(ctx.metrics) if ctx.metrics else {}

    # Compute IC stats from predictions if not already in metrics
    if "mean_ic" not in ml_metrics:
        adapter = _get_prediction_adapter(ctx)
        if adapter is not None:
            try:
                from .ml_plots import _compute_daily_ic, _first_present_column

                preds = adapter.predictions_df
                score_col = "prediction_value" if "prediction_value" in preds.columns else None
                outcome_col = _first_present_column(
                    preds,
                    ("y_true", "actual", "target", "realized_return", "forward_return"),
                )
                date_col = "timestamp" if "timestamp" in preds.columns else None
                asset_col = "asset" if "asset" in preds.columns else None
                if score_col and outcome_col and date_col and asset_col:
                    frame = (
                        preds.select([date_col, asset_col, score_col, outcome_col])
                        .rename(
                            {
                                date_col: "date",
                                asset_col: "asset",
                                score_col: "score",
                                outcome_col: "outcome",
                            }
                        )
                        .with_columns(pl.col("date").cast(pl.Date, strict=False))
                        .filter(
                            pl.col("date").is_not_null()
                            & pl.col("score").is_not_null()
                            & pl.col("outcome").is_not_null()
                        )
                    )
                    daily_ic = _compute_daily_ic(frame)
                    if not daily_ic.is_empty():
                        ic_arr = daily_ic["ic"].to_numpy()
                        ml_metrics["mean_ic"] = float(np.mean(ic_arr))
                        if len(ic_arr) > 1:
                            std_ic = float(np.std(ic_arr, ddof=1))
                            if std_ic > 0:
                                ml_metrics["ic_tstat"] = float(
                                    np.mean(ic_arr) / std_ic * np.sqrt(len(ic_arr))
                                )
                    # Hit rate
                    if not frame.is_empty():
                        correct = ((frame["score"] > 0) & (frame["outcome"] > 0)) | (
                            (frame["score"] <= 0) & (frame["outcome"] <= 0)
                        )
                        ml_metrics["hit_rate"] = float(correct.mean())
            except Exception as exc:
                from ml4t.diagnostic.errors import ReportGenerationError

                raise ReportGenerationError(
                    "Failed to compute model summary metrics",
                    context={"section": "ml_summary_strip"},
                    cause=exc,
                ) from exc

    if not any(k in ml_metrics for k in ("mean_ic", "ic_tstat", "hit_rate")):
        return None

    # Add signal utilization: how many predictions became trades
    if ctx.profile is not None:
        enriched = ctx.profile.prediction_enriched_trades_df
        if not enriched.is_empty():
            n_trades = enriched.height
            adapter = _get_prediction_adapter(ctx)
            n_preds = adapter.predictions_df.height if adapter else 0
            if n_preds > 0:
                ml_metrics["signal_utilization"] = n_trades / n_preds
                ml_metrics["n_enriched_trades"] = n_trades
                ml_metrics["n_predictions"] = n_preds

    from .overview_elements import create_ml_summary_strip_html

    return create_ml_summary_strip_html(ml_metrics)


def _render_credibility_box(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .html_tables import create_credibility_box_html

    return create_credibility_box_html(ctx.metrics)


def _render_top_contributors(ctx: _SectionContext) -> str | None:
    from .html_tables import create_top_contributors_html

    if ctx.profile is not None:
        return create_top_contributors_html(ctx.profile.attribution)

    # Fallback: compute from raw trades
    if ctx.trades is None or ctx.trades.is_empty():
        return None
    sym_col = None
    for candidate in ("symbol", "asset", "ticker"):
        if candidate in ctx.trades.columns:
            sym_col = candidate
            break
    if sym_col is None or "pnl" not in ctx.trades.columns:
        return None
    by_symbol = (
        ctx.trades.group_by(sym_col)
        .agg(pl.col("pnl").sum())
        .rename({sym_col: "symbol"})
        .sort("pnl", descending=True)
    )
    return create_top_contributors_html({"by_symbol": by_symbol})


def _render_cost_summary_line(ctx: _SectionContext) -> str | None:
    if not ctx.metrics:
        return None
    from .html_tables import create_cost_summary_line_html

    return create_cost_summary_line_html(ctx.metrics)


def _render_worst_trades_table(ctx: _SectionContext) -> str | None:
    if ctx.trades is None:
        return None
    from .html_tables import create_worst_trades_table_html

    return create_worst_trades_table_html(ctx.trades, max_rows=10)


def _render_stock_attribution(ctx: _SectionContext) -> str | None:
    if ctx.trades is None:
        return None
    from .html_tables import create_stock_attribution_table_html

    return create_stock_attribution_table_html(ctx.trades, max_rows=20)


# --- Portfolio-level renderers ---


def _render_portfolio_section(ctx: _SectionContext, section_name: str) -> Any:
    if ctx.returns is None:
        return None

    pa = _build_portfolio_analysis(
        ctx.returns,
        benchmark_returns=ctx.benchmark_returns,
        profile=ctx.profile,
        equity_curve=ctx.equity_curve,
        periods_per_year=ctx.periods_per_year,
    )
    if (
        section_name in {"monthly_returns", "monthly_heatmap_overview", "annual_returns"}
        and not pa.has_dates
    ):
        return (
            '<p data-availability="missing-dates">Calendar returns unavailable: '
            "supply matching dated equity data or a BacktestProfile.</p>"
        )

    if section_name == "equity_curve":
        from ml4t.diagnostic.visualization.portfolio import plot_cumulative_returns

        return plot_cumulative_returns(
            pa,
            theme=ctx.theme,
            benchmark_label=ctx.benchmark_name,
        )

    if section_name == "drawdowns":
        from ml4t.diagnostic.visualization.portfolio.drawdown_plots import (
            plot_drawdown_underwater,
        )

        return plot_drawdown_underwater(pa, theme=ctx.theme, height=200)

    if section_name == "top_drawdowns_table":
        from .html_tables import create_top_drawdowns_table_html

        dd_result = pa.compute_drawdown_analysis(top_n=5)
        return create_top_drawdowns_table_html(dd_result.top_drawdowns)

    if section_name in ("monthly_returns", "monthly_heatmap_overview"):
        from ml4t.diagnostic.visualization.portfolio import plot_monthly_returns_heatmap

        return plot_monthly_returns_heatmap(pa, theme=ctx.theme)

    if section_name == "annual_returns":
        from ml4t.diagnostic.visualization.portfolio import plot_annual_returns_bar

        return plot_annual_returns_bar(
            pa,
            theme=ctx.theme,
            benchmark_label=ctx.benchmark_name,
        )

    if section_name == "rolling_metrics":
        if len(ctx.returns) < 252:
            return "<p>Rolling metrics require 252 observations.</p>"
        if ctx.profile is not None:
            from .profile_sections import plot_stability_overview

            return plot_stability_overview(ctx.profile, theme=ctx.theme)
        # Fallback: build 2x2 grid from raw returns
        return _build_rolling_2x2(ctx)

    if section_name == "distribution":
        from ml4t.diagnostic.visualization.portfolio import plot_returns_distribution

        return plot_returns_distribution(pa, theme=ctx.theme)

    if section_name == "tail_risk":
        from .tail_risk import plot_tail_risk_analysis

        ret_arr = ctx.returns if isinstance(ctx.returns, np.ndarray) else ctx.returns.to_numpy()
        return plot_tail_risk_analysis(ret_arr, theme=ctx.theme)

    return None


# --- ML renderers ---


class _PredictionAdapter:
    """Lightweight adapter so ML plots can work without a full BacktestProfile."""

    def __init__(
        self,
        predictions_df: pl.DataFrame,
        equity_df: pl.DataFrame | None = None,
        trades_df: pl.DataFrame | None = None,
    ):
        # Normalize column names
        if "symbol" in predictions_df.columns and "asset" not in predictions_df.columns:
            predictions_df = predictions_df.rename({"symbol": "asset"})
        self._predictions_df = predictions_df
        self._equity_df = equity_df if equity_df is not None else pl.DataFrame()
        self._trades_df = trades_df if trades_df is not None else pl.DataFrame()

    @property
    def predictions_df(self) -> pl.DataFrame:
        return self._predictions_df

    @property
    def equity_df(self) -> pl.DataFrame:
        return self._equity_df

    @property
    def prediction_enriched_trades_df(self) -> pl.DataFrame:
        return pl.DataFrame()

    @property
    def strategy_metadata(self) -> dict:
        return {}

    @property
    def signals_df(self) -> pl.DataFrame:
        return pl.DataFrame()

    @property
    def ml(self) -> dict:
        return {
            "available": True,
            "has_predictions": True,
            "has_signals": False,
            "metrics": {"n_predictions": self._predictions_df.height},
            "strategy_metadata": {},
        }


def _get_prediction_adapter(ctx: _SectionContext) -> Any:
    """Return the profile or a lightweight adapter for raw predictions."""
    if ctx.profile is not None:
        return ctx.profile
    if ctx.predictions is not None and not ctx.predictions.is_empty():
        return _PredictionAdapter(ctx.predictions, ctx.equity_curve)
    return None


def _render_shap_worst_trades(ctx: _SectionContext) -> go.Figure | None:
    if ctx.shap_result is None or not ctx.shap_result.explanations:
        return None
    from .shap_patterns import plot_shap_worst_trades

    return plot_shap_worst_trades(ctx.shap_result, theme=ctx.theme)


def _render_shap_errors(ctx: _SectionContext) -> go.Figure | None:
    if ctx.shap_result is None or not ctx.shap_result.error_patterns:
        return None
    from .shap_patterns import plot_shap_error_patterns

    return plot_shap_error_patterns(ctx.shap_result, theme=ctx.theme)


def _render_signal_diagnostics(ctx: _SectionContext) -> go.Figure | None:
    adapter = _get_prediction_adapter(ctx)
    if adapter is None:
        return None
    from .ml_plots import plot_prediction_signal_diagnostics

    return plot_prediction_signal_diagnostics(adapter, theme=ctx.theme)


def _render_ic_time_series(ctx: _SectionContext) -> go.Figure | None:
    adapter = _get_prediction_adapter(ctx)
    if adapter is None:
        return None
    from .ml_plots import plot_ic_time_series

    return plot_ic_time_series(adapter, theme=ctx.theme)


def _render_quintile_returns(ctx: _SectionContext) -> go.Figure | None:
    adapter = _get_prediction_adapter(ctx)
    if adapter is None:
        return None
    from .ml_plots import plot_quintile_returns

    return plot_quintile_returns(adapter, theme=ctx.theme)


def _render_prediction_trade_alignment(ctx: _SectionContext) -> go.Figure | None:
    adapter = _get_prediction_adapter(ctx)
    if adapter is None:
        return None

    # Try profile-based enriched trades first
    from .ml_plots import plot_prediction_trade_alignment

    fig = plot_prediction_trade_alignment(adapter, theme=ctx.theme)
    if fig is not None:
        return fig

    # Fallback: build prediction-vs-outcome scatter from raw predictions
    return _build_prediction_vs_outcome_scatter(adapter, ctx.theme)


def _build_prediction_vs_outcome_scatter(
    adapter: Any,
    theme: str = "default",
) -> go.Figure | None:
    """Build prediction score vs realized outcome scatter from raw predictions."""
    import plotly.graph_objects as go

    from .ml_plots import _first_present_column

    preds = adapter.predictions_df
    if preds.is_empty():
        return None

    score_col = "prediction_value" if "prediction_value" in preds.columns else None
    outcome_col = _first_present_column(
        preds,
        ("y_true", "actual", "target", "realized_return", "forward_return"),
    )
    if score_col is None or outcome_col is None:
        return None

    # Sample if too many points
    df = preds.filter(pl.col(score_col).is_not_null() & pl.col(outcome_col).is_not_null())
    if df.is_empty():
        return None
    if df.height > 5000:
        df = df.sample(5000, seed=42)

    scores = df[score_col].to_numpy()
    outcomes = df[outcome_col].to_numpy()
    winners = outcomes >= 0

    from ml4t.diagnostic.visualization.core import get_theme_config, validate_theme

    validate_theme(theme)
    theme_config = get_theme_config(theme)

    fig = go.Figure()
    for mask, name, color in [
        (winners, "Winners", COLORS["positive"]),
        (~winners, "Losers", COLORS["negative"]),
    ]:
        if mask.sum() > 0:
            fig.add_trace(
                go.Scatter(
                    x=scores[mask],
                    y=outcomes[mask],
                    mode="markers",
                    name=name,
                    marker={"color": color, "size": 4, "opacity": 0.4},
                    hovertemplate="Score: %{x:.4f}<br>Return: %{y:.4f}<extra></extra>",
                )
            )

    # Binned mean overlay
    n_bins = min(20, max(5, len(scores) // 50))
    edges = np.percentile(scores, np.linspace(0, 100, n_bins + 1))
    bin_centers, bin_means = [], []
    for j in range(n_bins):
        mask = (scores >= edges[j]) & (scores <= edges[j + 1])
        if mask.sum() > 0:
            bin_centers.append(float(np.mean(scores[mask])))
            bin_means.append(float(np.mean(outcomes[mask])))
    if bin_centers:
        fig.add_trace(
            go.Scatter(
                x=bin_centers,
                y=bin_means,
                mode="lines+markers",
                name="Binned Mean",
                line={"color": COLORS["amber"], "width": 2.5},
                marker={"size": 6, "color": COLORS["amber"]},
            )
        )

    fig.update_layout(theme_config["layout"])
    fig.update_layout(
        xaxis_title="Prediction Score",
        yaxis_title="Realized Return",
        height=360,
        showlegend=True,
        legend={"orientation": "h", "y": -0.15, "x": 0.5, "xanchor": "center"},
    )
    return fig


# --- Factor renderers ---


def _render_holdings_factor_section(ctx: _SectionContext, section_name: str) -> Any:
    from .html_tables import (
        _supplied_holdings_attribution,
        create_holdings_attribution_summary_html,
    )

    result = _supplied_holdings_attribution(ctx.metrics, ctx.returns)
    if result is None:
        return None
    from ml4t.diagnostic.visualization.factor import (
        plot_holdings_attribution,
        plot_holdings_exposures,
    )

    if section_name == "holdings_factor_exposures":
        return plot_holdings_exposures(result, theme=ctx.theme)
    if section_name == "holdings_factor_attribution":
        return plot_holdings_attribution(result, theme=ctx.theme)
    return create_holdings_attribution_summary_html(result)


def _render_factor_section(ctx: _SectionContext, section_name: str) -> Any:
    if ctx.factor_analysis is None:
        return None

    if section_name == "factor_exposure":
        from ml4t.diagnostic.visualization.factor import plot_factor_betas_bar

        return plot_factor_betas_bar(ctx.factor_analysis.static_model(), theme=ctx.theme)

    if section_name == "factor_legend":
        return _render_factor_legend(ctx)

    if section_name == "factor_regression_table":
        return _render_factor_regression_table(ctx)

    if section_name == "factor_attribution":
        from ml4t.diagnostic.visualization.factor import plot_return_attribution_waterfall

        return plot_return_attribution_waterfall(
            ctx.factor_analysis.attribution(),
            theme=ctx.theme,
        )

    if section_name == "factor_risk":
        from ml4t.diagnostic.visualization.factor import plot_risk_attribution_pie

        return plot_risk_attribution_pie(
            ctx.factor_analysis.risk_attribution(),
            theme=ctx.theme,
        )

    return None


def _render_factor_regression_table(ctx: _SectionContext) -> str | None:
    """Render an HTML table of factor regression statistics."""
    if ctx.factor_analysis is None:
        return None
    model = ctx.factor_analysis.static_model()

    rows: list[str] = []
    for f in model.factor_names:
        beta = model.betas.get(f, 0.0)
        se = model.beta_ses.get(f, 0.0)
        t = model.beta_ts.get(f, 0.0)
        p = model.beta_ps.get(f, 1.0)
        sig = " *" if p < 0.05 else ""
        p_class = ' class="positive"' if p < 0.05 else ""
        rows.append(
            f"<tr><td>{html_mod.escape(f)}</td>"
            f'<td class="num">{beta:.4f}</td>'
            f'<td class="num">{se:.4f}</td>'
            f'<td class="num">{t:.2f}</td>'
            f'<td class="num"{p_class}>{p:.3f}{sig}</td></tr>'
        )
    # Alpha row
    a = getattr(model, "alpha", 0.0) or 0.0
    a_se = getattr(model, "alpha_se", 0.0) or 0.0
    a_t = getattr(model, "alpha_t", 0.0) or 0.0
    a_p = getattr(model, "alpha_p", 1.0) or 1.0
    a_sig = " *" if a_p < 0.05 else ""
    a_class = ' class="positive"' if a_p < 0.05 else ""
    rows.append(
        f"<tr><td><em>Alpha (annlzd)</em></td>"
        f'<td class="num">{a * ctx.periods_per_year:.4f}</td>'
        f'<td class="num">{a_se * ctx.periods_per_year:.4f}</td>'
        f'<td class="num">{a_t:.2f}</td>'
        f'<td class="num"{a_class}>{a_p:.3f}{a_sig}</td></tr>'
    )

    # Model fit stats
    r2 = getattr(model, "r_squared", None)
    adj_r2 = getattr(model, "adj_r_squared", None)
    dw = getattr(model, "durbin_watson", None)
    n = getattr(model, "n_obs", None)
    hac = getattr(model, "hac", False)

    footer_parts = []
    if r2 is not None:
        footer_parts.append(f"R\u00b2={r2:.4f}")
    if adj_r2 is not None:
        footer_parts.append(f"Adj R\u00b2={adj_r2:.4f}")
    if n is not None:
        footer_parts.append(f"N={n:,}")
    if dw is not None:
        footer_parts.append(f"DW={dw:.2f}")
    if hac:
        footer_parts.append("HAC SEs")
    footer = " &nbsp;|&nbsp; ".join(footer_parts)

    return (
        '<table class="data-table">'
        "<thead><tr>"
        "<th>Factor</th><th>Beta</th><th>SE</th><th>t-stat</th><th>p-value</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        f'<div style="font-size:11px;color:var(--c-text-muted);padding:6px 12px;">'
        f"{footer}</div>"
    )


def _render_factor_legend(ctx: _SectionContext) -> str | None:
    """Render factor legend sidebar with descriptions, betas, R², and source."""
    if ctx.factor_analysis is None or ctx.factor_data is None:
        return None

    from .overview_elements import create_factor_legend_html

    model = ctx.factor_analysis.static_model()
    return create_factor_legend_html(
        factor_names=model.factor_names,
        betas=model.betas,
        r_squared=model.r_squared,
        source=ctx.factor_data.source,
    )


# --- Methodology renderer ---

_METHODOLOGY_SECTIONS: list[tuple[str, str, str, tuple[str, ...]]] = [
    # (tab, title, description, data_source_keys)
    (
        "Overview",
        "KPI Strip & Equity Curve",
        "Sharpe, Sortino, Calmar, CAGR computed from daily returns via "
        "PortfolioAnalysis. Equity curve from equity.parquet if available, "
        "otherwise compounded from daily returns and initial capital from spec.json.",
        ("equity",),
    ),
    (
        "Overview",
        "Metrics Sidebar",
        "24 metrics across 6 groups (Returns, Risk-Adjusted, Benchmark, Drawdown, "
        "Trading, Tail &amp; Shape). All derived from daily returns and trade records.",
        (),
    ),
    (
        "Performance",
        "Rolling Metrics",
        "Rolling windows count return observations independently of annualization. "
        "The report's declared periods-per-year scale applies to all annualized metrics.",
        ("equity",),
    ),
    (
        "Trading",
        "Activity &amp; Rebalancing",
        "Fill counts, turnover, and rebalance events from fills.parquet if available. "
        "Otherwise reconstructed from portfolio weight changes (price=1.0, commission=0, "
        "slippage=0). Turnover averaged over rebalance days only.",
        ("fills",),
    ),
    (
        "Trading",
        "Cost Bridge &amp; Execution Quality",
        "Gross PnL decomposed into commission and slippage costs. Implementation "
        "shortfall computed as total_slippage_cost / trade_notional per trade. "
        "Execution analysis requires recorded fills.",
        ("fills",),
    ),
    (
        "Trading",
        "Exposure Timeline",
        "Gross and net exposure fractions from portfolio_state.parquet if available. "
        "Portfolio weights alone do not establish actual exposure.",
        ("portfolio_state",),
    ),
    (
        "Validation",
        "Deflated Sharpe Ratio",
        "L\u00f3pez de Prado, Lipton &amp; Zoonekynd (2026). Multi-trial DSR uses "
        "cross-trial Sharpe dispersion, not a trial count alone. Supply a score "
        "computed from the actual trial returns. Return-only reports use "
        "single-strategy PSR when no cohort score is supplied.",
        (),
    ),
    (
        "Validation",
        "Sharpe Bootstrap",
        "5,000 block-bootstrap replications (block size = 21 observations) of the Sharpe ratio. "
        "Reports P(SR\u22640) — probability the true Sharpe is zero or negative.",
        (),
    ),
    (
        "ML",
        "IC &amp; Decile Returns",
        "Information Coefficient: daily Spearman rank correlation between prediction "
        "scores and realized forward returns. Decile returns: mean realized return "
        "per prediction score decile (D1=lowest, D10=highest).",
        (),
    ),
    (
        "ML",
        "Signal Utilization",
        "Fraction of predictions that matched a trade entry (joined by timestamp + asset). "
        "Requires prediction_enriched_trades from ml4t-backtest.",
        (),
    ),
    (
        "Factors",
        "Factor Model",
        "Fama-French 5-factor OLS regression with Newey-West HAC standard errors (3 lags). "
        "Attribution: \u03b2 \u00d7 factor return (additive). Risk: variance decomposition "
        "via \u03b2\u03a3\u03b2' per Paleologo (2025).",
        (),
    ),
]


def _render_methodology_notes(ctx: _SectionContext) -> str | None:
    """Render structured methodology documentation with active data-source flags."""
    data_sources = ctx.data_sources or {}

    rows: list[str] = [
        "<tr><td>Methodology</td><td><strong>Annualization</strong><br>"
        f"{ctx.periods_per_year} return observations per year. "
        "This numerical scale does not establish calendar or bar completeness.</td></tr>"
    ]
    metadata = ctx.report_metadata
    if metadata is not None:
        metadata_rows = [
            (
                "Methodology",
                "Run Provenance",
                " | ".join(
                    part
                    for part in (
                        f"window {metadata.evaluation_window}"
                        if metadata.evaluation_window
                        else None,
                        f"run_id {metadata.run_id}" if metadata.run_id else None,
                        (
                            f"ml4t-backtest {metadata.library_version}"
                            if metadata.library_version
                            else None
                        ),
                    )
                    if part
                ),
            ),
            (
                "Methodology",
                "Execution Contract",
                " | ".join(
                    part
                    for part in (
                        f"calendar {metadata.calendar}" if metadata.calendar else None,
                        metadata.execution_summary,
                        metadata.cost_summary,
                    )
                    if part
                ),
            ),
            (
                "Methodology",
                "Surface Availability",
                metadata.data_summary,
            ),
            (
                "ML",
                "Prediction Translation Surface",
                metadata.ml_summary,
            ),
        ]
        for tab, title, description in metadata_rows:
            if not description:
                continue
            rows.append(
                f"<tr>"
                f'<td style="font-weight:600;white-space:nowrap">{tab}</td>'
                f"<td><strong>{title}</strong><br>"
                f'<span style="color:#64748b;font-size:12px">{html_mod.escape(description)}</span>'
                f"</td></tr>"
            )

    for tab, title, description, source_keys in _METHODOLOGY_SECTIONS:
        if not ctx.include_statistical and tab == "Validation":
            continue
        # Build source status badges
        badges = ""
        for key in source_keys:
            source = data_sources.get(key, "")
            if source and source != "artifact":
                badges += f' <span style="color:#ef4444;font-size:10px;">\u26a0 {source}</span>'
            elif source == "artifact":
                badges += ' <span style="color:#10b981;font-size:10px;">\u2713 from artifact</span>'

        rows.append(
            f"<tr>"
            f'<td style="font-weight:600;white-space:nowrap">{tab}</td>'
            f"<td><strong>{title}</strong>{badges}<br>"
            f'<span style="color:#64748b;font-size:12px">{description}</span></td>'
            f"</tr>"
        )

    return (
        '<div class="metrics-table-wrap">'
        '<table class="metrics-table">'
        "<thead><tr><th>Tab</th><th>Section &amp; Methodology</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        '<div style="font-size:11px;color:#94a3b8;margin-top:8px;">'
        "Sections marked \u26a0 use reconstructed data. Re-run the backtest with "
        "engine-path artifact saving to replace reconstructions with measured values."
        "</div></div>"
    )


# --- Registry ---

_SECTION_REGISTRY: dict[str, Any] = {
    # Overview
    "executive_summary": _render_executive_summary,
    "overview_snapshot": _render_overview_snapshot,
    "metrics_sidebar": _render_metrics_sidebar,
    "credibility_box": _render_credibility_box,
    "cost_summary_line": _render_cost_summary_line,
    "top_contributors": _render_top_contributors,
    "monthly_heatmap_overview": lambda ctx: _render_portfolio_section(
        ctx, "monthly_heatmap_overview"
    ),
    # Performance
    "equity_curve": lambda ctx: _render_portfolio_section(ctx, "equity_curve"),
    "top_drawdowns_table": lambda ctx: _render_portfolio_section(ctx, "top_drawdowns_table"),
    "drawdowns": lambda ctx: _render_portfolio_section(ctx, "drawdowns"),
    "rolling_metrics": lambda ctx: _render_portfolio_section(ctx, "rolling_metrics"),
    "annual_returns": lambda ctx: _render_portfolio_section(ctx, "annual_returns"),
    "distribution": lambda ctx: _render_portfolio_section(ctx, "distribution"),
    "stock_attribution": _render_stock_attribution,
    # Trading
    "activity_strip": _render_activity_strip,
    "activity_overview": _render_activity_overview,
    "occupancy_overview": _render_occupancy_overview,
    "rebalance_timeline": _render_rebalance_timeline,
    "cost_waterfall": _render_cost_waterfall,
    "cost_sensitivity": _render_cost_sensitivity,
    "execution_quality": _render_execution_quality,
    "attribution_overview": _render_attribution_overview,
    "mfe_mae": _render_mfe_mae,
    "duration": _render_duration,
    "worst_trades_table": _render_worst_trades_table,
    "trade_waterfall": _render_trade_waterfall,
    "exit_reasons": _render_exit_reasons,
    # Validation
    "validity_card": _render_validity_card,
    "confidence_intervals": _render_confidence_intervals,
    "min_trl": _render_min_trl,
    "sharpe_bootstrap": _render_sharpe_bootstrap,
    "drawdown_anatomy": _render_drawdown_anatomy,
    # ML
    "ml_summary_strip": _render_ml_summary_strip,
    "signal_diagnostics": _render_signal_diagnostics,
    "ic_time_series": _render_ic_time_series,
    "quintile_returns": _render_quintile_returns,
    "prediction_trade_alignment": _render_prediction_trade_alignment,
    "shap_worst_trades": _render_shap_worst_trades,
    "shap_errors": _render_shap_errors,
    # Factors
    "holdings_factor_exposures": lambda ctx: _render_holdings_factor_section(
        ctx, "holdings_factor_exposures"
    ),
    "holdings_factor_attribution": lambda ctx: _render_holdings_factor_section(
        ctx, "holdings_factor_attribution"
    ),
    "holdings_factor_coverage": lambda ctx: _render_holdings_factor_section(
        ctx, "holdings_factor_coverage"
    ),
    "factor_exposure": lambda ctx: _render_factor_section(ctx, "factor_exposure"),
    "factor_legend": lambda ctx: _render_factor_section(ctx, "factor_legend"),
    "factor_regression_table": lambda ctx: _render_factor_section(ctx, "factor_regression_table"),
    "factor_attribution": lambda ctx: _render_factor_section(ctx, "factor_attribution"),
    "factor_risk": lambda ctx: _render_factor_section(ctx, "factor_risk"),
    # Methodology
    "methodology_notes": _render_methodology_notes,
}


def _create_section_figure(
    section_name: str,
    preset: BacktestDashboardPreset | None = None,
    profile: BacktestProfile | None = None,
    trades: pl.DataFrame | None = None,
    returns: pl.Series | np.ndarray | None = None,
    equity_curve: pl.DataFrame | None = None,
    metrics: dict[str, Any] | None = None,
    predictions: pl.DataFrame | None = None,
    benchmark_returns: pl.Series | np.ndarray | None = None,
    benchmark_metrics: dict[str, float] | None = None,
    benchmark_name: str = "Benchmark",
    n_trials: int | None = None,
    shap_result: TradeShapResult | None = None,
    factor_data: FactorData | None = None,
    factor_analysis: Any | None = None,
    report_metadata: BacktestReportMetadata | None = None,
    theme: str = "default",
    periods_per_year: int = 252,
    include_statistical: bool = True,
) -> go.Figure | str | None:
    """Create the Plotly figure for a specific section.

    Dispatches to the appropriate renderer via ``_SECTION_REGISTRY``.
    """
    renderer = _SECTION_REGISTRY.get(section_name)
    if renderer is None:
        return None

    ctx = _SectionContext(
        preset=preset or get_dashboard_preset("full"),
        profile=profile,
        trades=trades,
        returns=returns,
        equity_curve=equity_curve,
        metrics=metrics or {},
        predictions=predictions,
        benchmark_returns=benchmark_returns,
        benchmark_metrics=benchmark_metrics,
        benchmark_name=benchmark_name,
        n_trials=n_trials,
        shap_result=shap_result,
        factor_data=factor_data,
        factor_analysis=factor_analysis,
        report_metadata=report_metadata,
        theme=theme,
        periods_per_year=periods_per_year,
        include_statistical=include_statistical,
        data_sources=profile.data_sources if profile is not None else None,
    )
    return renderer(ctx)


class BacktestTearsheet:
    """Object-oriented interface for building tearsheets incrementally.

    Provides a fluent API for customizing tearsheet content before generation.

    Examples
    --------
    >>> tearsheet = BacktestTearsheet(template="quant_trader")
    >>> tearsheet.add_trades(my_trades)
    >>> tearsheet.add_metrics({"sharpe": 1.5, "max_drawdown": -0.15})
    >>> tearsheet.enable_section("dsr_gauge")
    >>> html = tearsheet.generate()
    """

    def __init__(
        self,
        template: Literal["quant_trader", "hedge_fund", "risk_manager", "full"] = "full",
        theme: Literal["default", "dark", "print", "presentation"] = "default",
        title: str | None = None,
        *,
        periods_per_year: int | None = None,
    ):
        """Initialize tearsheet builder."""
        self.template = get_template(template)
        self.theme = theme
        self.title = title
        self.subtitle: str | None = None
        self.profile: BacktestProfile | None = None
        self.report_metadata: BacktestReportMetadata | None = None
        if periods_per_year is not None:
            _resolve_periods_per_year(periods_per_year)
        self.periods_per_year = periods_per_year

        # Data
        self.trades: pl.DataFrame | None = None
        self.returns: pl.Series | np.ndarray | None = None
        self.equity_curve: pl.DataFrame | None = None
        self.metrics: dict[str, Any] = {}
        self.benchmark_returns: pl.Series | np.ndarray | None = None
        self.benchmark_name = "Benchmark"
        self.n_trials: int | None = None
        self.shap_result: TradeShapResult | None = None
        self.factor_data: FactorData | None = None

    def add_profile(self, profile: BacktestProfile) -> BacktestTearsheet:
        """Add a BacktestProfile and hydrate default surfaces from it."""
        scale = _resolve_periods_per_year(self.periods_per_year, profile)
        if scale != profile.periods_per_year:
            profile = replace(profile, annualization_factor=scale)
        self.profile = profile
        self.trades = profile.trades_df
        self.returns = profile.daily_returns
        self.equity_curve = profile.equity_df
        self.metrics.update(_normalize_profile_metrics(profile))
        return self

    def add_trades(self, trades: pl.DataFrame) -> BacktestTearsheet:
        """Add trade records to the tearsheet."""
        self.trades = trades
        return self

    def add_returns(self, returns: pl.Series | np.ndarray) -> BacktestTearsheet:
        """Add daily returns series."""
        self.returns = returns
        return self

    def add_equity_curve(self, equity: pl.DataFrame) -> BacktestTearsheet:
        """Add equity curve DataFrame."""
        self.equity_curve = equity
        return self

    def add_metrics(self, metrics: dict[str, Any]) -> BacktestTearsheet:
        """Add or update metrics dictionary."""
        from .html_tables import _supplied_holdings_attribution

        result = _supplied_holdings_attribution(metrics, self.returns)
        self.metrics.update(metrics)
        if result is not None:
            for section in self.template.sections:
                if section.name.startswith("holdings_factor_"):
                    section.enabled = True
        return self

    def add_benchmark(
        self,
        returns: pl.Series | np.ndarray,
        name: str = "Benchmark",
    ) -> BacktestTearsheet:
        """Add benchmark returns for comparison."""
        self.benchmark_returns = returns
        self.benchmark_name = name
        return self

    def add_report_metadata(self, report_metadata: BacktestReportMetadata) -> BacktestTearsheet:
        """Attach structured report metadata."""
        self.report_metadata = report_metadata
        return self

    def add_shap_result(self, shap_result: TradeShapResult) -> BacktestTearsheet:
        """Add a Trade-SHAP result and enable its worst-trade and error-pattern sections."""
        self.shap_result = shap_result
        _enable_shap_sections(self.template, shap_result)
        return self

    def add_factor_data(self, factor_data: FactorData) -> BacktestTearsheet:
        """Add factor data for factor exposure/attribution/risk sections.

        Automatically enables all factor sections in the template.
        """
        self.factor_data = factor_data
        for section in self.template.sections:
            if section.name.startswith("factor_"):
                section.enabled = True
        return self

    def set_n_trials(self, n: int) -> BacktestTearsheet:
        """Set the search count; a return-only report still needs a supplied cohort DSR."""
        self.n_trials = n
        return self

    def set_title(self, title: str | None, subtitle: str | None = None) -> BacktestTearsheet:
        """Set report title and subtitle."""
        self.title = title
        self.subtitle = subtitle
        return self

    def enable_section(self, name: str) -> BacktestTearsheet:
        """Enable a section by name."""
        self.template.enable_section(name)
        return self

    def disable_section(self, name: str) -> BacktestTearsheet:
        """Disable a section by name."""
        self.template.disable_section(name)
        return self

    def generate(
        self,
        output_path: str | Path | None = None,
        interactive: bool = True,
        include_plotlyjs: bool = True,
    ) -> str:
        """Generate the tearsheet HTML.

        Uses the stored template directly so that enable_section/disable_section
        customizations are preserved.

        Parameters
        ----------
        output_path : str or Path, optional
            If provided, save HTML to this path
        interactive : bool
            Whether charts should be interactive
        include_plotlyjs : bool
            Whether to include Plotly.js

        Returns
        -------
        str
            HTML string of the complete tearsheet
        """
        if not interactive:
            import warnings

            warnings.warn(
                "interactive=False has no effect; all output is interactive Plotly HTML. "
                "This parameter will be removed in a future version.",
                DeprecationWarning,
                stacklevel=2,
            )

        from .html_tables import _supplied_holdings_attribution

        _supplied_holdings_attribution(self.metrics, self.returns)
        if "gpd_tail_risk" in self.metrics:
            from .html_tables import _gpd_tail_fit

            _gpd_tail_fit(self.metrics)
        # Use stored template directly (not recreated from name) to preserve
        # enable_section/disable_section customizations
        periods_per_year = _resolve_periods_per_year(self.periods_per_year, self.profile)
        if self.returns is not None:
            for key, value in _compute_portfolio_summary_metrics(
                self.returns, periods_per_year=periods_per_year
            ).items():
                self.metrics.setdefault(key, value)
            if self.benchmark_returns is not None:
                _enrich_benchmark_metrics(
                    self.returns, self.benchmark_returns, self.metrics, periods_per_year
                )
        if "sharpe_ratio" in self.metrics:
            self.metrics.setdefault("sharpe", self.metrics["sharpe_ratio"])
        if self.trades is not None:
            _enrich_from_trades(self.trades, self.metrics)
        benchmark_metrics = _compute_portfolio_summary_metrics(
            self.benchmark_returns,
            periods_per_year=periods_per_year,
        )
        document_title, report_title, report_subtitle, resolved_benchmark_name = (
            _resolve_report_metadata(
                self.report_metadata,
                self.title,
                self.subtitle,
                self.benchmark_name,
            )
        )
        sections_html = _generate_sections(
            self.template,
            preset=get_dashboard_preset(self.template.name),
            profile=self.profile,
            trades=self.trades,
            returns=self.returns,
            equity_curve=self.equity_curve,
            metrics=self.metrics,
            benchmark_returns=self.benchmark_returns,
            benchmark_metrics=benchmark_metrics,
            benchmark_name=resolved_benchmark_name,
            n_trials=self.n_trials,
            shap_result=self.shap_result,
            factor_data=self.factor_data,
            report_metadata=self.report_metadata,
            theme=self.theme,
            interactive=interactive,
            periods_per_year=periods_per_year,
        )

        html = HTML_TEMPLATE.format(
            theme=self.theme if self.theme == "dark" else "light",
            document_title=html_mod.escape(document_title),
            title=html_mod.escape(report_title),
            subtitle=html_mod.escape(report_subtitle),
            timestamp=datetime.now().strftime("%Y-%m-%d"),
            css=TEARSHEET_CSS,
            plotly_js=_plotly_js_tag(include_plotlyjs),
            sections_html=sections_html,
        )

        html = _with_annualization_metadata(html, periods_per_year)
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html, encoding="utf-8")

        return html
