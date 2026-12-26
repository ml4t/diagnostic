"""Currency-denominated views of a completed session ledger."""

from __future__ import annotations

import math
from datetime import date
from html import escape
from typing import Any

import plotly.graph_objects as go

from .dashboard_model import (
    BacktestDashboardModel,
    BacktestSectionContent,
    BacktestWorkspaceContent,
    BacktestWorkspaceSpec,
)
from .interactive_controls import linked_date_range
from .tearsheet import _figure_to_clean_html, _plotly_js_tag, _render_dashboard_shell
from .template_system import HTML_TEMPLATE, TEARSHEET_CSS, TearsheetSection, get_template


def _summary(record: dict[str, Any]) -> str:
    values = {
        "Net P&L": record["cumulative_pnl"][-1],
        "Deepest drawdown": record["max_drawdown"],
        "Worst session": min(record["net"]),
    }
    for key, name in (("gross", "Gross P&L"), ("cost", "Net costs")):
        if key in record:
            values[name] = math.fsum(record[key])
    cards = "".join(
        f'<div class="executive-kpi"><span class="executive-kpi-label">{name}</span>'
        f'<span class="executive-kpi-value">{value:,.2f}</span></div>'
        for name, value in values.items()
    )
    return f'<div class="executive-strip">{cards}</div>'


def _chart(record: dict[str, Any], key: str, name: str, color: str) -> str:
    dates = record["dates"]
    fig = go.Figure()
    if key in {"net", "cost"}:
        fig.add_bar(x=dates, y=record[key], name=name, marker_color=color)
        if key == "net" and "gross" in record:
            fig.add_scatter(
                x=dates,
                y=record["gross"],
                name="Gross",
                mode="markers",
                marker={"color": "#00847b", "size": 6},
            )
        if key == "net" and "idle" in record:
            fig.add_scatter(
                x=dates,
                y=[0 if idle else None for idle in record["idle"]],
                name="Idle",
                mode="markers",
                marker={"symbol": "x", "color": "#835721"},
            )
        fig.update_layout(legend={"orientation": "h", "y": -0.3})
    else:
        fig.add_scatter(
            x=dates,
            y=record[key],
            name=name,
            line_color=color,
            mode="lines+markers",
            marker_size=4,
            fill="tozeroy" if key == "drawdown" else None,
        )
    fig.update_layout(
        height=300,
        margin={"l": 30, "r": 25, "t": 40, "b": 30},
        template="plotly_white",
        title={"text": name, "font_size": 16},
        hovermode="x unified",
        hoverlabel_namelength=-1,
        yaxis={"title": record["currency"], "tickformat": ",.2f", "automargin": True},
        xaxis={
            "type": "date",
            "hoverformat": "%Y-%m-%d",
            "tickformat": "%d %b %Y",
            "automargin": True,
        },
    )
    return f'<div class="chart-container">{_figure_to_clean_html(fig)}</div>'


def session_report(record: dict[str, Any]) -> str:
    """Render observed currency amounts in the standard offline report shell."""
    dates = record["dates"]
    subtitle = (
        f"{record['currency']} · {len(dates):,} observed sessions · {dates[0]} to {dates[-1]}"
    )
    if "idle" in record:
        subtitle += f" · {sum(record['idle']):,} idle"
    note = "Drawdown starts from zero. Missing dates are excluded. No capital assumed."
    if "cost" not in record:
        note += " Add gross or cost to investigate execution costs."
    else:
        note += " Costs are included in net P&L. Negative costs represent savings."
    panels = [
        (
            "performance",
            "Performance",
            [
                ("cumulative_pnl", "Cumulative net P&L", "#006d77"),
                ("drawdown", "Drawdown from peak", "#bb4d36"),
            ],
        ),
        ("sessions", "Session P&L", [("net", "Net by session", "#285979")]),
    ]
    if "cost" in record:
        panels[1][2].append(("cost", "Costs by session", "#ac6426"))
    dashboard = BacktestDashboardModel()
    for ident, label, charts in panels:
        workspace = BacktestWorkspaceContent(BacktestWorkspaceSpec(ident, label))
        for key, name, color in charts:
            workspace.sections.append(
                BacktestSectionContent(
                    TearsheetSection(key, name), _chart(record, key, name, color)
                )
            )
        dashboard.workspaces.append(workspace)
    shell = _render_dashboard_shell(get_template("full"), dashboard)
    selector = linked_date_range(dates[0], dates[-1]) if len(dates) > 1 else ""
    title = escape(record["title"])
    return HTML_TEMPLATE.format(
        theme="light",
        document_title=title,
        title=title,
        subtitle=subtitle,
        timestamp=date.today().isoformat(),
        css=TEARSHEET_CSS,
        plotly_js=_plotly_js_tag(True),
        sections_html=_summary(record)
        + f'<p style="padding:8px 16px">{note}</p>'
        + selector
        + shell,
    )
