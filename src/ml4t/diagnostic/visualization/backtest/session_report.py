"""Shared offline session drill-down for individual runs and the local catalog."""

from __future__ import annotations

import json
from datetime import date
from html import escape
from pathlib import Path
from typing import Any

from .dashboard_model import (
    BacktestDashboardModel,
    BacktestSectionContent,
    BacktestWorkspaceContent,
    BacktestWorkspaceSpec,
)
from .tearsheet import _add_workspaces, _plotly_js_tag, _render_dashboard_shell
from .template_system import HTML_TEMPLATE, TEARSHEET_CSS, TearsheetSection, get_template


def comparison_series(item: dict[str, Any], key: str) -> dict[str, Any]:
    """Keep optional evidence attached to its original run and observation order."""
    currency = item.get("currency", "")
    columns = ("gross", "cost", "positions", "orders", "filled_orders", "idle")
    return {
        "id": key,
        "dates": item["dates"],
        "name": item["title"],
        "values": item["net" if currency else "returns"],
        "currency": currency,
        "scale": item.get("periods_per_year"),
        **{k: item[k] for k in columns if k in item},
    }


def explorer(series: list[dict[str, Any]], *, catalog: bool = False) -> str:
    data = json.dumps(series, allow_nan=False).replace("<", r"\u003c")
    script = Path(__file__).with_name("session_explorer.js").read_text(encoding="utf-8")
    action = "" if catalog else "sessionExplorer(traces);"
    return _EXPLORER + f"<script>{script}\nconst traces={data};{action}</script>"


def session_report(record: dict[str, Any], workspaces: dict[str, list[Any]] | None = None) -> str:
    """Render observed currency amounts in the standard offline report shell."""
    note = "Drawdown starts from zero. Missing dates are excluded. No capital assumed."
    if "cost" in record:
        note += " Costs are included in net P&L. Negative costs represent savings."
    note += " " + " ".join(escape(n) for n in record["notes"])
    content = explorer([comparison_series(record, "")])
    if workspaces:
        workspace = BacktestWorkspaceContent(
            BacktestWorkspaceSpec("performance", "Performance"),
            [BacktestSectionContent(TearsheetSection("sessions", "Sessions"), content)],
        )
        dashboard = BacktestDashboardModel([workspace])
        _add_workspaces(dashboard, workspaces)
        content = _render_dashboard_shell(get_template("full"), dashboard)
    title = escape(record["title"])
    return HTML_TEMPLATE.format(
        theme="light",
        document_title=title,
        title=title,
        subtitle=note,
        timestamp=date.today().isoformat(),
        css=TEARSHEET_CSS,
        plotly_js=_plotly_js_tag(True),
        sections_html=content,
    )


_EXPLORER = """
<style>
#compare{padding:1rem;background:white;color:#17354d;border-radius:12px;min-width:0}
#compare [hidden]{display:none}
#compare .controls{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
#compare input,#compare select,#compare button{padding:.45rem;border-radius:5px;
border:1px solid #abc1cb;color:inherit;background:white;font:inherit;max-width:100%}
#compare button{cursor:pointer}#compare button:disabled{opacity:.45}
#compare #reset{background:#17354d;color:white}
#compare .scroll{overflow:auto;background:white;border-radius:8px}
#compare table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
#compare th,#compare td{text-align:right;padding:.6rem;border-bottom:1px solid #dce4ec}
#compare th{background:#17354d;color:white;font-size:.85rem}
#compare td:first-child,#compare th:first-child{text-align:left;white-space:normal;overflow-wrap:anywhere;min-width:7em}
#compare p{margin:.6rem 0;color:#52697c}
#compare .day{background:#f2f6fa;border-radius:10px;padding:1rem}
#compare #gap{font-weight:600;color:#17354d}
#compare #scale-note{font-size:.9rem}
@media(max-width:760px){
#compare .scroll table,#compare tbody,#compare tr{display:block}
#compare thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
#compare td{display:flex;justify-content:space-between;gap:.5rem;padding:.35rem .5rem}
#compare td:first-child{background:#17354d;color:white;font-weight:600}
#compare td:not(:first-child)::before{content:attr(data-label);color:#52697c}
#compare .day{padding:.6rem}
}
</style>
<section id="compare" hidden>
<div class="controls"><label><span id="from-caption">From</span> <input id="from" type="date"></label>
<label>Through <input id="through" type="date"></label><button id="reset">Reset view</button></div>
<p id="coverage" role="status"></p>
<div id="detail" hidden>
<div class="scroll"><table>
<thead><tr><th>Run</th><th>Total</th><th id="difference">Difference vs first</th><th>Deepest drawdown</th><th id="unmatched">Unmatched</th></tr></thead>
<tbody id="common-rows"></tbody></table></div>
<div id="chart"></div><div id="dd"></div>
<div class="day">
<div class="controls"><label>Inspect session <select id="session"></select></label>
<label id="focus-label">Inspect run <select id="focus"></select></label>
<button id="prev">Previous</button><button id="next">Next</button>
<button id="inspect-worst">Worst session</button><button id="shortfall">Largest shortfall</button></div>
<p id="gap" role="status"></p>
<div class="scroll"><table><thead><tr><th>Run</th><th id="col-net">Net</th>
<th id="col-gross">Gross</th><th id="col-cost">Cost</th><th id="col-positions">Positions</th>
<th id="col-orders">Orders</th><th id="col-filled_orders">Filled orders</th>
<th id="col-idle">Activity</th></tr></thead>
<tbody id="session-rows"></tbody></table></div>
<div id="daily"></div>
<div class="controls"><label><input type="checkbox" id="scale"> Full scale</label>
<span id="scale-note"></span></div>
<p>Click a point or bar to inspect its session.</p><p id="missing"></p>
</div></div></section>
"""
