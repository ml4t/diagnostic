"""Offline report catalog. Only explicitly inspected runs enter the library."""

from __future__ import annotations

import hashlib
import json
import math
import re
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any


def _save(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _cell(value: float | None, fmt: str) -> str:
    return format(value, fmt) if value is not None and math.isfinite(value) else "N/A"


def _index(directory: Path, incoming: Path) -> str:
    from .tearsheet import _plotly_js_tag

    rows = []
    traces = []
    previous = (p for p in directory.glob("run-*.json") if p.name != incoming.name)
    for file in [incoming, *sorted(previous, key=lambda f: f.stat().st_mtime_ns, reverse=True)]:
        if (
            not re.fullmatch(r"run-[0-9a-f]{24}", file.stem)
            or not file.with_suffix(".html").exists()
        ):
            continue
        item = json.loads(file.read_text(encoding="utf-8"))
        name = escape(item["title"])
        description = escape(item["source"])
        if item.get("status") == "partial":
            description += " · Partial report"
        dates = item["dates"]
        sample = (
            f"{escape(dates[0][:10])} to {escape(dates[-1][:10])}" if dates else "No return series"
        )
        checkbox = ""
        currency = escape(item.get("currency", ""))
        if currency:
            net = _cell(item["cumulative_pnl"][-1], ",.2f")
            loss = _cell(abs(item["max_drawdown"]), ",.2f")
            rows.append(f"""<tr><td></td><td><a href="{file.stem}.html">{name}</a>
            <small>{description}</small></td><td>{sample}<small>{len(dates):,} sessions</small></td>
            <td>{currency} {net}</td><td>N/A</td><td>N/A</td><td>{currency} {loss}</td></tr>""")
            continue
        if dates:
            checkbox = f'<input type="checkbox" aria-label="Compare {name}" value="{len(traces)}">'
            traces.append(
                {"x": dates, "y": item["growth"], "name": name, "type": "scatter", "mode": "lines"}
            )
        rows.append(f"""<tr><td>{checkbox}</td><td><a href="{file.stem}.html">{name}</a>
        <small>{description}</small></td><td>{sample}<small>{len(dates):,} periods</small></td>
        <td>{_cell(item["total_return"], ".2%")}</td><td>{_cell(item["cagr"], ".2%")}</td>
        <td>{_cell(item["sharpe_ratio"], ".2f")}</td><td>{_cell(item["max_drawdown"], ".2%")}</td>
        </tr>""")
    data = json.dumps(traces, allow_nan=False).replace("<", r"\u003c")
    return (
        _PAGE.replace("<!--plotly-->", _plotly_js_tag(bool(traces)))
        .replace("/*series*/", data)
        .replace("<!--rows-->", "".join(rows))
    )


def _run_id(identity: str) -> str:
    return "run-" + hashlib.sha256(identity.encode()).hexdigest()[:24]


def publish_local(directory: Path, identity: str, report: str, record: dict[str, Any]) -> Path:
    """Publish the self-contained report first, then refresh its searchable local index."""
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / "index.html"
    if index.exists():
        with index.open(encoding="utf-8") as existing:
            if existing.read(len(_MARKER)) != _MARKER:
                raise FileExistsError(
                    f"Choose a dedicated report directory. Refusing to replace {index}"
                )
    key = _run_id(identity)
    output = directory / (key + ".html")
    links = f"""<nav style="padding:12px 4%;background:#132c40;color:white">
    <a style="color:inherit" href="index.html">All backtests</a>
    <button type="button" style="float:right" id="save-report">Download HTML</button></nav>
    <script>
    document.getElementById("save-report").onclick=function(){{
        const copy=document.documentElement.cloneNode(true);
        copy.querySelectorAll(".js-plotly-plot").forEach(chart=>{{
            const target=document.createElement("div");
            target.id=chart.id;
            chart.replaceWith(target);
        }});
        copy.querySelectorAll(".js-plotly-tester, #js-plotly-tester, .plotly-notifier").forEach(node=>node.remove());
        copy.querySelector("#save-report").parentElement.remove();
        copy.querySelector("body > script").remove();
        const file=new Blob(["<!DOCTYPE html>",copy.outerHTML],{{type:"text/html;charset=utf-8"}});
        const link=document.createElement("a");
        link.href=URL.createObjectURL(file);
        link.download="{key}.html";
        link.click();
        setTimeout(()=>URL.revokeObjectURL(link.href),10000);
    }};
    </script>"""
    record = dict(record, run_id=key, status="partial" if record.get("notes") else "complete")
    with TemporaryDirectory(dir=directory) as folder:
        stage = Path(folder)
        html = stage / output.name
        data = stage / (key + ".json")
        _save(html, report.replace("<body>", "<body>" + links, 1))
        _save(data, json.dumps(record, allow_nan=False))
        lock = directory / ".report-update"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise BlockingIOError(
                "Another report is updating this library. Retry after it finishes."
            ) from exc
        try:
            _save(stage / index.name, _index(directory, data))
            _replace_all(directory, [html, data, stage / index.name])
        finally:
            lock.rmdir()
    return output


def _replace_all(directory: Path, staged: list[Path]) -> None:
    """Keep previous versions until every replacement, including the index, succeeds."""
    import shutil

    updated: list[tuple[Path, Path | None]] = []
    try:
        for candidate in staged:
            target = directory / candidate.name
            backup = None
            if target.exists():
                backup = candidate.with_suffix(".previous" + candidate.suffix)
                try:
                    backup.hardlink_to(target)
                except OSError:
                    shutil.copy2(target, backup)
            candidate.replace(target)
            updated.append((target, backup))
    except BaseException:
        for target, backup in reversed(updated):
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                backup.replace(target)
        raise


_MARKER = "<!doctype html><!-- ml4t diagnostic run library -->"
_PAGE = (
    _MARKER
    + """
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Backtests | ML4T Diagnostic</title><!--plotly-->
<style>
body{margin:5vh auto;padding:0 4%;max-width:1240px;background:#f4f7fa;color:#172f45;
font:16px/1.5 system-ui,sans-serif} h1{margin:.25em 0;font-weight:600;font-size:2.4rem}
header{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
main,#chart{overflow:auto;background:white;border-radius:10px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:14px;text-align:right;border-bottom:1px solid #dce4ec}
th{font-size:.85rem;background:#17354d;color:white}
td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}
input[type=search]{padding:.8em;border-radius:6px;border:1px solid #a1b5c3;font:inherit}
input[type=checkbox]{accent-color:#006d77;width:18px;height:18px}a{color:#006374;font-weight:600}
small{display:block;color:#52697c}#chart{margin-top:1rem}tr:hover{background:#eff9fa}
</style></head><body>
<small>ML4T DIAGNOSTIC / LOCAL REPORTS</small>
<header><h1>Backtests</h1><input type="search" placeholder="Find a strategy or date" aria-label="Search backtests"></header>
<p>Open a run or select strategies to compare. Each curve starts from its own initial capital.
Statistics use each full sample. Drawdown shows loss magnitude.</p>
<main><table><thead><tr><th>Plot</th><th>Strategy</th><th>Sample</th><th>Return / net P&amp;L</th><th>CAGR</th>
<th>Sharpe</th><th>Max drawdown</th></tr></thead>
<tbody><!--rows--></tbody></table></main>
<p id="empty" hidden>No matching runs.</p><div id="chart" hidden></div>
<script>
const traces=/*series*/;
const rows=Array.from(document.querySelectorAll("tbody tr"));
document.querySelector("input[type=search]").oninput=function(){
    for (const row of rows) row.hidden=!row.innerText.toLowerCase().includes(this.value.trim().toLowerCase());
    document.getElementById("empty").hidden=rows.some(row=>!row.hidden);
};
document.querySelector("tbody").onchange=()=>{
    const selected=Array.from(document.querySelectorAll("input:checked"),box=>traces[box.value]);
    const chart=document.getElementById("chart");
    chart.hidden=!selected.length;
    if(selected.length) Plotly.react(chart,selected,{
        title:{text:"Cumulative return since each run began"},height:420,
        hovermode:"x unified",xaxis:{type:"date"},yaxis:{tickformat:".2~%"},
        legend:{orientation:"h",y:-.2}
    },{responsive:true,displaylogo:false});
};
</script></body></html>"""
)
