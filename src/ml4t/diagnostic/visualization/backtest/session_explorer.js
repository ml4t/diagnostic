// Shared by a standalone session report and the searchable library.
function sessionExplorer(runs) {
  const el = (id) => document.getElementById(id);
  const start = el("from"),
    end = el("through"),
    session = el("session"),
    scale = el("scale");
  const message = el("coverage");
  el("compare").hidden = !runs.length;
  el("detail").hidden = true;
  if (!runs.length) return;
  start.onchange = end.onchange = null;
  el("reset").onclick = () => {
    start.value = end.value = "";
  };
  el("reset").click();
  const first = runs[0],
    unit = first.currency;
  if (runs.some((r) => r.currency !== unit || r.scale !== first.scale)) {
    message.textContent =
      "Choose the same currency or returns at the same observation frequency.";
    return;
  }
  const indexes = runs.map((r) => new Map(r.dates.map((d, i) => [d, i])));
  const shared = first.dates.filter((d) => indexes.every((m) => m.has(d)));
  const colors = ["#006d77", "#bc5425", "#4356aa", "#955c9d", "#846825"];
  const amount = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const fmt = (v) =>
    v == null
      ? "Unavailable"
      : unit
        ? amount.format(v)
        : (100 * v).toFixed(2) + "%";
  function row(id, values) {
    const tr = el(id).insertRow();
    const headers = el(id)
      .closest("table")
      .querySelectorAll("th:not([hidden])");
    values.forEach((v, i) => {
      const cell = tr.insertCell();
      cell.textContent = v;
      cell.dataset.label = headers[i].textContent;
    });
  }
  let revision;
  function draw(id, traces, title, height, selected, clicked) {
    const bars = id === "daily",
      target = el(id);
    const max = traces.reduce(
      (m, t) => t.y.reduce((a, v) => Math.max(a, Math.abs(v)), m),
      0,
    );
    const divisor = !unit ? 0.01 : max >= 1e6 ? 1e6 : max >= 1000 ? 1000 : 1;
    const suffix =
      divisor === 1e6 ? " million" : divisor === 1000 ? " thousand" : "";
    for (const t of traces) {
      t.customdata = (t.actual || t.y).map(fmt);
      if (divisor !== 1) t.y = t.y.map((v) => v / divisor);
      delete t.actual;
      t.hovertemplate = "%{customdata}<extra>%{fullData.name}</extra>";
    }
    const layout = {
      uirevision: bars ? false : revision,
      title: {
        text: title + " · " + (unit || "%") + suffix,
        x: 0.015,
        xanchor: "left",
        font: { size: 15 },
      },
      height,
      margin: { l: 62, r: 18, t: 36, b: 33 },
      hovermode: "x unified",
      showlegend: false,
      xaxis: {
        type: bars ? "category" : "date",
        nticks: window.innerWidth < 650 ? 4 : bars ? 6 : 8,
        automargin: true,
        showgrid: false,
      },
      yaxis: {
        gridcolor: "#e0e8ee",
        nticks: 5,
        automargin: true,
        zerolinecolor: "#91a4b0",
        tickformat: ",~g",
      },
      shapes: [
        {
          type: "line",
          xref: "x",
          x0: selected,
          x1: selected,
          yref: "paper",
          y0: 0,
          y1: 1,
          line: { color: "#324156", width: 1.6, dash: "dot" },
        },
      ],
    };
    Plotly.react(target, traces, layout, {
      responsive: true,
      displaylogo: false,
      displayModeBar: false,
    }).then(() => {
      target.removeAllListeners("plotly_click");
      target.on("plotly_click", (event) => clicked(event.points[0].pointIndex));
    });
  }
  function update() {
    revision = performance.now();
    const inside = (d) =>
      (!start.value || d.slice(0, 10) >= start.value) &&
      (!end.value || d.slice(0, 10) <= end.value);
    const dates = shared.filter(inside);
    el("detail").hidden = !dates.length;
    if (!dates.length) {
      message.textContent =
        "No shared observations in this window. Check dates and clocks.";
      return;
    }
    const paired = runs.length > 1;
    el("from-caption").textContent = paired ? "Compare from" : "From";
    el("difference").hidden = el("unmatched").hidden = !paired;
    el("col-net").textContent = unit ? "Net" : "Return";
    message.textContent =
      dates.length +
      (paired ? " shared" : "") +
      " observations from " +
      dates[0] +
      " to " +
      dates.at(-1) +
      (unit ? " · " + unit : " · Compounded returns");
    el("common-rows").replaceChildren();
    let baseline = 0;
    const paths = runs.map((r, i) => {
      const at = dates.map((d) => indexes[i].get(d));
      const net = at.map((j) => r.values[j]),
        dd = [];
      let value = unit ? 0 : 1,
        peak = value,
        depth = 0;
      const cumulative = net.map((x) => {
        value = unit ? value + x : value * (1 + x);
        peak = Math.max(peak, value);
        const loss = unit ? value - peak : value / peak - 1;
        dd.push(loss);
        depth = Math.min(depth, loss);
        return unit ? value : value - 1;
      });
      if (!i) baseline = cumulative.at(-1);
      const unmatched = r.dates.filter(inside).length - dates.length;
      const color = colors[i % colors.length];
      row("common-rows", [
        r.name,
        fmt(cumulative.at(-1)),
        ...(paired ? [i ? fmt(cumulative.at(-1) - baseline) : "–"] : []),
        fmt(depth),
        ...(paired ? [unmatched] : []),
      ]);
      el("common-rows").lastElementChild.cells[0].style.borderLeft =
        "5px solid " + color;
      return {
        at,
        net,
        cumulative,
        dd,
        color,
        name: r.name.replaceAll("&", "&amp;").replaceAll("<", "&lt;"),
      };
    });
    const menu = el("focus");
    const selected = menu.value === "" ? (paired ? 1 : 0) : Number(menu.value);
    menu.replaceChildren(...runs.map((r, i) => new Option(r.name, String(i))));
    menu.selectedIndex = selected;
    el("focus-label").hidden = !paired;
    menu.onchange = update;
    const focus = paths[selected].net;
    const minimum = (vs) =>
      vs.reduce((best, v, i) => (v < vs[best] ? i : best), 0);
    const worst = minimum(focus);
    const shortfall = minimum(focus.map((v, i) => v - paths[0].net[i]));
    session.replaceChildren(...dates.map((d) => new Option(d, d)));
    el("shortfall").hidden =
      selected === 0 || focus[shortfall] >= paths[0].net[shortfall];

    el("shortfall").onclick = () => inspect(shortfall);
    el("inspect-worst").onclick = () => inspect(worst);
    el("prev").onclick = () => inspect(session.selectedIndex - 1);
    el("next").onclick = () => inspect(session.selectedIndex + 1);
    session.onchange = scale.onchange = () => inspect(session.selectedIndex);
    let drawn = false;
    function inspect(k) {
      session.selectedIndex = k;
      el("prev").disabled = k === 0;
      el("next").disabled = k === dates.length - 1;
      for (const [id, title, height] of [
        ["chart", unit ? "Cumulative net" : "Cumulative return", 210],
        ["dd", "Drawdown", 145],
      ]) {
        if (drawn) {
          Plotly.relayout(el(id), {
            "shapes[0].x0": dates[k],
            "shapes[0].x1": dates[k],
          });
          continue;
        }
        draw(
          id,
          paths.map((p) => ({
            x: dates,
            y: id === "chart" ? p.cumulative : p.dd,
            name: p.name,
            type: "scatter",
            mode: dates.length < 40 ? "lines+markers" : "lines",
            marker: { size: 5 },
            line: { color: p.color },
          })),
          title,
          height,
          dates[k],
          inspect,
        );
      }
      drawn = true;
      const width = window.innerWidth < 650 ? 13 : 41;
      const offset = Math.max(
        0,
        Math.min(k - Math.floor(width / 2), dates.length - width),
      );
      const days = dates.slice(offset, offset + width);
      const samples = paths.map((p) => p.net.slice(offset, offset + width));
      const sorted = samples
        .flat()
        .map(Math.abs)
        .filter((x) => x > 0)
        .sort((a, b) => a - b);
      const cap =
        !scale.checked && sorted.length >= 10
          ? 1.25 * sorted[Math.floor(0.95 * (sorted.length - 1))]
          : Infinity;
      let clipped = 0;
      const bars = paths.map((p, i) => {
        const values = samples[i];
        const y = values.map((x) => Math.sign(x) * Math.min(cap, Math.abs(x)));
        const text = values.map((x) => {
          if (Math.abs(x) <= cap) return "";
          clipped++;
          return x > 0 ? "▲" : "▼";
        });
        return {
          type: "bar",
          x: days,
          y,
          name: p.name,
          marker: {
            color: paired
              ? p.color
              : values.map((x) => (x < 0 ? "#b84a2b" : p.color)),
          },
          text,
          textposition: "inside",
          textfont: { color: "white" },
          actual: values,
        };
      });
      el("scale-note").textContent =
        days.length +
        " of " +
        dates.length +
        " sessions" +
        (clipped
          ? " · ▲ or ▼ marks " +
            clipped +
            (clipped === 1 ? " capped bar." : " capped bars.") +
            " Select for exact values."
          : "");
      draw(
        "daily",
        bars,
        unit ? "Session net" : "Period return",
        240,
        dates[k],
        (i) => inspect(offset + i),
      );
      el("session-rows").replaceChildren();
      const columns = [
        "gross",
        "cost",
        "positions",
        "orders",
        "filled_orders",
        "idle",
      ];
      const visible = columns.filter((c) => runs.some((r) => r[c]));
      for (const c of columns) el("col-" + c).hidden = !visible.includes(c);
      el("missing").textContent =
        unit && columns.slice(0, 5).some((c) => !runs.every((r) => r[c]))
          ? "For more detail add " +
            columns
              .slice(0, 5)
              .filter((c) => !runs.every((r) => r[c]))
              .join(", ") +
            " to the session ledger."
          : "";
      runs.forEach((r, i) => {
        const at = paths[i].at[k];
        const fields = visible.map((c) => {
          const val = r[c]?.[at];
          if (val == null) return "Unavailable";
          if (c === "idle") return val ? "Idle" : "Active";
          return ["gross", "cost"].includes(c) ? fmt(val) : val;
        });
        row("session-rows", [r.name, fmt(r.values[at]), ...fields]);
        el("session-rows").lastElementChild.cells[0].style.borderLeft =
          "5px solid " + paths[i].color;
      });
      el("gap").textContent = selected
        ? runs[selected].name +
          " vs " +
          first.name +
          " · " +
          fmt(focus[k] - paths[0].net[k])
        : "";
    }
    inspect(worst);
  }
  start.onchange = end.onchange = update;
  el("reset").onclick = () => {
    start.value = end.value = "";
    el("focus").replaceChildren();
    scale.checked = false;
    update();
  };
  el("focus").replaceChildren();
  el("reset").click();
}
