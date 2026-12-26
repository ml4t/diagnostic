# Inspect a backtest

Use `inspect_backtest` after `Engine.run()`. It returns the path to a standalone
interactive HTML report and adds the run to a searchable local library.
This entry point requires the updated source. From the Diagnostic checkout,
install the extras with `uv sync --extra viz --extra backtest`.

```python
import numpy as np
import pandas as pd

from ml4t.diagnostic import inspect_backtest

# Replace this sample with the result of Engine.run() or its export directory.
sample = pd.Series(
    np.random.default_rng(42).normal(0.0005, 0.01, 300),
    index=pd.bdate_range("2024-01-02", periods=300),
)
report = inspect_backtest(sample, title="Sample strategy", output_dir="research/reports")
assert report.is_file() and report.with_name("index.html").is_file()
print(report.as_uri())
print(report.with_name("index.html").as_uri())
```

Run `uv run python examples/backtest_portfolio_inputs.py` to replay a captured
account or add `--run-engine` to produce one with Backtest. Both write to
`backtest-reports/` by default. Set `--library research/reports` to change it.
The report uses the clock, holdings and fills from `PortfolioAnalysis.from_frames`.
For retained directories or return files, run the following with your own paths.

```bash
python -m ml4t.diagnostic.inspect runs/first runs/second --output-dir research/reports
```

Open `index.html` in a browser and select a run by name. For a comparison,
tick the reference first, then the other runs. The catalog shows each full
sample. The charts below it use the exact timestamps present in every selected
run. Adjust **Compare from** and **Through** to recompute totals and signed
drawdowns on that intersection. Each unmatched count covers observations
dropped from that run within the window. The catalog reports drawdown as a
positive loss magnitude.

Compare like with like. Diagnostic checks the currency or the number of return
periods per year. You need to check the trading clock, capital, costs and
source of the results before deciding whether two runs are comparable.
Regenerate older reports if the catalog lacks the original returns.
In an individual return report, zooming a chart keeps full-sample metrics.
Use **Download HTML**
to save a standalone copy. Keep the folder private. It includes observations,
HTML reports and JSON comparison data. Reusing a path and title refreshes that entry.

## Generate reports at completion

Save the backtest first. In the producer's completion step, pass the result
or its export directory. This example uses the sample above. Choose a key that
identifies the producer, the run and the variant within a private library.

```python
from ml4t.diagnostic import record_backtest_report, report_coverage

directory = "research/reports"
key = "daily/2025-03-04/rebalance"
outcome = record_backtest_report(sample, run_key=key, title="Rebalance", output_dir=directory)
if outcome["status"] == "failed":
    print("Backtest saved. Report failed.", outcome["error"])
else:
    print(outcome["report"], outcome["notes"])

# Read expected keys from the producer's completed runs, including any missed jobs.
for run, item in report_coverage([key], output_dir=directory).items():
    print(run, item["status"], item.get("error", ""))
```

For a session ledger, supply `pnl_currency` as described below. Keep the same
key on refresh, even if the input moved. A different run, variant or unit
needs its own key. Serialize writes to a shared folder. Each successful
inspection updates the catalog. A partial report lists missing evidence.
A failed refresh preserves the last good report and records a separate
failure in `outcomes/`. Always check the returned outcome because an
unwritable directory can also prevent saving that failure.

Coverage checks each expected key against its recorded outcome, the
catalog link, companion file and HTML digest. Missing keys need inspection.
Failed entries need a corrected input or delivery retry. Check the source
revision separately if a producer overwrites an existing run. Keep the
entire folder private, including failure details.

## Open a report on the desktop

With a graphical session, append `--open` to the inspection command. A
single successful run requests its report. A batch requests the catalog
when at least one input succeeds. Reopen a catalog without rerunning any
analysis with `python -m ml4t.diagnostic.inspect --open --output-dir research/reports`.
To open one entry, pass its generated HTML file to the same command.

The command requests a graphical browser directly. A request does not
establish that the page loaded. Check the window title and a chart before
reporting delivery. Without a supported browser, the command reports a
launch failure and gives the path. The report remains on disk. From a
remote terminal, transfer the private folder securely to the desktop and
open its index there.

## Share selected aggregates with a local site

Keep the HTML and companion JSON in the private report directory. Both
contain sensitive data. Give an existing site renderer only the fields
its owner approved. For example, using the report above:

```python
from ml4t.diagnostic.report_delivery import open_report, report_summary

preview = report_summary(report, fields=("observations", "total_return"))
# On the workstation, open_report(report) requests the local detail.
```

Other return fields include `cagr` and `sharpe_ratio`. For session amounts,
select `net_pnl` and `currency`. Both formats support `max_drawdown` in
the input units and the original sign convention. An unavailable field
raises an error. Even aggregate values can disclose a strategy result.
Apply the site's own review and minimum sample rules before sharing.

Keep the lookup from your local run to the returned report path on the
workstation. The helpers check catalog membership, the run ID and the
HTML digest saved with the observations. Regenerate older individual
reports to add that digest. These checks catch stale or mixed files.
Use only trusted folders.

## Inspect profit and loss without starting capital

When the producer saves signed currency increments, use a single strategy and
one observation per session. Set the currency explicitly to keep these
amounts separate from decimal returns.

```python
import polars as pl
from ml4t.diagnostic import inspect_backtest

ledger = pl.DataFrame({
    "session": ["2025-01-02", "2025-01-03", "2025-01-07"],
    "net": [-9.0, None, 13.0],
    "gross": [-7.0, None, 12.0],
    "idle": [False, True, False],
})
report = inspect_backtest(ledger, pnl_currency="USD", title="Session ledger")
```

For a CSV or Parquet file with the same columns, run
`python -m ml4t.diagnostic.inspect sessions.csv --pnl-currency USD`.
Use strictly increasing ISO dates with no duplicates. The producer must
resolve timestamps to session dates. Declare `idle=true` only for a confirmed
inactive session with zero P&L. Blank amounts on that row count as zero.
January 6 is absent in this example and stays unobserved.

The first loss creates a drawdown of USD 9 from the zero starting balance.
The final cumulative net P&L is USD 4. Click a point on either path to
inspect that date. Use **Previous** and **Next** to step through observed
sessions. The bars show nearby sessions. A triangle marks a capped bar.
Hover for its actual value, select **Full scale** to see the extreme, or use
**Reset view** to restore the original window and scale.

Supply any of `positions`, `orders` and `filled_orders` as nonnegative integer
counts for each session. Count distinct orders with fills among that session's
orders. Optional costs equal gross minus net, including negative costs when execution improves the
result. If you supply both `gross` and `cost`, they must reconcile to `net`
on each date. Use consistent precision. No cost is deducted again.

## What to supply

| Input | Analysis |
|---|---|
| Live Backtest result or its `to_parquet` directory | Returns, recorded trades, costs and account exposures where available. Capture `holdings_sampling="bar"` for position analysis. |
| Research directory with `daily_returns.parquet` or `equity.parquet` | Performance and drawdowns. Add `trades.parquet`, `fills.parquet` and `portfolio_state.parquet` independently. |
| Dated pandas Series, pandas or Polars frame, or return parquet | Supply `date` or `timestamp` and a decimal `daily_return`, `net_return`, `return`, `returns` or `return_pct`. Set `periods_per_year=12` for monthly returns. |
| Course directory with `07_backtest.parquet` | Uses net period returns and the benchmark on that clock. Reads corresponding `07_backtest_` trade, fill and portfolio state files. If the period table is missing, performance starts at the first recorded `07_backtest_equity.parquet` value. Other available records remain usable independently. |
| Dated `benchmark=` Series or `benchmark_return` column | Comparison on matching strategy dates. Unlabelled arrays must already be in observation order. |
| `predictions.parquet` and optional signals or weights | Prediction diagnostics where outcomes are available. Weights alone cannot establish model skill. |
| `signal_panel=` | Pass the [prepared Alphalens panel](migration.md) to add returns, information coefficient and turnover charts. |
| `factor_data=` or aligned `factors.parquet` | Estimated factor attribution from decimal factor returns, timestamp and optional RF column. Supply exactly the strategy observation dates. |

Missing files limit only analyses that rely on them. Expand the additional
data notice to see what is missing. A partial export can have unverified
daily returns if its equity or holdings provenance was lost. Restore the
original artifacts before relying on those figures. Invalid present components
and incompatible dates are errors. An absent observation is never a zero return.
If an explicitly requested signal or prediction file is absent, inspection
also looks for the run's retained inputs and identifies the missing file.
Inspect the notice before comparing runs. An available weights table
describes allocations and cannot establish predictive skill.

## Connect signals to a portfolio report

Pass a [prepared factor panel](migration.md#alphalens-factor-analysis) as
`signal_panel=` to `inspect_backtest`. Use a pandas index named `date` and
`asset`, the original `factor` and `factor_quantile`, and forward returns
labelled by their actual horizons, such as `1D` and `5D`. The same argument
works with a currency ledger. Keep the producer's session clock and factor
direction explicit.

Open **Signals** to inspect returns by quantile, information coefficients
and turnover. The caption and `signal_coverage` in the report JSON give the
panel size, outcomes by horizon and overlap with the account by calendar
date. The plots use the full prepared panel. With no shared dates, the
report omits the panel and explains why. Overlap alone cannot establish
which forecasts led to fills.

For a return history, check **Validation** for the observation count,
annualization and score source. The automatic probabilistic Sharpe ratio
concerns one strategy. To assess selection across trials, compute
`deflated_sharpe_ratio` from the actual trial returns and pass its
`probability` as `metrics={"dsr_probability": score}`. Keep the cohort
and evaluation assumptions with the run. A currency ledger alone supplies
no return denominator for this inference.

| Research question | Where to look |
|---|---|
| Which holdings and transactions drove the outcome? | Inspect the captured portfolio with bar holdings and fills. Use [account reports](migration.md#pyfolio-portfolio-and-performance-analysis) for round trips and capacity. |
| What happened around individual events? | Use [the Alphalens event sheets](migration.md#alphalens-factor-analysis) with dated events and the corresponding prices. |
| How sensitive are benchmark or tail metrics to definitions? | Compare [metric definitions and inputs](empyrical-migration.md) before interpreting differences. |

## Check batch outcomes

The CLI prints the generated file locations and input notes. It also writes
one local `outcomes/<run_id>.json` per input. The ID follows the resolved
source path and, for P&L, the currency. Read the latest outcome before
opening an older file. A failed refresh leaves the previous working report
in the library.

| Status | Meaning |
|---|---|
| `complete` | Inspection completed with no additional input notes for this mode. |
| `partial` | Use the report now. Read `notes` for unavailable panels or limitations. |
| `failed` | This attempt produced no new report. Read `error` and correct the input or destination. |

The command continues with the remaining paths and exits with a nonzero
status if a run failed. The Python API still returns the HTML path and
raises on invalid input. Its companion JSON includes `run_id`, `status`
and `notes`. Keep these files private alongside the HTML.

Use a dedicated local output directory. Only one writer can update an
index at a time. After a reported write failure the previous files are
restored. If a process is forcibly terminated during publication, inspect
the files and confirm no writer is active before clearing a leftover
`.report-update` directory. The library does not watch directories,
contact providers or publish results.

## Generate an HTML report

For a single report with custom sections, use the renderer directly.
Install the `viz` extra. This example uses synthetic daily returns.

```python
from pathlib import Path

import numpy as np

from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet

rng = np.random.default_rng(42)
daily_returns = rng.normal(loc=0.0005, scale=0.01, size=252)

output = Path("backtest_report.html")
html = generate_backtest_tearsheet(
    returns=daily_returns,
    template="quant_trader",
    theme="default",
    output_path=output,
    periods_per_year=252,
)

assert output.exists()
assert "plotly" in html.lower()
print(f"Wrote {output}")
```

Open the file and compare Sharpe, drawdown and any reported trial count with the source.

Automatic statistical validation from one return series uses the single-strategy
Probabilistic Sharpe Ratio (PSR). Supplying `n_trials` alone cannot estimate the
dispersion of Sharpe ratios across a search. Counts above one emit a
`RuntimeWarning` when no precomputed DSR score is supplied; the report retains
the PSR fallback instead of inventing repeated trials.

For multiple-trial DSR, use
[`deflated_sharpe_ratio` on the actual trial returns](../methods/deflated-sharpe-ratio.md)
and supply its `probability` as `metrics["dsr_probability"]`. The report's return
series must describe the same selected strategy. A precomputed score is retained;
the supplied count is not a substitute for the underlying cohort.

Set `periods_per_year` from the cadence of the return observations, not the
number of observations or the rebalance frequency. Use 12 for monthly returns,
252 for a declared daily trading-year convention, or 365 for daily continuous
returns. The value must be a positive integer. It is a numerical convention,
not evidence that an expected calendar/bar grid is complete.

The same override is available on `BacktestTearsheet`, `export_workspaces`,
`generate_tearsheet_from_result`, and `generate_tearsheet_from_run_artifacts`.
Without an override, profile reports inherit the profile's annualization scale;
raw-return reports use the documented 252-period daily convention at every
sample length. Computed metrics, benchmark comparisons, rolling plots, factor
analysis and statistical-validation sections use that scale. Profile reports recompute performance on the
selected return sample. Any supplied trial statistics must use the same convention. Reports record the scale
in their methodology section and the `ml4t-periods-per-year` HTML metadata.

In 0.1.9 and earlier, raw reports with fewer than 100 observations incorrectly
selected a 12-period scale. That published release remains unchanged; this
correction applies to subsequent source revisions. Portfolio input alignment,
calendar selection and full Pyfolio/Alphalens capability coverage are separate
requirements, not guarantees established by report generation.

### Keep calendar omission distinct from disabling aggregation

Unreleased after 0.1.9, the lazy Backtest bridge uses the shared calendar
contract: an explicit argument overrides declared producer feed metadata, then
the default is NYSE. Omitting `calendar` inherits that resolution. Explicit
`calendar=None` instead keeps the producer's observation-level returns and exact
timestamp keys, without daily/session aggregation. It does not mean "inherit the
engine calendar". No return is reconstructed from NAV by this choice.

For an existing `result = engine.run()`, choose the return scale explicitly:

```pycon
>>> from ml4t.diagnostic.integration import analyze_backtest_result
>>> observed = analyze_backtest_result(result, calendar=None, periods_per_year=252)
>>> observed.resolved_calendar is None
True
>>> observed.daily_returns.equals(result.to_returns_series().alias("daily_return"))
True
```

Here 252 declares a daily trading-year convention for already-daily observations;
use the scale appropriate to the actual return cadence. Backtest observation-mode
metrics and reports reject a missing scale. The same `periods_per_year` override reaches
`compute_metrics_from_result`, `portfolio_analysis_from_result`, artifact profiles
and HTML reports. Passing a descriptive report calendar that conflicts with the
resolved analysis calendar is rejected before writing an output file.

The runnable `examples/legacy_migration_comparison.py --task exposure` exercises
this bridge on actual engine output. The captured calendar regression uses a
Sunday-night CME run: omission retains the declared CME calendar while explicit
None retains all three observed bars. Neither a selected scale nor three received
bars establishes a complete exchange grid. The optional producer remains optional
for ordinary supplied-return analysis.

## Choose a template

Profile attribution bars and contributor rankings use signed cash P&L. The
table's "Share of net P&L" is a separate ratio: a losing total can give a
losing asset a positive share, so its sign does not determine profit/loss
colors or rankings. Undefined shares display `N/A`; defined zero cash P&L
remains zero. Standalone share-only contributor inputs use neutral colors
and report unavailable values explicitly.
On narrow screens, the attribution panel scrolls horizontally to keep all table
labels and values readable.

| Template | Primary content |
|----------|-----------------|
| `quant_trader` | Trades, performance, and model diagnostics |
| `hedge_fund` | Performance, costs, and reporting context |
| `risk_manager` | Risk and statistical validation |
| `full` | Every available section |

Use `BacktestProfile` when you have normalized trades, returns, positions,
costs, predictions, and factor results. Use
`generate_tearsheet_from_result` for an `ml4t-backtest` result. The integration
normalizes the backtest object before rendering.

In unreleased source after 0.1.9, `include_statistical=False` on
`generate_tearsheet_from_result` or `generate_backtest_tearsheet` omits
inferential validation calculations, credibility/validity panels, confidence
intervals, minimum track record, Sharpe bootstrap and statistical summary KPIs.
Ordinary performance, trading and descriptive drawdown analysis remain.
The default is `True`. Previously the bridge silently ignored `False`.

For contract fills, provide the declared point-value multiplier. The Backtest
bridge uses a fill's explicit `multiplier` when present, otherwise the producer's
trade multiplier for that asset. Conflicting trade declarations or missing,
nonfinite or nonpositive declared multipliers raise an error. Direct
`compute_activity_metrics` callers can supply the corresponding `trades_df`.
Legacy inputs with no multiplier declaration retain cash-per-unit prices; they
do not establish support for contract prices quoted in points.

Filled notional is the absolute cash value of quantity times execution price times multiplier.
Slippage quoted in price points uses the same multiplier; commission is already
cash and is not multiplied again. In the tested one-contract example, price
100 and multiplier 50 produce $5,000 notional and 0.50 turnover against $10,000
end-observation NAV. With 0.5 points of slippage and $2 commission, implementation
cost is $27, not $2.50. Activity and symbol attribution use the same units and
leave producer tables unchanged.

These activity ratios use the NAV at the matched observed timestamp. They do
not establish exchange-session aggregation, Pyfolio's average-gross-book
denominator, or beginning-session-NAV return scenarios. Those workflows require
separate input and calendar contracts.
For supplied accounts, the unreleased native
[transaction workflow](migration.md#analyze-actual-transactions-and-incremental-costs)
provides explicit beginning-NAV/average-gross-book turnover and extra-bps scenarios.
It does not change this profile's matched-observation default.

The Cost Sensitivity panel (`hedge_fund` and `full` templates) scales the
commission and slippage the backtest actually paid. `BacktestProfile.cost_returns`
charges each fill's implementation cost to its equity observation and aggregates
it to the periods of `daily_returns`, so `daily_returns + cost_returns` is the
return before costs. The panel plots `daily_returns + (1 - k) * cost_returns` for
cost multiples `k`: zero is the return before costs, "Current" (`k = 1`) reproduces
the reported Sharpe ratio and CAGR, and the x axis is `k` times the realized cost
in bps of traded notional. Each point approximates a re-run at that cost; it does
not compound the cost difference or re-size positions. A report built from returns
alone omits the panel, because returns do not state their cost content. Direct
`plot_cost_sensitivity` callers pass either net returns with `realized_costs=`, or
gross returns with the published defaults of 10 bps and 252 full-equity trades per year.
Use `base_costs_bps=` and `trades_per_year=` to override either assumption.

Saved target weights do not establish executed quantities, prices or account
cash. Unreleased artifact loading now leaves execution and occupancy panels
unavailable when `fills.parquet` or `portfolio_state.parquet` is absent, rather
than manufacturing fills at price 1 or deriving cash as NAV times one minus gross
weight. Saved weights remain available as intended signals. Real execution and
account-state artifacts continue to take precedence.

Trade profit factor divides gross positive lifecycle cash P&L by gross loss
magnitude. Empty or all-flat samples have an unavailable `0/0` ratio, displayed
as `N/A`, rather than zero or infinity. Gains without losses retain infinity;
losses without gains retain zero. Unreleased source after 0.1.9 preserves this
availability through native profiles, the computed Backtest bridge and reports,
even when legacy producer metrics use zero for the missing sample. Producer
tables and metrics remain unchanged. Existing lifecycle eligibility is retained;
this is not the separate ratio of positive and negative period returns.
When the default bridge prefers the producer's closed-trade statistics, an
open-only account also has an unavailable ratio. Direct native lifecycle
metrics can still include marked P&L through their existing all-open fallback;
the repair does not reclassify either sample or change their trade counts.

PDF export also depends on the browser and rendering packages documented in the
[installation guide](../getting-started/installation.md).
A headless environment can verify HTML generation without claiming that
browser-dependent PDF export was exercised.
For charts without mathematical typesetting, explicitly disable MathJax before
exporting to avoid loading its default external script:

```python
import plotly.io as pio

pio.defaults.mathjax = False
```

The isolated PDF worker preserves this explicit setting. `None` and `True`
retain Kaleido's default MathJax resource; disabling MathJax does not change other
external resources that a chart may require, such as geographic data.
If rendering fails, the exporter attempts browser shutdown before its bounded
process cleanup and preserves the rendering error. An incomplete export does
not publish a partial PDF. A failed or hung browser close still requires verified
termination of the owned process tree before temporary profiles can be removed.

### Known Windows PDF cleanup limitation

Intermittent Windows browser shutdown failures remain under investigation in
[issue 112](https://github.com/ml4t/diagnostic/issues/112), including in the 0.2
release series. The exporter can report that an owned browser process did not
reach terminal state within its cleanup deadline, and temporary browser/profile
resources may remain. It reports an error instead of publishing a partial PDF.
HTML reports remain an alternative when PDF export fails.

Version 0.2.1 repairs a separate Windows pipe shutdown defect and requires patched
pypdf versions. Those fixes do not establish a cause or repair for the intermittent
native cleanup failure. Diagnostic 0.2 supports Python 3.12 through 3.14.

See the [visualization API](../api/index.md#visualization) and the book's
[performance reporting notebook](https://github.com/stefan-jansen/machine-learning-for-trading/blob/2d6e8f95eeccaee66906245606471f570b5807e5/16_strategy_simulation/09_performance_reporting.ipynb),
which directly calls Diagnostic in a longer backtest workflow. For Pyfolio
inputs, use the [migration guide](migration.md#pyfolio-portfolio-and-performance-analysis).

## Compare a simulated order with paper execution

Export the order evidence from Backtest and Live, then pass both exports to
`ml4t.diagnostic.integration.compare_order_traces`. Select the shared
`child_intent_id` and supply the reporting currency. To compare implementation
shortfall, also supply the decision price and a common terminal price.

The report keeps account checkpoints separate from the cost of the selected
order. It follows explicit replacement links and counts each identified
incremental execution once. Unlinked executions, missing execution identities,
and gaps between cumulative state and known fills appear under `unresolved`.
Missing fees, quote currency, multiplier, or benchmark prices leave the
affected cost fields unset.

To break execution cost into delay, spread and price versus touch, pass an
`ArrivalQuote` for each run with an observed bid, ask, currency and timestamp
on that run's execution clock. The quote must be for the same instrument and
currency and fall between the decision and every linked execution. Missing
or incompatible quotes leave those components unset. The trace may also carry
`market_data_sha256` to identify each run's frozen market input. When both
identities are present and differ, the report marks the difference before
comparing execution outcomes.
