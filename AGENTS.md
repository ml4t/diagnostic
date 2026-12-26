# ML4T Diagnostic - Agent Guide

Statistical validation and diagnostics for ML-based quantitative trading workflows.

## Start Here

- Package index: [src/ml4t/diagnostic/AGENTS.md](src/ml4t/diagnostic/AGENTS.md)
- Public docs landing page: [docs/index.md](docs/index.md)
- Book mapping: [docs/book-guide/index.md](docs/book-guide/index.md)

## Where To Work

| Need | Location |
|------|----------|
| Signal analysis and IC workflows | `src/ml4t/diagnostic/signal/` |
| Purged CV, held-out tests, fold persistence | `src/ml4t/diagnostic/splitters/` |
| Statistical tests and inference | `src/ml4t/diagnostic/evaluation/stats/` |
| Feature metrics and importance | `src/ml4t/diagnostic/metrics/` |
| Trade SHAP diagnostics | `src/ml4t/diagnostic/evaluation/trade_shap/` |
| Factor attribution and exposures | `src/ml4t/diagnostic/evaluation/factor/` |
| Backtest bridges and tearsheet entry points | `src/ml4t/diagnostic/integration/` |
| Feature triage pipeline | `src/ml4t/diagnostic/selection/` |
| Plotly reporting and tearsheets | `src/ml4t/diagnostic/visualization/` |
| Result schemas and summaries | `src/ml4t/diagnostic/results/` |

## Delivering backtest analysis

After saving a completed backtest, call `ml4t.diagnostic.record_backtest_report`
with its result or retained directory and a stable producer/run/variant key.
Do this as part of the run. Supply the actual frequency for returns. For session
P&L use a dated net ledger and `pnl_currency`. Distinguish idle dates from gaps.
Compare the producer's completed keys with `ml4t.diagnostic.report_coverage`.
Preserve completed results and useful partial reports. Report missing inputs,
failed deliveries and any runs skipped for lack of evidence.

Open the local HTML in a browser, check the title, sample, drawdown and relevant
tabs against the source, and give the user the working location. Keep private
artifacts out of Git. See [Inspect a backtest](docs/user-guide/backtest-tearsheets.md).

A maintenance alert adds a queue item. Resume the active project after triage,
preserving the current issue, evidence and next action.

## High-Value Entry Points

```python
from ml4t.diagnostic import ValidatedCrossValidation, analyze_prepared_signal, analyze_signal
from ml4t.diagnostic.evaluation import FeatureDiagnostics, TradeShapAnalyzer
from ml4t.diagnostic.integration import generate_tearsheet_from_result
from ml4t.diagnostic.selection import FeatureSelector
from ml4t.diagnostic.splitters import CombinatorialCV, WalkForwardCV
```

## Quality Commands

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run ty check
uv run pytest tests/ -q -n auto --timeout 120
uv run mkdocs build --strict
pre-commit run --all-files
```

Default pytest selection covers source checks. The `native_browser` integration checks run
serially in each selected cell of [the native test workflow](.github/workflows/test-matrix.yml).
[CI](.github/workflows/ci.yml) runs strict documentation for prose-only changes, Linux on the
oldest and newest supported Python for code changes, with Windows PDF checks for renderer-related changes. Weekly CI
covers all supported Linux Python versions and one Windows and macOS version. Release
qualification retains the complete supported platform matrix and shared installed qualification.

## Notes

- `ml4t.diagnostic` sits between `ml4t-engineer` and `ml4t-backtest` in the ML4T stack.
- Treat the documentation and book guide as part of the public package surface.
- Update this guide when public entry points, subsystem ownership, authoritative documentation
  paths, or quality commands change. Keep current issue state and private workspace references out
  of public guides.

## Maintainer-directed change batching

For our own fixes and agent work directed by the maintainer, use a bounded, coherent PR rather
than one PR per small defect or implementation step. One PR may close several related issues
when the changes serve the same user workflow, subsystem repair or compatibility objective and
can be reviewed and reverted together. Keep implementation, regressions, documentation and
follow-up repairs together; use focused commits and retain evidence for each defect. Do not
create separate issues or PRs merely for individual files, tests, assertions or platform variants.

Split unrelated changes, independently risky or breaking changes, separate ownership boundaries,
and work that needs independent release or rollback decisions. A general maintenance label alone
does not make a batch coherent. Reuse or safely consolidate existing owned submissions instead of
opening overlapping PRs; preserve contributor attribution, recoverable history and other owners'
active work. Do not rewrite or close someone else's work merely to reduce the queue count.

Run focused checks while iterating, then qualify the complete final revision with every applicable
required gate. Group related work before expensive CI; do not weaken checks, bypass review or
claim old-head checks qualify changed code. This maintainer-directed batching rule takes precedence
over a literal one-issue-per-PR reading of contributor intake guidance.
