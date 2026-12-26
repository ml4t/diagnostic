# ML4T Diagnostic

Signal diagnostics, statistical validation, and backtest evaluation for
quantitative trading workflows.

`ml4t.diagnostic` tests signals, models, and backtest results for leakage,
overfitting, and multiple-testing bias within the ML4T package suite.

**Have a backtest?** [Inspect a live result, saved run or dated returns](user-guide/backtest-tearsheets.md).
Open the local report, compare strategies and see which additional inputs unlock more analysis.

## Start with an executable check

This example asks whether the best of three strategy variants remains
significant after accounting for selection.

```python
import numpy as np

from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

rng = np.random.default_rng(42)
returns = rng.normal(
    loc=[0.0002, 0.0005, 0.0001],
    scale=0.01,
    size=(252, 3),
)

result = deflated_sharpe_ratio(
    returns,
    frequency="daily",
    correlation_method="effective_rank",
    min_k_eff=2.0,
)

print(f"Model confidence score: {result.probability:.3f}")
print(f"Expected maximum Sharpe from noise: {result.expected_max_sharpe:.3f}")
print(f"Significant: {result.is_significant}")
```

With this fixed seed, the result reports `Significant: False` and a corrected
probability near 0.39. The selected variant does not clear a 95% significance
threshold after accounting for three trials. For a signal-analysis first run,
continue to the [synthetic quickstart](getting-started/quickstart.md).

## Choose the guide for your task

| Task | Guide |
|------|-------|
| Analyze cross-sectional predictions | [Quickstart](getting-started/quickstart.md) |
| Prevent leakage in time-series validation | [Cross-validation](user-guide/cross-validation.md) |
| Correct Sharpe and IC significance | [Statistical tests](user-guide/statistical-tests.md) |
| Control false discoveries across signals | [Statistical tests](user-guide/statistical-tests.md#false-discovery-rate-control) |
| Diagnose feature quality | [Feature diagnostics](user-guide/feature-diagnostics.md) |
| Select features systematically | [Feature selection](user-guide/feature-selection.md) |
| Inspect trades and recurring losses | [Trade analysis](user-guide/trade-analysis.md) |
| Generate HTML backtest reports | [Backtest tearsheets](user-guide/backtest-tearsheets.md) |
| Find examples in the public book | [Book Guide](book-guide/index.md) |
| Move from Alphalens or Pyfolio | [Migration guide](user-guide/migration.md) |

## Validation areas

The package separates four stages of analysis:

1. Feature diagnostics test stationarity, autocorrelation, distribution, and volatility.
2. Signal analysis measures information coefficient, quantile returns, spread, and turnover.
3. Backtest analysis applies DSR, PBO, RAS, FDR control, and trade-level diagnostics.
4. Portfolio analysis measures returns, drawdowns, risk, and factor attribution.

The [API reference](api/index.md) lists functions, classes, and parameters. The
[book guide](book-guide/index.md) maps the library to *Machine Learning for
Trading, Third Edition*.

## Install

```bash
pip install ml4t-diagnostic
```

See the [installation guide](getting-started/installation.md) for optional
visualization, dashboard, backtest, and data integrations.
