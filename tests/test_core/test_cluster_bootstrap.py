import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ml4t.diagnostic.core.cluster_bootstrap import (
    cluster_draws,
    panel_replicates,
    percentile_interval,
)


def test_tied_rank_statistics_match_explicit_date_resampling():
    dates = ["b", "a", "b", "c", "a", "c"]
    codes = [0, 1, 0, 2, 1, 2]
    x = np.array([1.0, 0.0, 1.0, 2.0, 2.0, 3.0])
    y = np.array([0, 1, 1, 1, 0, 0])
    counts = cluster_draws(["b", "a", "c"], 20, 77)
    np.testing.assert_array_equal(counts, cluster_draws(["b", "a", "c"], 20, 77))
    mean = panel_replicates(dates, counts, x, statistic="mean")
    ic = panel_replicates(dates, counts, x, y, statistic="spearman")
    auc = panel_replicates(dates, counts, x, y, statistic="auc")
    for i, weights in enumerate(counts[:, codes]):
        xx, yy = np.repeat(x, weights), np.repeat(y, weights)
        assert np.isclose(mean[i], xx.mean())
        expected = spearmanr(xx, yy).statistic if np.ptp(xx) and np.ptp(yy) else np.nan
        np.testing.assert_allclose(ic[i], expected, equal_nan=True)
        np.testing.assert_allclose(auc[i], roc_auc_score(y, x, sample_weight=weights))


def test_within_date_dependence_widens_mean_interval():
    dates = np.repeat(np.arange(12), 25)
    values = (dates % 2).astype(float)

    def width(groups):
        draws = cluster_draws(np.unique(groups), 500, 42)
        lower, upper, dropped = percentile_interval(panel_replicates(groups, draws, values))
        assert dropped == 0
        return upper - lower

    assert width(dates) > 2 * width(np.arange(len(dates)))


def test_single_class_and_constant_score_report_undefined_replicates():
    counts = np.array([[2, 0], [0, 2], [1, 1]])
    for statistic in ["spearman", "auc"]:
        values = panel_replicates([0, 1], counts, [0, 1], [0, 1], statistic=statistic)
        np.testing.assert_allclose(values, [np.nan, np.nan, 1])
        assert percentile_interval(values) == (1.0, 1.0, 2)
