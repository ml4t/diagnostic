"""Whole-cluster bootstrap for panel means, rank correlations and ROC areas."""

from collections.abc import Iterator
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

_BOOTSTRAP_CHUNK_CELLS = 4_000_000


def iter_cluster_counts(
    n_clusters: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> Iterator[NDArray[np.int64]]:
    """Yield blocks of cluster multiplicities, one row per bootstrap replicate.

    Each row counts how often each cluster is drawn when ``n_clusters`` clusters
    are sampled with replacement, so a statistic built from per-cluster sums is
    recomputed for a replicate by a matrix product with the row.
    """
    chunk = max(1, _BOOTSTRAP_CHUNK_CELLS // n_clusters)
    done = 0
    while done < n_bootstrap:
        b = min(chunk, n_bootstrap - done)
        draws = rng.integers(0, n_clusters, size=(b, n_clusters))
        offsets = (np.arange(b) * n_clusters)[:, None]
        counts = np.bincount((draws + offsets).ravel(), minlength=b * n_clusters)
        yield counts.reshape(b, n_clusters).astype(np.int64, copy=False)
        done += b


def _cluster_codes(clusters: ArrayLike) -> tuple[np.ndarray, int]:
    labels = np.asarray(clusters)
    if labels.ndim != 1 or not labels.size:
        raise ValueError("clusters must be a nonempty vector")
    codes, roster = pd.factorize(labels, sort=False)
    if np.any(codes < 0):
        raise ValueError("missing cluster label")
    return codes, len(roster)


def cluster_draws(clusters: ArrayLike, draws: int, seed: int | None = None) -> np.ndarray:
    """Return integer multiplicities with columns in first-observed cluster order."""
    _, size = _cluster_codes(clusters)
    if draws < 1:
        raise ValueError("draws must be positive")
    return np.concatenate(list(iter_cluster_counts(size, draws, np.random.default_rng(seed))))


def _midranks(groups: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    """Weighted midranks shifted by half a rank (which leaves correlation unchanged)."""
    totals = np.bincount(groups, weights=weights, minlength=size)
    return (totals.cumsum() - totals / 2)[groups]


def panel_replicates(
    clusters: ArrayLike,
    draws: ArrayLike,
    values: ArrayLike,
    outcomes: ArrayLike | None = None,
    *,
    statistic: Literal["mean", "spearman", "auc"] = "mean",
) -> np.ndarray:
    """Evaluate replicates without expanding rows. Supply scores then binary labels for AUC.

    Draw columns must follow the order clusters first appear in this panel. Inputs must
    be finite. Undefined correlations and single-class ROC areas produce NaN.
    """
    codes, size = _cluster_codes(clusters)
    counts = np.asarray(draws)
    if (
        counts.ndim != 2
        or counts.shape[1] != size
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or np.any(counts.sum(axis=1) != size)
    ):
        raise ValueError("draws must contain one whole roster of integer counts per replicate")
    x = np.asarray(values, dtype=float)
    if x.shape != codes.shape or not np.isfinite(x).all():
        raise ValueError("values must be finite and aligned with clusters")
    if statistic == "mean":
        if outcomes is not None:
            raise ValueError("mean accepts one vector")
        return (counts @ np.bincount(codes, weights=x)) / (counts @ np.bincount(codes))
    y = np.asarray(outcomes, dtype=float)
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("outcomes must be finite and aligned with scores")
    if statistic not in ("auc", "spearman"):
        raise ValueError("unknown panel statistic")
    if statistic == "auc" and not np.isin(y, [0, 1]).all():
        raise ValueError("AUC outcomes must be binary")
    levels, xgroups = np.unique(x, return_inverse=True)
    result = np.full(len(counts), np.nan)
    if statistic == "auc":
        # Aggregate positives/negatives at each score before integrating the ROC.
        for i, draw in enumerate(counts):
            weights = draw[codes]
            pos = np.bincount(xgroups, weights=weights * y, minlength=len(levels))
            neg = np.bincount(xgroups, weights=weights * (1 - y), minlength=len(levels))
            pairs = pos.sum() * neg.sum()
            if pairs:
                result[i] = pos @ (neg.cumsum() - neg / 2) / pairs
    else:
        ylevels, ygroups = np.unique(y, return_inverse=True)
        for i, draw in enumerate(counts):
            weights = draw[codes].astype(float)
            center = weights.sum() / 2
            rx = _midranks(xgroups, weights, len(levels)) - center
            ry = _midranks(ygroups, weights, len(ylevels)) - center
            scale = np.sqrt(np.sum(weights * rx * rx) * np.sum(weights * ry * ry))
            if scale:
                result[i] = np.sum(weights * rx * ry) / scale
    return result


def percentile_interval(
    replicates: ArrayLike, confidence: float = 0.95
) -> tuple[float, float, int]:
    """Return lower and upper equal-tail quantiles and number of nonfinite replicates."""
    values = np.asarray(replicates, dtype=float)
    if values.ndim != 1 or not 0 < confidence < 1:
        raise ValueError("supply a vector of replicates and a confidence between 0 and 1")
    finite = values[np.isfinite(values)]
    if not finite.size:
        return np.nan, np.nan, values.size
    tail = (1 - confidence) / 2
    low, high = np.quantile(finite, [tail, 1 - tail])
    return float(low), float(high), values.size - finite.size
