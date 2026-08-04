"""Statistical tests and confidence intervals for model comparison.

Implements:
    - Bootstrap 95% CI for ROC-AUC (and any metric)
    - DeLong's non-parametric test for comparing two correlated AUCs
    - Per-epitope AUC breakdown

References:
    DeLong, DeLong & Clarke-Pearson, "Comparing the Areas under Two or More
    Correlated Receiver Operating Characteristic Curves", Biometrics 44 (1988).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable = roc_auc_score,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap (point, lower, upper) for a binary-classification metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))

    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            vals.append(metric_fn(yt, ys))
        except ValueError:
            continue
    if not vals:
        return point, point, point
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return point, lo, hi


# ---- DeLong's test ----


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Midrank for tied values, as used in the DeLong implementation."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    """Fast DeLong: returns AUCs and their covariance matrix.

    Adapted from Xu Sun et al.'s open implementation of DeLong (2014 ICML).
    """
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive = predictions_sorted_transposed[:, :m]
    negative = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_test(
    y_true: np.ndarray,
    y_score_a: np.ndarray,
    y_score_b: np.ndarray,
) -> tuple[float, float, float]:
    """Return (auc_a, auc_b, p_value) for H0: AUC_a == AUC_b (two-sided)."""
    from scipy import stats

    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true)  # positives first
    y_true_sorted = y_true[order]
    m = int(y_true_sorted.sum())
    ya = np.asarray(y_score_a, dtype=float)[order]
    yb = np.asarray(y_score_b, dtype=float)[order]
    preds = np.vstack([ya, yb])
    aucs, cov = _fast_delong(preds, m)
    contrast = np.array([[1, -1]])
    var = float(contrast @ cov @ contrast.T)
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(p)


# ---- Per-epitope AUC ----


def per_epitope_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    epitopes: np.ndarray,
    min_samples: int = 10,
) -> pd.DataFrame:
    """Compute ROC-AUC per epitope, sorted by support.

    Useful to expose hidden class imbalance effects — a global AUC of 0.95
    can hide the fact that the model only works on one or two dominant
    epitopes.
    """
    df = pd.DataFrame({"y": y_true, "s": y_score, "epi": epitopes})
    rows = []
    for epi, sub in df.groupby("epi"):
        n = len(sub)
        n_pos = int(sub["y"].sum())
        n_neg = n - n_pos
        if n < min_samples or n_pos == 0 or n_neg == 0:
            auc = np.nan
        else:
            try:
                auc = float(roc_auc_score(sub["y"], sub["s"]))
            except ValueError:
                auc = np.nan
        rows.append({"epitope": epi, "n": n, "n_pos": n_pos, "n_neg": n_neg, "auc": auc})
    out = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    return out
