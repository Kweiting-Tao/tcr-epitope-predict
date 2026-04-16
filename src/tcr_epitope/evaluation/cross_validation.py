"""Cross-validation strategies for TCR-epitope prediction.

Implements epitope-grouped cross-validation to prevent data leakage.
Standard random splitting would allow the same epitope to appear in
both training and test sets, inflating performance estimates.

Per Nature Methods 2025: "epitope-grouped splitting is essential for
realistic performance estimation of TCR-epitope prediction models."
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

logger = logging.getLogger(__name__)


def epitope_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    epitopes: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate epitope-grouped cross-validation splits.

    Ensures that all TCRs for a given epitope are in the same fold,
    preventing information leakage between train and test sets.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    epitopes : np.ndarray
        Epitope identity for each sample (used as group).
    n_splits : int
        Number of CV folds.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of (train_idx, test_idx) tuples.
    """
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(sgkf.split(X, y, groups=epitopes))
    except ValueError:
        # Fall back to GroupKFold if stratification fails
        logger.warning("StratifiedGroupKFold failed, using GroupKFold")
        gkf = GroupKFold(n_splits=n_splits)
        splits = list(gkf.split(X, y, groups=epitopes))

    # Log split statistics
    for i, (train_idx, test_idx) in enumerate(splits):
        n_train_epi = len(set(epitopes[train_idx]))
        n_test_epi = len(set(epitopes[test_idx]))
        # Verify no overlap
        train_epi = set(epitopes[train_idx])
        test_epi = set(epitopes[test_idx])
        overlap = train_epi & test_epi
        if overlap:
            logger.warning(f"Fold {i}: {len(overlap)} epitopes overlap between train/test!")
        else:
            logger.debug(
                f"Fold {i}: train={len(train_idx)} ({n_train_epi} epitopes), "
                f"test={len(test_idx)} ({n_test_epi} epitopes), no overlap"
            )

    return splits


def epitope_disjoint_split(
    y: np.ndarray,
    epitopes: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
    min_test_epitopes: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce a train/test split where epitopes are completely disjoint.

    This is the critical fix for TCR-epitope benchmarking: a random stratified
    split allows the same epitope to appear in both train and test, so the
    model just memorizes epitope -> "bind" patterns. With an epitope-disjoint
    split the model must generalize to unseen epitopes, which is the real task.

    We greedily pick epitopes into the test set (shuffled order) until we've
    covered ~test_size of the rows. Both classes are preserved because shuffled
    negatives keep the same epitope distribution.

    Parameters
    ----------
    y : np.ndarray
        Labels (unused but kept for API symmetry).
    epitopes : np.ndarray
        Epitope identity per sample.
    test_size : float
        Target fraction of rows in the test set.
    seed : int
        Random seed.
    min_test_epitopes : int
        Minimum number of epitopes that must end up in the test set.

    Returns
    -------
    (train_idx, test_idx) : tuple of np.ndarray
    """
    rng = np.random.default_rng(seed)
    epitopes = np.asarray(epitopes)

    unique_epi, counts = np.unique(epitopes, return_counts=True)
    order = rng.permutation(len(unique_epi))
    unique_epi = unique_epi[order]
    counts = counts[order]

    total = counts.sum()
    target = int(total * test_size)

    test_epi: set = set()
    running = 0
    for epi, cnt in zip(unique_epi, counts):
        if running >= target and len(test_epi) >= min_test_epitopes:
            break
        test_epi.add(epi)
        running += cnt

    test_mask = np.isin(epitopes, list(test_epi))
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]

    train_epi_set = set(epitopes[train_idx])
    overlap = train_epi_set & test_epi
    if overlap:
        logger.warning(
            f"epitope_disjoint_split: {len(overlap)} epitopes still overlap (shouldn't happen)"
        )

    logger.info(
        f"Epitope-disjoint split: train={len(train_idx)} rows "
        f"({len(train_epi_set)} epitopes), test={len(test_idx)} rows "
        f"({len(test_epi)} epitopes), no epitope overlap"
    )
    return train_idx, test_idx
