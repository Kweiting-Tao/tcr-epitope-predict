"""Wrapper for NetTCR-2.2 external prediction model.

NetTCR (Montemurro et al., 2021) is a published CNN-based model
for predicting TCR-epitope binding specificity using paired
alpha-beta CDR3 sequences.

This wrapper:
    1. Formats input data for NetTCR's expected format
    2. Calls the NetTCR prediction server or local installation
    3. Parses output into our standard evaluation format

Reference:
    Montemurro et al. "NetTCR-2.0 enables accurate prediction of
    TCR-peptide binding by using paired TCRα and TCRβ sequence data."
    Communications Biology 2021.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _check_nettcr_available() -> bool:
    """Check if NetTCR is installed locally."""
    try:
        result = subprocess.run(["nettcr", "--help"], capture_output=True, text=True, timeout=10)
        return result.returncode == 0 or "usage" in result.stderr.lower()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def prepare_nettcr_input(
    df: pd.DataFrame,
    output_path: Path,
    max_peptide_length: int = 11,
) -> Path:
    """Prepare input file in NetTCR format.

    NetTCR expects: peptide, CDR3a, CDR3b (tab-separated).

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: epitope, cdr3a, cdr3b.
    output_path : Path
        Path for formatted input file.
    max_peptide_length : int
        Maximum peptide length supported by NetTCR.

    Returns
    -------
    Path
        Path to formatted input file.
    """
    nettcr_df = df[["epitope", "cdr3a", "cdr3b"]].copy()
    nettcr_df = nettcr_df.rename(
        columns={
            "epitope": "peptide",
            "cdr3a": "CDR3a",
            "cdr3b": "CDR3b",
        }
    )

    # Filter by peptide length (NetTCR limitation)
    nettcr_df = nettcr_df[nettcr_df["peptide"].str.len() <= max_peptide_length]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nettcr_df.to_csv(output_path, sep="\t", index=False)
    logger.info(f"Prepared NetTCR input: {len(nettcr_df)} entries -> {output_path}")
    return output_path


def run_nettcr_prediction(
    input_path: Path,
    output_dir: Path,
    version: str = "2.2",
) -> pd.DataFrame | None:
    """Run NetTCR prediction.

    Parameters
    ----------
    input_path : Path
        NetTCR-formatted input file.
    output_dir : Path
        Directory for NetTCR output.
    version : str
        NetTCR version.

    Returns
    -------
    pd.DataFrame | None
        Predictions with binding scores, or None if NetTCR unavailable.
    """
    if not _check_nettcr_available():
        logger.warning(
            "NetTCR not available locally. Please install from: "
            "https://services.healthtech.dtu.dk/services/NetTCR-2.2/"
        )
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "nettcr_predictions.tsv"

    cmd = [
        "nettcr",
        "-f",
        str(input_path),
        "-o",
        str(output_file),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0 and output_file.exists():
            predictions = pd.read_csv(output_file, sep="\t")
            logger.info(f"NetTCR predictions: {len(predictions)} entries")
            return predictions
        else:
            logger.error(f"NetTCR failed: {result.stderr[:500]}")
            return None
    except Exception as e:
        logger.error(f"NetTCR execution error: {e}")
        return None


def evaluate_nettcr(
    predictions: pd.DataFrame,
    true_labels: np.ndarray,
    score_column: str = "prediction",
    threshold: float = 0.5,
) -> dict:
    """Evaluate NetTCR predictions against true labels.

    Parameters
    ----------
    predictions : pd.DataFrame
        NetTCR output with prediction scores.
    true_labels : np.ndarray
        True binding labels.
    score_column : str
        Column name for prediction scores.
    threshold : float
        Decision threshold.

    Returns
    -------
    dict
        Evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    y_score = predictions[score_column].values
    y_pred = (y_score > threshold).astype(int)

    n = min(len(true_labels), len(y_pred))
    y_true = true_labels[:n]
    y_pred = y_pred[:n]
    y_score = y_score[:n]

    metrics = {
        "model": "NetTCR-2.2",
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    except ValueError:
        metrics["roc_auc"] = 0.0
    try:
        metrics["average_precision"] = average_precision_score(y_true, y_score)
    except ValueError:
        metrics["average_precision"] = 0.0

    metrics["y_true"] = y_true.tolist()
    metrics["y_score"] = y_score.tolist()

    logger.info(f"NetTCR-2.2: AUC={metrics['roc_auc']:.3f}, F1={metrics['f1']:.3f}")
    return metrics
