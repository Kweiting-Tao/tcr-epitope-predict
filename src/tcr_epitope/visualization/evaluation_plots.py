"""Evaluation and comparison visualizations for ML models.

Generates publication-quality figures including:
    - ROC curves (per model, per embedding method)
    - Precision-Recall curves
    - Confusion matrices
    - Model comparison heatmaps
    - BNN uncertainty calibration plots
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    auc,
    precision_recall_curve,
    roc_curve,
)

logger = logging.getLogger(__name__)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_roc_comparison(
    results: list[dict],
    output_path: Path,
    title: str = "ROC Curve Comparison",
) -> None:
    """Plot ROC curves for multiple models on a single figure.

    Parameters
    ----------
    results : list[dict]
        Each dict: {"name": str, "y_true": array, "y_score": array}.
    output_path : Path
        Path to save the figure.
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for result, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(result["y_true"], result["y_score"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{result["name"]} (AUC={roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved ROC comparison: {output_path}")


def plot_pr_comparison(
    results: list[dict],
    output_path: Path,
    title: str = "Precision-Recall Curve Comparison",
) -> None:
    """Plot Precision-Recall curves for multiple models."""
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for result, color in zip(results, colors):
        precision, recall, _ = precision_recall_curve(result["y_true"], result["y_score"])
        ap = auc(recall, precision)
        ax.plot(recall, precision, color=color, lw=2,
                label=f'{result["name"]} (AP={ap:.3f})')

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved PR comparison: {output_path}")


def plot_model_comparison_heatmap(
    metrics_df: pd.DataFrame,
    output_path: Path,
    title: str = "Model Performance Comparison",
) -> None:
    """Heatmap comparing models across metrics and embedding methods.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Columns: model, embedding, roc_auc, f1, accuracy, mcc, etc.
    output_path : Path
        Path to save figure.
    title : str
        Plot title.
    """
    metric_cols = [c for c in metrics_df.columns
                   if c in ("roc_auc", "average_precision", "f1", "accuracy", "mcc")]

    if not metric_cols:
        logger.warning("No metric columns found for heatmap")
        return

    # Create pivot: rows = model+embedding, columns = metrics
    metrics_df = metrics_df.copy()
    metrics_df["model_label"] = metrics_df["model"] + " + " + metrics_df["embedding"]
    pivot = metrics_df.set_index("model_label")[metric_cols]

    fig, ax = plt.subplots(figsize=(10, max(6, len(pivot) * 0.4)))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
        linewidths=0.5, vmin=0.5, vmax=1.0,
    )
    ax.set_title(title)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Model + Embedding")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved model comparison heatmap: {output_path}")


def plot_bnn_uncertainty(
    y_true: np.ndarray,
    y_pred_samples: np.ndarray,
    output_path: Path,
    title: str = "BNN Prediction Uncertainty",
) -> None:
    """Visualize BNN prediction uncertainty via posterior samples.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred_samples : np.ndarray
        Shape (n_samples, n_posterior_draws) - predicted probabilities.
    output_path : Path
        Output path.
    title : str
        Plot title.
    """
    mean_pred = y_pred_samples.mean(axis=1)
    std_pred = y_pred_samples.std(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Uncertainty vs correctness
    correct = (mean_pred.round() == y_true).astype(float)
    axes[0].scatter(mean_pred, std_pred, c=correct, cmap="RdYlGn",
                    alpha=0.5, s=10, edgecolors="none")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Prediction Uncertainty (std)")
    axes[0].set_title("Uncertainty vs Prediction")
    axes[0].axhline(y=std_pred.mean(), color="red", linestyle="--", alpha=0.5)

    # Calibration
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_means = []
    bin_true = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (mean_pred >= lo) & (mean_pred < hi)
        if mask.sum() > 0:
            bin_means.append(mean_pred[mask].mean())
            bin_true.append(y_true[mask].mean())

    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].scatter(bin_means, bin_true, s=50, zorder=5, color="steelblue")
    axes[1].plot(bin_means, bin_true, color="steelblue", alpha=0.7)
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Fraction of Positives")
    axes[1].set_title("Calibration Plot")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved BNN uncertainty plot: {output_path}")
