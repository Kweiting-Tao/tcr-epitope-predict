"""Radar (spider) chart for multi-metric model comparison.

Creates a circular radar plot with 6 axes — one per evaluation metric —
to visually compare model performance across all dimensions at once.
Useful for presentations and interviews to give an immediate impression
of each model's strengths and weaknesses.

Metrics typically shown:
    AUC-ROC, Average Precision, F1, Accuracy, MCC, 1-ECE (calibration)
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default metrics for the 6 radar axes
DEFAULT_METRICS = [
    "roc_auc",
    "average_precision",
    "f1",
    "accuracy",
    "mcc",
    "calibration",  # 1 - ECE, so higher is better
]

# Human-readable labels for radar axes
METRIC_LABELS = {
    "roc_auc": "AUC-ROC",
    "average_precision": "Avg Precision",
    "f1": "F1 Score",
    "accuracy": "Accuracy",
    "mcc": "MCC",
    "calibration": "Calibration\n(1−ECE)",
}


def _normalize_mcc(mcc: float) -> float:
    """Normalize MCC from [-1, 1] to [0, 1] for radar chart."""
    return (mcc + 1) / 2


def plot_radar_chart(
    metrics_df: pd.DataFrame,
    output_path: Path,
    metrics: list[str] | None = None,
    title: str = "Model Performance Comparison",
    fill_alpha: float = 0.15,
    line_width: float = 2.0,
) -> None:
    """Create a radar/spider chart comparing multiple models.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Must contain columns: "model", "embedding", and the metric columns.
        Optionally "ece" for calibration (will be converted to 1−ECE).
    output_path : Path
        Path to save the figure.
    metrics : list[str] | None
        Which metrics to include. Defaults to DEFAULT_METRICS.
    title : str
        Chart title.
    fill_alpha : float
        Transparency of the filled area.
    line_width : float
        Width of the radar polygon line.
    """
    if metrics is None:
        metrics = DEFAULT_METRICS.copy()

    # Ensure calibration column exists
    if "calibration" in metrics and "calibration" not in metrics_df.columns:
        if "ece" in metrics_df.columns:
            metrics_df = metrics_df.copy()
            metrics_df["calibration"] = 1.0 - metrics_df["ece"]
        else:
            metrics = [m for m in metrics if m != "calibration"]

    # Filter to available metrics
    available = [m for m in metrics if m in metrics_df.columns]
    if len(available) < 3:
        logger.warning(f"Need at least 3 metrics for radar chart, got {len(available)}")
        return

    metrics = available
    n_metrics = len(metrics)
    labels = [METRIC_LABELS.get(m, m) for m in metrics]

    # Compute angles for each axis
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    # Model labels
    metrics_df = metrics_df.copy()
    if "embedding" in metrics_df.columns:
        metrics_df["label"] = (
            metrics_df["model"]
            + "\n"
            + metrics_df["embedding"].str.replace("epi_", "").str.replace("+tcr_", " + ")
        )
    else:
        metrics_df["label"] = metrics_df["model"]

    # Color palette — distinct, colorblind-friendly
    n_models = len(metrics_df)
    cmap = plt.cm.get_cmap("tab10", max(n_models, 10))
    colors = [cmap(i) for i in range(n_models)]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for idx, (_, row) in enumerate(metrics_df.iterrows()):
        values = []
        for m in metrics:
            v = row.get(m, 0)
            if pd.isna(v):
                v = 0
            # Normalize MCC to [0, 1] range
            if m == "mcc":
                v = _normalize_mcc(v)
            values.append(float(v))
        values += values[:1]  # close polygon

        ax.plot(
            angles, values, "o-", color=colors[idx], lw=line_width, label=row["label"], markersize=5
        )
        ax.fill(angles, values, color=colors[idx], alpha=fill_alpha)

    # Style the chart
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")

    # Radial grid
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, alpha=0.6)
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(True, alpha=0.3)

    # Legend outside the chart
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.15, 1.1),
        fontsize=9,
        framealpha=0.9,
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=25)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved radar chart: {output_path}")


def plot_radar_by_embedding(
    metrics_df: pd.DataFrame,
    output_dir: Path,
    metrics: list[str] | None = None,
) -> None:
    """Generate one radar chart per embedding method.

    Useful when you have many model × embedding combinations and a
    single chart would be too crowded.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Full results with model, embedding, and metric columns.
    output_dir : Path
        Directory for output figures.
    metrics : list[str] | None
        Metrics to include on axes.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if "embedding" not in metrics_df.columns:
        plot_radar_chart(
            metrics_df,
            output_dir / "radar_all_models.png",
            metrics=metrics,
            title="Model Comparison",
        )
        return

    embeddings = metrics_df["embedding"].unique()
    for emb in embeddings:
        subset = metrics_df[metrics_df["embedding"] == emb].reset_index(drop=True)
        safe_name = emb.replace("+", "_").replace(" ", "_").replace("/", "_")
        plot_radar_chart(
            subset,
            output_dir / f"radar_{safe_name}.png",
            metrics=metrics,
            title=f"Model Comparison — {emb}",
        )

    # Also one combined chart with all models
    plot_radar_chart(
        metrics_df,
        output_dir / "radar_all_models.png",
        metrics=metrics,
        title="All Models — Performance Comparison",
    )
