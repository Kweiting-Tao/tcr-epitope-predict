"""Benchmarking and comparison of TCR-epitope prediction models.

Aggregates results from all models and embedding combinations,
applies post-hoc calibration, generates comparison visualizations
(including radar charts and reliability diagrams), and produces
a summary report.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tcr_epitope.evaluation.calibration import (
    calibrate_model_predictions,
    plot_calibration_summary,
    plot_reliability_diagram,
)
from tcr_epitope.visualization.evaluation_plots import (
    plot_model_comparison_heatmap,
    plot_pr_comparison,
    plot_roc_comparison,
)
from tcr_epitope.visualization.radar_chart import (
    plot_radar_by_embedding,
    plot_radar_chart,
)

logger = logging.getLogger(__name__)


def run_benchmark(
    results_dir: Path,
    output_dir: Path,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Run comprehensive benchmark comparison.

    Parameters
    ----------
    results_dir : Path
        Directory containing model_results.csv from prediction pipeline.
    output_dir : Path
        Directory for benchmark outputs.
    metrics : list[str]
        Which metrics to include in comparison.

    Returns
    -------
    pd.DataFrame
        Aggregated benchmark results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if metrics is None:
        metrics = ["roc_auc", "average_precision", "f1", "accuracy", "mcc"]

    # Load results
    results_path = results_dir / "model_results.csv"
    if not results_path.exists():
        logger.error(f"Results not found: {results_path}")
        return pd.DataFrame()

    df = pd.read_csv(results_path)
    logger.info(f"Loaded {len(df)} model evaluations")

    # 1. Summary table — include CI columns if present
    extra_cols = [c for c in ["auc_ci_lo", "auc_ci_hi", "split_strategy"] if c in df.columns]
    summary_cols = ["model", "embedding"] + [m for m in metrics if m in df.columns] + extra_cols
    summary = df[summary_cols].copy()
    summary = summary.sort_values("roc_auc", ascending=False)
    summary.to_csv(output_dir / "benchmark_summary.csv", index=False)

    # ---- Per-epitope summary + top 20 table ----
    per_epi_path = results_dir / "per_epitope_auc.csv"
    if per_epi_path.exists():
        per_epi = pd.read_csv(per_epi_path)
        # Focus on best model/embedding per (model, embedding) pair
        top20 = (
            per_epi.dropna(subset=["auc"])
            .sort_values("n", ascending=False)
            .groupby(["model", "embedding"])
            .head(20)
        )
        top20.to_csv(output_dir / "per_epitope_top20.csv", index=False)
        # Distribution figure
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 4))
            best_only = per_epi[(per_epi["model"] == "RandomForest")].dropna(subset=["auc"])
            if not best_only.empty:
                ax.hist(best_only["auc"], bins=20, color="#3498DB", edgecolor="white")
                ax.axvline(0.5, color="red", linestyle="--", label="chance")
                ax.set_xlabel("per-epitope AUC")
                ax.set_ylabel("# epitopes")
                ax.set_title("Random Forest — per-epitope ROC-AUC distribution")
                ax.legend()
                fig.tight_layout()
                fig.savefig(output_dir / "per_epitope_auc_hist.png", dpi=200)
                plt.close(fig)
        except Exception as e:
            logger.warning(f"per-epitope histogram failed: {e}")

    # ---- IEDB external validation merge ----
    iedb_path = results_dir / "iedb_validation_results.csv"
    if iedb_path.exists():
        iedb_df = pd.read_csv(iedb_path)
        iedb_df.to_csv(output_dir / "iedb_validation_results.csv", index=False)
        logger.info(f"IEDB results included: {len(iedb_df)} rows")
    logger.info(f"Benchmark summary saved: {output_dir / 'benchmark_summary.csv'}")

    # 2. Model comparison heatmap
    plot_model_comparison_heatmap(
        summary,
        output_dir / "model_comparison_heatmap.png",
        title="TCR-Epitope Prediction: Model Comparison",
    )

    # 3. ROC and PR curves (if y_true/y_score available)
    roc_data = []
    for _, row in df.iterrows():
        if "y_true" in row and "y_score" in row:
            try:
                y_true = (
                    json.loads(row["y_true"]) if isinstance(row["y_true"], str) else row["y_true"]
                )
                y_score = (
                    json.loads(row["y_score"])
                    if isinstance(row["y_score"], str)
                    else row["y_score"]
                )
                roc_data.append(
                    {
                        "name": f"{row['model']} ({row.get('embedding', 'unknown')})",
                        "y_true": np.array(y_true),
                        "y_score": np.array(y_score),
                    }
                )
            except (json.JSONDecodeError, TypeError):
                pass

    if roc_data:
        plot_roc_comparison(roc_data, output_dir / "roc_comparison.png")
        plot_pr_comparison(roc_data, output_dir / "pr_comparison.png")

    # ---- Post-hoc calibration ----
    logger.info("Running post-hoc calibration on all models")
    all_calibration = {}
    calibration_rows = []

    for _, row in df.iterrows():
        if "y_true" not in row or "y_score" not in row:
            continue
        try:
            y_true = json.loads(row["y_true"]) if isinstance(row["y_true"], str) else row["y_true"]
            y_score = (
                json.loads(row["y_score"]) if isinstance(row["y_score"], str) else row["y_score"]
            )
            y_true = np.array(y_true, dtype=float)
            y_score = np.array(y_score, dtype=float)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

        if len(y_true) < 20:
            logger.warning(f"Too few samples for calibration: {len(y_true)}")
            continue

        model_label = f"{row['model']} ({row.get('embedding', 'unknown')})"

        try:
            cal_results = calibrate_model_predictions(y_true, y_score)
            all_calibration[model_label] = cal_results

            # Save reliability diagram per model
            safe_name = (
                model_label.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
            )
            plot_reliability_diagram(
                cal_results,
                model_label,
                output_dir / f"reliability_{safe_name}.png",
            )

            # Collect ECE for summary
            for method_name, method_data in cal_results.items():
                calibration_rows.append(
                    {
                        "model": row["model"],
                        "embedding": row.get("embedding", "unknown"),
                        "calibration_method": method_name,
                        "ece": method_data["ece"],
                        "mce": method_data["mce"],
                        "brier": method_data["brier"],
                    }
                )

        except Exception as e:
            logger.warning(f"Calibration failed for {model_label}: {e}")

    if calibration_rows:
        cal_df = pd.DataFrame(calibration_rows)
        cal_df.to_csv(output_dir / "calibration_results.csv", index=False)
        logger.info(f"Calibration results saved: {output_dir / 'calibration_results.csv'}")

        # Calibration summary bar chart
        if all_calibration:
            plot_calibration_summary(all_calibration, output_dir / "calibration_summary.png")

        # Add ECE (uncalibrated) to the main summary for radar chart
        uncal_ece = cal_df[cal_df["calibration_method"] == "uncalibrated"][
            ["model", "embedding", "ece"]
        ].copy()
        summary = summary.merge(uncal_ece, on=["model", "embedding"], how="left")

    # ---- Radar chart ----
    logger.info("Generating radar charts")
    try:
        plot_radar_by_embedding(
            summary,
            output_dir / "radar",
            metrics=["roc_auc", "average_precision", "f1", "accuracy", "mcc", "calibration"],
        )
    except Exception as e:
        logger.warning(f"Radar chart generation failed: {e}")
        # Try without calibration metric
        try:
            plot_radar_chart(
                summary,
                output_dir / "radar" / "radar_all_models.png",
                metrics=["roc_auc", "average_precision", "f1", "accuracy", "mcc"],
                title="All Models — Performance Comparison",
            )
        except Exception as e2:
            logger.warning(f"Radar chart fallback also failed: {e2}")

    # 4. Best model summary
    if not summary.empty and "roc_auc" in summary.columns:
        best = summary.iloc[0]
        best_summary = {
            "best_model": best["model"],
            "best_embedding": best.get("embedding", "unknown"),
            "best_roc_auc": float(best["roc_auc"]),
            "total_models_evaluated": len(df),
            "unique_embeddings": int(df["embedding"].nunique()) if "embedding" in df.columns else 0,
        }
        # Add calibration info if available
        if "ece" in best:
            best_summary["best_ece_uncalibrated"] = (
                float(best["ece"]) if pd.notna(best["ece"]) else None
            )

        with open(output_dir / "best_model.json", "w") as fh:
            json.dump(best_summary, fh, indent=2)
        logger.info(
            f"Best model: {best['model']} + {best.get('embedding', '')} "
            f"(AUC={best['roc_auc']:.3f})"
        )

    return summary
