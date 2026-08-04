"""Post-hoc classifier calibration for TCR-epitope binding models.

Implements calibration methods from Silva Filho et al. (2023):
    - Platt scaling (logistic / sigmoid calibration)
    - Isotonic regression calibration
    - Reliability diagrams (calibration curves)
    - Expected Calibration Error (ECE) and related metrics

Post-hoc calibration is applied AFTER model training on a held-out
calibration set (or via cross-validation), adjusting predicted
probabilities so they better reflect true outcome frequencies.

Reference:
    Silva Filho T et al. "Classifier Calibration: a survey on how to
    assess and improve predicted class probabilities." Machine Learning
    112: 3211–3260 (2023).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_prob : array-like
        Predicted probabilities for the positive class.
    n_bins : int
        Number of bins.
    strategy : str
        Binning strategy: "uniform" (equal-width) or "quantile" (equal-count).

    Returns
    -------
    float
        ECE value in [0, 1]. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)

    if strategy == "quantile":
        quantiles = np.linspace(0, 1, n_bins + 1)
        bin_edges = np.percentile(y_prob, quantiles * 100)
        bin_edges = np.unique(bin_edges)
    else:
        bin_edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:], strict=False):
        if lo == hi:
            continue
        # Include right edge for the last bin
        if hi == bin_edges[-1]:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        n_b = mask.sum()
        if n_b == 0:
            continue
        acc_b = y_true[mask].mean()
        conf_b = y_prob[mask].mean()
        ece += (n_b / n) * abs(acc_b - conf_b)

    return float(ece)


def maximum_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Maximum Calibration Error (MCE) — worst-case bin miscalibration."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    max_err = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:], strict=False):
        if hi == bin_edges[-1]:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc_b = y_true[mask].mean()
        conf_b = y_prob[mask].mean()
        max_err = max(max_err, abs(acc_b - conf_b))
    return float(max_err)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score (mean squared error of probabilities)."""
    return float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))


# ---------------------------------------------------------------------------
# Calibration methods
# ---------------------------------------------------------------------------


def platt_scaling(
    y_true_cal: np.ndarray,
    y_prob_cal: np.ndarray,
    y_prob_test: np.ndarray,
) -> np.ndarray:
    """Apply Platt (sigmoid / logistic) scaling.

    Fits a logistic regression on log-odds of calibration predictions,
    then transforms the test predictions.

    Parameters
    ----------
    y_true_cal : array
        True labels for the calibration set.
    y_prob_cal : array
        Uncalibrated predicted probabilities on calibration set.
    y_prob_test : array
        Uncalibrated predicted probabilities on test set.

    Returns
    -------
    np.ndarray
        Calibrated probabilities for the test set.
    """
    y_prob_cal = np.asarray(y_prob_cal).reshape(-1, 1)
    y_prob_test = np.asarray(y_prob_test).reshape(-1, 1)

    # Clip to avoid log(0)
    eps = 1e-10
    y_prob_cal = np.clip(y_prob_cal, eps, 1 - eps)
    y_prob_test = np.clip(y_prob_test, eps, 1 - eps)

    # Transform to log-odds
    logits_cal = np.log(y_prob_cal / (1 - y_prob_cal))
    logits_test = np.log(y_prob_test / (1 - y_prob_test))

    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
    lr.fit(logits_cal, np.asarray(y_true_cal))

    calibrated = lr.predict_proba(logits_test)[:, 1]
    return calibrated


def isotonic_calibration(
    y_true_cal: np.ndarray,
    y_prob_cal: np.ndarray,
    y_prob_test: np.ndarray,
) -> np.ndarray:
    """Apply isotonic regression calibration.

    Non-parametric method that fits a monotonically increasing step function.

    Parameters
    ----------
    y_true_cal : array
        True labels for calibration set.
    y_prob_cal : array
        Uncalibrated probabilities on calibration set.
    y_prob_test : array
        Uncalibrated probabilities on test set.

    Returns
    -------
    np.ndarray
        Calibrated probabilities for test set.
    """
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit(np.asarray(y_prob_cal), np.asarray(y_true_cal))
    calibrated = iso.predict(np.asarray(y_prob_test))
    return calibrated


# ---------------------------------------------------------------------------
# Calibration pipeline (integrates with existing model results)
# ---------------------------------------------------------------------------


def calibrate_model_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    cal_fraction: float = 0.3,
    seed: int = 42,
) -> dict:
    """Apply all calibration methods and compute calibration metrics.

    Splits test data into calibration + evaluation subsets, applies
    Platt scaling and isotonic calibration, then evaluates all variants.

    Parameters
    ----------
    y_true : array
        True binary labels.
    y_score : array
        Uncalibrated predicted probabilities.
    cal_fraction : float
        Fraction of data to use for calibration fitting.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Keys: "uncalibrated", "platt", "isotonic" — each with:
            - y_prob: calibrated probabilities
            - ece: Expected Calibration Error
            - mce: Maximum Calibration Error
            - brier: Brier score
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    # Split into calibration fit set and final evaluation set
    y_cal, y_eval, prob_cal, prob_eval = train_test_split(
        y_true,
        y_score,
        test_size=1 - cal_fraction,
        random_state=seed,
        stratify=y_true,
    )

    results = {}

    # Uncalibrated baseline
    results["uncalibrated"] = {
        "y_prob": prob_eval,
        "y_true": y_eval,
        "ece": expected_calibration_error(y_eval, prob_eval),
        "mce": maximum_calibration_error(y_eval, prob_eval),
        "brier": brier_score(y_eval, prob_eval),
    }

    # Platt scaling
    try:
        platt_probs = platt_scaling(y_cal, prob_cal, prob_eval)
        results["platt"] = {
            "y_prob": platt_probs,
            "y_true": y_eval,
            "ece": expected_calibration_error(y_eval, platt_probs),
            "mce": maximum_calibration_error(y_eval, platt_probs),
            "brier": brier_score(y_eval, platt_probs),
        }
    except Exception as e:
        logger.warning(f"Platt scaling failed: {e}")

    # Isotonic calibration
    try:
        iso_probs = isotonic_calibration(y_cal, prob_cal, prob_eval)
        results["isotonic"] = {
            "y_prob": iso_probs,
            "y_true": y_eval,
            "ece": expected_calibration_error(y_eval, iso_probs),
            "mce": maximum_calibration_error(y_eval, iso_probs),
            "brier": brier_score(y_eval, iso_probs),
        }
    except Exception as e:
        logger.warning(f"Isotonic calibration failed: {e}")

    return results


# ---------------------------------------------------------------------------
# Reliability diagram (calibration curve visualization)
# ---------------------------------------------------------------------------


def plot_reliability_diagram(
    calibration_results: dict[str, dict],
    model_name: str,
    output_path: Path,
    n_bins: int = 10,
) -> None:
    """Plot reliability diagram comparing uncalibrated and calibrated models.

    Shows calibration curves for uncalibrated, Platt-scaled, and
    isotonic-calibrated predictions side-by-side, plus a histogram
    of prediction confidence.

    Parameters
    ----------
    calibration_results : dict
        Output from calibrate_model_predictions().
    model_name : str
        Model name for title.
    output_path : Path
        Where to save the figure.
    n_bins : int
        Number of bins for the reliability diagram.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = {"uncalibrated": "#4C72B0", "platt": "#DD8452", "isotonic": "#55A868"}
    labels = {"uncalibrated": "Uncalibrated", "platt": "Platt Scaling", "isotonic": "Isotonic"}

    # --- Left panel: reliability diagram ---
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfectly calibrated")

    for method, data in calibration_results.items():
        if method not in colors:
            continue
        y_true = data["y_true"]
        y_prob = data["y_prob"]
        try:
            fraction_positives, mean_predicted = calibration_curve(
                y_true, y_prob, n_bins=n_bins, strategy="uniform"
            )
            ece_val = data["ece"]
            ax.plot(
                mean_predicted,
                fraction_positives,
                "o-",
                color=colors[method],
                lw=2,
                label=f"{labels[method]} (ECE={ece_val:.3f})",
            )
        except Exception as e:
            logger.warning(f"Calibration curve failed for {method}: {e}")

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Reliability Diagram — {model_name}")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    # --- Right panel: confidence histogram ---
    ax2 = axes[1]
    for method, data in calibration_results.items():
        if method not in colors:
            continue
        ax2.hist(
            data["y_prob"],
            bins=n_bins,
            range=(0, 1),
            alpha=0.4,
            color=colors[method],
            label=labels[method],
            edgecolor="white",
        )
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Count")
    ax2.set_title("Prediction Confidence Distribution")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved reliability diagram: {output_path}")


def plot_calibration_summary(
    all_calibration: dict[str, dict[str, dict]],
    output_path: Path,
) -> None:
    """Plot a summary of ECE across all models before/after calibration.

    Parameters
    ----------
    all_calibration : dict
        Nested dict: {model_name: {method: {ece, mce, brier, ...}}}.
    output_path : Path
        Where to save the figure.
    """
    models = []
    ece_uncal = []
    ece_platt = []
    ece_iso = []

    for model_name, cal_results in all_calibration.items():
        models.append(model_name)
        ece_uncal.append(cal_results.get("uncalibrated", {}).get("ece", np.nan))
        ece_platt.append(cal_results.get("platt", {}).get("ece", np.nan))
        ece_iso.append(cal_results.get("isotonic", {}).get("ece", np.nan))

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 6))
    bars1 = ax.bar(x - width, ece_uncal, width, label="Uncalibrated", color="#4C72B0")
    bars2 = ax.bar(x, ece_platt, width, label="Platt Scaling", color="#DD8452")
    bars3 = ax.bar(x + width, ece_iso, width, label="Isotonic", color="#55A868")

    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xlabel("Model + Embedding")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("Calibration Comparison Across Models")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
    ax.legend()
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved calibration summary: {output_path}")
