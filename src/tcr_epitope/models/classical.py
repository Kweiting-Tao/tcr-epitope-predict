"""Classical machine learning models for TCR-epitope binding prediction.

Implements Logistic Regression and Random Forest with hyperparameter
tuning via cross-validation. These serve as strong baselines that are
interpretable and computationally efficient.

Per Nature Methods 2025 benchmarking:
    Simple models with good features often match or outperform complex
    deep learning approaches for TCR-epitope prediction.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute standard evaluation metrics."""
    metrics = {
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
    return metrics


def train_classical_models(
    X: np.ndarray,
    y: np.ndarray,
    model_cfg: dict,
    eval_cfg: dict,
    seed: int = 42,
    groups: np.ndarray | None = None,
    sample_ids: np.ndarray | None = None,
    return_estimators: bool = False,
) -> list[dict]:
    """Train and evaluate classical ML models.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Binary labels.
    model_cfg : dict
        Model hyperparameter configuration.
    eval_cfg : dict
        Evaluation configuration.
    seed : int
        Random seed.
    groups : np.ndarray | None
        Group labels for grouped cross-validation (e.g., epitope IDs).
    sample_ids : np.ndarray | None
        Stable sample identifiers persisted with split assignments and predictions.

    Returns
    -------
    list[dict]
        List of result dictionaries per model.
    """
    results = []
    n_splits = eval_cfg.get("cross_validation", {}).get("n_splits", 5)
    test_size = eval_cfg.get("cross_validation", {}).get("test_size", 0.2)
    split_strategy = eval_cfg.get("cross_validation", {}).get("split_strategy", "random")
    sample_ids = np.asarray(sample_ids) if sample_ids is not None else np.arange(len(y)).astype(str)
    if len(sample_ids) != len(y):
        raise ValueError("sample_ids must contain one identifier per row")

    # Split: either random-stratified (the old behaviour, leaks epitopes) or
    # epitope-disjoint (the correct setting — train and test share no epitopes).
    if split_strategy == "epitope_disjoint" and groups is not None:
        from tcr_epitope.evaluation.cross_validation import epitope_disjoint_split

        train_idx, test_idx = epitope_disjoint_split(
            y,
            groups,
            test_size=test_size,
            seed=seed,
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        groups_test = groups[test_idx]
    else:
        from sklearn.model_selection import train_test_split

        all_indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if groups is not None:
            groups_train, groups_test = groups[train_idx], groups[test_idx]
        else:
            groups_train = groups_test = None

    row_ids_train = list(map(str, sample_ids[train_idx]))
    row_ids_test = list(map(str, sample_ids[test_idx]))

    # Inner-CV strategy for hyperparameter search
    inner_cv = min(n_splits, 5)
    if groups_train is not None and split_strategy == "epitope_disjoint":
        inner_cv = GroupKFold(n_splits=min(n_splits, 5))

    # --- Logistic Regression (gated: enable with classical.logistic_regression.enabled=true) ---
    lr_cfg = model_cfg.get("logistic_regression", {})
    if lr_cfg.get("enabled", True):
        logger.info("Training Logistic Regression")

        lr_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=lr_cfg.get("max_iter", 1000),
                        solver=lr_cfg.get("solver", "lbfgs"),
                        random_state=seed,
                    ),
                ),
            ]
        )

        # Hyperparameter search
        C_values = lr_cfg.get("C", [0.01, 0.1, 1.0, 10.0])
        lr_grid = GridSearchCV(
            lr_pipe,
            {"clf__C": C_values},
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=-1,
        )
        if isinstance(inner_cv, GroupKFold):
            lr_grid.fit(X_train, y_train, groups=groups_train)
        else:
            lr_grid.fit(X_train, y_train)
        best_lr = lr_grid.best_estimator_

        y_pred = best_lr.predict(X_test)
        y_score = best_lr.predict_proba(X_test)[:, 1]
        lr_metrics = _evaluate(y_test, y_pred, y_score)
        lr_metrics["model"] = "LogisticRegression"
        lr_metrics["best_params"] = str(lr_grid.best_params_)
        lr_metrics["y_true"] = y_test.tolist()
        lr_metrics["y_score"] = y_score.tolist()
        if groups_test is not None:
            lr_metrics["epitopes_test"] = list(map(str, groups_test))
        lr_metrics["split_strategy"] = split_strategy
        lr_metrics["row_ids_train"] = row_ids_train
        lr_metrics["row_ids_test"] = row_ids_test
        if return_estimators:
            lr_metrics["_estimator"] = best_lr
        results.append(lr_metrics)
        logger.info(f"LR: AUC={lr_metrics['roc_auc']:.3f}, F1={lr_metrics['f1']:.3f}")
    else:
        logger.info("Logistic Regression skipped (classical.logistic_regression.enabled=false)")

    # --- Random Forest (gated: enable with classical.random_forest.enabled=true) ---
    rf_cfg = model_cfg.get("random_forest", {})
    if rf_cfg.get("enabled", True):
        logger.info("Training Random Forest")

        rf = RandomForestClassifier(random_state=seed, n_jobs=-1)
        rf_param_grid = {
            "n_estimators": rf_cfg.get("n_estimators", [100, 300]),
            "max_depth": rf_cfg.get("max_depth", [10, 20, None]),
            "min_samples_leaf": rf_cfg.get("min_samples_leaf", [1, 5]),
        }

        rf_grid = GridSearchCV(
            rf,
            rf_param_grid,
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=-1,
        )
        if isinstance(inner_cv, GroupKFold):
            rf_grid.fit(X_train, y_train, groups=groups_train)
        else:
            rf_grid.fit(X_train, y_train)
        best_rf = rf_grid.best_estimator_

        y_pred = best_rf.predict(X_test)
        y_score = best_rf.predict_proba(X_test)[:, 1]
        rf_metrics = _evaluate(y_test, y_pred, y_score)
        rf_metrics["model"] = "RandomForest"
        rf_metrics["best_params"] = str(rf_grid.best_params_)
        rf_metrics["y_true"] = y_test.tolist()
        rf_metrics["y_score"] = y_score.tolist()
        if groups_test is not None:
            rf_metrics["epitopes_test"] = list(map(str, groups_test))
        rf_metrics["split_strategy"] = split_strategy
        rf_metrics["row_ids_train"] = row_ids_train
        rf_metrics["row_ids_test"] = row_ids_test
        if return_estimators:
            rf_metrics["_estimator"] = best_rf
        # Save top-50 feature importances
        try:
            importances = best_rf.feature_importances_
            top = np.argsort(importances)[::-1][:50]
            rf_metrics["feature_importances_top50_idx"] = top.tolist()
            rf_metrics["feature_importances_top50_val"] = [float(importances[i]) for i in top]
        except Exception:
            pass
        results.append(rf_metrics)
        logger.info(f"RF: AUC={rf_metrics['roc_auc']:.3f}, F1={rf_metrics['f1']:.3f}")
    else:
        logger.info("Random Forest skipped (classical.random_forest.enabled=false)")

    # --- FastMLP — NetTCR-style small MLP head over precomputed embeddings ---
    mlp_cfg = model_cfg.get("fast_mlp", {})
    if mlp_cfg.get("enabled", True):
        from sklearn.neural_network import MLPClassifier

        hidden = tuple(mlp_cfg.get("hidden_dims", [128, 64]))
        logger.info(f"Training FastMLP (NetTCR-style) hidden={hidden}")

        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=hidden,
                        activation="relu",
                        solver="adam",
                        alpha=mlp_cfg.get("dropout_alpha", 1e-4),
                        batch_size=mlp_cfg.get("batch_size", 256),
                        learning_rate_init=mlp_cfg.get("learning_rate_init", 1e-3),
                        max_iter=mlp_cfg.get("max_iter", 60),
                        early_stopping=mlp_cfg.get("early_stopping", True),
                        validation_fraction=mlp_cfg.get("validation_fraction", 0.1),
                        n_iter_no_change=10,
                        random_state=seed,
                    ),
                ),
            ]
        )
        mlp_pipe.fit(X_train, y_train)

        y_pred = mlp_pipe.predict(X_test)
        y_score = mlp_pipe.predict_proba(X_test)[:, 1]
        mlp_metrics = _evaluate(y_test, y_pred, y_score)
        mlp_metrics["model"] = "FastMLP"
        mlp_metrics["best_params"] = str({"hidden_dims": list(hidden)})
        mlp_metrics["y_true"] = y_test.tolist()
        mlp_metrics["y_score"] = y_score.tolist()
        if groups_test is not None:
            mlp_metrics["epitopes_test"] = list(map(str, groups_test))
        mlp_metrics["split_strategy"] = split_strategy
        mlp_metrics["row_ids_train"] = row_ids_train
        mlp_metrics["row_ids_test"] = row_ids_test
        if return_estimators:
            mlp_metrics["_estimator"] = mlp_pipe
        results.append(mlp_metrics)
        logger.info(f"FastMLP: AUC={mlp_metrics['roc_auc']:.3f}, F1={mlp_metrics['f1']:.3f}")

    return results
