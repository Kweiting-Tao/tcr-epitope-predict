"""Machine learning models for TCR-epitope binding prediction.

Implements:
    - Classical models: Logistic Regression, Random Forest
    - Bayesian Neural Network (PyTorch + Pyro)
    - External model wrappers: NetTCR-2.2
    - Ensemble methods

The prediction pipeline:
    1. Load precomputed embeddings (epitope + TCR)
    2. Construct feature matrices (concatenated embeddings)
    3. Train models with epitope-grouped cross-validation
    4. Evaluate on held-out IEDB validation set
    5. Compare and report results
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tcr_epitope.artifacts import (
    ensure_artifact_ids,
    write_artifact_manifest,
    write_run_metadata,
)
from tcr_epitope.models.classical import train_classical_models

logger = logging.getLogger(__name__)


def _find_data_file(embedding_dir: Path, data_file: Path | None) -> Path | None:
    """Locate the training data TSV that corresponds to the embeddings."""
    if data_file and data_file.exists():
        return data_file

    # Search common locations
    candidates = [
        embedding_dir / "training_data.tsv",
        embedding_dir.parent / "training_data.tsv",
        embedding_dir.parent / "processed" / "training_data.tsv",
        embedding_dir.parent.parent / "processed" / "training_data.tsv",
    ]
    # Also look for the embedding source file (saved by embed step)
    source_marker = embedding_dir / "_source_data.txt"
    if source_marker.exists():
        src_path = Path(source_marker.read_text().strip())
        if src_path.exists():
            candidates.insert(0, src_path)

    for p in candidates:
        if p.exists():
            logger.info(f"Found data file: {p}")
            return p

    return None


def _build_feature_matrix(
    embedding_dir: Path,
    data_path: Path,
    negative_cfg: dict | None = None,
    seed: int = 42,
) -> list[tuple[str, np.ndarray, np.ndarray, pd.Series, pd.Series]]:
    """Build feature matrices from all available embedding combinations.

    Handles the epitope embedding mapping: embed step saves embeddings for
    unique epitopes only, so we map them back to each row via epitope sequence.

    Returns list of (embedding_name, X, y, epitope_groups, row_ids) tuples.
    """
    df = pd.read_csv(data_path, sep="\t")

    # Normalize column names (same aliases as embed step)
    _COL_ALIASES = {
        "TRA_CDR3": "cdr3a",
        "TRB_CDR3": "cdr3b",
        "TRA_aa": "TRA_full",
        "TRB_aa": "TRB_full",
    }
    for old_name, new_name in _COL_ALIASES.items():
        if old_name in df.columns and new_name not in df.columns:
            df[new_name] = df[old_name]

    # Generate negative samples if no label column
    if "label" not in df.columns:
        logger.info("No 'label' column found — generating negative samples")
        from tcr_epitope.data.integrator import _generate_negatives

        if negative_cfg is None:
            negative_cfg = {"strategy": "shuffle_epitope", "ratio": 1.0, "seed": seed}
        df = _generate_negatives(
            df,
            strategy=negative_cfg.get("strategy", "shuffle_epitope"),
            ratio=negative_cfg.get("ratio", 1.0),
            seed=negative_cfg.get("seed", seed),
        )
        # Save for reference
        neg_path = embedding_dir / "training_data_with_labels.tsv"
        df.to_csv(neg_path, sep="\t", index=False)
        logger.info(f"Saved training data with labels: {neg_path} ({len(df)} rows)")

    df = ensure_artifact_ids(df)

    y = df["label"].values
    n_total = len(df)

    # Determine number of positive samples (original data before negatives)
    n_pos = int((y == 1).sum())
    logger.info(f"Training data: {n_total} rows ({n_pos} positive, {n_total - n_pos} negative)")

    feature_sets = []

    # Find all epitope and TCR embedding files
    epitope_files = sorted(embedding_dir.glob("epitope_*.npy"))
    tcr_files = sorted(embedding_dir.glob("tcr_paired_*.npy"))

    if not tcr_files:
        # Try to construct paired from individual chain files
        for alpha_f in sorted(embedding_dir.glob("tcr_alpha_*.npy")):
            method = alpha_f.stem.replace("tcr_alpha_", "")
            beta_f = embedding_dir / f"tcr_beta_{method}.npy"
            if beta_f.exists():
                alpha_emb = np.load(alpha_f)
                beta_emb = np.load(beta_f)
                min_n = min(len(alpha_emb), len(beta_emb))
                tcr_emb = np.concatenate([alpha_emb[:min_n], beta_emb[:min_n]], axis=1)
                tcr_paired_path = embedding_dir / f"tcr_paired_{method}.npy"
                np.save(tcr_paired_path, tcr_emb)
                tcr_files.append(tcr_paired_path)

    # Also load TCRdist if available
    tcrdist_file = embedding_dir / "tcr_tcrdist.npy"
    if tcrdist_file.exists():
        tcr_files.append(tcrdist_file)

    for epi_f in epitope_files:
        epi_name = epi_f.stem.replace("epitope_", "")
        epi_emb = np.load(epi_f)

        # Prefer the persisted mapping contract. This is intentionally strict:
        # a missing ID must fail instead of being replaced with a zero vector.
        epitope_index_path = embedding_dir / "epitope_index.tsv"
        if epitope_index_path.exists():
            epitope_index = pd.read_csv(epitope_index_path, sep="\t")
            if len(epitope_index) != len(epi_emb):
                raise ValueError(
                    f"{epi_f.name} has {len(epi_emb)} rows but epitope_index.tsv has "
                    f"{len(epitope_index)}"
                )
            epi_row = dict(
                zip(epitope_index["epitope_id"], epitope_index["embedding_row"], strict=False)
            )
            missing_epitopes = sorted(set(df["epitope_id"]) - set(epi_row))
            if missing_epitopes:
                raise ValueError(
                    f"No embedding mapping for {len(missing_epitopes)} epitope IDs; "
                    "rerun the embedding stage on this exact cohort"
                )
            epi_matrix = epi_emb[[epi_row[epitope_id] for epitope_id in df["epitope_id"]]]
        else:
            unique_epitopes = df["epitope"].dropna().unique().tolist()
            if len(epi_emb) != len(unique_epitopes):
                raise ValueError(
                    "Legacy epitope embeddings have no epitope_index.tsv and their row count "
                    "does not exactly match the current unique-epitope order"
                )
            logger.warning(
                "Using legacy epitope order because epitope_index.tsv is missing; "
                "rerun embedding to create an explicit mapping"
            )
            epi_lookup = dict(zip(unique_epitopes, epi_emb, strict=False))
            epi_matrix = np.asarray([epi_lookup[epitope] for epitope in df["epitope"]])

        for tcr_f in tcr_files:
            tcr_name = tcr_f.stem.replace("tcr_paired_", "").replace("tcr_", "")
            tcr_emb = np.load(tcr_f)

            tcr_index_path = embedding_dir / "tcr_paired_index.tsv"
            if tcr_index_path.exists():
                tcr_index = pd.read_csv(tcr_index_path, sep="\t")
                if len(tcr_index) != len(tcr_emb):
                    raise ValueError(
                        f"{tcr_f.name} has {len(tcr_emb)} rows but tcr_paired_index.tsv has "
                        f"{len(tcr_index)}"
                    )
                # Repeated occurrences of the same paired sequence have identical
                # embeddings, so the first explicit mapped row is sufficient.
                tcr_row = (
                    tcr_index.drop_duplicates(subset=["tcr_id"], keep="first")
                    .set_index("tcr_id")["embedding_row"]
                    .to_dict()
                )
                missing_tcrs = sorted(set(df["tcr_id"]) - set(tcr_row))
                if missing_tcrs:
                    raise ValueError(
                        f"No embedding mapping for {len(missing_tcrs)} TCR IDs; "
                        "rerun the embedding stage on this cohort"
                    )
                tcr_matrix = tcr_emb[[tcr_row[tcr_id] for tcr_id in df["tcr_id"]]]
            elif len(tcr_emb) == n_total:
                logger.warning(
                    "Using legacy TCR row order because tcr_paired_index.tsv is missing; "
                    "rerun embedding to create an explicit mapping"
                )
                tcr_matrix = tcr_emb
            else:
                raise ValueError(
                    f"Legacy TCR embeddings have {len(tcr_emb)} rows for {n_total} samples and "
                    "no tcr_paired_index.tsv; refusing a best-effort alignment"
                )

            # Concatenate epitope + TCR features
            X = np.concatenate([epi_matrix, tcr_matrix], axis=1).astype(np.float32)
            combo_name = f"epi_{epi_name}+tcr_{tcr_name}"
            feature_sets.append((combo_name, X, y, df["epitope"], df["row_id"]))
            logger.info(f"Feature set '{combo_name}': shape {X.shape}")

            del tcr_matrix
            gc.collect()

        del epi_matrix
        gc.collect()

    return feature_sets


def run_prediction_pipeline(
    embedding_dir: Path,
    output_dir: Path,
    model_cfg: dict,
    eval_cfg: dict,
    negative_cfg: dict | None = None,
    seed: int = 42,
    device: str = "auto",
    data_file: Path | None = None,
    validation_file: Path | None = None,
) -> pd.DataFrame:
    """Run the full prediction pipeline across all embedding combinations.

    Parameters
    ----------
    embedding_dir : Path
        Directory with precomputed embeddings.
    output_dir : Path
        Output directory for predictions and metrics.
    model_cfg : dict
        Model configuration from YAML.
    eval_cfg : dict
        Evaluation configuration.
    negative_cfg : dict | None
        Negative sampling config (used if data has no labels).
    seed : int
        Random seed.
    device : str
        Device for BNN training.
    data_file : Path | None
        Explicit path to the data TSV used during embedding.

    Returns
    -------
    pd.DataFrame
        Summary of all model performances.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find the data file
    data_path = _find_data_file(embedding_dir, data_file)
    if data_path is None:
        logger.error(
            "Cannot find training data. Use --data-file to specify the TSV "
            "file used during the embed step."
        )
        return pd.DataFrame()

    logger.info(f"Using data file: {data_path}")

    feature_sets = _build_feature_matrix(
        embedding_dir,
        data_path,
        negative_cfg=negative_cfg,
        seed=seed,
    )
    if not feature_sets:
        logger.error("No feature sets could be constructed")
        return pd.DataFrame()

    # Optional IEDB external validation feature sets
    val_feature_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if validation_file is not None and Path(validation_file).exists():
        val_embed_dir = embedding_dir.parent / "embeddings_validation"
        if not val_embed_dir.exists():
            val_embed_dir = embedding_dir  # fall back
            logger.warning(
                "No separate validation embedding dir found at "
                f"{embedding_dir.parent / 'embeddings_validation'}; "
                "IEDB scoring needs matching embeddings — skipping."
            )
            val_feature_sets = {}
        else:
            try:
                vfs = _build_feature_matrix(
                    val_embed_dir,
                    Path(validation_file),
                    negative_cfg=negative_cfg,
                    seed=seed,
                )
                for combo, X_v, y_v, epi_v, row_ids_v in vfs:
                    val_feature_sets[combo] = (
                        X_v,
                        y_v,
                        np.asarray(epi_v),
                        np.asarray(row_ids_v),
                    )
                logger.info(f"Loaded IEDB validation for {len(val_feature_sets)} combos")
            except Exception as e:
                logger.warning(f"Failed to build validation feature sets: {e}")

    all_results = []
    validation_rows = []
    validation_prediction_rows = []

    for combo_name, X, y, epitope_groups, row_ids in feature_sets:
        logger.info(f"Training models for: {combo_name}")
        epitope_groups_arr = np.asarray(epitope_groups)

        # Classical models (LR, RF) — pass epitope groups so epitope-disjoint
        # splitting works when eval_cfg.cross_validation.split_strategy="epitope_disjoint"
        need_estimators = combo_name in val_feature_sets
        classical_results = train_classical_models(
            X,
            y,
            model_cfg=model_cfg.get("classical", {}),
            eval_cfg=eval_cfg,
            seed=seed,
            groups=epitope_groups_arr,
            sample_ids=np.asarray(row_ids),
            return_estimators=True,
        )

        # Score on IEDB external validation (same embedding combo)
        if need_estimators:
            X_v, y_v, epi_v, row_ids_v = val_feature_sets[combo_name]
            for res in classical_results:
                est = res.get("_estimator")
                if est is None:
                    continue
                try:
                    y_pv = est.predict(X_v)
                    y_sv = est.predict_proba(X_v)[:, 1]
                    from sklearn.metrics import (
                        accuracy_score as _acc,
                    )
                    from sklearn.metrics import (
                        average_precision_score as _ap,
                    )
                    from sklearn.metrics import (
                        f1_score as _f1,
                    )
                    from sklearn.metrics import (
                        matthews_corrcoef as _mcc,
                    )
                    from sklearn.metrics import (
                        roc_auc_score as _roc,
                    )

                    validation_rows.append(
                        {
                            "model": res["model"],
                            "embedding": combo_name,
                            "iedb_n": int(len(y_v)),
                            "iedb_roc_auc": float(_roc(y_v, y_sv)) if len(set(y_v)) > 1 else np.nan,
                            "iedb_average_precision": float(_ap(y_v, y_sv)),
                            "iedb_f1": float(_f1(y_v, y_pv, zero_division=0)),
                            "iedb_accuracy": float(_acc(y_v, y_pv)),
                            "iedb_mcc": float(_mcc(y_v, y_pv)),
                        }
                    )
                    validation_prediction_rows.extend(
                        {
                            "row_id": str(row_id),
                            "epitope": str(epitope),
                            "model": res["model"],
                            "embedding": combo_name,
                            "y_true": int(target),
                            "y_score": float(score),
                            "y_pred": int(prediction),
                        }
                        for row_id, epitope, target, score, prediction in zip(
                            row_ids_v, epi_v, y_v, y_sv, y_pv, strict=False
                        )
                    )
                    logger.info(
                        f"IEDB {res['model']}/{combo_name}: "
                        f"AUC={validation_rows[-1]['iedb_roc_auc']:.3f}"
                    )
                except Exception as e:
                    logger.warning(f"IEDB scoring failed for {res['model']}/{combo_name}: {e}")

        for res in classical_results:
            res["embedding"] = combo_name
            estimator = res.pop("_estimator", None)
            if estimator is not None:
                import joblib

                model_dir = output_dir / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                safe_combo = "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in combo_name
                )
                model_path = model_dir / f"{safe_combo}__{res['model']}.joblib"
                joblib.dump(estimator, model_path)
                res["model_artifact"] = str(model_path.relative_to(output_dir))
        all_results.extend(classical_results)

        # BNN (gated: enable with models.bayesian.bnn.enabled=true)
        bnn_cfg = model_cfg.get("bayesian", {}).get("bnn", {})
        if "bayesian" in model_cfg and bnn_cfg.get("enabled", True):
            try:
                from tcr_epitope.models.bnn import train_bnn

                model_dir = output_dir / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                safe_combo = "".join(
                    character if character.isalnum() or character in "-_" else "_"
                    for character in combo_name
                )
                bnn_checkpoint = model_dir / f"{safe_combo}__BNN.pt"

                bnn_results = train_bnn(
                    X,
                    y,
                    bnn_cfg=model_cfg["bayesian"]["bnn"],
                    eval_cfg=eval_cfg,
                    seed=seed,
                    device=device,
                    groups=epitope_groups_arr,
                    sample_ids=np.asarray(row_ids),
                    checkpoint_path=bnn_checkpoint,
                )
                bnn_results["embedding"] = combo_name
                if bnn_checkpoint.exists():
                    bnn_results["model_artifact"] = str(
                        bnn_checkpoint.relative_to(output_dir)
                    )
                bnn_results.pop("checkpoint_path", None)
                all_results.append(bnn_results)
            except Exception as e:
                logger.warning(f"BNN training failed for {combo_name}: {e}")

        gc.collect()

    # ---- Post-processing: bootstrap CI + per-epitope AUC ----
    from tcr_epitope.evaluation.stats import bootstrap_metric_ci, per_epitope_auc

    per_epi_rows = []
    for res in all_results:
        y_true = np.array(res.get("y_true", []), dtype=float)
        y_score = np.array(res.get("y_score", []), dtype=float)
        if len(y_true) < 20:
            continue
        try:
            pt, lo, hi = bootstrap_metric_ci(y_true, y_score, n_boot=1000, seed=seed)
            res["auc_ci_point"] = pt
            res["auc_ci_lo"] = lo
            res["auc_ci_hi"] = hi
        except Exception as e:
            logger.warning(f"Bootstrap failed: {e}")
        epis = res.get("epitopes_test")
        if epis is not None and len(epis) == len(y_true):
            try:
                pe = per_epitope_auc(y_true, y_score, np.asarray(epis))
                pe.insert(0, "model", res.get("model"))
                pe.insert(1, "embedding", res.get("embedding"))
                per_epi_rows.append(pe)
            except Exception as e:
                logger.warning(f"Per-epitope AUC failed: {e}")

    if validation_rows:
        pd.DataFrame(validation_rows).to_csv(
            output_dir / "iedb_validation_results.csv", index=False
        )
        logger.info(f"IEDB validation results saved: {output_dir / 'iedb_validation_results.csv'}")
    if validation_prediction_rows:
        pd.DataFrame(validation_prediction_rows).to_csv(
            output_dir / "iedb_predictions.tsv", sep="\t", index=False
        )
        logger.info(f"IEDB row-level predictions saved: {output_dir / 'iedb_predictions.tsv'}")

    if per_epi_rows:
        per_epi_df = pd.concat(per_epi_rows, ignore_index=True)
        per_epi_df.to_csv(output_dir / "per_epitope_auc.csv", index=False)
        logger.info(f"Per-epitope AUC saved: {output_dir / 'per_epitope_auc.csv'}")

    # Compile results (drop huge list columns from CSV but keep them in JSONL)
    results_df = pd.DataFrame(all_results)

    prediction_rows = []
    split_rows = []
    for result in all_results:
        test_ids = result.get("row_ids_test", [])
        test_epitopes = result.get("epitopes_test", [])
        y_true = result.get("y_true", [])
        y_score = result.get("y_score", [])
        y_uncertainty = result.get("y_uncertainty", [np.nan] * len(y_true))
        if test_ids and len(test_ids) == len(y_true) == len(y_score):
            prediction_rows.extend(
                {
                    "row_id": str(row_id),
                    "epitope": (
                        str(test_epitopes[index]) if index < len(test_epitopes) else ""
                    ),
                    "model": result.get("model"),
                    "embedding": result.get("embedding"),
                    "split_strategy": result.get("split_strategy"),
                    "y_true": int(target),
                    "y_score": float(score),
                    "y_pred": int(float(score) >= 0.5),
                    "y_uncertainty": (
                        float(y_uncertainty[index]) if index < len(y_uncertainty) else np.nan
                    ),
                }
                for index, (row_id, target, score) in enumerate(
                    zip(test_ids, y_true, y_score, strict=False)
                )
            )
        split_rows.extend(
            {
                "row_id": str(row_id),
                "model": result.get("model"),
                "embedding": result.get("embedding"),
                "split": split,
                "split_strategy": result.get("split_strategy"),
            }
            for split, ids in (
                ("train", result.get("row_ids_train", [])),
                ("test", result.get("row_ids_test", [])),
            )
            for row_id in ids
        )

    if prediction_rows:
        pd.DataFrame(prediction_rows).to_csv(
            output_dir / "predictions.tsv", sep="\t", index=False
        )
    if split_rows:
        pd.DataFrame(split_rows).to_csv(
            output_dir / "split_assignments.tsv", sep="\t", index=False
        )
    # Save JSONL (with full arrays) for downstream analysis
    with open(output_dir / "model_results.jsonl", "w") as fh:
        for r in all_results:
            fh.write(pd.Series(r).to_json() + "\n")
    # Save compact CSV
    drop_cols = [
        c
        for c in [
            "y_true",
            "y_score",
            "y_uncertainty",
            "row_ids_train",
            "row_ids_test",
            "epitopes_test",
            "feature_importances_top50_idx",
            "feature_importances_top50_val",
        ]
        if c in results_df.columns
    ]
    results_df.drop(columns=drop_cols).to_csv(output_dir / "model_results.csv", index=False)

    source_files = [data_path]
    if validation_file is not None:
        source_files.append(Path(validation_file))
    write_run_metadata(
        output_dir,
        stage="prediction",
        source_files=source_files,
        configuration={
            "models": model_cfg,
            "evaluation": eval_cfg,
            "negative_sampling": negative_cfg or {},
            "device": device,
        },
        seed=seed,
    )
    write_artifact_manifest(output_dir)

    logger.info(f"Prediction pipeline complete. {len(results_df)} model evaluations saved.")
    return results_df
