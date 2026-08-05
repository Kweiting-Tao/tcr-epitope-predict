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
) -> list[tuple[str, np.ndarray, np.ndarray, pd.Series]]:
    """Build feature matrices from all available embedding combinations.

    Handles the epitope embedding mapping: embed step saves embeddings for
    unique epitopes only, so we map them back to each row via epitope sequence.

    Returns list of (embedding_name, X, y, epitope_groups) tuples.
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

        # Map epitope embeddings: the embed step processes unique epitopes
        # in the order of df["epitope"].dropna().unique(), so we rebuild the lookup
        unique_epitopes_in_data = df["epitope"].dropna().unique().tolist()

        if len(epi_emb) == n_total:
            # Already one-per-row (unlikely but handle it)
            epi_matrix = epi_emb
        elif len(epi_emb) == len(unique_epitopes_in_data):
            # Perfect match: map unique epitopes back to all rows
            epi_lookup = dict(zip(unique_epitopes_in_data, epi_emb, strict=False))
            epi_matrix = np.array(
                [epi_lookup.get(e, np.zeros(epi_emb.shape[1])) for e in df["epitope"]],
                dtype=np.float32,
            )
        elif len(epi_emb) == n_pos:
            # Embeddings were computed on original data (before negatives)
            # Unique epitopes from the original positive set
            pos_epitopes = df[df["label"] == 1]["epitope"].dropna().unique().tolist()
            if len(epi_emb) == len(pos_epitopes):
                epi_lookup = dict(zip(pos_epitopes, epi_emb, strict=False))
            else:
                # Fallback: use all unique epitopes from full dataset
                all_unique = df["epitope"].dropna().unique().tolist()
                # The embed step may have used a superset; try to align by count
                epi_lookup = dict(zip(all_unique[: len(epi_emb)], epi_emb, strict=False))

            epi_matrix = np.array(
                [epi_lookup.get(e, np.zeros(epi_emb.shape[1])) for e in df["epitope"]],
                dtype=np.float32,
            )
        else:
            logger.warning(
                f"Epitope embedding size mismatch: {len(epi_emb)} embeddings, "
                f"{len(unique_epitopes_in_data)} unique epitopes in data, "
                f"{n_total} total rows. Trying best-effort mapping."
            )
            # Best effort: map by unique epitope sequences
            all_unique = df["epitope"].dropna().unique().tolist()
            epi_lookup = dict(zip(all_unique[: len(epi_emb)], epi_emb, strict=False))
            epi_matrix = np.array(
                [epi_lookup.get(e, np.zeros(epi_emb.shape[1])) for e in df["epitope"]],
                dtype=np.float32,
            )

        for tcr_f in tcr_files:
            tcr_name = tcr_f.stem.replace("tcr_paired_", "").replace("tcr_", "")
            tcr_emb = np.load(tcr_f)

            # TCR embeddings were computed for original data (before negatives)
            # For negatives, we reuse the same TCR embeddings (shuffled epitopes, same TCRs)
            if len(tcr_emb) == n_total:
                tcr_matrix = tcr_emb
            elif len(tcr_emb) == n_pos:
                # Need to expand: negatives reuse the same TCR sequences
                # The negative generation samples from positives, so indices map back
                # For simplicity, tile the embeddings to match
                neg_indices = df[df["label"] == 0].index
                # Map via CDR3 sequence matching
                cdr3_col = "cdr3b" if "cdr3b" in df.columns else "TRB_CDR3"
                if cdr3_col in df.columns:
                    pos_cdr3 = df[df["label"] == 1][cdr3_col].tolist()
                    cdr3_to_idx = {}
                    for idx, seq in enumerate(pos_cdr3):
                        if seq not in cdr3_to_idx:
                            cdr3_to_idx[seq] = idx

                    tcr_matrix = np.zeros((n_total, tcr_emb.shape[1]), dtype=np.float32)
                    # Fill positives
                    tcr_matrix[:n_pos] = tcr_emb
                    # Map negatives
                    for i, row_idx in enumerate(neg_indices):
                        neg_cdr3 = df.loc[row_idx, cdr3_col]
                        src_idx = cdr3_to_idx.get(neg_cdr3, i % n_pos)
                        tcr_matrix[row_idx] = tcr_emb[src_idx]
                else:
                    # Simple fallback: repeat embeddings
                    tcr_matrix = np.zeros((n_total, tcr_emb.shape[1]), dtype=np.float32)
                    tcr_matrix[:n_pos] = tcr_emb
                    tcr_matrix[n_pos:] = tcr_emb[: n_total - n_pos]
            else:
                logger.warning(f"TCR embedding size mismatch: {len(tcr_emb)} vs {n_total} rows")
                continue

            # Concatenate epitope + TCR features
            X = np.concatenate([epi_matrix, tcr_matrix], axis=1).astype(np.float32)
            combo_name = f"epi_{epi_name}+tcr_{tcr_name}"
            feature_sets.append((combo_name, X, y, df["epitope"]))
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
    val_feature_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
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
                for combo, X_v, y_v, epi_v in vfs:
                    val_feature_sets[combo] = (X_v, y_v, np.asarray(epi_v))
                logger.info(f"Loaded IEDB validation for {len(val_feature_sets)} combos")
            except Exception as e:
                logger.warning(f"Failed to build validation feature sets: {e}")

    all_results = []
    validation_rows = []

    for combo_name, X, y, epitope_groups in feature_sets:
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
            return_estimators=need_estimators,
        )

        # Score on IEDB external validation (same embedding combo)
        if need_estimators:
            X_v, y_v, epi_v = val_feature_sets[combo_name]
            for res in classical_results:
                est = res.pop("_estimator", None)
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
                    logger.info(
                        f"IEDB {res['model']}/{combo_name}: "
                        f"AUC={validation_rows[-1]['iedb_roc_auc']:.3f}"
                    )
                except Exception as e:
                    logger.warning(f"IEDB scoring failed for {res['model']}/{combo_name}: {e}")

        for res in classical_results:
            res["embedding"] = combo_name
            res.pop("_estimator", None)
        all_results.extend(classical_results)

        # BNN (gated: enable with models.bayesian.bnn.enabled=true)
        bnn_cfg = model_cfg.get("bayesian", {}).get("bnn", {})
        if "bayesian" in model_cfg and bnn_cfg.get("enabled", True):
            try:
                from tcr_epitope.models.bnn import train_bnn

                bnn_results = train_bnn(
                    X,
                    y,
                    bnn_cfg=model_cfg["bayesian"]["bnn"],
                    eval_cfg=eval_cfg,
                    seed=seed,
                    device=device,
                    groups=epitope_groups_arr,
                )
                bnn_results["embedding"] = combo_name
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

    if per_epi_rows:
        per_epi_df = pd.concat(per_epi_rows, ignore_index=True)
        per_epi_df.to_csv(output_dir / "per_epitope_auc.csv", index=False)
        logger.info(f"Per-epitope AUC saved: {output_dir / 'per_epitope_auc.csv'}")

    # Compile results (drop huge list columns from CSV but keep them in JSONL)
    results_df = pd.DataFrame(all_results)
    # Save JSONL (with full arrays) for downstream analysis
    with open(output_dir / "model_results.jsonl", "w") as fh:
        for r in all_results:
            fh.write(pd.Series(r).to_json() + "\n")
    # Save compact CSV
    drop_cols = [
        c
        for c in ["epitopes_test", "feature_importances_top50_idx", "feature_importances_top50_val"]
        if c in results_df.columns
    ]
    results_df.drop(columns=drop_cols).to_csv(output_dir / "model_results.csv", index=False)

    logger.info(f"Prediction pipeline complete. {len(results_df)} model evaluations saved.")
    return results_df
