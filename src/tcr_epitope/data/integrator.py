"""Integrate and harmonize data from multiple TCR-epitope databases.

This module merges cleaned data from VDJdb, McPAS-TCR, and IEDB into a
unified dataset, applies quality filters, generates descriptive statistics,
and prepares the negative sampling needed for ML training.

Data splitting strategy (per Nature Methods 2025 recommendations):
    - VDJdb + McPAS: merged for training (similar curation standards)
    - IEDB: held out for independent validation
    - Within training: epitope-grouped cross-validation to prevent leakage
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tcr_epitope.artifacts import (
    ensure_artifact_ids,
    write_artifact_manifest,
    write_run_metadata,
)
from tcr_epitope.data.cleaners import CLEANERS
from tcr_epitope.data.statistics import generate_data_report

logger = logging.getLogger(__name__)


def _read_raw_file(path: Path) -> pd.DataFrame:
    """Read raw file (TSV or CSV) into DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        # IEDB receptor exports use a two-row header (section, field).
        # Flatten it to the names expected by ``clean_iedb``.  Other CSVs
        # retain the ordinary one-row header path.
        if "iedb" in path.name.lower():
            probe = pd.read_csv(path, nrows=2, header=None, low_memory=False)
            second_row = " ".join(probe.iloc[1].astype(str).tolist()).lower()
            if "cdr3 curated" in second_row and "mhc allele names" in second_row:
                df = pd.read_csv(path, header=[0, 1], low_memory=False)
                df.columns = [f"{section} - {field}" for section, field in df.columns]
                return df
        return pd.read_csv(path, low_memory=False)
    elif suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", low_memory=False)
    elif suffix == ".parquet":
        return pd.read_parquet(path)
    else:
        logger.warning(f"Unknown file format: {path}")
        return pd.read_csv(path, sep="\t", low_memory=False)


def _detect_database(path: Path) -> str | None:
    """Detect which database a file belongs to based on filename."""
    name = path.stem.lower()
    if "vdjdb" in name:
        return "vdjdb"
    elif "mcpas" in name:
        return "mcpas"
    elif "iedb" in name:
        return "iedb"
    return None


def _apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply quality filters to the merged dataset."""
    n_before = len(df)

    # Require both CDR3 chains (paired data only)
    if filters.get("chain_type") == "paired":
        df = df.dropna(subset=["cdr3a", "cdr3b"])

    # CDR3 length filters
    min_len = filters.get("min_cdr3_length", 6)
    df = df[df["cdr3a"].str.len() >= min_len]
    df = df[df["cdr3b"].str.len() >= min_len]

    # Epitope length filters
    min_epi = filters.get("min_epitope_length", 7)
    max_epi = filters.get("max_epitope_length", 25)
    df = df[df["epitope"].str.len().between(min_epi, max_epi)]

    # Remove epitopes with too few observations
    min_tcrs = filters.get("min_tcrs_per_epitope", 10)
    epi_counts = df["epitope"].value_counts()
    valid_epitopes = epi_counts[epi_counts >= min_tcrs].index
    df = df[df["epitope"].isin(valid_epitopes)]

    # Deduplicate
    if filters.get("remove_duplicates", True):
        dedup_cols = filters.get("dedup_columns", ["cdr3a", "cdr3b", "epitope"])
        dedup_cols = [c for c in dedup_cols if c in df.columns]
        df = df.drop_duplicates(subset=dedup_cols)

    logger.info(f"Filtering: {n_before} -> {len(df)} rows ({n_before - len(df)} removed)")
    return df.reset_index(drop=True)


def _generate_negatives(
    df: pd.DataFrame, strategy: str = "shuffle_epitope", ratio: float = 1.0, seed: int = 42
) -> pd.DataFrame:
    """Generate negative TCR-epitope pairs for ML training.

    Strategy 'shuffle_epitope' randomly reassigns epitopes to TCRs,
    ensuring no positive pair is accidentally recreated. This is the
    recommended approach per recent benchmarking studies, as it avoids
    the bias introduced by using external negative TCR sources.

    Parameters
    ----------
    df : pd.DataFrame
        Positive (binding) TCR-epitope pairs.
    strategy : str
        Negative generation strategy.
    ratio : float
        Negative-to-positive ratio.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Combined positive and negative pairs with 'label' column.
    """
    rng = np.random.default_rng(seed)
    n_neg = int(len(df) * ratio)

    # Recompute identifiers after shuffling because ``epitope_id`` and
    # ``row_id`` describe the concrete pair, not merely the source row.
    positives = df.drop(columns=["tcr_id", "epitope_id", "row_id"], errors="ignore").copy()
    positives["label"] = 1

    if positives.empty:
        raise ValueError("Cannot generate negatives from an empty positive dataset")

    if strategy == "shuffle_epitope":
        # Iteratively shuffle until we reach the target count — the naive
        # one-shot approach loses ~30% of negatives to accidental positive
        # collisions (especially with dominant epitopes like SLLMWITQV).
        pos_keys = set(
            zip(positives["cdr3a"], positives["cdr3b"], positives["epitope"], strict=False)
        )
        collected: list[pd.DataFrame] = []
        collected_keys: set = set()
        attempts = 0
        max_attempts = 100
        while sum(len(c) for c in collected) < n_neg and attempts < max_attempts:
            batch_size = max(2 * (n_neg - sum(len(c) for c in collected)), 1000)
            batch = (
                df.sample(n=batch_size, replace=True, random_state=seed + attempts)
                .copy()
                .reset_index(drop=True)
            )
            shuffled = batch["epitope"].to_numpy(dtype=object, copy=True)
            rng.shuffle(shuffled)
            batch["epitope"] = shuffled
            keys = list(zip(batch["cdr3a"], batch["cdr3b"], batch["epitope"], strict=False))
            batch["_negative_key"] = keys
            batch = batch[~batch["_negative_key"].isin(pos_keys)]
            batch = batch[~batch["_negative_key"].isin(collected_keys)]
            batch = batch.drop_duplicates(subset=["_negative_key"])
            for k in batch["_negative_key"]:
                collected_keys.add(k)
            batch = batch.drop(columns=["_negative_key"])
            collected.append(batch)
            attempts += 1

        neg_df = pd.concat(collected, ignore_index=True).head(n_neg)
        if len(neg_df) != n_neg:
            raise RuntimeError(
                "Negative sampling did not reach the requested 1:1 target: "
                f"generated {len(neg_df)} of {n_neg} after {attempts} rounds"
            )
        neg_df["label"] = 0

        logger.info(
            f"Generated {len(neg_df)} negatives ({strategy}, "
            f"target={n_neg}, {len(neg_df)}/{len(positives)} neg/pos, "
            f"{attempts} shuffle rounds)"
        )
    else:
        raise ValueError(f"Unknown negative sampling strategy: {strategy}")

    return ensure_artifact_ids(pd.concat([positives, neg_df], ignore_index=True))


def integrate_databases(
    input_dir: Path,
    output_dir: Path,
    filters: dict,
    negative_cfg: dict,
) -> tuple[Path, Path]:
    """Integrate all databases into unified training and validation sets.

    Parameters
    ----------
    input_dir : Path
        Directory containing raw downloaded files.
    output_dir : Path
        Directory for processed output.
    filters : dict
        Quality filter configuration.
    negative_cfg : dict
        Negative sampling configuration.

    Returns
    -------
    tuple[Path, Path]
        Paths to (training_data.tsv, validation_data.tsv).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read and clean each database (accumulate multiple files per db)
    all_dfs: dict[str, list[pd.DataFrame]] = {}
    for fpath in sorted(input_dir.glob("*")):
        if fpath.is_dir() or fpath.suffix.lower() not in (".csv", ".tsv", ".txt"):
            continue
        db_name = _detect_database(fpath)
        if db_name is None:
            logger.warning(f"Could not detect database for: {fpath.name}")
            continue
        if db_name not in CLEANERS:
            continue

        raw_df = _read_raw_file(fpath)
        cleaned = CLEANERS[db_name](raw_df)
        if len(cleaned) > 0:
            all_dfs.setdefault(db_name, []).append(cleaned)
            logger.info(f"{db_name} ({fpath.name}): {len(cleaned)} clean records")

    # Concatenate multiple files per database
    merged_dfs: dict[str, pd.DataFrame] = {}
    for db_name, df_list in all_dfs.items():
        merged = pd.concat(df_list, ignore_index=True)
        merged_dfs[db_name] = merged
        logger.info(f"{db_name} total: {len(merged)} records from {len(df_list)} file(s)")

    # 2. Split into training (VDJdb + McPAS) and validation (IEDB)
    training_dfs = [df for name, df in merged_dfs.items() if name in ("vdjdb", "mcpas")]
    validation_dfs = [df for name, df in merged_dfs.items() if name == "iedb"]

    if not training_dfs:
        raise RuntimeError("No training data available after cleaning")

    train_df = pd.concat(training_dfs, ignore_index=True)
    train_df = _apply_filters(train_df, filters)
    train_df = ensure_artifact_ids(train_df)

    # 3. Save paired data (before negative sampling) for stitchr
    paired_path = output_dir / "paired_tcr_epitope.tsv"
    train_df.to_csv(paired_path, sep="\t", index=False)
    logger.info(f"Saved paired data: {paired_path} ({len(train_df)} rows)")

    # 4. Generate negative samples for training
    train_with_neg = _generate_negatives(
        train_df,
        strategy=negative_cfg.get("strategy", "shuffle_epitope"),
        ratio=negative_cfg.get("ratio", 1.0),
        seed=negative_cfg.get("seed", 42),
    )
    train_path = output_dir / "training_data.tsv"
    train_with_neg.to_csv(train_path, sep="\t", index=False)

    # 5. Process validation set
    val_path = output_dir / "validation_data.tsv"
    if validation_dfs:
        val_df = pd.concat(validation_dfs, ignore_index=True)
        val_df = _apply_filters(val_df, filters)
        val_df = ensure_artifact_ids(val_df)
        val_with_neg = _generate_negatives(val_df, **negative_cfg)
        val_with_neg.to_csv(val_path, sep="\t", index=False)
        logger.info(f"Saved validation data: {val_path} ({len(val_with_neg)} rows)")
    else:
        logger.warning("No IEDB validation data available")

    # 6. Generate descriptive statistics and plots
    stats_dir = output_dir / "statistics"
    generate_data_report(train_df, stats_dir, title="Training Data Report")

    # 7. Save integration summary
    validation_rows = len(val_with_neg) if validation_dfs else 0
    validation_positives = int((val_with_neg["label"] == 1).sum()) if validation_dfs else 0
    validation_negatives = int((val_with_neg["label"] == 0).sum()) if validation_dfs else 0
    summary = {
        "databases": list(merged_dfs.keys()),
        "training_rows": len(train_with_neg),
        "training_positives": int((train_with_neg["label"] == 1).sum()),
        "training_negatives": int((train_with_neg["label"] == 0).sum()),
        "validation_rows": validation_rows,
        "validation_positives": validation_positives,
        "validation_negatives": validation_negatives,
        "unique_epitopes": int(train_df["epitope"].nunique()),
        "unique_cdr3a": int(train_df["cdr3a"].nunique()),
        "unique_cdr3b": int(train_df["cdr3b"].nunique()),
        "filters_applied": filters,
    }
    with open(output_dir / "integration_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    write_run_metadata(
        output_dir,
        stage="integration",
        source_files=sorted(path for path in input_dir.glob("*") if path.is_file()),
        configuration={"filters": filters, "negative_sampling": negative_cfg},
        seed=negative_cfg.get("seed", 42),
    )
    write_artifact_manifest(output_dir)

    logger.info(
        f"Data integration complete. Training: {len(train_with_neg)}, "
        f"Validation: {summary['validation_rows']}"
    )
    return train_path, val_path
