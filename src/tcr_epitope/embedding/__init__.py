"""Sequence embedding methods for TCR and epitope sequences.

Provides multiple embedding strategies:
    - BLOSUM62: Position-wise biochemical similarity encoding
    - ESM-2: Protein language model (Facebook/Meta)
    - k-mer BoW: Bag-of-words on overlapping k-mers
    - TCRdist3: TCR-specific distance-based features

Per Briefings in Bioinformatics 2025 benchmarking:
    Handcrafted encodings (BLOSUM62) significantly outperform
    data-driven/transformer approaches for TCR-epitope prediction.
    ESM-2 is retained as a complementary method for comparison.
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
from tcr_epitope.embedding.blosum import embed_blosum62
from tcr_epitope.embedding.kmer import embed_kmer_bow

logger = logging.getLogger(__name__)


# Lazy imports for heavy dependencies (torch, plotly, umap, etc.)
def _lazy_import_esm2():
    from tcr_epitope.embedding.esm2 import embed_esm2

    return embed_esm2


def _lazy_import_umap():
    from tcr_epitope.visualization.umap_plot import run_umap_pipeline

    return run_umap_pipeline


def run_embedding_pipeline(
    input_path: Path,
    output_dir: Path,
    embedding_cfg: dict,
    umap_cfg: dict,
    target: str = "both",
    device: str = "auto",
) -> dict[str, Path]:
    """Run all configured embedding methods and UMAP visualization.

    Parameters
    ----------
    input_path : Path
        Processed TCR-epitope data TSV.
    output_dir : Path
        Directory for embedding outputs.
    embedding_cfg : dict
        Embedding configuration from YAML.
    umap_cfg : dict
        UMAP configuration.
    target : str
        What to embed: "epitope", "tcr", or "both".
    device : str
        Compute device for PLMs.

    Returns
    -------
    dict[str, Path]
        Mapping of embedding name to output file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path, sep="\t")

    # Save source data path so predict step can find it
    (output_dir / "_source_data.txt").write_text(str(input_path.resolve()))

    # Normalize column names to handle different input formats
    # User's stitchr output uses TRA_CDR3/TRB_CDR3, pipeline uses cdr3a/cdr3b
    _COL_ALIASES = {
        "TRA_CDR3": "cdr3a",
        "TRB_CDR3": "cdr3b",
        "TRA_aa": "TRA_full",
        "TRB_aa": "TRB_full",
    }
    for old_name, new_name in _COL_ALIASES.items():
        if old_name in df.columns and new_name not in df.columns:
            df[new_name] = df[old_name]
    df = ensure_artifact_ids(df)

    logger.info(f"Loaded {len(df)} records for embedding")

    results: dict[str, Path] = {}

    # Embedding dispatcher (esm2 lazy-loaded to avoid torch dependency at import time)
    _EMBED_FN = {
        "blosum62": embed_blosum62,
        "tfidf": embed_kmer_bow,  # k-mer TF-IDF (renamed from kmer_bow)
        "kmer_bow": embed_kmer_bow,  # back-compat alias
    }
    try:
        _EMBED_FN["esm2"] = _lazy_import_esm2()
    except ImportError:
        logger.warning("ESM-2 not available (torch/esm not installed). Skipping.")

    # Embed epitopes
    if target in ("epitope", "both"):
        for method_cfg in embedding_cfg.get("epitope", {}).get("methods", []):
            name = method_cfg["name"]
            params = method_cfg.get("params", {})
            embed_fn = _EMBED_FN.get(name)
            if embed_fn is None:
                logger.warning(f"Unknown epitope embedding method: {name}")
                continue

            logger.info(f"Embedding epitopes with {name}")
            epitope_index = (
                df.loc[df["epitope"].notna(), ["epitope_id", "epitope"]]
                .drop_duplicates(subset=["epitope_id"], keep="first")
                .reset_index(drop=True)
            )
            epitope_index.insert(0, "embedding_row", np.arange(len(epitope_index)))
            epitope_index.to_csv(output_dir / "epitope_index.tsv", sep="\t", index=False)
            seqs = epitope_index["epitope"].tolist()
            outpath = output_dir / f"epitope_{name}.npy"

            if name == "esm2":
                embeddings = embed_fn(seqs, device=device, **params)
            else:
                embeddings = embed_fn(seqs, **params)

            np.save(outpath, embeddings)
            results[f"epitope_{name}"] = outpath
            logger.info(f"Saved epitope {name} embeddings: {outpath} shape={embeddings.shape}")

            # UMAP visualization for this embedding
            try:
                umap_fn = _lazy_import_umap()
                # Build metadata: take first row per unique epitope, aligned to seqs
                epi_meta = df.drop_duplicates(subset=["epitope"]).set_index("epitope")
                # Only keep epitopes that exist in seqs (reindex safely)
                epi_meta = epi_meta.reindex(seqs).reset_index()
                umap_fn(
                    embeddings=embeddings,
                    labels=seqs,
                    metadata_df=epi_meta,
                    output_dir=output_dir / f"umap_epitope_{name}",
                    umap_cfg=umap_cfg,
                    title=f"Epitope Embedding: {name}",
                )
            except ImportError:
                logger.warning(f"UMAP/plotly not available. Skipping UMAP for epitope {name}.")
            except Exception as e:
                logger.warning(f"UMAP failed for epitope {name}: {e}")

            # Free memory after each embedding method
            del embeddings
            gc.collect()

    # Embed TCR sequences
    if target in ("tcr", "both"):
        for method_cfg in embedding_cfg.get("tcr", {}).get("methods", []):
            name = method_cfg["name"]
            params = method_cfg.get("params", {})

            if name == "tcrdist":
                # TCRdist uses its own distance computation
                from tcr_epitope.embedding.tcrdist_features import embed_tcrdist

                logger.info("Computing TCRdist3 features")
                embeddings = embed_tcrdist(df, **params)
                outpath = output_dir / "tcr_tcrdist.npy"
                np.save(outpath, embeddings)
                results["tcr_tcrdist"] = outpath
                continue

            embed_fn = _EMBED_FN.get(name)
            if embed_fn is None:
                logger.warning(f"Unknown TCR embedding method: {name}")
                continue

            chain_indexes: dict[str, pd.DataFrame] = {}

            # Embed both chains and persist the exact sample-to-array mapping.
            for chain, col in [("alpha", "cdr3a"), ("beta", "cdr3b")]:
                full_col = f"TR{'A' if chain == 'alpha' else 'B'}_full"
                seq_col = full_col if full_col in df.columns else col
                valid = df[seq_col].notna()
                chain_index = df.loc[
                    valid,
                    ["row_id", "tcr_id", "cdr3a", "cdr3b", "epitope"],
                ].copy()
                chain_index["embedded_sequence"] = df.loc[valid, seq_col].to_numpy()
                chain_index.insert(0, "embedding_row", np.arange(len(chain_index)))
                chain_index.to_csv(
                    output_dir / f"tcr_{chain}_index.tsv", sep="\t", index=False
                )
                chain_indexes[chain] = chain_index
                seqs = chain_index["embedded_sequence"].tolist()

                logger.info(f"Embedding TCR {chain} with {name} ({len(seqs)} sequences)")
                outpath = output_dir / f"tcr_{chain}_{name}.npy"

                if name == "esm2":
                    embeddings = embed_fn(seqs, device=device, **params)
                else:
                    embeddings = embed_fn(seqs, **params)

                np.save(outpath, embeddings)
                results[f"tcr_{chain}_{name}"] = outpath
                del embeddings
                gc.collect()

            # Concatenate alpha + beta only after an explicit row-id join.
            alpha_path = results.get(f"tcr_alpha_{name}")
            beta_path = results.get(f"tcr_beta_{name}")
            if alpha_path and beta_path:
                alpha_emb = np.load(alpha_path)
                beta_emb = np.load(beta_path)
                alpha_index = chain_indexes["alpha"]
                beta_index = chain_indexes["beta"]
                shared = alpha_index[["row_id", "tcr_id"]].merge(
                    beta_index[["row_id", "tcr_id"]],
                    on=["row_id", "tcr_id"],
                    how="inner",
                    validate="one_to_one",
                )
                if len(shared) != len(df):
                    raise ValueError(
                        "Paired TCR embedding requires both alpha and beta sequences "
                        "for every row: "
                        f"{len(shared)} aligned rows for {len(df)} input rows"
                    )
                alpha_row = dict(
                    zip(alpha_index["row_id"], alpha_index["embedding_row"], strict=False)
                )
                beta_row = dict(
                    zip(beta_index["row_id"], beta_index["embedding_row"], strict=False)
                )
                ordered_row_ids = df["row_id"].tolist()
                concat_emb = np.concatenate(
                    [
                        alpha_emb[[alpha_row[row_id] for row_id in ordered_row_ids]],
                        beta_emb[[beta_row[row_id] for row_id in ordered_row_ids]],
                    ],
                    axis=1,
                )
                concat_path = output_dir / f"tcr_paired_{name}.npy"
                np.save(concat_path, concat_emb)
                results[f"tcr_paired_{name}"] = concat_path
                paired_index = df[
                    ["row_id", "tcr_id", "cdr3a", "cdr3b", "epitope"]
                ].copy()
                paired_index.insert(0, "embedding_row", np.arange(len(paired_index)))
                paired_index.to_csv(output_dir / "tcr_paired_index.tsv", sep="\t", index=False)

                # UMAP for concatenated
                try:
                    umap_fn = _lazy_import_umap()
                    umap_fn(
                        embeddings=concat_emb,
                        labels=df["epitope"].tolist(),
                        metadata_df=df,
                        output_dir=output_dir / f"umap_tcr_paired_{name}",
                        umap_cfg=umap_cfg,
                        title=f"TCR Paired Embedding: {name}",
                    )
                except ImportError:
                    logger.warning(f"UMAP/plotly not available. Skipping UMAP for TCR {name}.")

                del concat_emb
                gc.collect()

    write_run_metadata(
        output_dir,
        stage="embedding",
        source_files=[input_path],
        configuration={
            "embedding": embedding_cfg,
            "umap": umap_cfg,
            "target": target,
            "device": device,
        },
    )
    write_artifact_manifest(output_dir)
    logger.info(f"Embedding pipeline complete. {len(results)} embeddings generated.")
    return results
