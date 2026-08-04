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
            seqs = df["epitope"].dropna().unique().tolist()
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

            # Embed both chains
            for chain, col in [("alpha", "cdr3a"), ("beta", "cdr3b")]:
                full_col = f"TR{'A' if chain == 'alpha' else 'B'}_full"
                seq_col = full_col if full_col in df.columns else col
                seqs = df[seq_col].dropna().tolist()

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

            # Concatenate alpha + beta for UMAP
            alpha_path = results.get(f"tcr_alpha_{name}")
            beta_path = results.get(f"tcr_beta_{name}")
            if alpha_path and beta_path:
                alpha_emb = np.load(alpha_path)
                beta_emb = np.load(beta_path)
                min_len = min(len(alpha_emb), len(beta_emb))
                concat_emb = np.concatenate([alpha_emb[:min_len], beta_emb[:min_len]], axis=1)
                concat_path = output_dir / f"tcr_paired_{name}.npy"
                np.save(concat_path, concat_emb)
                results[f"tcr_paired_{name}"] = concat_path

                # UMAP for concatenated
                try:
                    umap_fn = _lazy_import_umap()
                    umap_fn(
                        embeddings=concat_emb,
                        labels=df["epitope"].iloc[:min_len].tolist(),
                        metadata_df=df.iloc[:min_len],
                        output_dir=output_dir / f"umap_tcr_paired_{name}",
                        umap_cfg=umap_cfg,
                        title=f"TCR Paired Embedding: {name}",
                    )
                except ImportError:
                    logger.warning(f"UMAP/plotly not available. Skipping UMAP for TCR {name}.")

                del concat_emb
                gc.collect()

    logger.info(f"Embedding pipeline complete. {len(results)} embeddings generated.")
    return results
