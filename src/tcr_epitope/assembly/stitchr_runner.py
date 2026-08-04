"""Wrapper for Stitchr to reconstruct full-length TCR sequences.

Stitchr (Heather et al., 2022) reconstructs full-length, productive TCR
sequences from V/J gene usage and CDR3 information. This is essential for:
    - ESM2 embedding on full-length sequences (vs CDR3-only)
    - Structural analysis requiring complete variable domain
    - More biologically accurate representation

Usage:
    Stitchr must be installed: pip install stitchr
    It requires IMGT reference germline data.

Reference:
    Heather JM et al. "Stitchr: stitching coding TCR nucleotide sequences
    from V/J/CDR3 information." NAR 2022.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _check_stitchr_available() -> bool:
    """Check if stitchr CLI is available."""
    try:
        result = subprocess.run(["stitchr", "--help"], capture_output=True, text=True, timeout=10)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def run_stitchr_single(
    v_gene: str,
    j_gene: str,
    cdr3: str,
    chain: str = "TRB",
    species: str = "human",
) -> str | None:
    """Run stitchr for a single TCR chain.

    Parameters
    ----------
    v_gene : str
        V gene name (e.g., "TRBV7-2").
    j_gene : str
        J gene name (e.g., "TRBJ2-1").
    cdr3 : str
        CDR3 amino acid sequence.
    chain : str
        Chain type: "TRA" or "TRB".
    species : str
        Species (default: "human").

    Returns
    -------
    str | None
        Full-length amino acid sequence, or None on failure.
    """
    try:
        cmd = [
            "stitchr",
            "-v",
            v_gene,
            "-j",
            j_gene,
            "-cdr3",
            cdr3,
            "-s",
            species,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            # Parse stitchr output (tab-separated: name, nt_seq, aa_seq)
            lines = result.stdout.strip().split("\n")
            for line in lines:
                if not line.startswith("#") and "\t" in line:
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        return parts[2]  # AA sequence
        return None
    except (subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Stitchr failed for {v_gene}/{j_gene}/{cdr3}: {e}")
        return None


def run_stitchr_batch(
    input_path: Path,
    output_path: Path,
    species: str = "human",
) -> pd.DataFrame:
    """Run stitchr on all paired TCR entries in batch.

    Processes both alpha and beta chains. Entries that fail stitchr
    reconstruction are retained with CDR3-only sequences as fallback.

    Parameters
    ----------
    input_path : Path
        TSV file with columns: cdr3a, cdr3b, v_gene_a, j_gene_a, v_gene_b, j_gene_b.
    output_path : Path
        Output TSV with added full-length sequence columns.
    species : str
        Species for stitchr.

    Returns
    -------
    pd.DataFrame
        Data with added TRA_full, TRB_full columns.
    """
    if not _check_stitchr_available():
        logger.warning(
            "Stitchr not available. Using CDR3 sequences as fallback. "
            "Install with: pip install stitchr"
        )
        df = pd.read_csv(input_path, sep="\t")
        df["TRA_full"] = df["cdr3a"]
        df["TRB_full"] = df["cdr3b"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, sep="\t", index=False)
        return df

    logger.info(f"Running stitchr batch on {input_path}")
    df = pd.read_csv(input_path, sep="\t")

    # Try batch mode with thimble (stitchr's batch interface)
    success = _try_thimble_batch(df, output_path, species)
    if success is not None:
        return success

    # Fallback: row-by-row stitchr
    logger.info("Using row-by-row stitchr (slower)")
    tra_full = []
    trb_full = []
    n_success_a, n_success_b = 0, 0

    for idx, row in df.iterrows():
        # Alpha chain
        if pd.notna(row.get("v_gene_a")) and pd.notna(row.get("j_gene_a")):
            seq_a = run_stitchr_single(
                row["v_gene_a"],
                row["j_gene_a"],
                row["cdr3a"],
                chain="TRA",
                species=species,
            )
            if seq_a:
                n_success_a += 1
        else:
            seq_a = None
        tra_full.append(seq_a or row["cdr3a"])

        # Beta chain
        if pd.notna(row.get("v_gene_b")) and pd.notna(row.get("j_gene_b")):
            seq_b = run_stitchr_single(
                row["v_gene_b"],
                row["j_gene_b"],
                row["cdr3b"],
                chain="TRB",
                species=species,
            )
            if seq_b:
                n_success_b += 1
        else:
            seq_b = None
        trb_full.append(seq_b or row["cdr3b"])

        if (idx + 1) % 500 == 0:
            logger.info(f"Processed {idx + 1}/{len(df)} entries")

    df["TRA_full"] = tra_full
    df["TRB_full"] = trb_full

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep="\t", index=False)

    logger.info(
        f"Stitchr complete: {n_success_a}/{len(df)} alpha, "
        f"{n_success_b}/{len(df)} beta chains reconstructed"
    )
    return df


def _ensure_allele(gene: str | None) -> str | None:
    """Add default *01 allele suffix if missing (required by thimble)."""
    if gene is None or not isinstance(gene, str) or not gene.strip():
        return gene
    gene = gene.strip()
    if "*" not in gene and gene.startswith(("TRAV", "TRAJ", "TRBV", "TRBJ", "TRBD")):
        return f"{gene}*01"
    return gene


def _try_thimble_batch(df: pd.DataFrame, output_path: Path, species: str) -> pd.DataFrame | None:
    """Try to use thimble (stitchr batch mode) for faster processing.

    Uses the exact CLI format:
        thimble -i input.tsv -o output.tsv -r ab -s HUMAN
    """
    try:
        # Check thimble availability
        result = subprocess.run(["thimble", "--help"], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    logger.info("Using thimble for batch stitchr processing")

    # Map species name to thimble format (uppercase)
    species_map = {"human": "HUMAN", "mouse": "MOUSE"}
    thimble_species = species_map.get(species.lower(), species.upper())

    with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as tmp_in:
        # Prepare thimble input format — must match thimble's full template
        # All 17 columns required, extra ones can be empty
        n = len(df)
        thimble_df = pd.DataFrame(
            {
                "TCR_name": [f"tcr_{i}" for i in range(n)],
                "TRAV": df["v_gene_a"].map(_ensure_allele),
                "TRAJ": df["j_gene_a"].map(_ensure_allele),
                "TRA_CDR3": df["cdr3a"],
                "TRBV": df["v_gene_b"].map(_ensure_allele),
                "TRBJ": df["j_gene_b"].map(_ensure_allele),
                "TRB_CDR3": df["cdr3b"],
                "TRAC": "",
                "TRBC": "",
                "TRA_leader": "",
                "TRB_leader": "",
                "Linker": "",
                "Link_order": "",
                "TRA_5_prime_seq": "",
                "TRA_3_prime_seq": "",
                "TRB_5_prime_seq": "",
                "TRB_3_prime_seq": "",
            }
        )
        thimble_df.to_csv(tmp_in.name, sep="\t", index=False)

        with tempfile.NamedTemporaryFile(suffix=".tsv", delete=False) as tmp_out:
            cmd = [
                "thimble",
                "-i",
                tmp_in.name,
                "-o",
                tmp_out.name,
                "-r",
                "ab",
                "-s",
                thimble_species,
            ]
            logger.info(f"Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

            if result.returncode == 0:
                thimble_result = pd.read_csv(tmp_out.name, sep="\t")
                # Merge back with original data
                df["TRA_full"] = thimble_result.get("TRA_aa", pd.Series(dtype=str))
                df["TRB_full"] = thimble_result.get("TRB_aa", pd.Series(dtype=str))

                # Count results
                n_before = len(df)
                n_tra_ok = df["TRA_full"].notna().sum()
                n_trb_ok = df["TRB_full"].notna().sum()
                n_both_ok = (df["TRA_full"].notna() & df["TRB_full"].notna()).sum()
                logger.info(
                    f"Thimble results: {n_tra_ok}/{n_before} alpha, "
                    f"{n_trb_ok}/{n_before} beta, "
                    f"{n_both_ok}/{n_before} both chains reconstructed"
                )

                # Filter out rows without both full-length sequences
                df = df.dropna(subset=["TRA_full", "TRB_full"]).reset_index(drop=True)
                n_dropped = n_before - len(df)
                if n_dropped > 0:
                    logger.info(
                        f"Filtered out {n_dropped} rows with missing full-length sequences "
                        f"({len(df)} remaining)"
                    )

                output_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(output_path, sep="\t", index=False)
                logger.info(f"Thimble batch complete: {output_path}")
                return df
            else:
                logger.warning(f"Thimble failed (rc={result.returncode}): {result.stderr[:500]}")
                return None
