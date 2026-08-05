"""Unified data cleaning logic for TCR-epitope databases.

Handles format differences across VDJdb, McPAS-TCR, and IEDB,
normalizing them into a common schema:

    cdr3a, cdr3b, v_gene_a, j_gene_a, v_gene_b, j_gene_b,
    epitope, hla_allele, source_db, species, antigen_gene, pmid

CDR3 normalization follows community standards:
    - Remove stop codons and non-standard characters
    - Uppercase all sequences
    - Minimum length 6 amino acids

HLA normalization:
    - Standardize to HLA-X*XX:XX format
    - Map legacy names to current nomenclature
"""

from __future__ import annotations

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

# Valid amino acid characters (standard 20 + ambiguous)
_VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
_VALID_AA_EXTENDED = _VALID_AA | {"X", "B", "Z", "U"}

# Minimum CDR3 length (amino acids)
_MIN_CDR3_LEN = 6

# HLA normalization pattern
_HLA_PATTERN = re.compile(r"HLA-([A-Z]+\d*)\*?(\d{2}):?(\d{2})?")


def normalize_cdr3(seq: str | None) -> str | None:
    """Normalize a CDR3 amino acid sequence.

    - Remove stop codons (*), spaces, dashes
    - Uppercase
    - Replace non-standard AA with X
    - Return None if too short or empty
    """
    if seq is None or not isinstance(seq, str):
        return None
    seq = seq.strip().upper()
    seq = seq.replace("*", "").replace("-", "").replace(" ", "")
    if len(seq) < _MIN_CDR3_LEN:
        return None
    # Replace non-standard amino acids
    cleaned = "".join(c if c in _VALID_AA_EXTENDED else "X" for c in seq)
    # Reject if mostly invalid
    valid_ratio = sum(1 for c in cleaned if c in _VALID_AA) / len(cleaned)
    if valid_ratio < 0.8:
        return None
    return cleaned


def normalize_hla(hla: str | None) -> str | None:
    """Normalize HLA allele name to HLA-X*XX:XX format."""
    if hla is None or not isinstance(hla, str):
        return None
    hla = hla.strip()
    if not hla or hla.lower() in ("na", "nan", "none", "unknown", ""):
        return None
    # Try to parse standard HLA format
    m = _HLA_PATTERN.search(hla)
    if m:
        gene = m.group(1)
        allele1 = m.group(2)
        allele2 = m.group(3) or "01"
        return f"HLA-{gene}*{allele1}:{allele2}"
    return hla


def normalize_vj_gene(gene: str | None) -> str | None:
    """Normalize V/J gene name: remove allele suffixes like *01."""
    if gene is None or not isinstance(gene, str):
        return None
    gene = gene.strip()
    if not gene or gene.lower() in ("na", "nan", "none", ""):
        return None
    # Remove asterisk-based allele info (keep gene family)
    gene = re.sub(r"\*\d+", "", gene)
    return gene


# =============================================================================
# Database-specific parsers
# =============================================================================


def _is_vdjdb_paired_format(df: pd.DataFrame) -> bool:
    """Detect if VDJdb file is the paired/full export format.

    Paired format has columns like: cdr3.alpha, cdr3.beta, v.alpha, v.beta
    Row-per-chain format has: Gene, CDR3, V, J, complex.id
    """
    paired_cols = {"cdr3.alpha", "cdr3.beta"}
    return paired_cols.issubset(set(df.columns))


def _clean_vdjdb_paired(df: pd.DataFrame) -> pd.DataFrame:
    """Clean VDJdb paired/full export format.

    Columns: cdr3.alpha, v.alpha, j.alpha, cdr3.beta, v.beta, d.beta, j.beta,
             species, mhc.a, mhc.b, mhc.class, antigen.epitope, antigen.gene,
             antigen.species, reference.id, ...
    """
    logger.info(f"Cleaning VDJdb (paired format): {len(df)} rows")

    # Filter human only
    if "species" in df.columns:
        df = df[df["species"].str.contains("Homo", case=False, na=False)]

    result = pd.DataFrame(
        {
            "cdr3a": df["cdr3.alpha"].map(normalize_cdr3),
            "cdr3b": df["cdr3.beta"].map(normalize_cdr3),
            "v_gene_a": df.get("v.alpha", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_a": df.get("j.alpha", pd.Series(dtype=str)).map(normalize_vj_gene),
            "v_gene_b": df.get("v.beta", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_b": df.get("j.beta", pd.Series(dtype=str)).map(normalize_vj_gene),
            "epitope": df["antigen.epitope"].str.strip().str.upper(),
            "hla_allele": df.get("mhc.a", pd.Series(dtype=str)).map(normalize_hla),
            "source_db": "VDJdb",
            "species": "HomoSapiens",
            "antigen_gene": df.get("antigen.gene"),
            "pmid": df.get("reference.id"),
        }
    )

    logger.info(f"VDJdb (paired) after cleaning: {len(result)} human entries")
    return result


def _clean_vdjdb_rowperchain(df: pd.DataFrame) -> pd.DataFrame:
    """Clean VDJdb row-per-chain format.

    Columns: complex.id, Gene, CDR3, V, J, Species, MHC A, MHC B,
             MHC class, Epitope, Epitope gene, Reference, ...
    """
    logger.info(f"Cleaning VDJdb (row-per-chain format): {len(df)} rows")

    # Separate alpha and beta chains by Gene column
    alpha = df[df["Gene"] == "TRA"][
        [
            "complex.id",
            "CDR3",
            "V",
            "J",
            "Species",
            "MHC A",
            "MHC B",
            "MHC class",
            "Epitope",
            "Epitope gene",
            "Reference",
        ]
    ].rename(
        columns={
            "CDR3": "cdr3a",
            "V": "v_gene_a",
            "J": "j_gene_a",
        }
    )

    beta = df[df["Gene"] == "TRB"][["complex.id", "CDR3", "V", "J"]].rename(
        columns={
            "CDR3": "cdr3b",
            "V": "v_gene_b",
            "J": "j_gene_b",
        }
    )

    # Merge on complex.id (paired chains)
    if "complex.id" in alpha.columns and alpha["complex.id"].notna().any():
        paired = alpha.merge(beta, on="complex.id", how="inner")
        paired = paired[paired["complex.id"] != 0]  # 0 = unpaired
    else:
        logger.warning("VDJdb: No paired data available (complex.id missing)")
        return pd.DataFrame()

    # Standardize column names
    result = pd.DataFrame(
        {
            "cdr3a": paired["cdr3a"].map(normalize_cdr3),
            "cdr3b": paired["cdr3b"].map(normalize_cdr3),
            "v_gene_a": paired["v_gene_a"].map(normalize_vj_gene),
            "j_gene_a": paired["j_gene_a"].map(normalize_vj_gene),
            "v_gene_b": paired["v_gene_b"].map(normalize_vj_gene),
            "j_gene_b": paired["j_gene_b"].map(normalize_vj_gene),
            "epitope": paired["Epitope"].str.strip().str.upper(),
            "hla_allele": paired["MHC A"].map(normalize_hla),
            "source_db": "VDJdb",
            "species": paired["Species"],
            "antigen_gene": paired.get("Epitope gene"),
            "pmid": paired.get("Reference"),
        }
    )

    # Filter human only
    result = result[result["species"].str.contains("Homo", case=False, na=False)]
    logger.info(f"VDJdb (row-per-chain) after cleaning: {len(result)} paired human entries")
    return result


def clean_vdjdb(df: pd.DataFrame) -> pd.DataFrame:
    """Clean VDJdb data, auto-detecting the export format."""
    if _is_vdjdb_paired_format(df):
        return _clean_vdjdb_paired(df)
    else:
        return _clean_vdjdb_rowperchain(df)


def clean_mcpas(df: pd.DataFrame) -> pd.DataFrame:
    """Clean McPAS-TCR format data.

    McPAS columns: CDR3.alpha.aa, CDR3.beta.aa, TRAV, TRAJ, TRBV, TRBJ,
    Epitope.peptide, MHC, Pathology, Species, ...
    """
    logger.info(f"Cleaning McPAS data: {len(df)} rows")

    # Filter to human paired data
    if "Species" in df.columns:
        df = df[df["Species"].str.contains("Human", case=False, na=False)]

    result = pd.DataFrame(
        {
            "cdr3a": df.get("CDR3.alpha.aa", pd.Series(dtype=str)).map(normalize_cdr3),
            "cdr3b": df.get("CDR3.beta.aa", pd.Series(dtype=str)).map(normalize_cdr3),
            "v_gene_a": df.get("TRAV", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_a": df.get("TRAJ", pd.Series(dtype=str)).map(normalize_vj_gene),
            "v_gene_b": df.get("TRBV", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_b": df.get("TRBJ", pd.Series(dtype=str)).map(normalize_vj_gene),
            "epitope": df.get("Epitope.peptide", pd.Series(dtype=str)).str.strip().str.upper(),
            "hla_allele": df.get("MHC", pd.Series(dtype=str)).map(normalize_hla),
            "source_db": "McPAS",
            "species": "HomoSapiens",
            "antigen_gene": df.get("Antigen.protein"),
            "pmid": df.get("PubMed.ID"),
        }
    )

    logger.info(f"McPAS after cleaning: {len(result)} entries")
    return result


def clean_iedb(df: pd.DataFrame) -> pd.DataFrame:
    """Clean IEDB T-cell receptor paired data.

    IEDB paired export columns:
        Chain 1 - CDR3 Curated, Chain 1 - Curated V Gene, Chain 1 - Curated J Gene,
        Chain 2 - CDR3 Curated, Chain 2 - Curated V Gene, Chain 2 - Curated J Gene,
        Epitope - Name, Assay - MHC Allele Names, Epitope - Source Molecule, ...
    """
    logger.info(f"Cleaning IEDB data: {len(df)} rows")

    # Strip quotes from column names (IEDB TSV uses quoted headers)
    df.columns = [c.strip().strip('"') for c in df.columns]

    # Keep human paired alpha/beta receptors before projecting to the common
    # schema.  The full IEDB export also contains mouse and gamma/delta rows.
    receptor_type = next(
        (c for c in df.columns if c.lower() == "receptor - type"), None
    )
    chain1_type = next((c for c in df.columns if c.lower() == "chain 1 - type"), None)
    chain2_type = next((c for c in df.columns if c.lower() == "chain 2 - type"), None)
    chain1_org = next(
        (c for c in df.columns if c.lower() == "chain 1 - organism iri"), None
    )
    chain2_org = next(
        (c for c in df.columns if c.lower() == "chain 2 - organism iri"), None
    )
    if receptor_type:
        df = df[df[receptor_type].astype(str).str.lower().eq("alphabeta")]
    if chain1_type and chain2_type:
        df = df[
            df[chain1_type].astype(str).str.lower().eq("alpha")
            & df[chain2_type].astype(str).str.lower().eq("beta")
        ]
    if chain1_org and chain2_org:
        human = "NCBITaxon_9606"
        df = df[
            df[chain1_org].astype(str).str.contains(human, na=False)
            & df[chain2_org].astype(str).str.contains(human, na=False)
        ]

    # Build column mapping by fuzzy matching
    col_map = {
        "Chain 1 - CDR3 Curated": "cdr3a",
        "Chain 2 - CDR3 Curated": "cdr3b",
        "Chain 1 - Curated V Gene": "v_gene_a",
        "Chain 1 - Curated J Gene": "j_gene_a",
        "Chain 2 - Curated V Gene": "v_gene_b",
        "Chain 2 - Curated J Gene": "j_gene_b",
        "Epitope - Name": "epitope",
        "Assay - MHC Allele Names": "hla_allele",
        "Epitope - Source Molecule": "antigen_gene",
        "Reference - IEDB IRI": "pmid",
        "Chain 1 - Type": "chain1_type",
    }

    # Find matching columns (case-insensitive partial match)
    available = {}
    for src, tgt in col_map.items():
        matches = [c for c in df.columns if src.lower() in c.lower()]
        if matches:
            available[matches[0]] = tgt
        else:
            # Try even looser match
            src_words = src.lower().split(" - ")[-1].strip()
            matches = [c for c in df.columns if src_words in c.lower()]
            if matches:
                available[matches[0]] = tgt

    if "cdr3a" not in available.values() and "cdr3b" not in available.values():
        logger.warning(f"IEDB: Could not find CDR3 columns. Available: {list(df.columns[:10])}")
        return pd.DataFrame()

    df_renamed = df.rename(columns=available)

    result = pd.DataFrame(
        {
            "cdr3a": df_renamed.get("cdr3a", pd.Series(dtype=str)).map(normalize_cdr3),
            "cdr3b": df_renamed.get("cdr3b", pd.Series(dtype=str)).map(normalize_cdr3),
            "v_gene_a": df_renamed.get("v_gene_a", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_a": df_renamed.get("j_gene_a", pd.Series(dtype=str)).map(normalize_vj_gene),
            "v_gene_b": df_renamed.get("v_gene_b", pd.Series(dtype=str)).map(normalize_vj_gene),
            "j_gene_b": df_renamed.get("j_gene_b", pd.Series(dtype=str)).map(normalize_vj_gene),
            "epitope": df_renamed.get("epitope", pd.Series(dtype=str)).str.strip().str.upper(),
            "hla_allele": df_renamed.get("hla_allele", pd.Series(dtype=str)).map(normalize_hla),
            "source_db": "IEDB",
            "species": "HomoSapiens",
            "antigen_gene": df_renamed.get("antigen_gene"),
            "pmid": df_renamed.get("pmid"),
        }
    )

    logger.info(f"IEDB after cleaning: {len(result)} entries")
    return result


# Dispatcher
CLEANERS: dict[str, callable] = {
    "vdjdb": clean_vdjdb,
    "mcpas": clean_mcpas,
    "iedb": clean_iedb,
}
