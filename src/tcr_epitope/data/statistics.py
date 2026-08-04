"""Descriptive statistics and data visualizations for TCR-epitope datasets.

Generates publication-quality figures showing:
    - Epitope length distribution
    - Top epitopes by TCR count
    - HLA allele frequency
    - CDR3 length distributions (alpha and beta)
    - Database source composition
    - V/J gene usage
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Publication-quality defaults
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE = sns.color_palette("Set2")


def _save_fig(fig: plt.Figure, path: Path, title: str) -> None:
    """Save figure and close."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"Saved plot: {title} -> {path}")


def plot_epitope_length_distribution(df: pd.DataFrame, outdir: Path) -> None:
    """Histogram of epitope lengths, colored by source database."""
    df = df.copy()
    df["epitope_length"] = df["epitope"].str.len()

    fig, ax = plt.subplots(figsize=(8, 5))
    if "source_db" in df.columns:
        for i, (db, grp) in enumerate(df.groupby("source_db")):
            ax.hist(
                grp["epitope_length"],
                bins=range(5, 30),
                alpha=0.6,
                label=db,
                color=PALETTE[i % len(PALETTE)],
            )
        ax.legend()
    else:
        ax.hist(df["epitope_length"], bins=range(5, 30), alpha=0.7, color=PALETTE[0])

    ax.set_xlabel("Epitope Length (amino acids)")
    ax.set_ylabel("Count")
    ax.set_title("Epitope Length Distribution")
    _save_fig(fig, outdir / "epitope_length_distribution.png", "Epitope length distribution")


def plot_top_epitopes(df: pd.DataFrame, outdir: Path, top_n: int = 20) -> None:
    """Bar chart of epitopes with the most TCR observations."""
    counts = df["epitope"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(counts)), counts.values, color=PALETTE[1])
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(counts.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Paired TCR Observations")
    ax.set_title(f"Top {top_n} Epitopes by TCR Count")

    # Add count labels
    for bar, val in zip(bars, counts.values, strict=False):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            str(val),
            va="center",
            fontsize=8,
        )

    _save_fig(fig, outdir / "top_epitopes.png", "Top epitopes")


def plot_hla_frequency(df: pd.DataFrame, outdir: Path, top_n: int = 15) -> None:
    """Bar chart of HLA allele frequency."""
    hla = df["hla_allele"].dropna()
    if hla.empty:
        logger.warning("No HLA data available for plotting")
        return

    counts = hla.value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(counts)), counts.values, color=PALETTE[2])
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(counts.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.set_title(f"Top {top_n} HLA Alleles")
    _save_fig(fig, outdir / "hla_frequency.png", "HLA frequency")


def plot_cdr3_length_distribution(df: pd.DataFrame, outdir: Path) -> None:
    """Side-by-side histograms of CDR3 alpha and beta lengths."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, chain, col in zip(axes, ["Alpha", "Beta"], ["cdr3a", "cdr3b"], strict=False):
        lengths = df[col].str.len().dropna()
        ax.hist(
            lengths,
            bins=range(5, 30),
            alpha=0.7,
            color=PALETTE[0] if chain == "Alpha" else PALETTE[3],
        )
        ax.set_xlabel("CDR3 Length (amino acids)")
        ax.set_ylabel("Count")
        ax.set_title(f"CDR3 {chain} Length Distribution")
        ax.axvline(
            lengths.median(), color="red", linestyle="--", label=f"Median={lengths.median():.0f}"
        )
        ax.legend()

    fig.tight_layout()
    _save_fig(fig, outdir / "cdr3_length_distribution.png", "CDR3 lengths")


def plot_source_composition(df: pd.DataFrame, outdir: Path) -> None:
    """Pie chart of database source composition."""
    if "source_db" not in df.columns:
        return
    counts = df["source_db"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=PALETTE[: len(counts)],
        startangle=90,
    )
    ax.set_title("Database Source Composition")
    _save_fig(fig, outdir / "source_composition.png", "Source composition")


def plot_vj_gene_usage(df: pd.DataFrame, outdir: Path, top_n: int = 15) -> None:
    """Heatmap-style visualization of V and J gene usage."""
    for chain, v_col, j_col in [
        ("alpha", "v_gene_a", "j_gene_a"),
        ("beta", "v_gene_b", "j_gene_b"),
    ]:
        v_genes = df[v_col].dropna()
        j_genes = df[j_col].dropna()
        if v_genes.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # V gene usage
        v_counts = v_genes.value_counts().head(top_n)
        axes[0].barh(range(len(v_counts)), v_counts.values, color=PALETTE[0])
        axes[0].set_yticks(range(len(v_counts)))
        axes[0].set_yticklabels(v_counts.index, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_title(f"Top {top_n} V Genes ({chain.title()} Chain)")

        # J gene usage
        j_counts = j_genes.value_counts().head(top_n)
        axes[1].barh(range(len(j_counts)), j_counts.values, color=PALETTE[3])
        axes[1].set_yticks(range(len(j_counts)))
        axes[1].set_yticklabels(j_counts.index, fontsize=8)
        axes[1].invert_yaxis()
        axes[1].set_title(f"Top {top_n} J Genes ({chain.title()} Chain)")

        fig.tight_layout()
        _save_fig(fig, outdir / f"vj_gene_usage_{chain}.png", f"V/J gene usage ({chain})")


def generate_data_report(df: pd.DataFrame, outdir: Path, title: str = "Data Report") -> None:
    """Generate all descriptive statistics and plots.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned TCR-epitope data.
    outdir : Path
        Output directory for plots and summary.
    title : str
        Report title.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating data report: {title}")

    # Summary statistics
    summary = {
        "title": title,
        "total_records": len(df),
        "unique_epitopes": int(df["epitope"].nunique()),
        "unique_cdr3a": int(df["cdr3a"].nunique()) if "cdr3a" in df.columns else 0,
        "unique_cdr3b": int(df["cdr3b"].nunique()) if "cdr3b" in df.columns else 0,
        "unique_hla": int(df["hla_allele"].nunique()) if "hla_allele" in df.columns else 0,
        "median_epitope_length": float(df["epitope"].str.len().median()),
        "median_cdr3a_length": (
            float(df["cdr3a"].str.len().median()) if "cdr3a" in df.columns else None
        ),
        "median_cdr3b_length": (
            float(df["cdr3b"].str.len().median()) if "cdr3b" in df.columns else None
        ),
    }

    import json

    with open(outdir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # Generate all plots
    plot_epitope_length_distribution(df, outdir)
    plot_top_epitopes(df, outdir)
    plot_hla_frequency(df, outdir)
    plot_cdr3_length_distribution(df, outdir)
    plot_source_composition(df, outdir)
    plot_vj_gene_usage(df, outdir)

    logger.info(f"Data report generated: {outdir}")
