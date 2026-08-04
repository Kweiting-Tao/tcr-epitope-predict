"""UMAP dimensionality reduction and interactive Plotly visualization.

Generates 2D UMAP projections of sequence embeddings with interactive
scatter plots colored by various metadata (epitope, HLA, source database).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import umap

logger = logging.getLogger(__name__)


def compute_umap(
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    n_components: int = 2,
    random_state: int = 42,
    precomputed: bool = False,
) -> np.ndarray:
    """Compute UMAP 2D projection.

    Parameters
    ----------
    embeddings : np.ndarray
        Input embeddings (n_samples, n_features) or distance matrix if precomputed.
    n_neighbors : int
        Number of neighbors for UMAP.
    min_dist : float
        Minimum distance between points in low-D space.
    metric : str
        Distance metric (ignored if precomputed=True).
    n_components : int
        Output dimensions (usually 2).
    random_state : int
        Random seed.
    precomputed : bool
        If True, treat embeddings as a precomputed distance matrix.

    Returns
    -------
    np.ndarray
        UMAP coordinates of shape (n_samples, n_components).
    """
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="precomputed" if precomputed else metric,
        n_components=n_components,
        random_state=random_state,
    )
    coords = reducer.fit_transform(embeddings)
    logger.info(f"UMAP projection: {embeddings.shape[0]} points -> {n_components}D")
    return coords


def plot_umap_interactive(
    coords: np.ndarray,
    color_values: list | np.ndarray,
    color_name: str,
    title: str,
    output_path: Path,
    hover_data: dict | None = None,
) -> None:
    """Create interactive Plotly UMAP scatter plot.

    Parameters
    ----------
    coords : np.ndarray
        UMAP coordinates (n, 2).
    color_values : array-like
        Values for coloring points.
    color_name : str
        Legend/axis label for color.
    title : str
        Plot title.
    output_path : Path
        Path to save HTML file.
    hover_data : dict | None
        Additional hover information.
    """
    df_plot = pd.DataFrame(
        {
            "UMAP1": coords[:, 0],
            "UMAP2": coords[:, 1],
            color_name: color_values,
        }
    )

    if hover_data:
        for k, v in hover_data.items():
            df_plot[k] = v

    # Determine if color is continuous or discrete
    try:
        unique_vals = len(set(color_values))
    except TypeError:
        unique_vals = 0

    if unique_vals <= 30 and isinstance(color_values[0], str):
        fig = px.scatter(
            df_plot,
            x="UMAP1",
            y="UMAP2",
            color=color_name,
            title=title,
            color_discrete_sequence=px.colors.qualitative.Set2,
            hover_data=[c for c in df_plot.columns if c not in ("UMAP1", "UMAP2")],
            opacity=0.7,
        )
    else:
        fig = px.scatter(
            df_plot,
            x="UMAP1",
            y="UMAP2",
            color=color_name,
            title=title,
            color_continuous_scale="Viridis",
            hover_data=[c for c in df_plot.columns if c not in ("UMAP1", "UMAP2")],
            opacity=0.7,
        )

    fig.update_layout(
        width=900,
        height=700,
        template="plotly_white",
        legend=dict(font=dict(size=10)),
    )
    fig.update_traces(marker=dict(size=4))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))
    logger.info(f"Saved UMAP plot: {output_path}")


def run_umap_pipeline(
    embeddings: np.ndarray,
    labels: list[str],
    metadata_df: pd.DataFrame,
    output_dir: Path,
    umap_cfg: dict,
    title: str = "UMAP Projection",
    precomputed: bool = False,
) -> pd.DataFrame:
    """Run complete UMAP pipeline: compute projection + generate multiple plots.

    Parameters
    ----------
    embeddings : np.ndarray
        Embedding matrix or distance matrix.
    labels : list[str]
        Primary labels (e.g., epitope names).
    metadata_df : pd.DataFrame
        Metadata for coloring (must align with embeddings).
    output_dir : Path
        Output directory.
    umap_cfg : dict
        UMAP parameters from config.
    title : str
        Base title for plots.
    precomputed : bool
        If True, embeddings is a distance matrix.

    Returns
    -------
    pd.DataFrame
        UMAP coordinates with metadata.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compute UMAP
    coords = compute_umap(
        embeddings,
        n_neighbors=umap_cfg.get("n_neighbors", 15),
        min_dist=umap_cfg.get("min_dist", 0.1),
        metric=umap_cfg.get("metric", "cosine"),
        random_state=umap_cfg.get("random_state", 42),
        precomputed=precomputed,
    )

    # Build results DataFrame
    n = len(coords)
    result_df = pd.DataFrame(
        {
            "umap_1": coords[:, 0],
            "umap_2": coords[:, 1],
        }
    )

    if len(labels) == n:
        result_df["label"] = labels

    # Align metadata
    if len(metadata_df) >= n:
        for col in metadata_df.columns:
            if col not in result_df.columns and col != "label":
                result_df[col] = metadata_df[col].iloc[:n].values

    # Save coordinates
    result_df.to_csv(output_dir / "umap_coordinates.csv", index=False)

    # Generate plots for each color_by option
    top_n_epitopes = umap_cfg.get("top_n_epitopes", 15)
    color_columns = umap_cfg.get("color_by", ["epitope"])
    for color_col in color_columns:
        if color_col in result_df.columns:
            color_vals = result_df[color_col].fillna("Unknown").tolist()
        elif color_col == "epitope_length" and "epitope" in result_df.columns:
            color_vals = result_df["epitope"].str.len().tolist()
        else:
            continue

        # Post-process color values for cleaner visualization
        if color_col == "epitope":
            # Only color top N most frequent epitopes; rest become "Other"
            counts = pd.Series(color_vals).value_counts()
            top_labels = set(counts.head(top_n_epitopes).index)
            color_vals = [v if v in top_labels else "Other" for v in color_vals]
        elif color_col == "hla_allele":
            # Group HLA by supertype (HLA-A, HLA-B, HLA-C, etc.)
            def _hla_supertype(hla: str) -> str:
                if not isinstance(hla, str) or hla in ("Unknown", "nan", "None"):
                    return "Unknown"
                # Extract gene family: HLA-A*02:01 -> HLA-A, HLA-B*07:02 -> HLA-B
                hla = hla.strip()
                if hla.startswith("HLA-"):
                    parts = hla.split("*")
                    return parts[0]  # e.g. "HLA-A", "HLA-B", "HLA-C"
                # Try to extract from non-standard formats
                if hla.startswith("HLA"):
                    # HLA-DRB1, HLA-DQB1, etc.
                    gene = hla.split("*")[0]
                    return gene
                return "Other"

            color_vals = [_hla_supertype(v) for v in color_vals]

        plot_umap_interactive(
            coords=coords,
            color_values=color_vals,
            color_name=color_col,
            title=f"{title} - colored by {color_col}",
            output_path=output_dir / f"umap_{color_col}.html",
        )

    return result_df
