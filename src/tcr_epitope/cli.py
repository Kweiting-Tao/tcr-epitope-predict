"""Command-line interface for the TCR-Epitope prediction pipeline.

Provides subcommands for each pipeline stage:
    tcr-predict download   - Fetch raw data from public databases
    tcr-predict clean      - Clean and integrate data
    tcr-predict stitchr    - Reconstruct full-length TCR sequences
    tcr-predict embed      - Generate sequence embeddings
    tcr-predict predict    - Train and evaluate ML models
    tcr-predict evaluate   - Benchmark and compare results
    tcr-predict run-all    - Execute the full pipeline
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import yaml

logger = logging.getLogger("tcr_epitope")


def _load_config(config_path: str | Path) -> dict:
    """Load YAML configuration file."""
    config_path = Path(config_path)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(config_path) as fh:
        return yaml.safe_load(fh)


@click.group()
@click.option(
    "--config",
    "-c",
    default="configs/default.yaml",
    help="Path to YAML configuration file.",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.pass_context
def main(ctx: click.Context, config: str, verbose: bool) -> None:
    """TCR-Epitope Binding Prediction Pipeline."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = _load_config(config)
    level = "DEBUG" if verbose else ctx.obj["config"].get("general", {}).get("log_level", "INFO")
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


# ---- Subcommands ----


@main.command()
@click.option("--output-dir", "-o", default="data/raw", help="Directory for downloaded files.")
@click.pass_context
def download(ctx: click.Context, output_dir: str) -> None:
    """Download raw data from public TCR databases (VDJdb, McPAS, IEDB)."""
    from tcr_epitope.data.downloaders import download_all

    cfg = ctx.obj["config"]
    download_all(cfg["data"]["databases"], output_dir=Path(output_dir))


@main.command()
@click.option("--input-dir", "-i", default="data/raw", help="Directory with raw data files.")
@click.option("--output-dir", "-o", default="data/processed", help="Directory for cleaned data.")
@click.pass_context
def clean(ctx: click.Context, input_dir: str, output_dir: str) -> None:
    """Clean, filter, and integrate data from multiple databases."""
    from tcr_epitope.data.integrator import integrate_databases

    cfg = ctx.obj["config"]
    integrate_databases(
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        filters=cfg["data"]["filters"],
        negative_cfg=cfg["data"]["negative_sampling"],
    )


@main.command()
@click.option("--input-file", "-i", required=True, help="Cleaned paired TCR data TSV.")
@click.option("--output-file", "-o", default="data/processed/tcr_full_length.tsv")
@click.pass_context
def stitchr(ctx: click.Context, input_file: str, output_file: str) -> None:
    """Reconstruct full-length TCR sequences using Stitchr."""
    from tcr_epitope.assembly.stitchr_runner import run_stitchr_batch

    cfg = ctx.obj["config"]
    run_stitchr_batch(
        input_path=Path(input_file),
        output_path=Path(output_file),
        species=cfg["stitchr"]["species"],
    )


@main.command()
@click.option("--input-file", "-i", required=True, help="Processed TCR-epitope data.")
@click.option("--output-dir", "-o", default="data/results/embeddings")
@click.option(
    "--target",
    type=click.Choice(["epitope", "tcr", "both"]),
    default="both",
    help="What to embed.",
)
@click.pass_context
def embed(ctx: click.Context, input_file: str, output_dir: str, target: str) -> None:
    """Generate sequence embeddings using multiple methods."""
    from tcr_epitope.embedding import run_embedding_pipeline

    cfg = ctx.obj["config"]
    run_embedding_pipeline(
        input_path=Path(input_file),
        output_dir=Path(output_dir),
        embedding_cfg=cfg["embedding"],
        umap_cfg=cfg["umap"],
        target=target,
        device=cfg["general"]["device"],
    )


@main.command()
@click.option("--input-dir", "-i", default="data/results/embeddings")
@click.option("--output-dir", "-o", default="data/results/predictions")
@click.option("--data-file", "-d", default=None,
              help="Path to the data TSV used for embedding (with epitope column). "
                   "If it has no 'label' column, negatives are auto-generated.")
@click.option("--split-strategy",
              type=click.Choice(["random", "epitope_disjoint"]),
              default=None,
              help="Train/test split strategy. 'epitope_disjoint' (recommended) "
                   "ensures train and test share no epitopes. Overrides YAML.")
@click.option("--validation-file", default=None,
              help="Optional IEDB validation TSV. Expects matching embeddings at "
                   "<input-dir>/../embeddings_validation.")
@click.pass_context
def predict(
    ctx: click.Context,
    input_dir: str,
    output_dir: str,
    data_file: str | None,
    split_strategy: str | None,
    validation_file: str | None,
) -> None:
    """Train and evaluate ML models for TCR-epitope binding prediction."""
    from tcr_epitope.models import run_prediction_pipeline

    cfg = ctx.obj["config"]
    if split_strategy is not None:
        cfg.setdefault("evaluation", {}).setdefault("cross_validation", {})[
            "split_strategy"
        ] = split_strategy
        logger.info(f"Split strategy: {split_strategy}")

    run_prediction_pipeline(
        embedding_dir=Path(input_dir),
        output_dir=Path(output_dir),
        model_cfg=cfg["models"],
        eval_cfg=cfg["evaluation"],
        negative_cfg=cfg["data"]["negative_sampling"],
        seed=cfg["general"]["seed"],
        device=cfg["general"]["device"],
        data_file=Path(data_file) if data_file else None,
        validation_file=Path(validation_file) if validation_file else None,
    )


@main.command()
@click.option("--results-dir", "-i", default="data/results/predictions")
@click.option("--output-dir", "-o", default="data/results/evaluation")
@click.pass_context
def evaluate(ctx: click.Context, results_dir: str, output_dir: str) -> None:
    """Benchmark and compare model predictions."""
    from tcr_epitope.evaluation.benchmark import run_benchmark

    cfg = ctx.obj["config"]
    run_benchmark(
        results_dir=Path(results_dir),
        output_dir=Path(output_dir),
        metrics=cfg["evaluation"]["metrics"],
    )


@main.command(name="run-all")
@click.pass_context
def run_all(ctx: click.Context) -> None:
    """Execute the full pipeline end-to-end."""
    logger.info("Starting full TCR-epitope prediction pipeline")
    ctx.invoke(download)
    ctx.invoke(clean)
    # stitchr requires the cleaned paired data
    ctx.invoke(stitchr, input_file="data/processed/paired_tcr_epitope.tsv")
    ctx.invoke(embed, input_file="data/processed/tcr_full_length.tsv")
    ctx.invoke(predict)
    ctx.invoke(evaluate)
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
