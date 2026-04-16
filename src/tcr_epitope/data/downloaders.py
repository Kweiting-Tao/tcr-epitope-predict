"""Download raw TCR-epitope data from public databases.

Supported databases:
    - VDJdb: curated TCR specificity database
    - McPAS-TCR: pathology-associated TCR database
    - IEDB: Immune Epitope Database (used for independent validation)

Data splitting rationale (per Nature Methods 2025):
    VDJdb + McPAS are used for training because they share similar curation
    standards and have significant overlap in epitope coverage. IEDB is held
    out for independent validation to avoid data leakage, as it uses different
    annotation standards and covers a broader antigen space.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# Timeout for HTTP requests (seconds)
_TIMEOUT = 120


def _download_file(url: str, dest: Path, description: str) -> Path:
    """Download a single file with progress logging."""
    if dest.exists():
        logger.info(f"[skip] {description} already exists: {dest}")
        return dest

    logger.info(f"Downloading {description} from {url}")
    resp = requests.get(url, timeout=_TIMEOUT, stream=True)
    resp.raise_for_status()

    dest.parent.mkdir(parents=True, exist_ok=True)

    # Handle ZIP files
    content_type = resp.headers.get("Content-Type", "")
    if url.endswith(".zip") or "zip" in content_type:
        logger.info(f"Extracting ZIP archive to {dest.parent}")
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            zf.extractall(dest.parent)
        # Find the extracted file
        extracted = list(dest.parent.glob("*.tsv")) + list(dest.parent.glob("*.csv"))
        if extracted:
            return extracted[0]
        return dest

    with open(dest, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=8192):
            fh.write(chunk)

    size_mb = dest.stat().st_size / 1_048_576
    logger.info(f"Downloaded {description}: {dest} ({size_mb:.1f} MB)")
    return dest


def download_vdjdb(output_dir: Path, url: str | None = None) -> Path:
    """Download the full VDJdb database.

    VDJdb provides curated TCR sequences with experimentally validated
    epitope specificity. Used as primary training data.
    """
    url = url or "https://vdjdb.cdr3.net/vdjdb/vdjdb_full.txt"
    return _download_file(url, output_dir / "vdjdb_full.tsv", "VDJdb")


def download_mcpas(output_dir: Path, url: str | None = None) -> Path:
    """Download the McPAS-TCR database.

    McPAS-TCR catalogs TCR sequences associated with various pathologies
    including autoimmune diseases, cancer, and infectious diseases.
    """
    url = url or "https://friedmanlab.weizmann.ac.il/McPAS-TCR/McPAS-TCR.csv"
    return _download_file(url, output_dir / "mcpas_tcr.csv", "McPAS-TCR")


def download_iedb(output_dir: Path, url: str | None = None) -> Path:
    """Download IEDB T-cell receptor data.

    IEDB is used exclusively for independent validation to ensure
    unbiased performance estimation (different curation pipeline).
    """
    url = url or "https://www.iedb.org/downloader.php?file_name=doc/tcell_receptor_table_export.zip"
    return _download_file(url, output_dir / "iedb_tcr.zip", "IEDB")


def download_all(db_config: dict, output_dir: Path) -> dict[str, Path]:
    """Download all configured databases.

    Parameters
    ----------
    db_config : dict
        Database configuration from YAML (name -> {url, role, description}).
    output_dir : Path
        Directory for downloaded files.

    Returns
    -------
    dict[str, Path]
        Mapping of database name to downloaded file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    dispatchers = {
        "vdjdb": download_vdjdb,
        "mcpas": download_mcpas,
        "iedb": download_iedb,
    }
    paths: dict[str, Path] = {}
    for name, cfg in db_config.items():
        func = dispatchers.get(name)
        if func is None:
            logger.warning(f"No downloader for database: {name}")
            continue
        try:
            paths[name] = func(output_dir, url=cfg.get("url"))
        except Exception:
            logger.exception(f"Failed to download {name}")
    return paths
