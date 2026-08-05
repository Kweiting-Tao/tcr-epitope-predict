"""Stable sample identifiers and lightweight artifact provenance helpers.

The numerical arrays used by the pipeline are intentionally stored separately
from tabular metadata.  These helpers make the join between both explicit so
that filtering or reordering a notebook dataframe cannot silently misalign an
embedding with the wrong TCR--epitope pair.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _normalise(value: object) -> str:
    """Return a stable textual representation for identifier construction."""
    if value is None or (not isinstance(value, list | tuple | dict) and pd.isna(value)):
        return ""
    return str(value).strip()


def stable_id(prefix: str, *values: object) -> str:
    """Create a compact deterministic identifier from biological fields."""
    payload = "\x1f".join([prefix, *(_normalise(value) for value in values)])
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def ensure_artifact_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add stable TCR, epitope and row identifiers without changing row order.

    ``tcr_id`` depends only on the paired CDR3 sequences and can therefore map
    shuffled-epitope negatives back to the correct TCR embedding. ``row_id``
    identifies a concrete labelled pair. Duplicate concrete rows receive a
    deterministic occurrence suffix; upstream deduplication is still preferred.
    """
    required = ["cdr3a", "cdr3b", "epitope"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot create artifact IDs; missing columns: {missing}")

    result = df.copy()
    if "tcr_id" not in result.columns:
        result["tcr_id"] = [
            stable_id("tcr", alpha, beta)
            for alpha, beta in zip(result["cdr3a"], result["cdr3b"], strict=False)
        ]
    if "epitope_id" not in result.columns:
        result["epitope_id"] = [stable_id("epi", epitope) for epitope in result["epitope"]]

    if "row_id" not in result.columns:
        labels = result["label"] if "label" in result.columns else pd.Series("", index=result.index)
        sources = (
            result["source_db"]
            if "source_db" in result.columns
            else pd.Series("", index=result.index)
        )
        base_ids = [
            stable_id("row", tcr_id, epitope_id, label, source)
            for tcr_id, epitope_id, label, source in zip(
                result["tcr_id"], result["epitope_id"], labels, sources, strict=False
            )
        ]
        duplicate_rank = pd.Series(base_ids).groupby(base_ids, sort=False).cumcount().to_numpy()
        result["row_id"] = [
            base if rank == 0 else f"{base}_{rank + 1}"
            for base, rank in zip(base_ids, duplicate_rank, strict=False)
        ]

    if result["row_id"].isna().any() or result["row_id"].duplicated().any():
        raise ValueError("row_id must be present and unique for every sample")
    return result


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_metadata(
    output_dir: Path,
    *,
    stage: str,
    source_files: Iterable[Path] = (),
    configuration: dict | None = None,
    seed: int | None = None,
) -> Path:
    """Write machine-readable runtime, input-hash and configuration metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = []
    for source in source_files:
        source = Path(source)
        if source.exists() and source.is_file():
            inputs.append(
                {
                    "path": str(source.resolve()),
                    "bytes": source.stat().st_size,
                    "sha256": sha256_file(source),
                }
            )
    payload = {
        "stage": stage,
        "created_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "seed": seed,
        "configuration": configuration or {},
        "inputs": inputs,
    }
    path = output_dir / "run_metadata.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    return path


def write_artifact_manifest(output_dir: Path) -> Path:
    """Hash persisted stage outputs and record array/table dimensions where cheap."""
    rows: list[dict] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.tsv":
            continue
        record: dict[str, object] = {
            "path": str(path.relative_to(output_dir)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "rows": "",
            "columns": "",
            "shape": "",
        }
        try:
            if path.suffix == ".npy":
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                record["shape"] = "x".join(map(str, array.shape))
            elif path.suffix in {".tsv", ".csv"}:
                separator = "\t" if path.suffix == ".tsv" else ","
                table = pd.read_csv(path, sep=separator)
                record["rows"] = len(table)
                record["columns"] = len(table.columns)
        except Exception:
            # A manifest must still be written when an optional reader is absent.
            pass
        rows.append(record)
    manifest = output_dir / "artifact_manifest.tsv"
    pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False)
    return manifest
