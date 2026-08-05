"""Tests for persisted sample/embedding mappings and row-level outputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from tcr_epitope.artifacts import ensure_artifact_ids, write_artifact_manifest


def _paired_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cdr3a": ["CAVRDSNYQLIW", "CAVKDSNYQLIW", "CAVMDSNYQLIW", "CAVTDSNYQLIW"],
            "cdr3b": ["CASSIRSSYEQYF", "CASSIRASYEQYF", "CASSIRGSYEQYF", "CASSIRTSYEQYF"],
            "epitope": ["GILGFVFTL", "NLVPMVATV", "GILGFVFTL", "NLVPMVATV"],
            "label": [1, 1, 0, 0],
            "source_db": ["test"] * 4,
        }
    )


def test_artifact_ids_survive_reordering() -> None:
    original = ensure_artifact_ids(_paired_rows())
    reordered = ensure_artifact_ids(_paired_rows().iloc[[2, 0, 3, 1]].reset_index(drop=True))

    original_by_pair = original.set_index(["cdr3a", "cdr3b", "epitope", "label"])
    reordered_by_pair = reordered.set_index(["cdr3a", "cdr3b", "epitope", "label"])
    assert original_by_pair["row_id"].sort_index().equals(
        reordered_by_pair["row_id"].sort_index()
    )
    assert original_by_pair["tcr_id"].sort_index().equals(
        reordered_by_pair["tcr_id"].sort_index()
    )


def test_manifest_records_array_shape_and_hash(tmp_path: Path) -> None:
    np.save(tmp_path / "features.npy", np.zeros((4, 7), dtype=np.float32))
    _paired_rows().to_csv(tmp_path / "training.tsv", sep="\t", index=False)

    manifest_path = write_artifact_manifest(tmp_path)
    manifest = pd.read_csv(manifest_path, sep="\t")

    array_row = manifest.set_index("path").loc["features.npy"]
    table_row = manifest.set_index("path").loc["training.tsv"]
    assert array_row["shape"] == "4x7"
    assert int(table_row["rows"]) == 4
    assert len(array_row["sha256"]) == 64


def test_embedding_mapping_is_row_order_independent(tmp_path: Path) -> None:
    from tcr_epitope.embedding import run_embedding_pipeline
    from tcr_epitope.embedding.blosum import embed_blosum62
    from tcr_epitope.models import _build_feature_matrix

    source = ensure_artifact_ids(_paired_rows())
    source_path = tmp_path / "training.tsv"
    source.to_csv(source_path, sep="\t", index=False)
    embedding_dir = tmp_path / "embeddings"
    embedding_cfg = {
        "epitope": {"methods": [{"name": "blosum62", "params": {"normalize": True}}]},
        "tcr": {"methods": [{"name": "blosum62", "params": {"normalize": True}}]},
    }
    run_embedding_pipeline(
        source_path,
        embedding_dir,
        embedding_cfg=embedding_cfg,
        umap_cfg={},
        target="both",
    )

    reordered = source.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    reordered_path = tmp_path / "training_reordered.tsv"
    reordered.to_csv(reordered_path, sep="\t", index=False)
    feature_sets = _build_feature_matrix(embedding_dir, reordered_path)
    _, features, labels, _, row_ids = feature_sets[0]

    expected = np.concatenate(
        [
            embed_blosum62(reordered["epitope"].tolist()),
            embed_blosum62(reordered["cdr3a"].tolist()),
            embed_blosum62(reordered["cdr3b"].tolist()),
        ],
        axis=1,
    )
    assert np.allclose(features, expected)
    assert labels.tolist() == reordered["label"].tolist()
    assert row_ids.tolist() == reordered["row_id"].tolist()
