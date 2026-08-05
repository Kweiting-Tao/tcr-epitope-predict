"""Tests that training results retain sample identity for later audit."""

import numpy as np
import pandas as pd

from tcr_epitope.artifacts import ensure_artifact_ids
from tcr_epitope.models.classical import train_classical_models


def test_classical_training_returns_disjoint_row_ids() -> None:
    rng = np.random.default_rng(4)
    features = rng.normal(size=(40, 6)).astype(np.float32)
    labels = np.array([0, 1] * 20)
    row_ids = np.array([f"row_{index:03d}" for index in range(40)])
    model_cfg = {
        "logistic_regression": {"enabled": True, "C": [1.0], "max_iter": 200},
        "random_forest": {"enabled": False},
        "fast_mlp": {"enabled": False},
    }
    eval_cfg = {
        "cross_validation": {"split_strategy": "random", "n_splits": 2, "test_size": 0.25}
    }

    result = train_classical_models(
        features,
        labels,
        model_cfg,
        eval_cfg,
        seed=9,
        sample_ids=row_ids,
    )[0]

    train_ids = set(result["row_ids_train"])
    test_ids = set(result["row_ids_test"])
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(row_ids)
    assert len(result["y_score"]) == len(test_ids)


def test_prediction_pipeline_persists_models_predictions_and_splits(tmp_path) -> None:
    from tcr_epitope.embedding import run_embedding_pipeline
    from tcr_epitope.models import run_prediction_pipeline

    amino = "ACDEFGHIKLMNPQRSTVWY"
    table = pd.DataFrame(
        {
            "cdr3a": [f"CAV{amino[index % 20]}DSNYQLIW" for index in range(40)],
            "cdr3b": [f"CASSIR{amino[(index * 3) % 20]}SYEQYF" for index in range(40)],
            "epitope": ["GILGFVFTL" if index % 4 < 2 else "NLVPMVATV" for index in range(40)],
            "label": [index % 2 for index in range(40)],
            "source_db": ["test"] * 40,
        }
    )
    table = ensure_artifact_ids(table)
    data_path = tmp_path / "training.tsv"
    table.to_csv(data_path, sep="\t", index=False)
    embedding_dir = tmp_path / "embeddings"
    embedding_cfg = {
        "epitope": {"methods": [{"name": "blosum62", "params": {"normalize": True}}]},
        "tcr": {"methods": [{"name": "blosum62", "params": {"normalize": True}}]},
    }
    run_embedding_pipeline(
        data_path,
        embedding_dir,
        embedding_cfg=embedding_cfg,
        umap_cfg={},
        target="both",
    )

    prediction_dir = tmp_path / "predictions"
    run_prediction_pipeline(
        embedding_dir,
        prediction_dir,
        model_cfg={
            "classical": {
                "logistic_regression": {"enabled": True, "C": [1.0], "max_iter": 200},
                "random_forest": {"enabled": False},
                "fast_mlp": {"enabled": False},
            }
        },
        eval_cfg={
            "metrics": ["roc_auc"],
            "cross_validation": {
                "split_strategy": "random",
                "n_splits": 2,
                "test_size": 0.25,
            },
        },
        data_file=data_path,
        seed=3,
    )

    assert (prediction_dir / "predictions.tsv").exists()
    assert (prediction_dir / "split_assignments.tsv").exists()
    assert (prediction_dir / "artifact_manifest.tsv").exists()
    assert list((prediction_dir / "models").glob("*.joblib"))
    predictions = pd.read_csv(prediction_dir / "predictions.tsv", sep="\t")
    assert set(predictions["row_id"]) <= set(table["row_id"])
