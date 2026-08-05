"""Integration input-format tests."""

from pathlib import Path

import pandas as pd
import pytest

from tcr_epitope.data.integrator import _generate_negatives, _read_raw_file


def test_read_iedb_two_row_header(tmp_path: Path) -> None:
    path = tmp_path / "iedb_receptors.csv"
    path.write_text(
        "Receptor,Assay,Chain 1,Chain 2\n"
        "Type,MHC Allele Names,CDR3 Curated,CDR3 Curated\n"
        "alphabeta,HLA-A*02:01,CAVRDSNYQLIW,CASSIRSSYEQYF\n"
    )

    df = _read_raw_file(path)

    assert list(df.columns) == [
        "Receptor - Type",
        "Assay - MHC Allele Names",
        "Chain 1 - CDR3 Curated",
        "Chain 2 - CDR3 Curated",
    ]
    assert len(df) == 1


def test_negative_generation_rejects_empty_input() -> None:
    empty = pd.DataFrame(columns=["cdr3a", "cdr3b", "epitope"])

    with pytest.raises(ValueError, match="empty positive dataset"):
        _generate_negatives(empty)


def test_negative_generation_is_balanced_unique_and_collision_free() -> None:
    positives = pd.DataFrame(
        {
            "cdr3a": ["CAVRDSNYQLIA", "CAVRDSNYQLIC", "CAVRDSNYQLID", "CAVRDSNYQLIE"],
            "cdr3b": ["CASSIRSAYEQYF", "CASSIRSCYEQYF", "CASSIRSDYEQYF", "CASSIRSEYEQYF"],
            "epitope": ["GILGFVFTL", "GILGFVFTL", "NLVPMVATV", "NLVPMVATV"],
        }
    )

    combined = _generate_negatives(positives, seed=7)
    negatives = combined[combined["label"] == 0]
    positive_keys = set(zip(positives.cdr3a, positives.cdr3b, positives.epitope, strict=False))
    negative_keys = set(
        zip(negatives.cdr3a, negatives.cdr3b, negatives.epitope, strict=False)
    )

    assert len(negatives) == len(positives)
    assert len(negative_keys) == len(negatives)
    assert positive_keys.isdisjoint(negative_keys)
