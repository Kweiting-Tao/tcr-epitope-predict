"""Tests for data cleaning functions."""

import pandas as pd

from tcr_epitope.data.cleaners import clean_iedb, normalize_cdr3, normalize_hla, normalize_vj_gene


class TestNormalizeCdr3:
    def test_valid_sequence(self):
        assert normalize_cdr3("CASSLGTGELFF") == "CASSLGTGELFF"

    def test_lowercase_converted(self):
        assert normalize_cdr3("casslgtgelff") == "CASSLGTGELFF"

    def test_stop_codons_removed(self):
        assert normalize_cdr3("CASSL*GTGELFF") == "CASSLGTGELFF"

    def test_too_short_returns_none(self):
        assert normalize_cdr3("CAS") is None

    def test_none_input(self):
        assert normalize_cdr3(None) is None

    def test_empty_string(self):
        assert normalize_cdr3("") is None

    def test_spaces_removed(self):
        assert normalize_cdr3("CASS LGT GELFF") == "CASSLGTGELFF"

    def test_mostly_invalid_returns_none(self):
        assert normalize_cdr3("123456789") is None


class TestNormalizeHla:
    def test_standard_format(self):
        assert normalize_hla("HLA-A*02:01") == "HLA-A*02:01"

    def test_missing_colon(self):
        assert normalize_hla("HLA-A*0201") == "HLA-A*02:01"

    def test_none_input(self):
        assert normalize_hla(None) is None

    def test_na_string(self):
        assert normalize_hla("NA") is None

    def test_empty_string(self):
        assert normalize_hla("") is None


class TestNormalizeVjGene:
    def test_removes_allele(self):
        assert normalize_vj_gene("TRBV7-2*01") == "TRBV7-2"

    def test_no_allele(self):
        assert normalize_vj_gene("TRBV7-2") == "TRBV7-2"

    def test_none(self):
        assert normalize_vj_gene(None) is None

    def test_empty(self):
        assert normalize_vj_gene("") is None


def test_clean_iedb_keeps_only_human_alpha_beta_pairs():
    base = {
        "Receptor - Type": "alphabeta",
        "Chain 1 - Type": "alpha",
        "Chain 2 - Type": "beta",
        "Chain 1 - Organism IRI": "http://purl.obolibrary.org/obo/NCBITaxon_9606",
        "Chain 2 - Organism IRI": "http://purl.obolibrary.org/obo/NCBITaxon_9606",
        "Chain 1 - CDR3 Curated": "CAVRDSNYQLIW",
        "Chain 2 - CDR3 Curated": "CASSIRSSYEQYF",
        "Epitope - Name": "GILGFVFTL",
        "Assay - MHC Allele Names": "HLA-A*02:01",
    }
    mouse = dict(base)
    mouse["Chain 1 - Organism IRI"] = "http://purl.obolibrary.org/obo/NCBITaxon_10090"

    cleaned = clean_iedb(pd.DataFrame([base, mouse]))

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["epitope"] == "GILGFVFTL"
