"""Tests for embedding modules."""

import numpy as np
import pytest


class TestBlosumEmbedding:
    def test_output_shape(self):
        from tcr_epitope.embedding.blosum import embed_blosum62
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF", "CASSYEQYF"]
        emb = embed_blosum62(seqs)
        assert emb.shape == (3, 20)

    def test_normalized(self):
        from tcr_epitope.embedding.blosum import embed_blosum62
        seqs = ["CASSLGTGELFF"]
        emb = embed_blosum62(seqs, normalize=True)
        norm = np.linalg.norm(emb[0])
        assert abs(norm - 1.0) < 1e-5

    def test_empty_sequence(self):
        from tcr_epitope.embedding.blosum import embed_blosum62
        seqs = [""]
        emb = embed_blosum62(seqs)
        assert emb.shape == (1, 20)
        assert np.allclose(emb[0], 0)

    def test_different_sequences_differ(self):
        from tcr_epitope.embedding.blosum import embed_blosum62
        seqs = ["AAAAAAA", "WWWWWWW"]
        emb = embed_blosum62(seqs, normalize=False)
        assert not np.allclose(emb[0], emb[1])


class TestKmerEmbedding:
    def test_output_shape(self):
        from tcr_epitope.embedding.kmer import embed_kmer_bow
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF"]
        emb = embed_kmer_bow(seqs, k=3)
        assert emb.shape[0] == 2
        assert emb.shape[1] > 0

    def test_different_k(self):
        from tcr_epitope.embedding.kmer import embed_kmer_bow
        seqs = ["CASSLGTGELFF"]
        emb3 = embed_kmer_bow(seqs, k=3)
        emb2 = embed_kmer_bow(seqs, k=2)
        assert emb3.shape[1] != emb2.shape[1]

    def test_tfidf_vs_bow(self):
        from tcr_epitope.embedding.kmer import embed_kmer_bow
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF"]
        tfidf = embed_kmer_bow(seqs, use_tfidf=True)
        bow = embed_kmer_bow(seqs, use_tfidf=False)
        # Both should produce same-shaped output but different values
        assert tfidf.shape == bow.shape


class TestBlosumDistance:
    def test_symmetric(self):
        from tcr_epitope.embedding.blosum import blosum_pairwise_distance
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF", "CASSYEQYF"]
        D = blosum_pairwise_distance(seqs)
        assert D.shape == (3, 3)
        assert np.allclose(D, D.T)

    def test_zero_diagonal(self):
        from tcr_epitope.embedding.blosum import blosum_pairwise_distance
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF"]
        D = blosum_pairwise_distance(seqs)
        assert D[0, 0] == 0
        assert D[1, 1] == 0

    def test_values_in_range(self):
        from tcr_epitope.embedding.blosum import blosum_pairwise_distance
        seqs = ["CASSLGTGELFF", "CASSPDRGEQYF"]
        D = blosum_pairwise_distance(seqs)
        assert np.all(D >= 0)
        assert np.all(D <= 1)
