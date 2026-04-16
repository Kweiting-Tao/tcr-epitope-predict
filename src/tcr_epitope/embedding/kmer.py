"""k-mer bag-of-words embedding for protein sequences.

Splits sequences into overlapping k-mers and represents each sequence
as a sparse count vector or TF-IDF weighted vector over the k-mer vocabulary.

This simple baseline method is computationally efficient and provides
a useful comparison against more complex embedding methods.
"""

from __future__ import annotations

import logging
from collections import Counter

import math

import numpy as np

logger = logging.getLogger(__name__)


def _kmer_tokenize(seq: str, k: int = 3) -> list[str]:
    """Split a sequence into overlapping k-mers."""
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]


def embed_kmer_bow(
    sequences: list[str],
    k: int = 3,
    normalize: bool = True,
    use_tfidf: bool = True,
) -> np.ndarray:
    """Embed sequences using k-mer bag-of-words or TF-IDF.

    Parameters
    ----------
    sequences : list[str]
        Amino acid sequences.
    k : int
        k-mer length (default 3).
    normalize : bool
        L2-normalize output embeddings.
    use_tfidf : bool
        If True, use TF-IDF weighting; otherwise, raw counts.

    Returns
    -------
    np.ndarray
        Dense embedding matrix of shape (n_sequences, vocab_size).
    """
    # Build vocabulary and count matrix (pure numpy/stdlib)
    vocab: dict[str, int] = {}
    all_kmers = []
    for seq in sequences:
        kmers = _kmer_tokenize(seq.upper(), k)
        all_kmers.append(kmers)
        for kmer in kmers:
            if kmer not in vocab:
                vocab[kmer] = len(vocab)

    vocab_size = len(vocab)
    embeddings = np.zeros((len(sequences), vocab_size), dtype=np.float32)

    for i, kmers in enumerate(all_kmers):
        counts = Counter(kmers)
        for kmer, count in counts.items():
            if kmer in vocab:
                embeddings[i, vocab[kmer]] = count

    if use_tfidf:
        # Manual TF-IDF: tf * idf
        n_docs = len(sequences)
        df_counts = (embeddings > 0).sum(axis=0)  # document frequency
        idf = np.log((1 + n_docs) / (1 + df_counts)) + 1  # smooth IDF
        embeddings = embeddings * idf  # TF-IDF weighting

    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms

    logger.info(
        f"k-mer embedding (k={k}, tfidf={use_tfidf}): "
        f"{len(sequences)} sequences -> shape {embeddings.shape} (vocab={vocab_size})"
    )
    return embeddings
