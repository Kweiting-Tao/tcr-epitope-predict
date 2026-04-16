"""BLOSUM62-based sequence embedding.

Encodes each amino acid as its BLOSUM62 substitution score row,
then averages across positions to produce a fixed-length embedding.

This approach is supported by Briefings in Bioinformatics 2025 findings
that BLOSUM62 encodings significantly outperform transformer-based
protein language models for TCR-epitope prediction tasks.

Two modes:
    1. Mean embedding: Average BLOSUM row per residue -> [20,] vector
    2. Pairwise distance: Full BLOSUM-based alignment distance matrix
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Standard amino acids in BLOSUM62 order
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_AA_TO_IDX = {aa: i for i, aa in enumerate(_AA_ORDER)}

# Hard-coded BLOSUM62 matrix (20x20, standard order ARNDCQEGHILKMFPSTWYV)
# Source: NCBI BLOSUM62 substitution matrix
_BLOSUM62_MATRIX = np.array([
    # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],  # A
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],  # R
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],  # N
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],  # D
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],  # C
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],  # Q
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],  # E
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],  # G
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],  # H
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],  # I
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],  # L
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],  # K
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],  # M
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],  # F
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],  # P
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],  # S
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0],  # T
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],  # W
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],  # Y
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],  # V
], dtype=np.float32)

# Pre-compute lookup: aa -> BLOSUM62 row vector
_BLOSUM_LOOKUP = {aa: _BLOSUM62_MATRIX[i] for i, aa in enumerate(_AA_ORDER)}
_DEFAULT_ROW = np.zeros(20, dtype=np.float32)


def embed_blosum62(
    sequences: list[str],
    normalize: bool = True,
) -> np.ndarray:
    """Embed sequences using mean BLOSUM62 row encoding.

    Each sequence is represented as the mean of its per-residue BLOSUM62
    substitution score rows, yielding a 20-dimensional vector.

    Parameters
    ----------
    sequences : list[str]
        Amino acid sequences.
    normalize : bool
        L2-normalize embeddings.

    Returns
    -------
    np.ndarray
        Embedding matrix of shape (n_sequences, 20).
    """
    embeddings = np.zeros((len(sequences), 20), dtype=np.float32)

    for i, seq in enumerate(sequences):
        if not seq:
            continue
        rows = [_BLOSUM_LOOKUP.get(aa, _DEFAULT_ROW) for aa in seq.upper()]
        if rows:
            embeddings[i] = np.mean(rows, axis=0)

    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms

    logger.info(f"BLOSUM62 embedding: {len(sequences)} sequences -> shape {embeddings.shape}")
    return embeddings


def blosum_pairwise_distance(
    sequences: list[str],
    mode: str = "global",
    max_pairs: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """Compute pairwise BLOSUM62 alignment-based distance matrix.

    Uses Biopython's PairwiseAligner if available, otherwise falls back
    to a simple position-wise BLOSUM scoring (pad to equal length).

    Parameters
    ----------
    sequences : list[str]
        Amino acid sequences.
    mode : str
        Alignment mode: "global" or "local" (only with Biopython).
    max_pairs : int
        If n_sequences > max_pairs, subsample for memory.
    seed : int
        Random seed for subsampling.

    Returns
    -------
    np.ndarray
        Distance matrix of shape (n, n), values in [0, 1].
    """
    n = len(sequences)
    if n > max_pairs:
        logger.warning(f"Subsampling {max_pairs} from {n} sequences for distance matrix")
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_pairs, replace=False)
        sequences = [sequences[i] for i in idx]
        n = max_pairs

    try:
        return _blosum_distance_biopython(sequences, mode)
    except ImportError:
        logger.info("Biopython not available, using position-wise BLOSUM distance")
        return _blosum_distance_simple(sequences)


def _blosum_distance_biopython(sequences: list[str], mode: str) -> np.ndarray:
    """Use Biopython PairwiseAligner for BLOSUM distance."""
    from Bio.Align import substitution_matrices
    from Bio import Align

    blosum62 = substitution_matrices.load("BLOSUM62")
    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = blosum62
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.mode = mode

    n = len(sequences)
    scores = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        scores[i, i] = aligner.score(sequences[i], sequences[i])
        for j in range(i + 1, n):
            s = aligner.score(sequences[i], sequences[j])
            scores[i, j] = s
            scores[j, i] = s
        if (i + 1) % 500 == 0:
            logger.info(f"Distance matrix: {i + 1}/{n}")

    diag = np.diag(scores).copy()
    max_possible = np.sqrt(np.outer(diag, diag))
    max_possible = np.where(max_possible == 0, 1, max_possible)
    similarity = scores / max_possible
    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0)
    return distance


def _blosum_distance_simple(sequences: list[str]) -> np.ndarray:
    """Simple position-wise BLOSUM distance (no alignment, pad with gaps)."""
    n = len(sequences)
    # Embed all sequences
    embeddings = embed_blosum62(sequences, normalize=True)
    # Cosine distance from embeddings
    dot = embeddings @ embeddings.T
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    cosine_sim = dot / (norms @ norms.T)
    distance = 1.0 - cosine_sim
    np.fill_diagonal(distance, 0)
    distance = np.clip(distance, 0, 1)
    logger.info(f"BLOSUM simple distance matrix: shape {distance.shape}")
    return distance
