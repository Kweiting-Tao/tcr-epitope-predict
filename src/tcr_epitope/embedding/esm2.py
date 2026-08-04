"""ESM-2 protein language model embedding for sequences.

Uses Facebook/Meta's ESM-2 (Evolutionary Scale Modeling) to generate
dense vector representations of protein sequences. Mean-pooling of
token-level hidden states is used to produce fixed-length embeddings.

Models available (trade-off: accuracy vs speed):
    - esm2_t6_8M_UR50D:   6 layers,   8M params,  320-dim (fast, default)
    - esm2_t12_35M_UR50D: 12 layers,  35M params,  480-dim
    - esm2_t30_150M_UR50D: 30 layers, 150M params, 640-dim
    - esm2_t33_650M_UR50D: 33 layers, 650M params, 1280-dim (slow, most accurate)

Reference:
    Lin et al. "Evolutionary-scale prediction of atomic-level protein
    structure with a language model." Science 2023.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _get_device(device: str = "auto") -> torch.device:
    """Detect the best available compute device."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def embed_esm2(
    sequences: list[str],
    model_id: str = "facebook/esm2_t6_8M_UR50D",
    batch_size: int = 64,
    pooling: str = "mean",
    normalize: bool = True,
    device: str = "auto",
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Generate ESM-2 embeddings for protein sequences.

    Parameters
    ----------
    sequences : list[str]
        Amino acid sequences.
    model_id : str
        HuggingFace model identifier for ESM-2.
    batch_size : int
        Number of sequences per batch.
    pooling : str
        Pooling strategy: "mean" (average all tokens) or "cls" (CLS token).
    normalize : bool
        L2-normalize output embeddings.
    device : str
        Compute device: "auto", "cuda", "cpu", "mps".
    cache_dir : Path | None
        If set, cache embeddings to this directory.

    Returns
    -------
    np.ndarray
        Embedding matrix of shape (n_sequences, embed_dim).
    """
    # Check cache
    if cache_dir is not None:
        cache_path = cache_dir / f"embeddings_{model_id.replace('/', '_')}.npy"
        if cache_path.exists():
            logger.info(f"Loading cached ESM-2 embeddings from {cache_path}")
            return np.load(cache_path)

    dev = _get_device(device)
    logger.info(f"ESM-2 embedding: {len(sequences)} sequences, model={model_id}, device={dev}")

    # Load model
    import esm

    # Map model_id to direct pretrained function (avoids torch hub issues)
    _MODEL_LOADERS = {
        "facebook/esm2_t6_8M_UR50D": "esm2_t6_8M_UR50D",
        "esm2_t6_8M_UR50D": "esm2_t6_8M_UR50D",
        "facebook/esm2_t12_35M_UR50D": "esm2_t12_35M_UR50D",
        "esm2_t12_35M_UR50D": "esm2_t12_35M_UR50D",
        "facebook/esm2_t30_150M_UR50D": "esm2_t30_150M_UR50D",
        "esm2_t30_150M_UR50D": "esm2_t30_150M_UR50D",
        "facebook/esm2_t33_650M_UR50D": "esm2_t33_650M_UR50D",
        "esm2_t33_650M_UR50D": "esm2_t33_650M_UR50D",
    }
    loader_name = _MODEL_LOADERS.get(model_id)
    if loader_name and hasattr(esm.pretrained, loader_name):
        loader_fn = getattr(esm.pretrained, loader_name)
        model, alphabet = loader_fn()
    else:
        # Fallback to generic loader
        model, alphabet = esm.pretrained.load_model_and_alphabet(model_id)

    model = model.eval().to(dev)
    batch_converter = alphabet.get_batch_converter()

    # Determine embedding dimension from model
    repr_layer = model.num_layers

    # ESM-2 valid tokens: standard 20 AA + X, B, U, Z, O
    _ESM_VALID = set("ACDEFGHIKLMNPQRSTVWYXBUZO")

    def _sanitize(seq: str) -> str:
        """Remove characters not in ESM-2 alphabet (e.g. stop codons '*')."""
        return "".join(c for c in seq if c in _ESM_VALID) or "X"

    all_embeddings = []

    for start in range(0, len(sequences), batch_size):
        end = min(start + batch_size, len(sequences))
        batch_seqs = [_sanitize(s) for s in sequences[start:end]]

        # Prepare batch: list of (label, sequence) tuples
        batch_data = [(f"seq_{start + i}", seq) for i, seq in enumerate(batch_seqs)]
        _, _, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(dev)

        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[repr_layer])

        token_embeddings = results["representations"][repr_layer]  # (B, L, D)

        for i in range(len(batch_seqs)):
            seq_len = len(batch_seqs[i])
            if pooling == "mean":
                # Exclude BOS and EOS tokens
                emb = token_embeddings[i, 1 : seq_len + 1, :].mean(dim=0)
            elif pooling == "cls":
                emb = token_embeddings[i, 0, :]
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            all_embeddings.append(emb.cpu().numpy())

        if (end) % (batch_size * 10) == 0 or end == len(sequences):
            logger.info(f"ESM-2 progress: {end}/{len(sequences)}")

    # Release model from memory before stacking results
    del model, batch_converter, alphabet
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()
    import gc

    gc.collect()

    embeddings = np.stack(all_embeddings, axis=0).astype(np.float32)
    del all_embeddings

    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms

    # Save cache
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"Cached ESM-2 embeddings to {cache_path}")

    logger.info(f"ESM-2 embedding complete: shape {embeddings.shape}")
    return embeddings
