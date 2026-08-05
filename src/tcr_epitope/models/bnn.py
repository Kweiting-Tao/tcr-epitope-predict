"""Bayesian Neural Network (BNN) for TCR-epitope binding prediction.

Implements a BNN using PyTorch and Pyro for probabilistic inference.
Key advantages over point-estimate models:
    - Uncertainty quantification per prediction
    - Better calibrated confidence estimates
    - Robustness to overfitting on small datasets

Architecture:
    Input -> Linear(H1) -> ReLU -> Linear(H2) -> ReLU -> Linear(1) -> Sigmoid
    All weights have Normal priors; inference via SVI with AutoDiagonalNormal guide.

Reference:
    Blundell et al. "Weight Uncertainty in Neural Networks." ICML 2015.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BNNClassifier(nn.Module):
    """Feedforward neural network for binary classification."""

    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def train_bnn(
    X: np.ndarray,
    y: np.ndarray,
    bnn_cfg: dict,
    eval_cfg: dict,
    seed: int = 42,
    device: str = "auto",
    groups: np.ndarray | None = None,
    sample_ids: np.ndarray | None = None,
    checkpoint_path: Path | None = None,
) -> dict:
    """Train a Bayesian Neural Network using Pyro SVI.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Binary labels.
    bnn_cfg : dict
        BNN hyperparameters (hidden_dims, num_epochs, learning_rate, num_samples).
    eval_cfg : dict
        Evaluation configuration.
    seed : int
        Random seed.
    device : str
        Compute device.

    Returns
    -------
    dict
        Metrics including uncertainty estimates.
    """
    try:
        import pyro
        import pyro.distributions as dist
        from pyro.infer import SVI, Trace_ELBO
        from pyro.infer.autoguide import AutoDiagonalNormal
        from pyro.optim import Adam
    except ImportError:
        logger.error("Pyro not installed. Install with: pip install pyro-ppl")
        return {"model": "BNN", "error": "pyro not installed"}

    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)
    dev = _get_device(device)

    # Config
    hidden_dims = bnn_cfg.get("hidden_dims", [128, 64])
    num_epochs = bnn_cfg.get("num_epochs", 100)
    lr = bnn_cfg.get("learning_rate", 0.001)
    num_samples = bnn_cfg.get("num_samples", 100)
    batch_size = bnn_cfg.get("batch_size", 1024)

    # Train/test split (match classical.py behaviour)
    test_size = eval_cfg.get("cross_validation", {}).get("test_size", 0.2)
    split_strategy = eval_cfg.get("cross_validation", {}).get("split_strategy", "random")
    sample_ids = np.asarray(sample_ids) if sample_ids is not None else np.arange(len(y)).astype(str)
    if len(sample_ids) != len(y):
        raise ValueError("sample_ids must contain one identifier per row")

    if split_strategy == "epitope_disjoint" and groups is not None:
        from tcr_epitope.evaluation.cross_validation import epitope_disjoint_split

        train_idx, test_idx = epitope_disjoint_split(
            y,
            groups,
            test_size=test_size,
            seed=seed,
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_test = groups[test_idx]
    else:
        all_indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_test = groups[test_idx] if groups is not None else None

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32).to(dev)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(dev)
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32).to(dev)

    input_dim = X_train_s.shape[1]
    net = BNNClassifier(input_dim, hidden_dims).to(dev)

    n_train = X_train_t.shape[0]

    # Pyro model with poutine.scale for correct mini-batch ELBO:
    # the likelihood term inside the plate is scaled by N_total/batch_size
    # so that SUM(mini-batch ELBO) over an epoch ≈ full-dataset ELBO.
    # Weight priors live outside the plate and are NOT scaled.
    def model(x: torch.Tensor, y: torch.Tensor | None = None, N_total: int = 1) -> torch.Tensor:
        priors = {}
        for name, param in net.named_parameters():
            priors[name] = dist.Normal(torch.zeros_like(param), torch.ones_like(param)).to_event(
                param.dim()
            )

        lifted_module = pyro.random_module("module", net, priors)
        lifted_net = lifted_module()

        logits = lifted_net(x).squeeze(-1)
        scale_factor = float(N_total) / float(x.shape[0])
        with pyro.plate("data", x.shape[0]):
            with pyro.poutine.scale(scale=scale_factor):
                pyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)
        return logits

    # Guide (variational posterior)
    guide = AutoDiagonalNormal(model)

    # SVI training with mini-batching
    optimizer = Adam({"lr": lr})
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

    n_batches = max(1, (n_train + batch_size - 1) // batch_size)
    logger.info(
        f"Training BNN (mini-batch SVI): {num_epochs} epochs × {n_batches} batches "
        f"(batch_size={batch_size}, n_train={n_train}, hidden={hidden_dims}, lr={lr})"
    )
    pyro.clear_param_store()

    rng = np.random.default_rng(seed)
    losses = []  # per-epoch mean ELBO

    for epoch in range(num_epochs):
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        n_seen = 0
        for bstart in range(0, n_train, batch_size):
            bidx = perm[bstart : bstart + batch_size]
            xb = X_train_t[bidx]
            yb = y_train_t[bidx]
            batch_loss = svi.step(xb, yb, n_train)
            epoch_loss += batch_loss
            n_seen += len(bidx)
        mean_loss = epoch_loss / n_batches
        losses.append(mean_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"  Epoch {epoch + 1}/{num_epochs}, mean batch ELBO loss: {mean_loss:.2f}")

    # Posterior predictive sampling using Pyro's Predictive utility
    logger.info(f"Sampling {num_samples} posterior predictions")
    from pyro.infer import Predictive

    predictive = Predictive(
        model, guide=guide, num_samples=num_samples, return_sites=("obs", "_RETURN")
    )

    with torch.no_grad():
        pred_result = predictive(X_test_t)

    # Extract predictions: use returned logits or obs samples
    if "_RETURN" in pred_result:
        logits_samples = pred_result["_RETURN"]  # (num_samples, n_test)
        prob_samples = torch.sigmoid(logits_samples).cpu().numpy()
    else:
        # Fallback: use obs samples directly
        prob_samples = pred_result["obs"].cpu().numpy().astype(float)

    predictive_samples = [prob_samples[i] for i in range(num_samples)]

    y_pred_samples = np.stack(predictive_samples, axis=1)  # (n_test, n_samples)
    y_score = y_pred_samples.mean(axis=1)
    y_pred = (y_score > 0.5).astype(int)
    y_uncertainty = y_pred_samples.std(axis=1)

    # Evaluate
    metrics = {
        "model": "BNN",
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "mean_uncertainty": float(y_uncertainty.mean()),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_test, y_score)
    except ValueError:
        metrics["roc_auc"] = 0.0
    try:
        metrics["average_precision"] = average_precision_score(y_test, y_score)
    except ValueError:
        metrics["average_precision"] = 0.0

    metrics["y_true"] = y_test.tolist()
    metrics["y_score"] = y_score.tolist()
    metrics["y_uncertainty"] = y_uncertainty.tolist()
    metrics["final_elbo_loss"] = losses[-1] if losses else None
    if groups_test is not None:
        metrics["epitopes_test"] = list(map(str, groups_test))
    metrics["split_strategy"] = split_strategy
    metrics["row_ids_train"] = list(map(str, sample_ids[train_idx]))
    metrics["row_ids_test"] = list(map(str, sample_ids[test_idx]))

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "tcr_epitope_pyro_bnn_v1",
                "input_dim": input_dim,
                "hidden_dims": hidden_dims,
                "seed": seed,
                "bnn_config": bnn_cfg,
                "scaler_mean": scaler.mean_,
                "scaler_scale": scaler.scale_,
                "param_store_state": pyro.get_param_store().get_state(),
            },
            checkpoint_path,
        )
        metrics["checkpoint_path"] = str(checkpoint_path)
        logger.info(f"BNN checkpoint saved: {checkpoint_path}")

    logger.info(
        f"BNN: AUC={metrics['roc_auc']:.3f}, F1={metrics['f1']:.3f}, "
        f"Mean uncertainty={metrics['mean_uncertainty']:.4f}"
    )
    return metrics
