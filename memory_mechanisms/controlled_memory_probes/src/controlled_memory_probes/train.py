"""Training and evaluation loop for a single controlled memory probe run."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model, count_parameters
from .task import ProbeBatch, make_probe_batch


def query_logits(logits: torch.Tensor, query_positions: torch.Tensor) -> torch.Tensor:
    """Gather logits at query positions: [N, T, V] -> [N, K, V]."""
    n_values = logits.shape[-1]
    index = query_positions.unsqueeze(-1).expand(-1, -1, n_values)
    return logits.gather(1, index)


def evaluate(model: torch.nn.Module, batch: ProbeBatch) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(batch.input_ids)
        predictions = query_logits(logits, batch.query_positions).argmax(dim=-1)
        exact = (predictions == batch.targets).float().mean().item()
        overwritten = batch.overwritten
        stale_hit = batch.stale_mask.gather(2, predictions.unsqueeze(-1)).squeeze(-1)
        n_overwritten = int(overwritten.sum().item())
        stale_error = float((stale_hit & overwritten).sum().item()) / n_overwritten if n_overwritten else 0.0
    model.train()
    return {"exact_match": exact, "stale_error": stale_error, "n_overwritten": n_overwritten}


def train_single_run(
    *,
    model_name: str,
    seed: int,
    n_keys: int,
    n_values: int,
    p_conflict: float,
    d: int,
    steps: int,
    batch_size: int,
    lr: float,
    train_samples: int,
    eval_samples: int,
    n_heads: int = 2,
    n_layers: int = 1,
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    vocab_size = 2 * n_keys + n_values
    model = build_model(model_name, vocab_size, n_values, d, n_heads=n_heads, n_layers=n_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_batch = make_probe_batch(train_samples, n_keys, n_values, p_conflict, seed=10_000 + seed)
    eval_batch = make_probe_batch(eval_samples, n_keys, n_values, p_conflict, seed=20_000 + seed)
    rng = np.random.default_rng(seed)
    n_train = train_batch.input_ids.shape[0]

    model.train()
    for _ in range(steps):
        indices = rng.integers(0, n_train, size=batch_size)
        idx = torch.from_numpy(indices)
        logits = model(train_batch.input_ids[idx])
        q_logits = query_logits(logits, train_batch.query_positions[idx])
        loss = F.cross_entropy(q_logits.reshape(-1, n_values), train_batch.targets[idx].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    metrics = evaluate(model, eval_batch)
    return {
        "model": model_name,
        "seed": seed,
        "n_keys": n_keys,
        "d": d,
        "p_conflict": p_conflict,
        "steps": steps,
        "params": count_parameters(model),
        **metrics,
    }
