"""Synthetic key-value write/overwrite memory probe.

Sequence layout (token vocabulary):
  keys:          0 .. K-1
  query tokens:  K .. 2K-1
  value tokens:  2K .. 2K+V-1

Each sample writes every key once (random order, random value), then appends
``round(p_conflict * K)`` overwrite writes (random keys, random new values),
followed by K query tokens (random order). At each query token the model must
predict the latest value written for that key.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ProbeBatch:
    input_ids: torch.Tensor       # [N, T] long
    query_positions: torch.Tensor  # [N, K] long
    targets: torch.Tensor          # [N, K] long
    overwritten: torch.Tensor      # [N, K] bool
    stale_mask: torch.Tensor       # [N, K, V] bool


def make_probe_batch(
    n_samples: int,
    n_keys: int,
    n_values: int,
    p_conflict: float,
    seed: int,
) -> ProbeBatch:
    rng = np.random.default_rng(seed)
    n_overwrites = int(round(p_conflict * n_keys)) if p_conflict > 0 else 0
    seq_len = 2 * (n_keys + n_overwrites) + n_keys
    input_ids = np.zeros((n_samples, seq_len), dtype=np.int64)
    query_positions = np.zeros((n_samples, n_keys), dtype=np.int64)
    targets = np.zeros((n_samples, n_keys), dtype=np.int64)
    overwritten = np.zeros((n_samples, n_keys), dtype=bool)
    stale_mask = np.zeros((n_samples, n_keys, n_values), dtype=bool)

    for i in range(n_samples):
        order = rng.permutation(n_keys)
        latest = rng.integers(0, n_values, size=n_keys)
        seen = [[int(latest[k])] for k in range(n_keys)]
        overwritten_keys = np.zeros(n_keys, dtype=bool)
        writes = [(int(k), int(latest[k])) for k in order]
        for _ in range(n_overwrites):
            k = int(rng.integers(0, n_keys))
            v = int(rng.integers(0, n_values))
            writes.append((k, v))
            seen[k].append(v)
            latest[k] = v
            overwritten_keys[k] = True

        pos = 0
        for k, v in writes:
            input_ids[i, pos] = k
            input_ids[i, pos + 1] = 2 * n_keys + v
            pos += 2
        for j, k in enumerate(rng.permutation(n_keys)):
            key = int(k)
            input_ids[i, pos] = n_keys + key
            query_positions[i, j] = pos
            targets[i, j] = int(latest[key])
            overwritten[i, j] = bool(overwritten_keys[key])
            if overwritten_keys[key]:
                for old in seen[key][:-1]:
                    stale_mask[i, j, old] = True
                stale_mask[i, j, int(latest[key])] = False
            pos += 1

    return ProbeBatch(
        input_ids=torch.from_numpy(input_ids),
        query_positions=torch.from_numpy(query_positions),
        targets=torch.from_numpy(targets),
        overwritten=torch.from_numpy(overwritten),
        stale_mask=torch.from_numpy(stale_mask),
    )
