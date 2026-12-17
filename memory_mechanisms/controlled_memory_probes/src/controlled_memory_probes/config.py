"""YAML configuration defaults for controlled memory probes."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "n_values": 8,
    "task": {"n_keys": 8, "p_conflict": 0.5},
    "model": {"d": 32, "n_heads": 2, "n_layers": 2},
    "train": {
        "steps": 200,
        "batch_size": 64,
        "lr": 0.005,
        "train_samples": 2048,
        "eval_samples": 512,
    },
    "main": {"seeds": [0, 1, 2], "models": ["gru", "linear_ungated", "linear_gated", "transformer"]},
    "scaling": {
        "enabled": True,
        "seeds": [0],
        "steps": 100,
        "d_values": [16, 32, 64],
        "n_keys_values": [4, 8, 16],
    },
    "conflict": {"enabled": True, "seeds": [0], "steps": 200, "values": [0.0, 0.25, 0.5]},
    "output_dir": "results",
    "save_figures": True,
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    if not isinstance(user, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return _merge(DEFAULT_CONFIG, user)
