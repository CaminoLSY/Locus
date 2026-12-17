"""Configuration default and YAML loader for the logit-lens diagnostic study."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "use_chat_template": True,
    "local_files_only": False,
    "n_prompts": 24,
    "n_updates": 4,
    "n_neutral": 6,
    "seed": 0,
    "layer": None,
    "alphas": [0.0, 0.5, 1.0, 2.0, 4.0],
    "tiny_layers": 2,
    "tiny_d": 32,
    "tiny_heads": 2,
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
