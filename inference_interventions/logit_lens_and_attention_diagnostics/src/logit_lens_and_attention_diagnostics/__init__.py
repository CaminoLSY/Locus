"""Logit-lens and attention diagnostics for conflict contexts in small LMs."""
from .config import load_config
from .prompts import COLORS, NEUTRAL_PROMPTS, make_prompts

__version__ = "0.1.0"

__all__ = ["COLORS", "NEUTRAL_PROMPTS", "load_config", "make_prompts"]
