"""Model and tokenizer loading for pretrained or tiny local test models."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .prompts import COLORS


class WordTokenizer:
    """Whitespace tokenizer for the tiny random-weight smoke model."""

    def __init__(self, texts: list[str]) -> None:
        words = []
        for text in texts:
            for token in text.split():
                if token not in words:
                    words.append(token)
        for color in COLORS:
            if color not in words:
                words.append(color)
        self.vocab = {word: i for i, word in enumerate(words)}
        self.vocab_size = len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.vocab[token] for token in text.split() if token in self.vocab]


def format_text(text: str, tokenizer: Any, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
    return text


def tokenize_text(text: str, tokenizer: Any, use_chat_template: bool) -> torch.Tensor:
    formatted = format_text(text, tokenizer, use_chat_template)
    if isinstance(tokenizer, WordTokenizer):
        ids = torch.tensor([tokenizer.encode(formatted)], dtype=torch.long)
    else:
        ids = tokenizer(formatted, return_tensors="pt")["input_ids"]
    return ids


def color_token_ids(tokenizer: Any) -> dict[str, int]:
    ids: dict[str, int] = {}
    for color in COLORS:
        if isinstance(tokenizer, WordTokenizer):
            ids[color] = tokenizer.vocab[color]
        else:
            tokens = tokenizer.encode(color, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"Color {color!r} is not a single token: {tokens}")
            ids[color] = tokens[0]
    return ids


def load_runtime(config: dict[str, Any], all_texts: list[str]) -> tuple[nn.Module, Any, int]:
    model_name = config["model_name"]
    if model_name == "tiny":
        from transformers import GPT2Config, GPT2LMHeadModel

        tokenizer = WordTokenizer(all_texts)
        max_len = max(len(tokenizer.encode(text)) for text in all_texts) + 4
        model_config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=max(32, max_len),
            n_embd=int(config["tiny_d"]),
            n_layer=int(config["tiny_layers"]),
            n_head=int(config["tiny_heads"]),
            n_inner=2 * int(config["tiny_d"]),
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            bos_token_id=0,
            eos_token_id=0,
        )
        model_config._attn_implementation = "eager"
        torch.manual_seed(int(config["seed"]))
        model = GPT2LMHeadModel(model_config)
        model.eval()
        return model, tokenizer, int(config["tiny_layers"])
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=bool(config["local_files_only"]))
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=bool(config["local_files_only"]),
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    n_layers = getattr(model.config, "num_hidden_layers", None) or len(model_layers(model))
    return model, tokenizer, int(n_layers)


def model_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "transformer"):
        return model.transformer.h
    return model.model.layers


def layer_attention_module(model: nn.Module, layer_index: int) -> nn.Module:
    layer = model_layers(model)[layer_index]
    return layer.self_attn if hasattr(layer, "self_attn") else layer.attn


def final_norm(model: nn.Module) -> nn.Module:
    if hasattr(model, "transformer"):
        return model.transformer.ln_f
    return model.model.norm


def lm_head(model: nn.Module) -> nn.Module:
    return model.lm_head
