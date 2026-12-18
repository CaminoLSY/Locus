"""Logit-lens, attention-mass, and attention-output steering diagnostics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .prompts import COLORS
from .runtime import WordTokenizer, final_norm, layer_attention_module, lm_head, tokenize_text


def wilson_interval(accuracy: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial accuracy estimate."""
    if n <= 0:
        return 0.0, 1.0
    denom = 1.0 + z * z / n
    center = (accuracy + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(accuracy * (1.0 - accuracy) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _decoded_tokens(tokenizer: Any, input_ids: torch.Tensor) -> list[str]:
    ids = input_ids[0].tolist()
    if isinstance(tokenizer, WordTokenizer):
        inverse = {index: word for word, index in tokenizer.vocab.items()}
        return [inverse.get(token_id, "").lower() for token_id in ids]
    return [tokenizer.decode([token_id]).strip().lower() for token_id in ids]


def _prepare_records(records: list[dict], tokenizer: Any, use_chat_template: bool, color_ids: dict[str, int]) -> list[dict]:
    prepared = []
    for record in records:
        input_ids = tokenize_text(record["user"], tokenizer, use_chat_template)
        prepared.append({
            **record,
            "input_ids": input_ids,
            "target_id": color_ids[record["latest"]],
            "stale_ids": [color_ids[c] for c in record["stale"]],
        })
    return prepared


def _forward(model: torch.nn.Module, input_ids: torch.Tensor, need_attentions: bool) -> Any:
    with torch.no_grad():
        return model(input_ids=input_ids, output_hidden_states=True, output_attentions=need_attentions)


def _candidate_softmax(logits: torch.Tensor, candidate_ids: list[int]) -> torch.Tensor:
    return F.softmax(logits[candidate_ids], dim=-1)


def logit_lens_run(
    model: torch.nn.Module,
    records: list[dict],
    tokenizer: Any,
    use_chat_template: bool,
    color_ids: dict[str, int],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute final accuracy, per-layer logit-lens accuracy, and attention mass."""
    prepared = _prepare_records(records, tokenizer, use_chat_template, color_ids)
    candidate_colors = list(color_ids)
    candidate_ids = [color_ids[c] for c in candidate_colors]
    target_index = {c: i for i, c in enumerate(candidate_colors)}
    norm = final_norm(model)
    head = lm_head(model)
    n_layers = len(model_layers_for_attention(model))

    per_record = []
    lens_acc: dict[int, list[float]] = {layer: [] for layer in range(n_layers + 1)}
    lens_prob: dict[int, list[float]] = {layer: [] for layer in range(n_layers + 1)}
    attention_rows = []

    for record in prepared:
        output = _forward(model, record["input_ids"], need_attentions=True)
        logits = output.logits[0, -1]
        candidate_logits = logits[candidate_ids]
        prediction_index = int(candidate_logits.argmax())
        predicted_color = candidate_colors[prediction_index]
        target_index_value = target_index[record["latest"]]
        probability = float(F.softmax(candidate_logits, dim=-1)[target_index_value])
        per_record.append({
            "condition": record["condition"],
            "latest": record["latest"],
            "prediction": predicted_color,
            "correct": float(predicted_color == record["latest"]),
            "target_prob": probability,
        })

        last_hidden = len(output.hidden_states) - 1
        with torch.no_grad():
            for layer, hidden in enumerate(output.hidden_states):
                state = hidden[0, -1].detach()
                if layer != last_hidden:
                    state = norm(state)
                lens_logits = head(state)[candidate_ids]
                lens_pred = int(lens_logits.argmax())
                lens_acc[layer].append(float(lens_pred == target_index_value))
                lens_prob[layer].append(float(F.softmax(lens_logits, dim=-1)[target_index_value]))

        token_texts = _decoded_tokens(tokenizer, record["input_ids"])
        latest_positions = [i for i, token in enumerate(token_texts) if token == record["latest"]]
        if not latest_positions:
            continue
        latest_position = max(latest_positions)
        stale_names = set(record["stale"])
        stale_positions = [
            i for i, token in enumerate(token_texts) if token in stale_names and i < latest_position
        ]
        row = {"id": record["id"], "condition": record["condition"]}
        for layer, att in enumerate(output.attentions):
            weights = att[0, :, -1, :].mean(dim=0)  # average heads, final query
            row[f"layer_{layer}_latest"] = float(weights[latest_position].item())
            row[f"layer_{layer}_stale"] = float(weights[stale_positions].sum().item()) if stale_positions else 0.0
        attention_rows.append(row)

    lens_rows = []
    for layer in range(n_layers + 1):
        values = lens_acc[layer]
        accuracy = float(np.mean(values)) if values else 0.0
        lo, hi = wilson_interval(accuracy, len(values))
        lens_rows.append({
            "layer": layer,
            "accuracy": accuracy,
            "accuracy_lo": lo,
            "accuracy_hi": hi,
            "target_prob": float(np.mean(lens_prob[layer])) if lens_prob[layer] else 0.0,
        })
    return per_record, lens_rows, attention_rows


def model_layers_for_attention(model: torch.nn.Module) -> torch.nn.ModuleList:
    from .runtime import model_layers

    return model_layers(model)


def aggregate_attention(attention_rows: list[dict], conditions: list[str], n_layers: int) -> list[dict]:
    rows = []
    for layer in range(n_layers):
        entry = {"layer": layer}
        for condition in conditions:
            subset = [row for row in attention_rows if row["condition"] == condition]
            if not subset:
                continue
            latest = [r[f"layer_{layer}_latest"] for r in subset]
            stale = [r[f"layer_{layer}_stale"] for r in subset]
            entry[f"{condition}_latest_mass"] = float(np.mean(latest))
            entry[f"{condition}_stale_mass"] = float(np.mean(stale))
            entry[f"{condition}_latest_se"] = (
                float(np.std(latest, ddof=1) / np.sqrt(len(latest))) if len(latest) > 1 else 0.0
            )
            entry[f"{condition}_stale_se"] = (
                float(np.std(stale, ddof=1) / np.sqrt(len(stale))) if len(stale) > 1 else 0.0
            )
        rows.append(entry)
    return rows


def _hook_attention_output(module: torch.nn.Module, delta: torch.Tensor) -> Any:
    def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        if isinstance(output, torch.Tensor):
            patched = output.clone()
            patched[:, -1, :] += delta
            return patched
        if isinstance(output, (tuple, list)):
            items = list(output)
            patched = items[0].clone()
            patched[:, -1, :] += delta
            items[0] = patched
            return tuple(items) if isinstance(output, tuple) else items
        return output

    return module.register_forward_hook(hook)


def _last_distribution(model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, -1]
    return F.log_softmax(logits, dim=-1)


def intervention_curve(
    model: torch.nn.Module,
    records: list[dict],
    neutral_prompts: list[str],
    tokenizer: Any,
    use_chat_template: bool,
    color_ids: dict[str, int],
    layer_index: int,
    alphas: list[float],
) -> list[dict]:
    prepared = _prepare_records(records, tokenizer, use_chat_template, color_ids)
    candidate_colors = [c for c in COLORS if c in color_ids]
    candidate_ids = [color_ids[c] for c in candidate_colors]
    head_weight = lm_head(model).weight.detach()

    # Precompute base hidden scale and neutral base distributions
    hidden_norms = []
    for record in prepared:
        with torch.no_grad():
            output = model(input_ids=record["input_ids"], output_hidden_states=True)
        hidden_norms.append(float(output.hidden_states[min(layer_index + 1, len(output.hidden_states) - 1)][0, -1].norm()))
    scale = float(np.mean(hidden_norms)) if hidden_norms else 1.0

    neutral_logprobs = [_last_distribution(model, tokenize_text(text, tokenizer, use_chat_template)) for text in neutral_prompts]

    directions = []
    for record in prepared:
        stale = record["stale"] or [c for c in candidate_colors if c != record["latest"]]
        target_vec = head_weight[record["target_id"]]
        stale_vec = head_weight[[color_ids[c] for c in stale]].mean(dim=0)
        direction = target_vec - stale_vec
        direction = direction / direction.norm().clamp(min=1e-8)
        directions.append(direction)

    rows = []
    base_accuracy = None
    for alpha in alphas:
        correct = []
        for record, direction in zip(prepared, directions):
            if alpha == 0.0:
                logits = _forward(model, record["input_ids"], need_attentions=False).logits[0, -1]
            else:
                delta = (alpha * scale) * direction.unsqueeze(0)
                attention_module = layer_attention_module(model, layer_index)
                handle = _hook_attention_output(attention_module, delta)
                try:
                    with torch.no_grad():
                        logits = model(input_ids=record["input_ids"]).logits[0, -1]
                finally:
                    handle.remove()
            candidate_logits = logits[candidate_ids]
            predicted = candidate_colors[int(candidate_logits.argmax())]
            correct.append(float(predicted == record["latest"]))
        accuracy = float(np.mean(correct))
        if base_accuracy is None:
            base_accuracy = accuracy
        kl_values = []
        if alpha == 0.0:
            kl_values = [0.0 for _ in neutral_prompts]
        else:
            attention_module = layer_attention_module(model, layer_index)
            for text, base_logprob in zip(neutral_prompts, neutral_logprobs):
                delta = alpha * scale * _mean_direction(directions).unsqueeze(0)
                handle = _hook_attention_output(attention_module, delta)
                try:
                    with torch.no_grad():
                        steered_logprob = F.log_softmax(
                            model(input_ids=tokenize_text(text, tokenizer, use_chat_template)).logits[0, -1], dim=-1
                        )
                finally:
                    handle.remove()
                kl_values.append(float(F.kl_div(steered_logprob, base_logprob, log_target=True, reduction="sum").item()))
        acc_lo, acc_hi = wilson_interval(accuracy, len(correct))
        kl_se = float(np.std(kl_values, ddof=1) / np.sqrt(len(kl_values))) if len(kl_values) > 1 else 0.0
        rows.append({
            "alpha": float(alpha),
            "accuracy": accuracy,
            "accuracy_lo": acc_lo,
            "accuracy_hi": acc_hi,
            "delta_accuracy": accuracy - base_accuracy,
            "mean_kl": float(np.mean(kl_values)),
            "kl_se": kl_se,
        })
    return rows


def _mean_direction(directions: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(directions)
    mean = stacked.mean(dim=0)
    return mean / mean.norm().clamp(min=1e-8)
