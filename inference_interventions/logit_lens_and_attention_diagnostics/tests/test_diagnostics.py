"""Unit tests for prompt construction, tiny-model diagnostics, and hooks."""
from logit_lens_and_attention_diagnostics.config import DEFAULT_CONFIG
from logit_lens_and_attention_diagnostics.diagnostics import (
    aggregate_attention,
    intervention_curve,
    logit_lens_run,
)
from logit_lens_and_attention_diagnostics.prompts import COLORS, NEUTRAL_PROMPTS, make_prompts
from logit_lens_and_attention_diagnostics.runtime import color_token_ids, load_runtime


def _tiny_runtime():
    config = {**DEFAULT_CONFIG, "model_name": "tiny", "use_chat_template": False, "tiny_layers": 2}
    conflict = make_prompts(4, 3, 0, "conflict")
    single = make_prompts(4, 1, 1, "single")
    neutral = NEUTRAL_PROMPTS[:3]
    texts = [r["user"] for r in conflict + single] + neutral + COLORS
    model, tokenizer, n_layers = load_runtime(config, texts)
    color_ids = color_token_ids(tokenizer)
    return config, conflict, single, neutral, model, tokenizer, n_layers, color_ids


def test_prompt_generation_has_latest_and_stale():
    records = make_prompts(5, 4, seed=0, condition="conflict")
    assert len(records) == 5
    for record in records:
        assert len(record["sequence"]) == 4
        assert record["latest"] == record["sequence"][-1]
        assert all(color in COLORS for color in record["sequence"])
        assert record["latest"] in record["user"]
    single = make_prompts(3, 1, seed=1, condition="single")
    assert all(len(r["sequence"]) == 1 and r["stale"] == [] for r in single)


def test_tiny_logit_lens_and_attention_shapes():
    config, conflict, single, neutral, model, tokenizer, n_layers, color_ids = _tiny_runtime()
    per_record, lens_rows, att_rows = logit_lens_run(
        model, conflict, tokenizer, False, color_ids
    )
    assert len(per_record) == len(conflict)
    assert [row["layer"] for row in lens_rows] == list(range(n_layers + 1))
    assert all(0.0 <= row["accuracy"] <= 1.0 for row in lens_rows)
    assert len(att_rows) == len(conflict)
    aggregated = aggregate_attention(att_rows + [
        {**row, "condition": "single"} for row in att_rows
    ], ["conflict", "single"], n_layers)
    assert len(aggregated) == n_layers
    assert "conflict_latest_mass" in aggregated[0]


def test_tiny_intervention_curve_returns_metrics():
    config, conflict, single, neutral, model, tokenizer, n_layers, color_ids = _tiny_runtime()
    well_formed = [r for r in conflict if r["stale"]]
    rows = intervention_curve(
        model, well_formed, neutral, tokenizer, False, color_ids,
        layer_index=max(0, n_layers - 1), alphas=[0.0, 1.0],
    )
    assert len(rows) == 2
    assert rows[0]["alpha"] == 0.0 and rows[0]["mean_kl"] == 0.0
    assert 0.0 <= rows[1]["accuracy"] <= 1.0
    assert rows[1]["mean_kl"] >= 0.0
