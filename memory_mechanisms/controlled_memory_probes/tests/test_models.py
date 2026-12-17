"""Shape, parameter-count, and causality tests for the four toy models."""
import torch
from controlled_memory_probes.models import build_model, count_parameters
from controlled_memory_probes.task import make_probe_batch

MODELS = ["gru", "linear_ungated", "linear_gated", "transformer"]


def test_models_return_logits_for_every_token():
    batch = make_probe_batch(n_samples=3, n_keys=4, n_values=5, p_conflict=0.25, seed=0)
    vocab = 2 * 4 + 5
    for name in MODELS:
        model = build_model(name, vocab, 5, d=8, n_heads=2, n_layers=1)
        logits = model(batch.input_ids)
        assert logits.shape == (3, batch.input_ids.shape[1], 5)
        assert count_parameters(model) > 0


def test_models_are_causal_at_query_positions():
    torch.manual_seed(0)
    batch = make_probe_batch(n_samples=2, n_keys=4, n_values=4, p_conflict=0.5, seed=2)
    input_ids = batch.input_ids
    position = int(batch.query_positions[0, 0])
    modified = input_ids.clone()
    if position + 1 < modified.shape[1]:
        modified[:, position + 1] = (modified[:, position + 1] + 1) % (2 * 4 + 4)
    vocab = 2 * 4 + 4
    for name in MODELS:
        model = build_model(name, vocab, 4, d=8, n_heads=2, n_layers=1)
        model.eval()
        with torch.no_grad():
            original_logits = model(input_ids)
            changed_logits = model(modified)
        torch.testing.assert_close(original_logits[:, position], changed_logits[:, position])
