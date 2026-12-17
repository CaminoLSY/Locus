"""Tiny end-to-end training runs for every model baseline."""
from controlled_memory_probes.train import train_single_run


def test_each_model_trains_and_reports_metrics():
    for model_name in ["gru", "linear_ungated", "linear_gated", "transformer"]:
        result = train_single_run(
            model_name=model_name,
            seed=0,
            n_keys=4,
            n_values=4,
            p_conflict=0.5,
            d=8,
            steps=3,
            batch_size=4,
            lr=0.01,
            train_samples=8,
            eval_samples=4,
        )
        assert result["model"] == model_name
        assert result["params"] > 0
        assert 0.0 <= result["exact_match"] <= 1.0
        assert 0.0 <= result["stale_error"] <= 1.0
        assert result["n_overwritten"] > 0
