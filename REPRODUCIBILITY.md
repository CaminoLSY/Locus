# Reproducibility

How to recreate every number and figure in Locus. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time.

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4` and `pytest==9.1.1`; the committed full runs used Python 3.14.6 on Windows 11 (torch 2.13.0+cu126; transformers 5.15.1 for the pretrained-model study). All runs execute on CPU.
- Each study is a self-contained package in its own directory; install both from the repository root:

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' | sort); do
  python -m pip install -e "$(dirname "$p")"
done
```

- CI runs `ruff check .` and `pytest -q <study-dir>` separately for each study (6 tests in `controlled_memory_probes`, 4 in `logit_lens_and_attention_diagnostics`). Figures are rendered with the non-interactive `Agg` backend.

## 1. Controlled memory probes

Directory: `memory_mechanisms/controlled_memory_probes/`

```bash
cd memory_mechanisms/controlled_memory_probes
python -m pip install -e .

# Fast CPU smoke test (synthetic config, a few seconds)
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke

# Full run: main grid + d/K scaling + overwrite-rate sweep (about 12 minutes on CPU)
python -m controlled_memory_probes.cli --config configs/full.yaml --output results
```

- **Seeds and grids** (`configs/full.yaml`): main comparison `seeds: [0, 1, 2]`, `K=8`, `d=32`, `p_conflict=0.5`, 200 steps; scaling `seeds: [0, 1, 2]`, 100 steps, `d ∈ {16, 32, 64}`, `K ∈ {4, 8, 16}`; overwrite sweep `seeds: [0, 1, 2]`, 200 steps, `p_conflict ∈ {0, 0.125, 0.25, 0.375, 0.5}`.
- **Outputs**: `results/main_results.csv`, `main_summary.csv`, `conflict_results.csv`, `conflict_summary.csv`, `scaling_results.csv`, `scaling_summary.csv`, `summary.json`, `manifest.json`, and the figures `main_metrics.png`, `conflict_sweep.png`, `scaling_d.png`, `scaling_k.png`.
- **Notes**: synthetic task; all model initializations and batches are derived from the configured seeds. The committed full run is recorded in `results/manifest.json` (`date_utc`, Python/torch versions, config snapshot).

## 2. Logit-lens and attention diagnostics

Directory: `inference_interventions/logit_lens_and_attention_diagnostics/`

```bash
cd inference_interventions/logit_lens_and_attention_diagnostics
python -m pip install -e .

# Fast CPU smoke test (tiny random-weight GPT-2, a few seconds; no download)
python -m logit_lens_and_attention_diagnostics.cli --config configs/smoke.yaml --output results_smoke

# Full run: Qwen/Qwen2.5-0.5B-Instruct FP32 on CPU (about 4-5 minutes)
python -m logit_lens_and_attention_diagnostics.cli --config configs/full.yaml --output results
```

- **Model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), loaded through Transformers with `local_files_only: false` in `configs/full.yaml` (downloaded on first use or read from the local Hugging Face cache; model weights are not redistributed in this repository). For an offline cache, set `local_files_only: true` and `HF_HUB_OFFLINE=1`.
- **Prompts and grids**: `n_prompts: 32`, `n_updates: 4`, `n_neutral: 6`, `seed: 0`, `alphas: [0.0, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0]`; the steering hook uses layer `int(round(0.75 * (n_layers - 1))) = 17` (reported as layer 18).
- **Outputs**: `results/final_accuracy.csv`, `logit_lens_by_layer.csv` (includes `accuracy_lo` / `accuracy_hi` Wilson intervals), `attention_by_layer.csv` (includes `*_se` columns), `intervention_curve.csv` (includes `accuracy_lo`, `accuracy_hi`, `kl_se`), `manifest.json`, and the figures `logit_lens.png`, `attention_diagnostic.png`, `intervention.png`.
- **Notes**: greedy candidate-restricted scoring over 8 single-token color words; no sampling. The committed full run used CPU FP32 and is recorded in `results/manifest.json` (`n_layers: 24`, `intervention_layer: 17`, `n_prompts: 32`, torch/transformers versions).

## Verification

```bash
# repository-wide lint and per-study tests
ruff check .
(cd memory_mechanisms/controlled_memory_probes && pytest -q)
(cd inference_interventions/logit_lens_and_attention_diagnostics && pytest -q)
```

CI runs the same steps on every push (Python 3.12, CPU). Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
