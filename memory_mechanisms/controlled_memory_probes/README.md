# Controlled Memory Probes

Synthetic key-value overwrite probes for fixed-state sequence models.

## Research Question

After a stream of key-value writes followed by overwrites, can a fixed-state model read out the latest value, and how often does it return an earlier (stale) value? The probe compares a GRU, two linear-attention variants, and a causal Transformer under one protocol.

## Setup & Method

- **Task**: vocabulary of K key tokens, K query tokens, V value tokens. Each sample writes every key once (random values), appends `round(p_conflict * K)` overwrite writes, then queries all K keys. Prediction at each query token is one of V values (K=8, p=0.5 → sequence length 32).
- **Metrics**: Latest-Value Exact Match over all queries; Stale-Read Error over overwritten-key queries (prediction equals an earlier value, not the latest).
- **Baselines**: GRU; linear attention with outer-product state `S_t = S_{t-1} + k_t v_t^T` (ungated) and with a learned scalar forget gate; causal Transformer with full attention as upper bound.
- **Protocol** (`configs/full.yaml`): K=8, V=8, p=0.5, d=32, Transformer 2 layers / 2 heads, Adam lr 0.005, 200 steps, batch 64, 3 seeds, CPU.

## Key Results

Main run (mean over 3 seeds; chance exact match = `1/8 = 0.125`):

| Model | Params | Exact Match | Stale-Read Error |
|---|---:|---:|---:|
| GRU | 7,368 | 0.279 ± 0.005 | 0.216 ± 0.013 |
| Linear attention (ungated) | 4,168 | 0.284 ± 0.005 | 0.254 ± 0.019 |
| Linear attention (gated) | 4,201 | 0.288 ± 0.008 | 0.232 ± 0.006 |
| Causal Transformer | 34,568 | **0.997 ± 0.002** | **0.006 ± 0.003** |

![Main metrics](results/main_metrics.png)

Scaling sweeps: d ∈ {16, 32, 64} at K=8 and K ∈ {4, 8, 16} at d=32 (1 seed, 100 steps) — [`results/scaling_summary.csv`](results/scaling_summary.csv) · [`scaling_d.png`](results/scaling_d.png) · [`scaling_k.png`](results/scaling_k.png).

Tables: [`results/main_results.csv`](results/main_results.csv) · [`results/summary.json`](results/summary.json) · [`results/manifest.json`](results/manifest.json).

## Reproduce

```bash
cd memory_mechanisms/controlled_memory_probes
python -m pip install -e .
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

Requires PyTorch. Smoke (K=6, d=16, tiny scaling sweep) runs in under ten seconds on CPU; `pytest -q` runs it end to end. Full run: `--config configs/full.yaml --output results` (~2 min on CPU).

## Limitations & Citation

- Small synthetic probe (K ≤ 16, V=8, one overwrite rate), not a natural-language benchmark; no claim about real models.
- Fixed short training budget and three seeds for main; scaling cells use one seed and 100 steps (the Transformer is under-trained at d=32 within that budget).
- Linear-attention baselines are deliberately simple outer-product memories; stronger update rules (e.g., delta rule) are out of scope.

```bibtex
@misc{lu2026controlledmemoryprobes,
  author = {Lu, Shiyuan},
  title  = {Controlled Memory Probes: Key-Value Overwrite and Readout in Fixed-State Sequence Models},
  year   = {2026},
  howpublished = {\url{https://github.com/CaminoLSY/Locus}}
}
```

Baseline references: Cho et al. (2014); Vaswani et al. (2017); Katharopoulos et al. (2020); Schlag et al. (2021).
