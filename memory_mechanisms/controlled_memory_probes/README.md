# Controlled Memory Probes

Synthetic key-value write/overwrite probes for fixed-state sequence models.

## Research Question

A sequence model with a fixed-size state receives a stream of key-value writes
followed by queries for those keys. When some keys are overwritten, can the
model read out the **latest** value, and how often does it return an earlier
(stale) value instead? This probe isolates interference and overwrite handling
from natural-language confounds and compares a GRU, two linear-attention
variants, and a small causal Transformer under one protocol.

## Setup & Method

**Task** (`src/controlled_memory_probes/task.py`). The vocabulary has `K` key
tokens, `K` query tokens, and `V` value tokens. Each sample writes every key
once in random order with a random value, appends `round(p_conflict * K)`
overwrite writes (random key, random new value), then query tokens for all `K`
keys in random order. At each query token the model predicts one of `V` value
classes. A token sequence for K=8, p_conflict=0.5 has length 32.

**Metrics.** *Latest-Value Exact Match* is the fraction of query predictions
equal to the latest value written for that key. *Stale-Read Error* is the
fraction of overwritten-key queries whose prediction equals an earlier value
for that key (and not the latest one).

**Baselines** (`models.py`, trained from scratch):
- `gru`: token embedding → GRU (`d` hidden units) → linear readout.
- `linear_ungated`: outer-product fast-weight memory `S_t = S_{t-1} + k_t v_t^T`
  with learned key/query/value projections, layer-norm readout, and linear head.
- `linear_gated`: same with input-dependent scalar forget gate
  `S_t = g_t S_{t-1} + k_t v_t^T`.
- `transformer`: causal Transformer with learned positional embeddings
  (full attention over the write history as an upper-bound reference).

**Main protocol** (`configs/full.yaml`): K=8, V=8, p_conflict=0.5, d=32,
transformer with 2 layers / 2 heads, Adam (lr 0.005), 200 steps, batch 64,
2,048 training and 512 evaluation samples per seed, 3 seeds, CPU.

## Key Results

Main run (mean over 3 seeds; chance exact match is `1/8 = 0.125`):

| Model | Params | Latest-Value Exact Match | Stale-Read Error |
|---|---:|---:|---:|
| GRU | 7,368 | 0.279 ± 0.005 | 0.216 ± 0.013 |
| Linear attention (ungated) | 4,168 | 0.284 ± 0.005 | 0.254 ± 0.019 |
| Linear attention (gated) | 4,201 | 0.288 ± 0.008 | 0.232 ± 0.006 |
| Causal Transformer (2 layers) | 34,568 | **0.997 ± 0.002** | **0.006 ± 0.003** |

![Main metrics](results/main_metrics.png)

Scaling sweeps vary state width `d ∈ {16, 32, 64}` at K=8 and key count
`K ∈ {4, 8, 16}` at d=32 (single seed, 100 steps): GRU and linear-attention
recall degrade as K grows, while the Transformer reaches near-ceiling only at
the wider/tuned setting and degrades with K within this short budget. See
[`results/scaling_summary.csv`](results/scaling_summary.csv),
[d= scaling](results/scaling_d.png), and [K= scaling](results/scaling_k.png).

Tables and provenance: [`results/main_results.csv`](results/main_results.csv) ·
[`results/main_summary.csv`](results/main_summary.csv) ·
[`results/summary.json`](results/summary.json) · [`results/manifest.json`](results/manifest.json).

## Reproduce

Requires Python 3.10+ and PyTorch.

```bash
cd memory_mechanisms/controlled_memory_probes
python -m pip install -e .
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

The smoke config (K=6, d=16, 10 steps, tiny scaling sweep) runs in under ten
seconds on CPU; `pytest -q` also executes it end to end. The full run:

```bash
python -m controlled_memory_probes.cli --config configs/full.yaml --output results
```

The archived full run took about two minutes on CPU.

## Limitations & Citation

- This is a small synthetic probe (K ≤ 16, V=8, one overwrite rate), not a
  natural-language memory benchmark; numbers show how these toy baselines
  behave under this protocol, not the capability of any real model.
- Training uses a fixed short budget (200 steps for main, 100 for scaling) and
  three seeds for main; the Transformer's sensitivity to step/width budget is
  visible in the scaling table (100-step d=32 cells under-train it).
- The task defines overwrite as a later write to the same key; stale values are
  any earlier values for that key. Other interference patterns are out of
  scope for this probe.
- The linear-attention baselines are deliberately simple outer-product
  memories; stronger update rules (e.g., delta rule) are studied elsewhere.

```bibtex
@misc{lu2026controlledmemoryprobes,
  author       = {Lu, Shiyuan},
  title        = {Controlled Memory Probes: Key-Value Overwrite and Readout in Fixed-State Sequence Models},
  year         = {2026},
  howpublished = {\url{https://github.com/CaminoLSY/Locus}}
}
```

Background references for the baselines: Cho et al. (2014) GRU; Vaswani et al.
(2017) Transformer; Katharopoulos et al. (2020) linear attention; Schlag et al.
(2021) fast-weight programmers. Code: MIT License. Citation metadata:
[`CITATION.cff`](../../CITATION.cff).
