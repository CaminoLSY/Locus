# Controlled memory probes

Probe suite for key-value overwrite in fixed-state sequence models. Each sequence writes K keys, overwrites some fraction `p_conflict` of them, then queries all keys. Models must output the latest value; we report exact match and the fraction of overwritten-key answers that return an older value.

Baselines are a GRU, two outer-product linear attention variants (no gate / learned scalar gate), and a causal Transformer. Full config: K=8, V=8, p_conflict=0.5, d=32, 3 seeds, 200 Adam steps on 2048 samples (`configs/full.yaml`).

Results (3 seeds, chance 0.125):

| model | params | exact match | stale read |
|---|---:|---:|---:|
| GRU | 7,368 | 0.279 +/- 0.005 | 0.216 +/- 0.013 |
| Linear attention | 4,168 | 0.284 +/- 0.005 | 0.254 +/- 0.019 |
| Linear attention + gate | 4,201 | 0.288 +/- 0.008 | 0.232 +/- 0.006 |
| Causal Transformer | 34,568 | 0.997 +/- 0.002 | 0.006 +/- 0.003 |

![main metrics](results/main_metrics.png)

Scaling runs (1 seed, 100 steps) are in `results/scaling_summary.csv` and `results/scaling_d.png` / `scaling_k.png`; raw values in `results/main_results.csv`.

## Run

```bash
pip install -e .
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

`smoke.yaml` runs on CPU in a few seconds and is also covered by `pytest`. Full run takes about 2 minutes on CPU with `--config configs/full.yaml --output results`.

Small synthetic task, short training schedule, and only three seeds for the main table; the 100-step scaling runs leave the Transformer under-trained at d=32. Numbers only describe these baselines under this protocol.
