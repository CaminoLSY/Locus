# Controlled memory probes

Probe suite for key-value overwrite in fixed-state sequence models. Each sequence writes K keys, overwrites some fraction `p_conflict` of them, then queries all keys. Models must output the latest value; we report exact match and the fraction of overwritten-key answers that return an older value.

Baselines are a GRU, two outer-product linear attention variants (no gate / learned scalar gate, both with causal local mixing blocks), and a causal Transformer. Full config: K=8, V=8, p_conflict=0.5, d=32, 2 layers, 3 seeds, 200 Adam steps on 2048 samples (`configs/full.yaml`).

Results (3 seeds, chance 0.125):

| model | params | exact match | stale read |
|---|---:|---:|---:|
| GRU | 13,704 | 0.280 +/- 0.006 | 0.216 +/- 0.014 |
| Linear attention | 12,680 | 0.817 +/- 0.005 | 0.442 +/- 0.013 |
| Linear attention + gate | 12,713 | 0.974 +/- 0.002 | 0.047 +/- 0.004 |
| Causal Transformer | 34,568 | 0.997 +/- 0.002 | 0.006 +/- 0.003 |

Overwrite-rate sweep (1 seed, 200 steps): with local mixing, ungated linear attention reaches 1.000 exact match at `p_conflict=0` and falls to 0.919 / 0.814 at `p_conflict=0.25 / 0.5` (stale reads 0.335 / 0.448); the gated variant stays at 0.990 / 0.973, and the Transformer stays at 0.999+.

![main metrics](results/main_metrics.png)
*Figure 1: Latest-value exact match and stale-read error across fixed-state baselines (`K = 8`, `d = 32`, `p_conflict = 0.50`; mean +/- SD over 3 seeds).*

![conflict sweep](results/conflict_sweep.png)
*Figure 2: Recall degradation and stale-read growth as overwrite rate increases from `0.0` to `0.5` (1 seed, 200 training steps).*

Scaling runs (1 seed, 100 steps) are in `results/scaling_summary.csv` and `results/scaling_d.png` / `scaling_k.png`; raw values in `results/main_results.csv`, `results/conflict_results.csv`.

## Run

```bash
pip install -e .
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

`smoke.yaml` runs on CPU in a few seconds and is also covered by `pytest`. Full run takes about 4 minutes on CPU with `--config configs/full.yaml --output results` (main + d/K scaling + overwrite-rate sweep).

Small synthetic task, short training schedule, three seeds for the main table and one seed for each sweep; numbers only describe these baselines under this protocol.

## 中文摘要

固定状态序列模型的键值覆写探针：每个序列写入 8 个键并覆写部分键，再查询全部键的最新值。加入因果局部混合后，线性注意力在无冲突时精确匹配达到 1.000；p_conflict 升到 0.5 时无门控版本降至 0.814（旧值误读 0.448），门控版本保持 0.973，Transformer 为 0.997。
