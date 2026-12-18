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

Overwrite-rate sweep (3 seeds, 200 steps, `p_conflict` in `{0, 0.125, 0.25, 0.375, 0.5}`): with local mixing, ungated linear attention reaches `0.999` exact match at `p_conflict=0` and falls to `0.954 / 0.904 / 0.839 / 0.817` at `0.125 / 0.25 / 0.375 / 0.5` (stale reads `0.000 / 0.360 / 0.407 / 0.434 / 0.442`); the gated variant stays at `1.000 / 0.990 / 0.966 / 0.968 / 0.974`, and the Transformer stays at `0.997+`.

![main metrics](results/main_metrics.png)
*Figure 1: Latest-value exact match and stale-read error across fixed-state baselines (`K = 8`, `d = 32`, `p_conflict = 0.50`; mean +/- SD over 3 seeds).*

![conflict sweep](results/conflict_sweep.png)
*Figure 2: Recall degradation and stale-read growth across five overwrite rates from `0.0` to `0.5` (3 seeds, 200 training steps; lines = mean, shaded bands = +/- SD).*

Scaling runs (3 seeds, 100 steps) are in `results/scaling_summary.csv` and `results/scaling_d.png` / `scaling_k.png`; raw values in `results/main_results.csv`, `results/conflict_results.csv`, `results/scaling_results.csv`.

## Run

```bash
pip install -e .
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

`smoke.yaml` runs on CPU in a few seconds and is also covered by `pytest`. Full run takes about 12 minutes on CPU with `--config configs/full.yaml --output results` (main + d/K scaling + overwrite-rate sweep).

Small synthetic task, short training schedule, three seeds for the main table and each sweep; numbers only describe these baselines under this protocol.

## 中文摘要

固定状态序列模型的键值覆写探针：每个序列写入 8 个键并覆写部分键，再查询全部键的最新值。主表 3 seeds：门控线性注意力把旧值误读从 0.442 降到 0.047、召回从 0.817 升到 0.974；5 档覆写率扫描（3 seeds）中，无门控版本从 0.999 持续降到 0.817（旧值误读 0.442），门控版本维持在 0.966 以上（0.5 时 0.974），Transformer 保持 0.997 以上。
