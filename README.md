<p align="center">
  <img src="assets/locus-wordmark.svg" width="640" alt="Locus">
</p>

<p align="center"><strong>Controlled memory and inference diagnostics for sequence models and pretrained transformers.</strong></p>

<p align="center">
  <a href="https://github.com/CaminoLSY/Locus/actions/workflows/ci.yml"><img src="https://github.com/CaminoLSY/Locus/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B6F?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square" alt="Python 3.10+">
  <a href="https://github.com/CaminoLSY/Locus/releases"><img src="https://img.shields.io/github/v/release/CaminoLSY/Locus?style=flat-square" alt="Release"></a>
</p>

<p align="center">
  <a href="#studies">Studies</a> · <a href="#results">Results</a> · <a href="RESULTS.md">All result tables</a> · <a href="REPRODUCIBILITY.md">Reproducibility</a>
</p>

## Overview

![Locus study map](assets/locus-overview.svg)

Locus contains two self-contained studies: controlled synthetic probes for fixed-state sequence models, and layer-wise inference diagnostics on a frozen pretrained transformer. Each study ships its own code, configs, tests, raw result CSVs, figures, and a runtime manifest.

## Studies

| Study | Setting | Headline |
|---|---|---|
| [controlled_memory_probes](memory_mechanisms/controlled_memory_probes/) | Key-value overwrite probes (`K=8`, `d=32`, 3 seeds; 5-rate sweep) | Gated linear attention cuts stale reads from `0.442` to `0.047` and lifts recall from `0.817` to `0.974` |
| [logit_lens_and_attention_diagnostics](inference_interventions/logit_lens_and_attention_diagnostics/) | Qwen2.5-0.5B-Instruct conflict prompts (`n=32`, 8 steering strengths) | Layer-18 steering restores conflict accuracy from `0.531` to `0.906` at `alpha=0.10` (`KL=0.024`) and `1.000` at `alpha=0.25` (`KL=0.153`) |

## Results

### Controlled memory probes

![Main memory-probe metrics](memory_mechanisms/controlled_memory_probes/results/main_metrics.png)
*Latest-value exact match and stale-read error across fixed-state baselines (`K = 8`, `d = 32`, `p_conflict = 0.50`; mean ± SD over 3 seeds).*

![Overwrite-rate sweep](memory_mechanisms/controlled_memory_probes/results/conflict_sweep.png)
*Recall degradation and stale-read growth over five overwrite rates (`0.0–0.5`, 3 seeds, 200 training steps; mean ± SD). Ungated linear attention falls from `0.999` to `0.817`; the gated variant stays at `0.974` at `p_conflict = 0.50`.*

### Logit-lens and attention diagnostics

![Attention-output steering](inference_interventions/logit_lens_and_attention_diagnostics/results/intervention.png)
*Layer-18 attention-output steering recovers conflict accuracy (`0.531 -> 0.906` at `alpha = 0.10`; `1.000` at `alpha = 0.25`) before neutral distribution drift (`KL = 2.35` at `alpha = 1.0`); shaded bands are 95% Wilson intervals (accuracy) and ±1.96 SE (KL).*

![Logit lens](inference_interventions/logit_lens_and_attention_diagnostics/results/logit_lens.png)
*Layer-wise logit-lens accuracy (`n = 32` per condition; 95% Wilson bands). Single-fact prompts reach `1.000` from layer 21; conflict prompts end at `0.531`.*

![Attention diagnostic](inference_interventions/logit_lens_and_attention_diagnostics/results/attention_diagnostic.png)
*Final-token attention mass on candidate value tokens (`n = 32`; ±1.96 SE bands). Stale-value attention exceeds latest-value attention in every layer and widens sharply from layer 12–14 onward.*

Full tables (per-seed values, five-rate sweep, scaling sweeps, layer-wise rows, steering curve) are in [RESULTS.md](RESULTS.md).

## Data and models

- **Pretrained model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), loaded at runtime through Transformers or from a local Hugging Face cache. Model weights are not redistributed in this repository; see the model card for license terms.
- **Synthetic data**: `controlled_memory_probes` generates its key-value task from fixed seeds; no external dataset is used.
- **Checkpoints**: no trained checkpoints are redistributed; the probe baselines train from scratch on CPU in minutes.

## Reproducibility

Each study has a fast CPU smoke config and a full config; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for environment, seeds, commands, expected outputs, and runtimes.

```bash
python -m pip install -e memory_mechanisms/controlled_memory_probes
cd memory_mechanisms/controlled_memory_probes
python -m controlled_memory_probes.cli --config configs/smoke.yaml --output results_smoke
```

## License

MIT, see [LICENSE](LICENSE).

## 中文

序列模型与预训练 Transformer 的受控记忆与推理诊断：键值覆写探针表明门控线性注意力把旧值误读从 0.442 降到 0.047、召回从 0.817 升到 0.974；在 Qwen2.5-0.5B-Instruct（32 个冲突/单事实提示）上，第 18 层注意力输出 steering 在 alpha=0.10 时把冲突准确率从 0.531 恢复到 0.906（中性提示 KL 0.024），alpha=0.25 时达到 1.000（KL 0.153）。完整数值表见 [RESULTS.md](RESULTS.md)，复现说明见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。
