# Logit-lens and attention diagnostics

Probes for conflict contexts in Qwen2.5-0.5B-Instruct: how final answer accuracy relates to layer-wise logit-lens accuracy, where the model's attention goes among overwritten values, and what an attention-output steering hook buys (and costs).

## Setup

Each conflict prompt lists four color updates for the same box and asks for the current color; the target is the last color. Single-fact prompts have one update. Candidate answers are eight color words (single tokens). For the pretrained model, 32 conflict and 32 single prompts, 8 steering strengths, and 6 neutral prompts (`configs/full.yaml`), with greedy candidate-restricted accuracy at the final position. Shaded bands show 95% Wilson intervals across prompts (accuracy) or ±1.96 SE across neutral prompts (KL).

- **Logit lens**: apply the final norm and LM head to the last-token hidden state after each layer; report top-1 accuracy over the candidate colors.
- **Attention diagnostic**: at the final query position, average attention over heads to positions of the latest-value token vs earlier (stale) value tokens for every layer.
- **Intervention**: a forward hook on the layer's attention module adds `alpha * scale * unit(W_U[target] - mean W_U[stale])` to its last-token output (layer 18 of 24, scale = mean residual norm). Side effect is measured as mean KL divergence from the base next-token distribution on four neutral prompts.

![Conflict diagnostic and layer-18 steering pipeline](results/probe_schematic.svg)
*Figure 1: Frozen-model diagnostic and layer-18 attention-output steering pipeline (`Qwen2.5-0.5B-Instruct`).*

## Results

| condition | n | final accuracy | mean target prob |
|---|---:|---:|---:|
| single fact | 32 | 1.000 | 0.993 |
| conflict (4 updates) | 32 | 0.531 | 0.471 |

Logit lens for single facts jumps to 1.000 at layer 21 and stays there; on conflict prompts it stays near chance through layer 16, rises to 0.375 at layers 18–19 and 0.500 at layer 21, and ends at 0.531 at layer 24, matching the final-model accuracy. Attention mass on stale value tokens exceeds mass on the latest value token in every layer; the gap widens sharply from layer 12–14 onward (for example, layer 15: `0.126` stale vs. `0.039` latest).

| steering alpha | conflict accuracy | mean KL on neutral prompts |
|---:|---:|---:|
| 0.00 | 0.531 | 0.000 |
| 0.05 | 0.656 | 0.006 |
| 0.10 | 0.906 | 0.024 |
| 0.15 | 0.969 | 0.055 |
| 0.25 | 1.000 | 0.153 |
| 0.50 | 1.000 | 0.585 |
| 0.75 | 1.000 | 1.310 |
| 1.00 | 1.000 | 2.347 |

![logit lens](results/logit_lens.png)
*Figure 2: Layer-wise logit-lens accuracy for single-fact and 4-update conflict prompts (`n = 32` each); shaded bands are 95% Wilson intervals.*

![attention diagnostic](results/attention_diagnostic.png)
*Figure 3: Final-token attention mass on latest vs. stale value tokens across layers (`n = 32`; shaded bands are ±1.96 SE). Stale attention exceeds latest in every layer and widens sharply from layer 12–14 onward.*

![intervention](results/intervention.png)
*Figure 4: Layer-18 attention-output steering raises conflict accuracy from `0.531` to `0.906` at `alpha = 0.10` (`KL = 0.024`) and to `1.000` at `alpha = 0.25` (`KL = 0.153`) before neutral KL rises sharply (`2.35` at `alpha = 1.0`). Bands: 95% Wilson intervals for accuracy, ±1.96 SE for neutral KL.*

Tables: `results/logit_lens_by_layer.csv` (with `accuracy_lo` / `accuracy_hi`), `results/attention_by_layer.csv` (with `*_se` columns), `results/intervention_curve.csv` (with `accuracy_lo`, `accuracy_hi`, `kl_se`).

## Run

```bash
pip install -e .
python -m logit_lens_and_attention_diagnostics.cli --config configs/smoke.yaml --output results_smoke
```

The smoke config builds a tiny random-weight GPT-2 with a word-level tokenizer on CPU and runs in a few seconds (`pytest` covers it). The full config uses `Qwen/Qwen2.5-0.5B-Instruct` via Transformers (about 4–5 minutes on CPU; weights are downloaded on first use or read from the local Hugging Face cache).

## Notes

Single seed, 32 prompts per condition, 6 neutral prompts, and candidate-restricted scoring; the steering direction is derived from the model's own unembedding rows and the layer/alpha grid is still modest. The hook and logit-lens results describe this 0.5B checkpoint under this prompt template, not Transformer memory generally. Logit lens and attention-mass diagnostics follow the standard layer-wise inspection practice for open-weight models.

## 中文摘要

在 Qwen2.5-0.5B-Instruct 上诊断冲突上下文（32 个冲突 / 32 个单事实提示）：单事实上下文回答准确率 1.000，四步覆写冲突上下文为 0.531；logit-lens 在单事实时于第 21 层达到 1.000，冲突条件在中间层徘徊后于第 24 层达到 0.531。所有层中模型对旧值的注意力都高于最新值，且从第 12–14 层起差距显著拉大。对第 18 层注意力输出施加目标方向 steering：alpha=0.10 时准确率升到 0.906（中性提示 KL 0.024），alpha=0.25 时达到 1.000（KL 0.153），继续增大只增加副作用（alpha=1.0 时 KL 2.35）。
