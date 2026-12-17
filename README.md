# Locus

Controlled memory and inference diagnostics for sequence models and pretrained transformers.

| Study | Setting | Key Finding |
|---|---|---|
| [controlled_memory_probes](memory_mechanisms/controlled_memory_probes/) | Key-value overwrite probes (`K=8`, `d=32`, 3 seeds) | Gated linear attention cuts stale reads from `0.442` to `0.047` and lifts recall from `0.817` to `0.974` |
| [logit_lens_and_attention_diagnostics](inference_interventions/logit_lens_and_attention_diagnostics/) | Qwen2.5-0.5B-Instruct conflict prompts (`n=16`) | Layer-18 steering restores conflict accuracy from `0.375` to `0.875` at `alpha=0.1` (`KL=0.025`) |

![Attention-output steering on Qwen2.5-0.5B-Instruct](inference_interventions/logit_lens_and_attention_diagnostics/results/intervention.png)
*Figure: Attention-output steering recovers conflict accuracy (`0.375 -> 0.875` at `alpha = 0.10`) before inducing neutral distribution drift.*

MIT License.
## 中文

序列模型与预训练 Transformer 的受控记忆与推理诊断：键值覆写探针表明门控线性注意力把旧值误读从 0.442 降到 0.047、召回从 0.817 升到 0.974；在 Qwen2.5-0.5B-Instruct 上，第 18 层注意力输出 steering 在 alpha=0.1 时把冲突准确率从 0.375 恢复到 0.875（中性提示 KL 0.025）。
