# Logit-lens and attention diagnostics

Probes for conflict contexts in Qwen2.5-0.5B-Instruct: how final answer accuracy relates to layer-wise logit-lens accuracy, where the model's attention goes among overwritten values, and what an attention-output steering hook buys (and costs).

## Setup

Each conflict prompt lists four color updates for the same box and asks for the current color; the target is the last color. Single-fact prompts have one update. Candidate answers are eight color words (single tokens). For the pretrained model, 16 conflict and 16 single prompts (`configs/full.yaml`), greedy candidate-restricted accuracy at the final position.

- **Logit lens**: apply the final norm and LM head to the last-token hidden state after each layer; report top-1 accuracy over the candidate colors.
- **Attention diagnostic**: at the final query position, average attention over heads to positions of the latest-value token vs earlier (stale) value tokens for every layer.
- **Intervention**: a forward hook on the layer's attention module adds `alpha * scale * unit(W_U[target] - mean W_U[stale])` to its last-token output (layer 18 of 24, scale = mean residual norm). Side effect is measured as mean KL divergence from the base next-token distribution on four neutral prompts.

## Results

| condition | n | final accuracy | mean target prob |
|---|---:|---:|---:|
| single fact | 16 | 1.000 | 0.993 |
| conflict (4 updates) | 16 | 0.375 | 0.403 |

Logit lens for single facts jumps to 1.000 at layer 21 and stays there; on conflict prompts it peaks at 0.56 (layer 21) and ends at 0.375 after the full model. Attention mass on stale value tokens exceeds mass on the latest value token from layer 12 onward.

| steering alpha | conflict accuracy | mean KL on neutral prompts |
|---:|---:|---:|
| 0.00 | 0.375 | 0.000 |
| 0.10 | 0.875 | 0.025 |
| 0.25 | 1.000 | 0.167 |
| 0.50 | 1.000 | 0.887 |
| 1.00 | 1.000 | 4.973 |

![logit lens](results/logit_lens.png)

![attention diagnostic](results/attention_diagnostic.png)

![intervention](results/intervention.png)

Tables: `results/logit_lens_by_layer.csv`, `results/attention_by_layer.csv`, `results/intervention_curve.csv`.

## Run

```bash
pip install -e .
python -m logit_lens_and_attention_diagnostics.cli --config configs/smoke.yaml --output results_smoke
```

The smoke config builds a tiny random-weight GPT-2 with a word-level tokenizer on CPU and runs in a few seconds (`pytest` covers it). The full config uses `Qwen/Qwen2.5-0.5B-Instruct` via Transformers (about 3 minutes on CPU; weights are downloaded on first use or read from the local Hugging Face cache).

## Notes

Single seed, 16 prompts per condition, and candidate-restricted scoring; the steering direction is derived from the model's own unembedding rows and the layer/alpha grid is small. The hook and logit-lens results describe this 0.5B checkpoint under this prompt template, not Transformer memory generally. Logit lens and attention-mass diagnostics follow the standard layer-wise inspection practice for open-weight models.
