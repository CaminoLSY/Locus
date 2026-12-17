# Locus

Memory and inference experiments for language models.

- [controlled_memory_probes](memory_mechanisms/controlled_memory_probes/) - key-value overwrite probes for GRU, linear attention, and Transformer baselines.
- [logit_lens_and_attention_diagnostics](inference_interventions/logit_lens_and_attention_diagnostics/) - logit-lens and attention-output diagnostics on Qwen2.5-0.5B-Instruct.

![logit-lens intervention](inference_interventions/logit_lens_and_attention_diagnostics/results/intervention.png)

On Qwen2.5-0.5B-Instruct, four-update conflict prompts drop final accuracy from 1.00 (single fact) to 0.375; attention-output steering restores it to 0.875 at alpha=0.1 with KL 0.025.

MIT License.
