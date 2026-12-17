# Locus: Language Model Memory and Inference Systems

Controlled studies of memory mechanisms and inference-time behavior in
sequence models. Each study is a self-contained package with deterministic
smoke runs, tests, and archived results.

## Studies

| Study | Question | Result | Code |
|---|---|---|---|
| [Controlled memory probes](memory_mechanisms/controlled_memory_probes/README.md) | What do fixed-state sequence models retain and read out after conflicting key-value writes? | Transformer reaches 0.997 latest-value exact match; GRU and linear-attention baselines stay near 0.28 on a synthetic overwrite probe | [`memory_mechanisms/controlled_memory_probes`](memory_mechanisms/controlled_memory_probes/) |

## Citation

If you use a study, cite its README references and this repository
([`CITATION.cff`](CITATION.cff)).

## License

MIT.
