"""Toy causal sequence models with fixed-size state used as memory baselines."""
from __future__ import annotations

import torch
import torch.nn as nn


class LocalMixBlock(nn.Module):
    """Causal local mixing block: each position combines itself with the previous token."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.mix = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev = torch.cat([x.new_zeros(x.shape[0], 1, x.shape[-1]), x[:, :-1]], dim=1)
        x = x + self.mix(torch.cat([prev, x], dim=-1))
        return x + self.ff(self.norm(x))


class GRUMemory(nn.Module):
    """GRU over token embeddings; hidden state has size ``d``."""

    def __init__(self, vocab_size: int, n_values: int, d: int, num_layers: int = 1) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.gru = nn.GRU(d, d, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(d, n_values)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(self.emb(input_ids))
        return self.head(hidden)


class LinearAttentionMemory(nn.Module):
    """Local-mixing projections followed by recurrent outer-product memory.

    ``S_t = decay * S_{t-1} + k_t v_t^T``. With ``gated=False`` the decay is 1
    (plain additive fast weights). With ``gated=True`` a learned input-dependent
    scalar forget gate multiplies the state before each write. Causal local
    residual blocks before the recurrence let keys and values bind locally.
    """

    def __init__(self, vocab_size: int, n_values: int, d: int, gated: bool = False, n_layers: int = 1) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.local_blocks = nn.ModuleList([LocalMixBlock(d) for _ in range(max(1, n_layers))])
        self.key = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 1) if gated else None
        if self.gate is not None:
            nn.init.constant_(self.gate.bias, 2.0)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_values)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)
        for block in self.local_blocks:
            x = block(x)
        keys, queries, values = self.key(x), self.query(x), self.value(x)
        batch, seq_len, d = x.shape
        state = x.new_zeros(batch, d, d)
        reads = []
        for t in range(seq_len):
            write = torch.einsum("bi,bj->bij", keys[:, t], values[:, t])
            if self.gate is not None:
                gate = torch.sigmoid(self.gate(x[:, t])).unsqueeze(-1)
                state = gate * state + write
            else:
                state = state + write
            reads.append(torch.einsum("bi,bij->bj", queries[:, t], state))
        readouts = self.norm(torch.stack(reads, dim=1))
        return self.head(readouts)


class CausalBlock(nn.Module):
    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attended, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attended
        return x + self.ff(self.ln2(x))


class CausalTransformerMemory(nn.Module):
    """Small causal Transformer (full attention over the write history)."""

    def __init__(
        self,
        vocab_size: int,
        n_values: int,
        d: int,
        n_heads: int = 2,
        n_layers: int = 1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([CausalBlock(d, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_values)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device), diagonal=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))


def build_model(
    name: str,
    vocab_size: int,
    n_values: int,
    d: int,
    n_heads: int = 2,
    n_layers: int = 1,
) -> nn.Module:
    if name == "gru":
        return GRUMemory(vocab_size, n_values, d, num_layers=n_layers)
    if name == "linear_ungated":
        return LinearAttentionMemory(vocab_size, n_values, d, gated=False, n_layers=n_layers)
    if name == "linear_gated":
        return LinearAttentionMemory(vocab_size, n_values, d, gated=True, n_layers=n_layers)
    if name == "transformer":
        return CausalTransformerMemory(vocab_size, n_values, d, n_heads=n_heads, n_layers=n_layers)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
