"""Codificador de texto próprio (Transformer pequeno), treinado junto com o DiT."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import Attention, RMSNorm, SwiGLU, rope_freqs


class TextBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.n1, self.attn = RMSNorm(dim), Attention(dim, heads)
        self.n2, self.ff = RMSNorm(dim), SwiGLU(dim)

    def forward(self, x, mask, rope):
        x = x + self.attn(self.n1(x), ctx_mask=mask, rope=rope)
        return x + self.ff(self.n2(x))


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 256, depth: int = 4, heads: int = 4, max_len: int = 77):
        super().__init__()
        self.dim, self.max_len, self.heads = dim, max_len, heads
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(TextBlock(dim, heads) for _ in range(depth))
        self.norm = RMSNorm(dim)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, ids, mask):
        """ids/mask [B, L] -> (tokens [B, L, D], vetor resumo [B, D])."""
        x = self.embed(ids)
        ang = rope_freqs(ids.shape[1], self.dim // self.heads, device=ids.device)
        rope = (ang.cos(), ang.sin())
        for blk in self.blocks:
            x = blk(x, mask, rope)
        x = self.norm(x)
        m = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return x, pooled
