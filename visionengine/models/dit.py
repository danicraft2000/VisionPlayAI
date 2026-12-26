"""DiT de vídeo (Diffusion Transformer), escrito do zero.

Entrada: latentes do VAE [B, C, T, H, W]. O vídeo vira tokens em pedaços
(1, 2, 2), passa por blocos Transformer com:
  - adaLN-Zero: o tempo de difusão, o gênero, o canal e o resumo do texto
    modulam cada bloco (shift, scale, gate), começando como identidade;
  - RoPE 3D (tempo, altura, largura) e QK-norm na autoatenção;
  - atenção cruzada com os tokens do texto (o roteiro do segmento);
  - quadros de contexto: quadros latentes já prontos entram limpos com uma
    máscara, para continuar um vídeo longo pedaço por pedaço.
Saída: a velocidade do rectified flow, no mesmo formato da entrada.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .. import kernels
from .layers import Attention, RMSNorm, SwiGLU, TimestepEmbedder, rope_3d


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, text_dim: int, mlp_mult: float = 8 / 3):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.cross_norm = RMSNorm(dim)
        self.cross = Attention(dim, heads, ctx_dim=text_dim)
        self.ff = SwiGLU(dim, mlp_mult)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c, text, text_mask, rope):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        x = x + g1[:, None] * self.attn(kernels.ln_modulate(x, sh1, sc1), rope=rope)
        x = x + self.cross(self.cross_norm(x), ctx=text, ctx_mask=text_mask)
        x = x + g2[:, None] * self.ff(kernels.ln_modulate(x, sh2, sc2))
        return x


class VideoDiT(nn.Module):
    def __init__(self, in_ch: int = 16, dim: int = 384, depth: int = 12, heads: int = 6, text_dim: int = 256,
                 patch=(1, 2, 2), num_genres: int = 8, num_channels: int = 64, mlp_mult: float = 8 / 3,
                 grad_checkpoint: bool = False, position_features: bool = False):
        super().__init__()
        self.in_ch, self.patch, self.dim, self.heads = in_ch, tuple(patch), dim, heads
        pt, ph, pw = self.patch
        self.patch_dim = in_ch * pt * ph * pw
        self.grad_checkpoint = grad_checkpoint
        # +1 canal por pedaço: máscara de "quadro de contexto"
        self.x_embed = nn.Linear(self.patch_dim + pt * ph * pw, dim)
        # Posição absoluta além do RoPE relativo. A grade varia com a resolução.
        self.position = nn.Linear(21, dim, bias=False) if position_features else None
        self.t_embed = TimestepEmbedder(dim)
        self.genre_embed = nn.Embedding(num_genres + 1, dim)     # 0 = sem gênero (para CFG)
        self.channel_embed = nn.Embedding(num_channels + 1, dim)  # 0 = sem canal
        self.text_pool = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList(DiTBlock(dim, heads, text_dim, mlp_mult) for _ in range(depth))
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final = nn.Linear(dim, self.patch_dim)
        for m in (self.final_ada[1], self.final):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.genre_embed.weight, std=0.02)
        nn.init.normal_(self.channel_embed.weight, std=0.02)

    def patchify(self, x):
        b, c, t, h, w = x.shape
        pt, ph, pw = self.patch
        x = x.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)  # b, T, H, W, c, pt, ph, pw
        return x.reshape(b, (t // pt) * (h // ph) * (w // pw), -1), (t // pt, h // ph, w // pw)

    def unpatchify(self, x, grid):
        b = x.shape[0]
        T, H, W = grid
        pt, ph, pw = self.patch
        x = x.reshape(b, T, H, W, self.in_ch, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return x.reshape(b, self.in_ch, T * pt, H * ph, W * pw)

    def forward(self, x, t, text, text_mask, text_pooled, genre=None, channel=None, ctx_mask=None):
        """x [B,C,T,H,W]; t [B] em 0..1; text [B,L,Dt]; ctx_mask [B,T] (1 = quadro de contexto)."""
        b, c, T, H, W = x.shape
        pt, ph, pw = self.patch
        if T % pt or H % ph or W % pw:
            raise ValueError("T, H e W dos latentes precisam ser múltiplos do patch")
        if ctx_mask is None:
            ctx_mask = torch.zeros(b, T, device=x.device, dtype=x.dtype)
        m = ctx_mask.to(x.dtype)[:, None, :, None, None].expand(b, 1, T, H, W)
        tokens, grid = self.patchify(x)
        mtok, _ = self.patchify(m)  # a máscara tem 1 canal: pt*ph*pw valores por token
        h = self.x_embed(torch.cat([tokens, mtok], dim=-1))
        if self.position is not None:
            axes = [torch.linspace(-1, 1, n, device=x.device) for n in grid]
            xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
            angles = torch.cat([xyz * (torch.pi * f) for f in (.5, 1, 2)], dim=-1)
            h = h + self.position(torch.cat([xyz, angles.sin(), angles.cos()], dim=-1))
        genre = torch.zeros(b, dtype=torch.long, device=x.device) if genre is None else genre
        channel = torch.zeros(b, dtype=torch.long, device=x.device) if channel is None else channel
        cvec = self.t_embed(t) + self.genre_embed(genre) + self.channel_embed(channel) + self.text_pool(text_pooled)
        cos, sin = rope_3d(*grid, self.dim // self.heads, device=x.device)
        rope = (cos, sin)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                h = checkpoint(blk, h, cvec, text, text_mask, rope, use_reentrant=False)
            else:
                h = blk(h, cvec, text, text_mask, rope)
        sh, sc = self.final_ada(cvec).chunk(2, dim=-1)
        out = self.final(kernels.ln_modulate(h, sh, sc))
        return self.unpatchify(out, grid)
