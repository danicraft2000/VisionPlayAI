"""Construtores dos modelos a partir das configurações YAML."""
from __future__ import annotations


def vae_norm(cfg: dict) -> str:
    """Normalização do VAE de uma configuração. Sem a chave 'norm' é um treino antigo,
    feito com GroupNorm ('group'); os YAML de hoje dizem norm: channel."""
    return str(cfg.get("norm", "group"))


def build_vae(cfg: dict):
    from .vae import VideoVAE
    return VideoVAE(in_ch=cfg.get("in_ch", 3), base=cfg.get("base", 64), mults=tuple(cfg.get("mults", (1, 2, 4, 4))),
                    blocks=cfg.get("blocks", 2), z_ch=cfg.get("z_ch", 16),
                    time_down=tuple(cfg.get("time_down", (True, True, False))), norm=vae_norm(cfg),
                    shortcut=bool(cfg.get("shortcut", False)))


def build_text_encoder(cfg: dict, vocab_size: int):
    from .text_encoder import TextEncoder
    return TextEncoder(vocab_size, dim=cfg.get("dim", 256), depth=cfg.get("depth", 4), heads=cfg.get("heads", 4),
                       max_len=cfg.get("max_len", 77))


def build_dit(cfg: dict, in_ch: int, text_dim: int):
    from .dit import VideoDiT
    return VideoDiT(in_ch=in_ch, dim=cfg.get("dim", 384), depth=cfg.get("depth", 12), heads=cfg.get("heads", 6),
                    text_dim=text_dim, patch=tuple(cfg.get("patch", (1, 2, 2))), num_genres=cfg.get("num_genres", 8),
                    num_channels=cfg.get("num_channels", 64), mlp_mult=cfg.get("mlp_mult", 8 / 3),
                    grad_checkpoint=cfg.get("grad_checkpoint", False),
                    position_features=cfg.get("position_features", False))


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
