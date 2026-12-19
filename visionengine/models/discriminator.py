"""Discriminador 3D PatchGAN: julga pedaços do vídeo como reais ou gerados."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .vae import _groups


class PatchDiscriminator3d(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 64, layers: int = 3):
        super().__init__()
        mods = [nn.Conv3d(in_ch, base, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1)), nn.LeakyReLU(0.2)]
        ch = base
        for i in range(1, layers):
            out = base * min(2 ** i, 8)
            mods += [nn.Conv3d(ch, out, (3, 4, 4), stride=(2 if i == 1 else 1, 2, 2), padding=(1, 1, 1)),
                     nn.GroupNorm(_groups(out), out), nn.LeakyReLU(0.2)]
            ch = out
        mods += [nn.Conv3d(ch, 1, (3, 3, 3), padding=1)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def d_hinge_loss(real_logits, fake_logits):
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def g_hinge_loss(fake_logits):
    return -fake_logits.mean()
