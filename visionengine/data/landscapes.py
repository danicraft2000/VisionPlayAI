"""Pequeno conjunto didático de paisagens. Usado apenas no treino, nunca no gerador."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .genres import genre_id

CAPTIONS = ("sol nascendo sobre o mar", "lua subindo sobre o mar",
            "sol nascendo sobre as montanhas", "lua subindo sobre as montanhas")


class Landscapes(Dataset):
    """Quatro legendas, com variações de posição, cor e fase das ondas por clipe."""

    def __init__(self, n: int, frames: int, size, seed: int):
        self.n, self.frames, self.seed = n, frames, seed
        w, h = size
        self.aspect = w / h
        self.y = (np.arange(h, dtype=np.float32)[None, :, None] + .5) / h
        self.x = (np.arange(w, dtype=np.float32)[None, None, :] + .5) / w
        self.t = np.linspace(0, 1, frames, dtype=np.float32)[:, None, None]

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        i = index % len(CAPTIONS)
        night, hills = i % 2, i >= 2
        rng = np.random.default_rng(self.seed + index)
        x, y, t = self.x, self.y, self.t
        cx = rng.uniform(.42, .58)
        cy = .64 - .40 * t
        phase = rng.uniform(0, 2 * np.pi)
        sky, horizon, light, far, near = np.array(
            [(21, 18, 73), (143, 98, 207), (237, 240, 250), (71, 58, 139), (26, 30, 83)] if night else
            [(173, 34, 100), (255, 141, 62), (255, 250, 163), (175, 55, 85), (67, 29, 78)],
            dtype=np.float32)
        blend = np.clip(y * 1.65 + .15 * t, 0, 1)
        rgb = sky + blend[..., None] * (horizon - sky)
        rgb = np.broadcast_to(rgb, (self.frames, y.shape[1], x.shape[-1], 3)).copy()
        radius = np.hypot((x - cx) * self.aspect, y - cy)
        rgb += 32 * np.exp(-5 * radius[..., None])
        rgb[radius < .16] = light
        if hills:
            crest = .61 + .09 * np.sin(x * 9 + phase) + .035 * np.cos(x * 24)
            ridge = .79 + .09 * np.sin(x * 8 - .5 * t) + .02 * np.sin(x * 25)
            rgb = np.where((y > crest)[..., None], far, rgb)
            rgb = np.where((y > ridge)[..., None], near, rgb)
        else:
            ripples = np.sin(x * 19 + t * 6 + y * 20 + phase)
            water = near + (1 - y[..., None]) * 2.5 * (far - near)
            glint = np.abs(x - cx + .025 * ripples) < .16 * (1.35 - y)
            reflection = .44 + .16 * np.sin(y * 56 - t * 10 + ripples)
            water = water + (light - water) * (glint * reflection)[..., None]
            rgb = np.where((y > .63 + .015 * ripples)[..., None], water, rgb)
        rgb *= rng.uniform(.92, 1.04)
        video = torch.from_numpy(np.clip(rgb, 0, 255)).permute(3, 0, 1, 2).float() / 127.5 - 1
        return {"video": video, "caption": CAPTIONS[i], "genre": genre_id("documentario"), "channel": 0}
