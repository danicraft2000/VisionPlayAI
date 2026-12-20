"""Dados de treino: clipes reais (com licença conferida) e clipes sintéticos.

O SyntheticBroadcastDataset desenha clipes simples de cada gênero (estúdio
de jornal, campo de futebol, paisagem, palco, produto, chamada) com legenda.
Ele serve para testar todo o treino sem nenhum vídeo baixado e para os
primeiros passos na sua GPU, antes de usar as suas referências.
"""
from __future__ import annotations

import json
import math
import os
import random
import warnings
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from . import licenses
from .genres import GENRE_ID, GENRES, genre_id  # noqa: F401
from .manifest import VIDEO_EXT, build_manifest  # noqa: F401



# ---------- clipes sintéticos ----------
def _grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy / h, xx / w


def _paint(img, mask, color, alpha=1.0):
    c = np.asarray(color, np.float32)
    img[mask] = img[mask] * (1 - alpha) + c * alpha


def _hsv(hh, s, v):
    i = int(hh * 6) % 6
    f = hh * 6 - int(hh * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def synth_clip(genre: str, frames: int, h: int, w: int, rng: random.Random):
    """Devolve (quadros uint8 [T,H,W,3], legenda)."""
    yy, xx = _grid(h, w)
    out = np.zeros((frames, h, w, 3), np.float32)
    hue = rng.random()
    base = np.array(_hsv(hue, 0.55, 0.55)) * 255
    if genre == "telejornal":
        speed = rng.uniform(0.6, 1.4)
        side = rng.choice(["esquerda", "direita"])
        ax = 0.35 if side == "esquerda" else 0.65
        cap = f"telejornal: apresentador no estúdio, tarja da manchete entrando pela {side}, letreiro correndo embaixo"
        for t in range(frames):
            img = out[t]
            img[:] = base * (0.6 + 0.4 * yy[..., None])
            _paint(img, (yy > 0.72), (40, 48, 60))  # bancada
            _paint(img, ((xx - ax) ** 2 * (w / h) ** 2 + (yy - 0.38) ** 2 < 0.012), (224, 186, 150))  # rosto
            _paint(img, (np.abs(xx - ax) < 0.12) & (yy > 0.48) & (yy < 0.75), (30, 40, 90))  # paletó
            k = min(1.0, t / max(1, frames - 1) * 2 * speed)
            _paint(img, (yy > 0.8) & (yy < 0.9) & (xx < k * 0.9), (250, 250, 250))  # tarja
            off = (t * 0.03 * speed) % 1.0
            _paint(img, (yy > 0.93) & (((xx + off) * 12 % 1.0) < 0.6), (255, 210, 63))  # letreiro
    elif genre == "esportes":
        vx = rng.uniform(-0.03, 0.03)
        cap = "esportes: campo de futebol visto de cima, bola cruzando o gramado, jogadores correndo"
        px = [rng.random() for _ in range(6)]
        py = [rng.uniform(0.2, 0.9) for _ in range(6)]
        for t in range(frames):
            img = out[t]
            img[:] = (40, 140, 60)
            _paint(img, ((xx * 10) % 1.0) < 0.5, (50, 160, 70))  # faixas do gramado
            _paint(img, np.abs(xx - 0.5) < 0.006, (240, 240, 240))
            _paint(img, np.abs(np.hypot((xx - 0.5) * w / h, yy - 0.5) - 0.18) < 0.01, (240, 240, 240))
            bx = (0.5 + vx * t) % 1.0
            by = 0.5 + 0.25 * math.sin(t * 0.35)
            for i in range(6):
                x = (px[i] + 0.01 * t * (1 if i % 2 else -1)) % 1.0
                _paint(img, (np.abs(xx - x) < 0.015) & (np.abs(yy - py[i]) < 0.04), (200, 40, 40) if i < 3 else (40, 70, 200))
            _paint(img, (xx - bx) ** 2 * (w / h) ** 2 + (yy - by) ** 2 < 0.0012, (255, 255, 255))
    elif genre == "documentario":
        ocean = rng.random() < 0.5
        cap = ("documentário: ondas do mar ao pôr do sol, câmera calma" if ocean
               else "documentário: serras e montanhas ao amanhecer, sol subindo devagar")
        for t in range(frames):
            img = out[t]
            sky = np.stack([255 - 80 * yy, 160 - 40 * yy + 60 * (1 - yy), 120 + 100 * yy], -1)
            img[:] = sky
            sy = 0.55 - 0.012 * t
            _paint(img, (xx - 0.7) ** 2 * (w / h) ** 2 + (yy - sy) ** 2 < 0.006, (255, 230, 120))
            if ocean:
                wave = 0.62 + 0.02 * np.sin(xx * 25 + t * 0.6)
                _paint(img, yy > wave, (20, 80, 140))
            else:
                ridge = 0.6 + 0.08 * np.sin(xx * 9 + t * 0.05) + 0.04 * np.sin(xx * 23)
                _paint(img, yy > ridge, (50, 90, 60))
    elif genre == "entretenimento":
        cap = "entretenimento: palco de auditório com luzes coloridas girando e plateia"
        for t in range(frames):
            img = out[t]
            img[:] = (40, 20, 50)
            for k in range(3):
                ang = t * 0.15 + k * 2.1
                cx = 0.5 + 0.35 * math.cos(ang)
                beam = np.abs((xx - cx) - (yy - 0.0) * 0.3 * math.sin(ang)) < 0.06 * (0.3 + yy)
                _paint(img, beam, np.array(_hsv((hue + k / 3) % 1, 0.8, 1.0)) * 255, 0.45)
            _paint(img, yy > 0.7, (90, 30, 80))
            for i in range(10):
                _paint(img, (xx - (i + 0.5) / 10) ** 2 * (w / h) ** 2 + (yy - 0.92) ** 2 < 0.004, (15, 10, 20))
    elif genre == "comercial":
        shape = rng.choice(["redondo", "quadrado"])
        cap = f"comercial: produto {shape} girando sobre fundo colorido, faixa com a marca"
        for t in range(frames):
            img = out[t]
            img[:] = base
            s = 0.18 + 0.03 * math.sin(t * 0.4)
            if shape == "redondo":
                m = (xx - 0.5) ** 2 * (w / h) ** 2 + (yy - 0.45) ** 2 < s * s
            else:
                a = t * 0.2
                u = (xx - 0.5) * math.cos(a) + (yy - 0.45) * math.sin(a)
                v = -(xx - 0.5) * math.sin(a) + (yy - 0.45) * math.cos(a)
                m = (np.abs(u) < s * 0.8) & (np.abs(v) < s * 0.8)
            _paint(img, m, (250, 250, 245))
            _paint(img, (yy > 0.78) & (yy < 0.9), (255, 210, 63))
    else:  # chamada
        cap = "chamada: faixas diagonais em movimento e título do programa com dia e horário"
        for t in range(frames):
            img = out[t]
            stripes = ((xx + yy + t * 0.04) * 6 % 1.0) < 0.5
            img[:] = base
            _paint(img, stripes, base * 0.6)
            k = min(1.0, t / max(1, frames // 2))
            _paint(img, (yy > 0.4) & (yy < 0.55) & (xx < 0.1 + 0.7 * k), (250, 250, 250))
            _paint(img, (yy > 0.58) & (yy < 0.65) & (xx > 0.1) & (xx < 0.4), (255, 210, 63))
    return np.clip(out, 0, 255).astype(np.uint8), cap


class SyntheticBroadcastDataset(Dataset):
    def __init__(self, n: int = 512, frames: int = 17, size=(64, 64), seed: int = 0, genres: Optional[List[str]] = None,
                 num_channels: int = 0):
        self.n, self.frames, self.seed = n, frames, seed
        self.w, self.h = size
        self.genres = genres or GENRES
        self.num_channels = num_channels

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        g = self.genres[i % len(self.genres)]
        frames, cap = synth_clip(g, self.frames, self.h, self.w, rng)
        video = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3,T,H,W]
        ch = (i % self.num_channels) + 1 if self.num_channels else 0
        return {"video": video, "caption": cap, "genre": genre_id(g), "channel": ch}


# ---------- clipes reais ----------
class VideoClipDataset(Dataset):
    """Lê clipes listados num manifesto JSON. Itens sem licença aceita ficam de fora.

    Um item pode ser o vídeo inteiro ou uma cena (start/end em segundos), com um
    recorte opcional (crop: tira as tarjas pretas). Cada leitura sorteia o trecho
    dentro da cena e a posição do corte de preenchimento (vídeos 4:3 em quadro de
    cinema). patch sorteia um pedaço menor do quadro (treino do VAE, que é
    convolucional) e flip espelha metade dos clipes. Com fixed=True o mesmo índice
    sempre dá o mesmo clipe (para guardar latentes) e repeats lê cada item várias
    vezes, de trechos diferentes. O campo weight do item multiplica as vezes
    (2 = em dobro; 0,5 = metade das cenas daquela fonte entra).
    """

    def __init__(self, manifest_path: str, frames: int = 17, size=(256, 144), fps: float = 12.0, seed: int = 0,
                 channel_ids: Optional[dict] = None, patch=None, flip: bool = False, repeats: int = 1,
                 fixed: bool = False):
        with open(manifest_path, encoding="utf-8") as f:
            man = json.load(f)
        if man.get("schema") != "visionengine.dataset/1":
            raise ValueError("manifesto precisa de schema visionengine.dataset/1")
        root = man.get("root") or ""
        if not root or not os.path.isdir(root):  # base copiada para outra máquina: caminhos relativos ao manifesto
            root = os.path.dirname(os.path.abspath(manifest_path))
        self.items, refused = [], 0
        for it in man.get("items", []):
            ok, why = licenses.check(it.get("license", ""))
            if not ok:
                refused += 1
                warnings.warn(f"fora do treino: {it.get('path')} ({why})")
                continue
            p = it["path"] if os.path.isabs(it["path"]) else os.path.join(root, it["path"])
            self.items.append(dict(it, path=p))
        if refused:
            warnings.warn(f"{refused} item(ns) recusado(s) por licença")
        self.frames, self.size, self.fps, self.seed = frames, tuple(size), fps, seed
        self.channel_ids = channel_ids or {}
        self.patch = tuple(patch) if patch else None
        if self.patch and (self.patch[0] > self.size[0] or self.patch[1] > self.size[1]):
            raise ValueError(f"data.patch {list(self.patch)} é maior que data.size {list(self.size)}")
        self.flip, self.repeats, self.fixed = bool(flip), max(1, int(repeats)), bool(fixed)
        self.index = []
        for j, it in enumerate(self.items):  # arredondamento sorteado, mas sempre o mesmo para a mesma base
            n = float(it.get("weight", 1.0)) * self.repeats
            self.index += [j] * (int(n) + (random.Random(seed * 7_919 + j).random() < n - int(n)))
        if self.items and not self.index:
            raise ValueError("todos os itens do manifesto têm peso zero")
        self._dur = {}

    def __len__(self):
        return len(self.index)

    def clip_span(self, i: int):
        """(item, início em segundos, rng) do clipe i."""
        from ..media import probe
        it = self.items[self.index[i]]
        extra = 0 if self.fixed else random.randrange(1 << 30)
        rng = random.Random(self.seed * 1_000_003 + i * 7919 + extra)
        t0, t1 = float(it.get("start") or 0.0), it.get("end")
        if t1 is None:
            if it["path"] not in self._dur:
                self._dur[it["path"]] = probe(it["path"])["duration"]
            t1 = self._dur[it["path"]]
        need = self.frames / self.fps
        return it, rng.uniform(t0, max(t0, float(t1) - need)), rng

    def __getitem__(self, i):
        from ..media import read_frames
        it, start, rng = self.clip_span(i)
        frames = read_frames(it["path"], self.size, fps=self.fps, start=start, max_frames=self.frames,
                             crop=it.get("crop"), anchor=(0.5, rng.uniform(0.15, 0.85)))
        if len(frames) == 0:
            raise RuntimeError(f"não consegui ler quadros de {it['path']} em {start:.1f} s")
        if len(frames) < self.frames:  # clipe curto: repete o último quadro
            frames = np.concatenate([frames, np.repeat(frames[-1:], self.frames - len(frames), 0)])
        if self.patch:
            pw, ph = self.patch
            x, y = rng.randint(0, self.size[0] - pw), rng.randint(0, self.size[1] - ph)
            frames = frames[:, y:y + ph, x:x + pw]
        if self.flip and rng.random() < 0.5:
            frames = frames[:, :, ::-1]
        video = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # copy: contíguo e gravável
        return {"video": video, "caption": it.get("caption", ""), "genre": genre_id(it.get("genre", "")),
                "channel": self.channel_ids.get(it.get("channel", ""), 0)}


class LatentDataset(Dataset):
    """Latentes já guardados (data.cache_latents): o DiT treina sem passar pelo VAE a cada passo."""

    def __init__(self, path: str):
        from .. import safetensors_io
        self.z = safetensors_io.load_file(path)["latents"]
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        self.captions, self.genres, self.channels = meta["captions"], meta["genres"], meta["channels"]
        if len(self.captions) != self.z.shape[0]:
            raise ValueError(f"cache de latentes incompleto: {path}")

    def __len__(self):
        return self.z.shape[0]

    def __getitem__(self, i):
        return {"latent": self.z[i].float(), "caption": self.captions[i], "genre": self.genres[i],
                "channel": self.channels[i]}


def collate(batch):
    key = "latent" if "latent" in batch[0] else "video"
    return {key: torch.stack([b[key] for b in batch]), "caption": [b["caption"] for b in batch],
            "genre": torch.tensor([b["genre"] for b in batch], dtype=torch.long),
            "channel": torch.tensor([b["channel"] for b in batch], dtype=torch.long)}
