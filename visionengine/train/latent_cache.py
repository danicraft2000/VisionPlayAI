"""Guarda os latentes dos clipes (VAE congelado) para o DiT treinar mais rápido.

Na CPU, passar cada clipe pelo VAE custa mais que o próprio passo do DiT. Com
data.cache_latents: N, cada cena do manifesto vira N clipes (trechos e cortes
diferentes) codificados uma vez só e guardados na pasta do treino:

  latentes.safetensors   tensor "latents" [clipes, canais, tempo, altura, largura] (fp16)
  latentes.json          legendas, gêneros, canais e a "chave" do cache

A chave junta o VAE, o manifesto e o tamanho dos clipes: se algum mudar, o cache
é refeito sozinho.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Optional

import torch

from .. import safetensors_io
from . import common as C

CACHE_VERSION = 1


def file_digest(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()[:16]


def cache_key(vae_path: str, dcfg: dict) -> dict:
    source = dcfg.get("source", "manifest")
    key = {"version": CACHE_VERSION, "vae": file_digest(vae_path), "source": source,
           "size": [int(v) for v in dcfg.get("size", (64, 64))], "frames": int(dcfg.get("frames", 17)),
           "fps": float(dcfg.get("fps", 12)), "per_scene": int(dcfg.get("cache_latents", 1)),
           "seed": int(dcfg.get("seed", 0))}
    if source == "landscapes":
        key["synthetic_n"] = int(dcfg.get("synthetic_n", 128))
    else:
        key["manifest"] = file_digest(dcfg["manifest"])
    return key


def build_latent_cache(vae, vae_path: str, dcfg: dict, out_path: str, device, dtype=None,
                       channel_ids: Optional[dict] = None, say: Callable = print, quiet: bool = False) -> str:
    """Codifica os clipes do manifesto com o VAE (uma vez) e devolve o caminho do cache."""
    from torch.utils.data import DataLoader

    from ..data.dataset import VideoClipDataset, collate
    from ..progress import Progress

    key = cache_key(vae_path, dcfg)
    meta_path = os.path.splitext(out_path)[0] + ".json"
    if os.path.exists(out_path) and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            if json.load(f).get("key") == key:
                say(f"Usando os latentes já guardados em {out_path}.")
                return out_path
    if key["source"] == "landscapes":
        data = C.build_dataset(dcfg)
    else:
        data = VideoClipDataset(dcfg["manifest"], frames=key["frames"], size=tuple(key["size"]), fps=key["fps"],
                                seed=key["seed"], channel_ids=channel_ids, repeats=key["per_scene"], fixed=True)
    workers = int(dcfg.get("workers", 0))
    # Refazer o cache numa sessão nova não pode consumir o RNG do treino.
    loader = DataLoader(data, generator=torch.Generator().manual_seed(key["seed"]),
                        batch_size=int(dcfg.get("cache_batch_size", 4)), shuffle=False,
                        num_workers=workers, collate_fn=collate)
    say(f"Guardando latentes de {len(data)} clipes. O VAE passa uma vez por clipe e depois o DiT treina só com eles.")
    prog = Progress(len(data), "Guardando latentes", unit="clipes", every=5.0, quiet=quiet)
    zs, caps, genres, chans = [], [], [], []
    vae.eval()
    with torch.no_grad():
        for batch in loader:
            with C.autocast(device, dtype):
                z = vae.to_latent(batch["video"].to(device)).float()
            zs.append(z.half().cpu())
            caps += list(batch["caption"])
            genres += [int(g) for g in batch["genre"]]
            chans += [int(c) for c in batch["channel"]]
            prog.update(len(batch["caption"]))
    prog.close()
    lat = torch.cat(zs)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    safetensors_io.save_file({"latents": lat}, out_path + ".tmp", {"kind": "latents", "clips": str(len(caps))})
    if os.path.exists(meta_path):  # sem a chave antiga, um cache pela metade nunca é usado
        os.remove(meta_path)
    os.replace(out_path + ".tmp", out_path)
    C.write_json(meta_path, {"format": "visionengine.latents/1", "key": key, "shape": list(lat.shape),
                             "captions": caps, "genres": genres, "channels": chans})
    say(f"Latentes guardados: {lat.shape[0]} clipes, {lat.numel() * 2 / 1e6:.2f} MB.")
    return out_path
