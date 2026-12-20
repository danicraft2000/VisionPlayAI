"""Gerador de vídeo do VisionEngine: texto -> latentes (DiT) -> quadros (VAE) -> MP4/HLS (FFmpeg).

Vídeos longos saem em janelas: cada janela continua a anterior usando os
últimos quadros latentes como contexto, e o VAE decodifica em fluxo, direto
para o FFmpeg. Cada plano (matéria, bloco, spot) começa com um corte seco.
O progresso aparece como "XX% pronto · quadros feitos N de M, faltam K · ETA".
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, List, Optional

import torch

from .data.genres import genre_id
from .diffusion import SamplerConfig, sample
from .media import VideoWriter, tensor_to_frames, to_hls, write_image
from .models import build_dit, build_text_encoder, build_vae
from .progress import Progress
from .tokenizer import BPETokenizer
from .train import common as C

RES_SIZES = {"480p": (854, 480), "720p": (1280, 720)}


class VisionPipeline:
    def __init__(self, vae, text_encoder, dit, tokenizer: BPETokenizer, config: dict, device=None, dtype=None):
        self.vae, self.text_encoder, self.dit, self.tok = vae, text_encoder, dit, tokenizer
        self.config = config
        self.device = device or next(dit.parameters()).device
        self.dtype = dtype
        self.size = tuple(config["data"]["size"])          # (largura, altura) do treino
        self.fps = float(config["data"].get("fps", 12))
        self.fps_out = config["data"].get("fps_out")          # ex.: 24 na receita cinema (FFmpeg interpola)
        self.clip_frames = int(config["data"].get("frames", 17))
        self.window = vae.latent_frames(self.clip_frames)   # quadros latentes por janela
        self.max_len = int(config["text"].get("max_len", 77))
        self.channels = dict(config.get("channels", {}))
        self.default_channel = int((config.get("channel") or {}).get("id", 0))

    # ---------- carregar ----------
    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto", precision: str = "auto") -> "VisionPipeline":
        from .safetensors_io import load_file
        from .train.lora import inject_lora, merge_lora

        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            conf = json.load(f)
        if conf.get("format") != "visionengine.model/1":
            raise ValueError(f"{path} não é uma pasta de modelo do VisionEngine (treine com train-dit)")
        if conf.get("base"):  # ajuste fino LoRA de um canal: carrega a base e soma o LoRA
            base = conf["base"]
            if not os.path.isdir(base):
                base = os.path.join(path, base)
            pipe = cls.from_checkpoint(base, device, precision)
            lc = conf["lora"]
            inject_lora(pipe.dit, lc["targets"], int(lc["rank"]), float(lc["alpha"]))
            state = load_file(os.path.join(path, "lora.safetensors"), device=str(pipe.device))
            res = pipe.dit.load_state_dict(state, strict=False)
            if res.unexpected_keys:
                raise ValueError(f"LoRA com camadas desconhecidas: {res.unexpected_keys[:3]}")
            merge_lora(pipe.dit)
            pipe.dit.eval()
            pipe.config = dict(pipe.config, channels=conf.get("channels", {}), channel=conf.get("channel"))
            pipe.channels = dict(conf.get("channels", {}))
            pipe.default_channel = int((conf.get("channel") or {}).get("id", 0))
            return pipe
        dev = C.pick_device(device)
        dtype = C.amp_dtype(precision, dev)
        tok = BPETokenizer.load(os.path.join(path, "tokenizer.json"))
        vae = build_vae(conf["vae"])
        C.load_weights(vae, os.path.join(path, "vae.safetensors"))
        text = build_text_encoder(conf["text"], tok.vocab_size)
        C.load_weights(text, os.path.join(path, "text_encoder.safetensors"))
        dit = build_dit(conf["dit"], in_ch=vae.z_ch, text_dim=int(conf["text"].get("dim", 256)))
        C.load_weights(dit, os.path.join(path, "dit.safetensors"))
        for m in (vae, text, dit):
            m.to(dev).eval().requires_grad_(False)
        return cls(vae, text, dit, tok, conf, dev, dtype)

    # ---------- condições ----------
    def channel_id(self, channel) -> int:
        if channel is None:
            return self.default_channel
        if isinstance(channel, int):
            return channel
        return int(self.channels.get(str(channel), 0))

    @torch.no_grad()
    def _cond(self, prompt: str, genre, channel: int) -> dict:
        ids, mask = self.tok.batch([prompt], self.max_len)
        ids = torch.tensor(ids, device=self.device)
        mask = torch.tensor(mask, device=self.device)
        with C.autocast(self.device, self.dtype):
            text, pooled = self.text_encoder(ids, mask)
        g = genre if isinstance(genre, int) else genre_id(genre or "")
        return {"text": text.float(), "text_mask": mask, "text_pooled": pooled.float(),
                "genre": torch.tensor([g], device=self.device), "channel": torch.tensor([channel], device=self.device)}

    def _model_fn(self, x, t, ctx_mask=None, **cond):
        with C.autocast(self.device, self.dtype):
            return self.dit(x, t, ctx_mask=ctx_mask, **cond).float()

    # ---------- gerar ----------
    def generate(self, prompt: str, genre=None, seconds: Optional[float] = None, out: Optional[str] = None,
                 **kw) -> dict:
        """Um único plano. seconds=None gera um clipe do tamanho do treino."""
        secs = seconds if seconds else self.clip_frames / self.fps
        return self.generate_shots([{"prompt": prompt, "genre": genre, "seconds": secs, "cut": True}], out=out, **kw)

    @torch.no_grad()
    def generate_shots(self, shots: List[dict], out: Optional[str] = None, fps: Optional[float] = None,
                       steps: int = 30, cfg: float = 4.5, seed: Optional[int] = 0, channel=None,
                       method: str = "heun", shift: float = 1.0, context: int = 2,
                       size: Optional[tuple] = None, out_size: Optional[tuple] = None, hls: bool = False,
                       hls_dir: Optional[str] = None, thumb: bool = True, quiet: bool = False,
                       progress_cb: Optional[Callable[[int, int], None]] = None, label: str = "Gerando vídeo",
                       fps_out: Optional[float] = None) -> dict:
        """Gera vários planos em sequência num só vídeo. Cada plano: {prompt, genre, seconds}.

        size: tamanho em que o DiT gera (padrão: o do treino; múltiplo de 16).
        out_size: tamanho gravado (o FFmpeg amplia, ex.: (854, 480) para 480p; num formato
        diferente do modelo, como cinema 2,4:1 numa tela 16:9, entram tarjas pretas).
        fps_out: taxa gravada (padrão: data.fps_out do modelo); o FFmpeg cria os quadros do meio.
        """
        t0 = time.monotonic()
        fps = float(fps or self.fps)
        w, h = tuple(size or self.size)
        f = self.vae.space_factor * self.dit.patch[1]
        if w % f or h % f:
            raise ValueError(f"largura e altura precisam ser múltiplos de {f}")
        seed = int(seed if seed is not None else torch.seed() % (2 ** 31))
        ch = self.channel_id(channel)
        lat_h, lat_w = h // self.vae.space_factor, w // self.vae.space_factor
        tf = self.vae.time_factor
        W = self.window
        context = max(0, min(int(context), W - 1))
        plan = []
        for s in shots:
            n = max(1, int(round(float(s["seconds"]) * fps)))
            plan.append((s, n, (math.ceil((n - 1) / tf) + 1) if n > 1 else 1))
        total = sum(n for _, n, _ in plan)
        prog = Progress(total, label, unit="quadros", quiet=quiet,
                        callback=(lambda d, t, p, e: progress_cb(d, t)) if progress_cb else None)
        scfg = SamplerConfig(steps=steps, cfg=cfg, method=method, shift=shift)
        uncond = self._cond("", 0, 0)
        writer = None
        if out:
            writer = VideoWriter(out, (w, h), fps, out_size=out_size, quiet=True,
                                 fps_out=fps_out if fps_out is not None else self.fps_out)
        thumb_frame = None
        written = 0
        try:
            for si, (s, n_frames, n_lat) in enumerate(plan):
                cond = self._cond(s["prompt"], s.get("genre"), ch)
                left = n_frames
                done_lat = 0
                prev = None
                win = 0
                with self.vae.streaming() as decode:
                    while done_lat < n_lat:
                        g = torch.Generator(device=self.device)
                        g.manual_seed(seed + 1_000_003 * si + 7919 * win)
                        shape = (1, self.vae.z_ch, W, lat_h, lat_w)
                        if prev is None or context == 0:
                            z = sample(self._model_fn, shape, cond, uncond, scfg, self.device, generator=g)
                            new = z
                        else:
                            ctx = torch.zeros(shape, device=self.device)
                            ctx[:, :, :context] = prev[:, :, -context:]
                            mask = torch.zeros(1, W, device=self.device)
                            mask[:, :context] = 1
                            z = sample(self._model_fn, shape, cond, uncond, scfg, self.device, generator=g,
                                       context=ctx, ctx_mask=mask)
                            new = z[:, :, context:]
                        prev = z
                        take = min(new.shape[2], n_lat - done_lat)
                        with C.autocast(self.device, self.dtype):
                            px = decode(new[:, :, :take])
                        frames = tensor_to_frames(px[0].float())
                        frames = frames[:left]
                        for fr in frames:
                            if writer:
                                writer.write(fr)
                            if thumb_frame is None and (si >= 1 or len(plan) == 1):
                                thumb_frame = fr
                        left -= len(frames)
                        written += len(frames)
                        prog.update(len(frames))
                        done_lat += take
                        win += 1
                        if left <= 0:
                            break
                if left > 0:  # (não deve acontecer) completa repetindo o último quadro
                    for _ in range(left):
                        if writer:
                            writer.write(frames[-1])
                    prog.update(left)
                    written += left
            if writer:
                writer.close()
                writer = None
        finally:
            if writer:
                writer.proc.kill()
        prog.close()
        fps_file = float(fps_out if fps_out is not None else (self.fps_out or fps))
        result = {"mp4": out, "hls": None, "thumb": None, "frames": written, "seconds": round(written / fps, 3),
                  "fps": fps, "fps_out": max(fps, fps_file), "size": list(out_size or (w, h)), "model_size": [w, h],
                  "seed": seed,
                  "shots": len(plan), "channel": ch, "steps": steps, "cfg": cfg, "method": method,
                  "time_s": round(time.monotonic() - t0, 2)}
        if out and thumb and thumb_frame is not None:
            result["thumb"] = write_image(thumb_frame, os.path.splitext(out)[0] + ".jpg", out_size)
        if out and hls:
            result["hls"] = to_hls(out, hls_dir or os.path.join(os.path.dirname(os.path.abspath(out)), "hls"), quiet=quiet)
        return result
