"""Treino do VAE de vídeo: reconstrução (L1) + KL + discriminador 3D (hinge).

Saída na pasta do treino:
  config.json         configuração usada
  vae.safetensors     pesos do VAE (com a escala dos latentes, para o DiT)
  disc.safetensors    pesos do discriminador
  trainer_state.pt    otimizadores e passo, para continuar com --resume
  log.jsonl           perdas ao longo do treino
  samples/            vídeos original | reconstrução

stop_at para no meio (salva tudo e o --resume continua do mesmo ponto, com o mesmo
plano de taxa de aprendizado) e init_from começa dos pesos de outro treino: o VAE é
convolucional, então pesos treinados em baixa resolução (CPU) servem de partida
para a resolução maior (GPU).
"""
from __future__ import annotations

import json
import os
import warnings
from typing import Callable, Optional

import torch

from ..models import build_vae, count_params, vae_norm
from ..models.discriminator import PatchDiscriminator3d, d_hinge_loss, g_hinge_loss
from ..models.vae import vae_loss
from . import common as C


@torch.no_grad()
def calibrate_latents(vae, loader, device, batches: int = 16, dtype=None) -> tuple:
    """Mede média e desvio dos latentes para normalizar a entrada do DiT."""
    vae.eval()
    vals = []
    it = iter(loader)
    for _ in range(batches):
        try:
            batch = next(it)
        except StopIteration:
            break
        with C.autocast(device, dtype):
            _, mean, _ = vae.encode(batch["video"].to(device), sample=False)
        vals.append(mean.float().flatten().cpu())
    allv = torch.cat(vals)
    shift = float(allv.mean())
    std = float(allv.std()) or 1.0
    vae.latent_shift.fill_(shift)
    vae.latent_scale.fill_(1.0 / std)
    return shift, 1.0 / std


def _sample_video(vae, batch, device, path: str, fps: float) -> None:
    from ..media import tensor_to_frames, write_video
    vae.eval()
    with torch.no_grad():
        x = batch["video"][:1].to(device)
        rec, _, _ = vae(x, sample=False)
    both = torch.cat([x[0], rec[0].float().clamp(-1, 1)], dim=-1)  # lado a lado
    write_video(tensor_to_frames(both), path, fps=fps, quiet=True)
    vae.train()


def train_vae(cfg: dict, out_dir: str, resume: bool = False, max_steps: Optional[int] = None,
              quiet: bool = False, stop_at: Optional[int] = None, init_from: Optional[str] = None,
              on_checkpoint: Optional[Callable[[int], None]] = None) -> str:
    C.seed_everything(int(cfg.get("seed", 0)))
    device = C.pick_device(cfg.get("device", "auto"))
    tcfg, dcfg = cfg["train"], cfg["data"]
    dtype = C.amp_dtype(tcfg.get("precision", "auto"), device)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)

    vae = build_vae(cfg["model"]["vae"]).to(device)
    dcfg_m = cfg["model"].get("disc", {})
    disc = PatchDiscriminator3d(base=int(dcfg_m.get("base", 32)), layers=int(dcfg_m.get("layers", 3))).to(device)
    if not vae.valid_frames(int(dcfg.get("frames", 17))):
        raise ValueError(f"data.frames precisa ser 1 + {vae.time_factor}k (ex.: 17, 33)")

    data = C.build_dataset(dcfg)
    opt = torch.optim.AdamW(vae.parameters(), lr=float(tcfg.get("lr", 1e-4)), betas=(0.9, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=float(tcfg.get("lr_disc", tcfg.get("lr", 1e-4))), betas=(0.5, 0.9))
    scaler, scaler_d = C.make_scaler(device, dtype), C.make_scaler(device, dtype)

    total = int(max_steps or tcfg.get("steps", 1000))
    step = 0
    accum = max(1, int(tcfg.get("grad_accum", 1)))
    consumed = 0
    batch_size = int(tcfg.get("batch_size", 1))
    state_path = os.path.join(out_dir, "trainer_state.pt")
    if resume and os.path.exists(state_path):
        C.load_weights(vae, os.path.join(out_dir, "vae.safetensors"), device=device)
        C.load_weights(disc, os.path.join(out_dir, "disc.safetensors"), device=device)
        state = C.load_trainer_state(state_path, [opt, opt_d], [scaler, scaler_d])
        step = state["step"]
        previous_batch = state["extra"].get("batch_size", batch_size)
        consumed = state["extra"].get("consumed", step * accum) * previous_batch // batch_size
        del state
        if not quiet:
            print(f"Continuando o treino do VAE do passo {step}.")
    elif init_from:
        cpath = os.path.join(init_from, "config.json")
        if os.path.exists(cpath):  # GroupNorm e ChannelNorm têm pesos do mesmo formato: confere antes
            with open(cpath, encoding="utf-8") as f:
                init_cfg = json.load(f).get("config", {}).get("model", {}).get("vae", {})
            def shape(c):
                return f"norm {vae_norm(c)}, atalho {'sim' if c.get('shortcut') else 'não'}"
            if shape(init_cfg) != shape(cfg["model"]["vae"]):
                raise ValueError(f"--init {init_from} é um VAE de outro formato ({shape(init_cfg)}) e esta receita "
                                 f"usa {shape(cfg['model']['vae'])}: os pesos não servem de partida")
        C.load_weights(vae, os.path.join(init_from, "vae.safetensors"), device=device)
        dpath = os.path.join(init_from, "disc.safetensors")
        if os.path.exists(dpath):
            try:
                C.load_weights(disc, dpath, device=device)
            except RuntimeError:
                warnings.warn("o discriminador de --init tem outro tamanho: ele começa do zero")
        if not quiet:
            print(f"Começando dos pesos de {init_from} (passo 0 de um plano novo).")
    batches = C.training_batches(data, batch_size, int(dcfg.get("workers", 0)),
                                 int(cfg.get("seed", 0)), consumed)
    C.write_json(os.path.join(out_dir, "config.json"), {"format": "visionengine.vae-run/1", "config": cfg})
    if not quiet:
        print(f"VAE: {count_params(vae) / 1e6:.1f} M parâmetros · discriminador {count_params(disc) / 1e6:.1f} M · "
              f"{device.type}{' ' + str(dtype).replace('torch.', '') if dtype else ''} · {len(data)} clipes")

    kl_w, gan_w = float(tcfg.get("kl_weight", 1e-6)), float(tcfg.get("gan_weight", 0.1))
    disc_start = int(tcfg.get("disc_start", total // 2))
    clip = float(tcfg.get("grad_clip", 1.0))
    log = C.RunLog(out_dir, total, "Treino do VAE", start=step, every=int(tcfg.get("log_every", 10)), quiet=quiet)
    fps = float(dcfg.get("fps", 12))
    sample_every = int(tcfg.get("sample_every", 0))
    save_every = int(tcfg.get("save_every", 1000))
    vae.train()
    disc.train()

    def save():
        C.save_weights(vae.state_dict(), os.path.join(out_dir, "vae.safetensors"), {"step": step, "kind": "vae"})
        C.save_weights(disc.state_dict(), os.path.join(out_dir, "disc.safetensors"), {"step": step, "kind": "disc"})
        C.save_trainer_state(state_path, step, [opt, opt_d], [scaler, scaler_d],
                             C.training_progress(vae, dtype, consumed, batch_size, accum))
        if on_checkpoint:
            on_checkpoint(step)

    sample_warned = False
    limit = min(total, int(stop_at)) if stop_at else total
    while step < limit:
        C.set_lr(opt, C.cosine_lr(step, float(tcfg.get("lr", 1e-4)), int(tcfg.get("warmup", 100)), total))
        use_gan = step >= disc_start and gan_w > 0
        logs = {}
        last = None
        if use_gan:
            disc.requires_grad_(False)
        for _ in range(accum):
            batch = next(batches)
            consumed += 1
            x = batch["video"].to(device, non_blocking=True)
            with C.autocast(device, dtype):
                rec, mean, logvar = vae(x)
                loss, parts = vae_loss(rec.float(), x, mean.float(), logvar.float(), kl_w)
                if use_gan:
                    g = g_hinge_loss(disc(rec))
                    loss = loss + gan_w * g
                    parts["gan_g"] = g.detach()
            scaler.scale(loss / accum).backward()
            for k, v in parts.items():
                logs[k] = logs.get(k, 0.0) + float(v) / accum
            last = (x, rec.detach())
        if C.optimizer_step(opt, scaler, vae.parameters(), clip) is None:
            continue
        if use_gan:
            disc.requires_grad_(True)
            x, rec = last
            with C.autocast(device, dtype):
                d = d_hinge_loss(disc(x), disc(rec))
            scaler_d.scale(d).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), clip)
            scaler_d.step(opt_d)
            scaler_d.update()
            opt_d.zero_grad(set_to_none=True)
            logs["gan_d"] = float(d.detach())
        log.add(step, **logs)
        step += 1
        if sample_every and step % sample_every == 0:
            try:
                _sample_video(vae, batch, device, os.path.join(out_dir, "samples", f"recon_{step:07d}.mp4"), fps)
            except Exception as e:  # sem FFmpeg o treino continua
                if not sample_warned:
                    warnings.warn(f"não consegui gravar a amostra: {e}")
                    sample_warned = True
        if step % save_every == 0 and step < limit:
            save()
    if step < total:  # parada no meio (stop_at): salva para o --resume
        save()
        if sample_every:
            try:
                _sample_video(vae, batch, device, os.path.join(out_dir, "samples", f"recon_{step:07d}.mp4"), fps)
            except Exception:  # noqa: BLE001
                pass
        if not quiet:
            print(f"Parei no passo {step} de {total} ({int(100 * step / total)}% pronto). "
                  f"Para continuar: o mesmo comando com --resume.")
        return out_dir
    shift, scale = calibrate_latents(vae, C.build_loader(data, int(tcfg.get("batch_size", 1)), 0, seed=1), device,
                                     int(tcfg.get("calib_batches", 16)), dtype)
    save()
    if not quiet:
        print(f"VAE pronto em {out_dir} (latentes: deslocamento {shift:.4f}, escala {scale:.4f}).")
    return out_dir
