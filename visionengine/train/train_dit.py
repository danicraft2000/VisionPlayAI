"""Treino do DiT de vídeo (o "cérebro" que gera), com o codificador de texto próprio.

- O VAE já treinado fica congelado: os vídeos viram latentes normalizados.
- Rectified flow: o DiT aprende a velocidade entre ruído e latente.
- 10% das legendas viram vazias (e gênero/canal = 0): é o que permite a guia (CFG).
- Parte dos exemplos traz quadros de contexto limpos: é assim que a IA aprende a
  continuar um vídeo, pedaço por pedaço, até virar um episódio inteiro.
- Com --channel e --base: ajuste fino LoRA só do estilo do canal (arquivo pequeno).
- data.cache_latents: N guarda N clipes por cena já codificados pelo VAE (bem mais
  rápido na CPU); stop_at para no meio e o --resume continua; init_from começa dos
  pesos de outro treino (o DiT usa RoPE, então serve em outra resolução).

A pasta de saída é a "pasta do modelo" que o gerador e o worker usam:
  config.json, tokenizer.json, vae.safetensors, text_encoder.safetensors,
  dit.safetensors (média EMA), dit_train.safetensors, trainer_state.pt, log.jsonl
  (no LoRA: lora.safetensors, lora_train.safetensors e channel.json)
"""
from __future__ import annotations

import json
import os
import random
import warnings
from typing import Callable, List, Optional

import torch

from .. import __version__
from ..data.genres import GENRES, genre_id
from ..diffusion import flow_loss
from ..models import build_dit, build_text_encoder, build_vae, count_params
from ..tokenizer import BPETokenizer
from . import common as C
from .lora import DEFAULT_TARGETS, inject_lora, lora_state_dict


# ---------- textos para o tokenizer ----------
def tokenizer_corpus(extra: Optional[List[str]] = None, pkg=None, n_synth: int = 600) -> List[str]:
    """Legendas sintéticas + roteiros de exemplo + textos do canal: o vocabulário dos prompts."""
    from ..channel import package as P
    from ..channel import jsport, rundown
    from ..data.dataset import synth_clip

    texts = list(extra or [])
    rng = random.Random(0)
    for i in range(n_synth):
        texts.append(synth_clip(GENRES[i % len(GENRES)], 1, 8, 8, rng)[1])
    pkgs = [P.from_dict(P.example())] + ([pkg] if pkg is not None else [])
    for pk in pkgs:
        ctx = rundown.Context.from_package(pk, now_ms=1766160000000)
        for dk in jsport.days_between("20261213", "20261226"):
            for p in pk.programs:
                if rundown.exists_on(p, dk, ctx.tz):
                    texts += [s["prompt"] for s in rundown.shots(rundown.episode(p, dk, ctx), ctx)]
        for sp in pk.spots:
            texts += [s["prompt"] for s in rundown.spot_shots(sp, ctx)]
        ch = pk.channel
        texts += [ch.get("instructions", ""), ch.get("desc", "")] + [r["title"] for r in ch.get("refs", [])]
    return [t for t in texts if t]


def train_tokenizer(texts: List[str], vocab_size: int, path: str, quiet: bool = False) -> BPETokenizer:
    from ..progress import Progress
    prog = None if quiet else Progress(max(1, vocab_size - 260), "Treinando o tokenizer", unit="fusões", every=1.0)
    tok = BPETokenizer.train(texts, vocab_size=vocab_size, min_freq=2,
                             progress=(lambda done, total: prog.set(done)) if prog else None)
    if prog:
        prog.total = max(1, tok.vocab_size - 260)
        prog.set(len(tok.merges))
    tok.save(path)
    return tok


def channel_style(pkg) -> str:
    from ..channel import rundown
    ctx = rundown.Context.from_package(pkg)
    return rundown._style(ctx, {"instructions": ""})


# ---------- treino ----------
def _load_vae(vae_dir: str, device):
    with open(os.path.join(vae_dir, "config.json"), encoding="utf-8") as f:
        meta = json.load(f)
    vae_cfg = meta["config"]["model"]["vae"] if "config" in meta else meta["vae"]
    vae = build_vae(vae_cfg)
    C.load_weights(vae, os.path.join(vae_dir, "vae.safetensors"))
    vae.to(device).eval().requires_grad_(False)
    return vae, vae_cfg


def train_dit(cfg: dict, out_dir: str, vae_dir: Optional[str] = None, resume: bool = False,
              max_steps: Optional[int] = None, quiet: bool = False, channel_pkg=None,
              base_dir: Optional[str] = None, stop_at: Optional[int] = None,
              init_from: Optional[str] = None, on_checkpoint: Optional[Callable[[int], None]] = None) -> str:
    C.seed_everything(int(cfg.get("seed", 0)))
    device = C.pick_device(cfg.get("device", "auto"))
    tcfg, dcfg, mcfg = cfg["train"], dict(cfg["data"]), cfg["model"]
    dtype = C.amp_dtype(tcfg.get("precision", "auto"), device)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    say = (lambda *a: None) if quiet else print

    base_cfg = None
    if base_dir:
        with open(os.path.join(base_dir, "config.json"), encoding="utf-8") as f:
            base_cfg = json.load(f)
        if base_cfg.get("base"):
            raise ValueError("--base precisa ser um modelo completo, não outro LoRA")
        vae_dir = base_dir
        mcfg = {"text": base_cfg["text"], "dit": base_cfg["dit"]}
    vae_dir = vae_dir or cfg.get("vae_dir")
    if not vae_dir or not os.path.exists(os.path.join(vae_dir, "vae.safetensors")):
        raise FileNotFoundError(f"VAE treinado não encontrado em {vae_dir!r} (treine antes com train-vae)")
    vae, vae_cfg = _load_vae(vae_dir, device)

    # canais conhecidos pelo modelo (o id 0 é "sem canal")
    channels = dict(base_cfg.get("channels", {})) if base_cfg else {}
    ch_id = 0
    if channel_pkg is not None:
        slug = channel_pkg.slug
        if slug not in channels:
            channels[slug] = len(channels) + 1
        ch_id = channels[slug]
        if ch_id > int(mcfg["dit"].get("num_channels", 64)):
            raise ValueError("o modelo não tem mais vagas de canal (aumente dit.num_channels e treine a base de novo)")
        formats = sorted({p["format"] for p in channel_pkg.programs} | {s["format"] for s in channel_pkg.spots})
        if dcfg.get("source", "synthetic") == "synthetic" and formats:
            dcfg["genres"] = formats
    use_lora = channel_pkg is not None and base_dir is not None and tcfg.get("lora", {}).get("enabled", True)

    state_path = os.path.join(out_dir, "trainer_state.pt")
    resuming = resume and os.path.exists(state_path)
    if init_from and base_dir:
        raise ValueError("use --init (começar de outro treino) ou --base (LoRA de canal), não os dois")

    # tokenizer
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if base_dir:
        tok = BPETokenizer.load(os.path.join(base_dir, "tokenizer.json"))
        tok.save(tok_path)
    elif resume and os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
    elif init_from:
        tok = BPETokenizer.load(os.path.join(init_from, "tokenizer.json"))
        tok.save(tok_path)
    elif mcfg["text"].get("tokenizer"):
        tok = BPETokenizer.load(mcfg["text"]["tokenizer"])
        tok.save(tok_path)
    elif dcfg.get("source") == "landscapes":
        from ..data.landscapes import CAPTIONS
        tok = train_tokenizer(list(CAPTIONS), int(mcfg["text"].get("vocab_size", 1024)), tok_path, quiet)
    else:
        extra = []
        if dcfg.get("source") == "manifest" and dcfg.get("manifest"):
            with open(dcfg["manifest"], encoding="utf-8") as f:
                extra = [it.get("caption", "") for it in json.load(f).get("items", [])]
        tok = train_tokenizer(tokenizer_corpus(extra, channel_pkg), int(mcfg["text"].get("vocab_size", 4096)),
                              tok_path, quiet)
    max_len = int(mcfg["text"].get("max_len", 77))

    text_enc = build_text_encoder(mcfg["text"], tok.vocab_size).to(device)
    dit = build_dit(mcfg["dit"], in_ch=vae.z_ch, text_dim=int(mcfg["text"].get("dim", 256))).to(device)
    if base_dir:
        C.load_weights(text_enc, os.path.join(base_dir, "text_encoder.safetensors"), device=device)
        C.load_weights(dit, os.path.join(base_dir, "dit.safetensors"), device=device)
    elif init_from and not resuming:
        try:
            C.load_weights(text_enc, os.path.join(init_from, "text_encoder.safetensors"), device=device)
            C.load_weights(dit, os.path.join(init_from, "dit.safetensors"), device=device)  # média EMA
        except RuntimeError as e:
            raise ValueError(f"os pesos de --init {init_from} são de outro tamanho de modelo "
                             f"(use a mesma config de modelo): {str(e).splitlines()[0]}") from None
        say(f"Começando dos pesos de {init_from} (passo 0 de um plano novo).")
    lcfg = tcfg.get("lora", {})
    if use_lora:
        inject_lora(dit, tuple(lcfg.get("targets", DEFAULT_TARGETS)), int(lcfg.get("rank", 16)),
                    float(lcfg.get("alpha", 16)), float(lcfg.get("dropout", 0.0)))
        dit.channel_embed.weight.requires_grad_(True)
        text_enc.requires_grad_(False)
        say(f"Ajuste fino LoRA do canal {channel_pkg.channel['name']} (rank {lcfg.get('rank', 16)}).")
    elif channel_pkg is not None:
        say("Sem modelo base (--base): treinando o modelo inteiro já com o canal. "
            "Depois, use --base para os ajustes semanais com LoRA.")
    params = [p for p in list(dit.parameters()) + list(text_enc.parameters()) if p.requires_grad]
    lr = float(lcfg.get("lr", 1e-4) if use_lora else tcfg.get("lr", 2e-4))
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0 if use_lora else float(tcfg.get("weight_decay", 0.01)))
    scaler = C.make_scaler(device, dtype)
    ema = C.EMA(dit, float(tcfg.get("ema_decay", 0.999)))

    total = int(max_steps or (lcfg.get("steps") if use_lora and lcfg.get("steps") else tcfg.get("steps", 1000)))
    step = 0
    consumed = 0
    batch_size = int(tcfg.get("batch_size", 1))
    accum = max(1, int(tcfg.get("grad_accum", 1)))
    if resuming:
        if use_lora:
            dit.load_state_dict(C.safetensors_io.load_file(os.path.join(out_dir, "lora_train.safetensors"), device=str(device)), strict=False)
            for n, v in C.safetensors_io.load_file(os.path.join(out_dir, "lora.safetensors")).items():
                if n in ema.shadow:
                    ema.shadow[n].copy_(v)
        else:
            C.load_weights(dit, os.path.join(out_dir, "dit_train.safetensors"), device=device)
            C.load_weights(text_enc, os.path.join(out_dir, "text_encoder.safetensors"), device=device)
            for n, v in C.safetensors_io.load_file(os.path.join(out_dir, "dit.safetensors")).items():
                if n in ema.shadow:
                    ema.shadow[n].copy_(v)
        state = C.load_trainer_state(state_path, [opt], [scaler])
        step = state["step"]
        previous_batch = state["extra"].get("batch_size", batch_size)
        consumed = state["extra"].get("consumed", step * accum) * previous_batch // batch_size
        del state
        ema.steps = step  # a média continua de onde estava (sem reaquecer)
        say(f"Continuando o treino do DiT do passo {step}.")

    if dcfg.get("cache_latents") and dcfg.get("source") in ("manifest", "landscapes"):
        from ..data.dataset import LatentDataset
        from .latent_cache import build_latent_cache
        cache = build_latent_cache(vae, os.path.join(vae_dir, "vae.safetensors"), dcfg,
                                   os.path.join(out_dir, "latentes.safetensors"), device, dtype,
                                   channel_ids=channels, say=say, quiet=quiet)
        data = LatentDataset(cache)
        workers = 0  # os latentes já estão na memória
    else:
        data = C.build_dataset(dcfg, channel_ids=channels, num_channels=int(dcfg.get("synthetic_channels", 0)))
        workers = int(dcfg.get("workers", 0))
    batches = C.training_batches(data, batch_size, workers, int(cfg.get("seed", 0)), consumed)
    style = channel_style(channel_pkg) if channel_pkg is not None else ""
    p_uncond = float(tcfg.get("cond_dropout", 0.1))
    p_ctx = float(tcfg.get("context_prob", 0.3))
    clip = float(tcfg.get("grad_clip", 1.0))
    save_every = int(tcfg.get("save_every", 1000))
    sample_every = int(tcfg.get("sample_every", 0))
    tlat = vae.latent_frames(int(dcfg.get("frames", 17)))
    say(f"DiT: {count_params(dit) / 1e6:.1f} M parâmetros · texto {count_params(text_enc) / 1e6:.1f} M · "
        f"vocabulário {tok.vocab_size} · {device.type}{' ' + str(dtype).replace('torch.', '') if dtype else ''} · "
        f"{len(data)} clipes · {tlat} quadros latentes por clipe")

    def run_config() -> dict:
        size = list(dcfg.get("size", (64, 64)))
        conf = {"format": "visionengine.model/1", "version": __version__, "vae": vae_cfg, "text": mcfg["text"],
                "dit": mcfg["dit"], "data": {"size": size, "frames": int(dcfg.get("frames", 17)),
                                            "fps": float(dcfg.get("fps", 12)), "fps_out": dcfg.get("fps_out")},
                "latent": {"scale": float(vae.latent_scale), "shift": float(vae.latent_shift)},
                "channels": channels, "genres": GENRES, "train_step": step, "base": None, "lora": None}
        if use_lora:
            conf["base"] = os.path.abspath(base_dir)
            conf["lora"] = {"rank": int(lcfg.get("rank", 16)), "alpha": float(lcfg.get("alpha", 16)),
                            "targets": list(lcfg.get("targets", DEFAULT_TARGETS))}
        if channel_pkg is not None:
            conf["channel"] = {"slug": channel_pkg.slug, "id": ch_id, "name": channel_pkg.channel["name"]}
        return conf

    def save() -> None:
        if use_lora:
            trained = {n for n, p in dit.named_parameters() if p.requires_grad}
            raw = {n: p for n, p in dit.named_parameters() if n in trained}
            C.save_weights({n: ema.shadow[n] for n in trained}, os.path.join(out_dir, "lora.safetensors"), {"step": step, "kind": "lora"})
            C.save_weights(raw, os.path.join(out_dir, "lora_train.safetensors"), {"step": step, "kind": "lora-train"})
            C.write_json(os.path.join(out_dir, "channel.json"), channel_pkg.raw)
        else:
            C.save_weights(ema.merged_state(dit), os.path.join(out_dir, "dit.safetensors"), {"step": step, "kind": "dit-ema"})
            C.save_weights(dit.state_dict(), os.path.join(out_dir, "dit_train.safetensors"), {"step": step, "kind": "dit"})
            C.save_weights(text_enc.state_dict(), os.path.join(out_dir, "text_encoder.safetensors"), {"step": step, "kind": "text"})
            vae_dst = os.path.join(out_dir, "vae.safetensors")
            if not os.path.exists(vae_dst):
                C.copy_file(os.path.join(vae_dir, "vae.safetensors"), vae_dst)
            if channel_pkg is not None:
                C.write_json(os.path.join(out_dir, "channel.json"), channel_pkg.raw)
        C.save_trainer_state(state_path, step, [opt], [scaler],
                             C.training_progress(dit, dtype, consumed, batch_size, accum))
        C.write_json(os.path.join(out_dir, "config.json"), run_config())
        if on_checkpoint:
            on_checkpoint(step)

    def sample() -> None:
        from ..pipeline import VisionPipeline
        backup = {k: v.detach().clone() for k, v in dit.state_dict().items()}
        dit.load_state_dict(ema.merged_state(dit))
        dit.eval()
        text_enc.eval()
        try:
            pipe = VisionPipeline(vae, text_enc, dit, tok, run_config(), device, dtype)
            g = (channel_pkg and dcfg.get("genres", [None])[0]) or tcfg.get("sample_genre") \
                or GENRES[(step // max(1, sample_every)) % len(GENRES)]
            prompt = tcfg.get("sample_prompt") or f"{g}: amostra do treino"
            pipe.generate(prompt, genre=g, seconds=None, steps=20, seed=0, channel=ch_id or None,
                          cfg=float(tcfg.get("sample_cfg", 4.5)),
                          out=os.path.join(out_dir, "samples", f"dit_{step:07d}.mp4"), quiet=True)
        finally:
            dit.load_state_dict(backup)
            dit.train()
            if not use_lora:
                text_enc.train()

    log = C.RunLog(out_dir, total, "Treino do DiT" if not use_lora else "Ajuste fino LoRA", start=step,
                   every=int(tcfg.get("log_every", 10)), quiet=quiet)
    dit.train()
    text_enc.train(not use_lora)
    sample_warned = False
    limit = min(total, int(stop_at)) if stop_at else total
    while step < limit:
        C.set_lr(opt, C.cosine_lr(step, lr, int(tcfg.get("warmup", 100)), total))
        loss_sum = 0.0
        for _ in range(accum):
            batch = next(batches)
            consumed += 1
            if "latent" in batch:
                z = batch["latent"].to(device, non_blocking=True).float()
            else:
                with torch.no_grad(), C.autocast(device, dtype):
                    z = vae.to_latent(batch["video"].to(device, non_blocking=True)).float()
            b = z.shape[0]
            caps = list(batch["caption"])
            genre = batch["genre"].to(device)
            chan = batch["channel"].to(device)
            if channel_pkg is not None:
                chan = torch.full_like(chan, ch_id)
                caps = [f"{c} | {style}" for c in caps]
            drop = torch.rand(b) < p_uncond
            for i in range(b):
                if drop[i]:
                    caps[i] = ""
            genre = torch.where(drop.to(device), torch.zeros_like(genre), genre)
            chan = torch.where(drop.to(device), torch.zeros_like(chan), chan)
            ids, mask = tok.batch(caps, max_len)
            ids = torch.tensor(ids, device=device)
            mask = torch.tensor(mask, device=device)
            ctx_mask = torch.zeros(b, z.shape[2], device=device)
            if tlat > 1:
                for i in range(b):
                    if random.random() < p_ctx:
                        ctx_mask[i, :random.randint(1, tlat - 1)] = 1
            with C.autocast(device, dtype):
                text, pooled = text_enc(ids, mask)
                cond = {"text": text, "text_mask": mask, "text_pooled": pooled, "genre": genre, "channel": chan}
                loss = flow_loss(dit, z, cond, ctx_mask=ctx_mask)
            scaler.scale(loss / accum).backward()
            loss_sum += float(loss.detach()) / accum
        gnorm = C.optimizer_step(opt, scaler, params, clip)
        if gnorm is None:
            continue
        ema.update(dit)
        log.add(step, loss=loss_sum, grad=float(gnorm))
        step += 1
        if step % save_every == 0 and step < limit:
            save()
        if sample_every and step % sample_every == 0:
            try:
                sample()
            except Exception as e:
                if not sample_warned:
                    warnings.warn(f"não consegui gerar a amostra: {e}")
                    sample_warned = True
    save()
    if step < total:
        if sample_every:
            try:
                sample()
            except Exception:  # noqa: BLE001
                pass
        say(f"Parei no passo {step} de {total} ({int(100 * step / total)}% pronto). "
            f"Para continuar: o mesmo comando com --resume.")
        return out_dir
    say(f"DiT pronto em {out_dir}.")
    return out_dir


def genre_of(name: str) -> int:
    return genre_id(name)
