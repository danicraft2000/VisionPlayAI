"""Teste completo na CPU (python -m visionengine smoke).

Em poucos minutos, com dados sintéticos e modelos minúsculos, passa por todo o
caminho de verdade: treina o VAE e o DiT, gera um vídeo de três planos em MP4 e
HLS, faz o ajuste fino LoRA de um canal e liga o worker, que gera um episódio de
5 minutos 2 horas antes da exibição e grava a grade do dia. A qualidade do vídeo
de um teste assim é só de rabiscos: o objetivo é provar que tudo funciona.
"""
from __future__ import annotations

import json
import os
import shutil
import time

from .channel import jsport


def _hr(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def _mini_package(now_ms: float) -> dict:
    """Canal de teste com um telejornal de 5 minutos que vai ao ar daqui a 40 minutos."""
    from .channel import package
    pkg = package.example()
    tz = jsport.get_tz(pkg["timezone"])
    t = jsport.ms_to_local(now_ms + 40 * 60000, tz)
    start = t.hour * 60 + t.minute
    if start + 5 > 1440:  # o programa precisa terminar até meia-noite
        start = 1435
    pkg["programs"] = [{"id": "p-plantao", "name": "Plantão da Serra", "format": "telejornal",
                        "description": "Edição curta de teste.", "days": [0, 1, 2, 3, 4, 5, 6],
                        "start": f"{start // 60:02d}:{start % 60:02d}", "duration_min": 5, "resolution": "480p",
                        "topics": "clima, trânsito", "instructions": "", "theme": "", "rev": 0, "created_at": 0}]
    pkg["spots"] = [pkg["spots"][0]]
    pkg["spots"][0]["seconds"] = 15
    return pkg


def run_smoke(out: str = "runs/smoke", keep: bool = True, worker: bool = True) -> dict:
    from .channel import package
    from .config import load_config
    from .pipeline import VisionPipeline
    from .train.train_dit import train_dit
    from .train.train_vae import train_vae

    t0 = time.monotonic()
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    cfg = load_config("train/smoke_cpu.yaml")
    print("Teste completo do VisionEngine na CPU (modelos minúsculos, dados sintéticos).", flush=True)

    _hr("1/5 Treino do VAE")
    vae_dir = train_vae(cfg, os.path.join(out, "vae"))

    _hr("2/5 Treino do DiT (com tokenizer próprio)")
    dit_dir = train_dit(cfg, os.path.join(out, "dit"), vae_dir=vae_dir)

    _hr("3/5 Gerando um vídeo de 3 planos (MP4 + HLS)")
    pipe = VisionPipeline.from_checkpoint(dit_dir)
    shots = [{"prompt": "telejornal: apresentador no estúdio, tarja da manchete", "genre": "telejornal", "seconds": 1.5},
             {"prompt": "esportes: campo de futebol visto de cima, bola cruzando o gramado", "genre": "esportes",
              "seconds": 1.5},
             {"prompt": "comercial: produto redondo girando sobre fundo colorido", "genre": "comercial", "seconds": 1.5}]
    gen = pipe.generate_shots(shots, out=os.path.join(out, "video", "tres_planos.mp4"), steps=8, method="euler",
                              out_size=(224, 128), hls=True, label="Gerando 3 planos")
    print(f"Vídeo: {gen['mp4']} · {gen['seconds']} s · {gen['frames']} quadros · HLS {gen['hls']}", flush=True)

    _hr("4/5 Ajuste fino LoRA do canal")
    pkg_d = _mini_package(time.time() * 1000)
    pkg_path = os.path.join(out, "canal-horizonte.json")
    with open(pkg_path, "w", encoding="utf-8") as f:
        json.dump(pkg_d, f, ensure_ascii=False, indent=2)
    pkg = package.load(pkg_path)
    lora_dir = train_dit(cfg, os.path.join(out, "canal-horizonte"), channel_pkg=pkg, base_dir=dit_dir)
    lpipe = VisionPipeline.from_checkpoint(lora_dir)
    lg = lpipe.generate("telejornal: abertura do Plantão da Serra", genre="telejornal", seconds=1.0, steps=6,
                        method="euler", out=os.path.join(out, "video", "canal_lora.mp4"), quiet=True)
    print(f"Canal {pkg.channel['name']} (id {lpipe.default_channel}): {lg['mp4']} · {lg['seconds']} s", flush=True)

    result = {"vae": vae_dir, "dit": dit_dir, "lora": lora_dir, "video": gen["mp4"], "hls": gen["hls"]}
    if worker:
        from .channel.worker import ChannelWorker
        _hr("5/5 Worker 24 horas: gera o episódio 2 horas antes")
        w = ChannelWorker(pkg, os.path.join(out, "out"), lora_dir, steps=4, method="euler", plan="plus")
        now = time.time() * 1000
        for r in w.upcoming(now):
            print(f"  {r['exibe']}  {r['programa']} — {r['titulo']} · {r['status']}", flush=True)
        s = w.run_once(now)
        print(f"Worker: {len(s['gerados'])} episódio(s), {len(s['spots'])} spot(s) · saldo {s['creditos']['saldo']} "
              f"créditos · registro {'íntegro' if s['creditos']['registro_integro'] else 'alterado'}", flush=True)
        for eid in s["gerados"]:
            st = w.state["episodes"][eid]
            print(f"  {eid}: {st['hls']}", flush=True)
        result["worker"] = s
    else:
        print("(worker pulado)")
    print(f"\nTudo certo em {time.monotonic() - t0:.0f} s. Arquivos em {out}.", flush=True)
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return result
