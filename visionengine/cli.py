"""Linha de comando do VisionEngine: python -m visionengine <comando>."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import CODENAME, __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _p(*a, **k):
    print(*a, **k, flush=True)


def _load_pkg(path: str, strict: bool = True):
    from .channel import package
    try:
        return package.load(path, strict)
    except package.PackageError as e:
        _p(str(e))
        sys.exit(2)
    except FileNotFoundError:
        _p(f"arquivo não encontrado: {path}")
        sys.exit(2)


def _day_arg(value: str | None, tz) -> str:
    from .channel import jsport
    now = time.time() * 1000
    today = jsport.key_of_ms(now, tz)
    if not value or value in ("hoje", "today"):
        return today
    if value in ("amanha", "amanhã", "tomorrow"):
        return jsport.add_days(today, 1)
    if value in ("ontem", "yesterday"):
        return jsport.add_days(today, -1)
    v = value.replace("-", "").replace("/", "")
    if len(v) == 8 and v.isdigit():
        return v
    raise SystemExit(f"data inválida: {value} (use AAAAMMDD, hoje ou amanhã)")


def _default_out(config_path: str) -> str:
    return os.path.join("runs", os.path.splitext(os.path.basename(config_path))[0])


# ---------- comandos ----------
def cmd_info(a):
    _p(f"VisionEngine {__version__} · {CODENAME}")
    _p("Motor de vídeo por IA do VisionPlay, escrito do zero: VAE 3D causal, DiT com rectified flow,")
    _p("tokenizer BPE próprio, SafeTensors próprio, kernels Triton e C++/CUDA, FFmpeg para MP4 e HLS.")
    try:
        from . import kernels
        st = kernels.status()
        _p("Kernels: " + ", ".join(f"{k}={v}" for k, v in st.items()))
    except Exception as e:  # sem torch
        _p(f"Kernels: indisponíveis ({e})")
    _p(f"Pasta do projeto: {ROOT}")


def cmd_gpu(a):
    from .gpu import print_report, report
    rep = report(a.path)
    if a.json:
        _p(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print_report(rep)


def cmd_validate(a):
    from . import credits as CR
    pkg = _load_pkg(a.channel)
    ch = pkg.channel
    _p(f"Pacote válido: {ch['name']} (@{ch['handle'] or ch['id']}) · plano {pkg.plan} · fuso {pkg.tz_name or 'local'}")
    _p(f"Programas: {len(pkg.programs)} · spots: {len(pkg.spots)} · referências aceitas: {len(ch['refs'])}")
    for p in pkg.programs:
        days = ",".join(["Dom", "Seg", "Ter", "Qua", "Qui", "Sex", "Sáb"][d] for d in sorted(p["days"]))
        _p(f"  • {p['name']} ({p['format']}) {days} {p['start']} · {p['dur']} min · {p['res']} · "
           f"{CR.cost(p['dur'] * 60, p['res'])} créditos por episódio")
    for s in pkg.spots:
        _p(f"  • {s['name']} ({s['format']}) {s['secs']} s · {s['perday']}x por dia · {CR.cost(s['secs'], s['res'])} créditos uma vez")
    cats = pkg.references_by_category()
    if cats:
        _p("Referências por gênero: " + ", ".join(f"{k} {v}" for k, v in sorted(cats.items())))
    need = sum(CR.cost(p["dur"] * 60, p["res"]) * len(p["days"]) for p in pkg.programs)
    _p(f"O canal precisa de {need} créditos por semana para gerar todos os inéditos.")
    for w in pkg.warnings + CR.plan_issues(pkg):
        _p(f"Aviso: {w}")


def cmd_schedule(a):
    from .channel import jsport, rundown, scheduler
    pkg = _load_pkg(a.channel)
    ctx = rundown.Context.from_package(pkg)
    dk = _day_arg(a.date, pkg.tz)
    gen = []
    state = os.path.join(a.out, pkg.slug, "state.json")
    if os.path.exists(state):
        with open(state, encoding="utf-8") as f:
            gen = [k for k, v in json.load(f).get("episodes", {}).items() if v.get("status") == "pronto"]
    for i in range(a.days):
        d = jsport.add_days(dk, i)
        slots = scheduler.day_slots(ctx, d, gen)
        _p(f"\nGrade de {pkg.channel['name']} · {jsport.day_label(d, ctx.now(), ctx.tz)} ({jsport.fmt_day(d)})")
        _p(scheduler.format_grade(slots))
        for s in slots:
            if s["kind"] == "programa":
                p = ctx.program(s["program"])
                ep = rundown.episode(p, d, ctx)
                parts = ", ".join(x["title"] for x in ep["parts"][:4])
                _p(f"   {s['title']}: {ep['title']} · a IA gera às {jsport.hm(ep['gen_at'], ctx.tz)} · {parts}"
                   f"{'…' if len(ep['parts']) > 4 else ''}")
        if not scheduler.coverage_ok(slots):
            _p("ERRO: a grade não cobre as 24 horas")
            sys.exit(1)


def cmd_rundown(a):
    from .channel import jsport, rundown
    pkg = _load_pkg(a.channel)
    ctx = rundown.Context.from_package(pkg)
    dk = _day_arg(a.date, pkg.tz)
    progs = [p for p in pkg.programs if (not a.program or a.program in (p["id"], p["name"]))]
    found = False
    for p in progs:
        if not rundown.exists_on(p, dk, ctx.tz):
            continue
        found = True
        ep = rundown.episode(p, dk, ctx)
        _p(f"\n{p['name']} · {ep['title']} · episódio {ep['n']} · {jsport.hm(ep['air_start'], ctx.tz)} · {ep['dur'] // 60} min")
        _p(f"  {ep['summary']}")
        for s in ep["segs"]:
            m, sec = divmod(s["start"], 60)
            _p(f"  {m:3d}:{sec:02d}  {s['dur']:5d} s  {s['type']:12s} {s['title']}")
        if a.prompts:
            _p("  Roteiro para a IA (um plano por segmento):")
            for sh in rundown.shots(ep, ctx):
                _p(f"   [{sh['genre']}] {sh['seconds']} s · {sh['prompt']}")
    if not found:
        _p(f"Nenhum episódio em {jsport.fmt_day(dk)}." + (" Confira o --program." if a.program else ""))


def cmd_train_tokenizer(a):
    from .train.train_dit import tokenizer_corpus, train_tokenizer
    extra = []
    for path in a.text or []:
        with open(path, encoding="utf-8") as f:
            extra += [ln.strip() for ln in f if ln.strip()]
    if a.manifest:
        with open(a.manifest, encoding="utf-8") as f:
            extra += [it.get("caption", "") for it in json.load(f).get("items", [])]
    pkg = _load_pkg(a.channel) if a.channel else None
    texts = tokenizer_corpus(extra, pkg)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tok = train_tokenizer(texts, a.vocab, a.out)
    _p(f"Tokenizer salvo em {a.out}: {tok.vocab_size} tokens, treinado em {len(texts)} textos.")
    sample = texts[min(len(texts) - 1, 700)]
    ids = tok.encode(sample)
    _p(f"Exemplo: {len(sample)} caracteres viram {len(ids)} tokens.")


def _config(a):
    from .config import load_config
    return load_config(a.config, a.set or [])


def cmd_train_vae(a):
    from .train.train_vae import train_vae
    cfg = _config(a)
    out = a.out or _default_out(a.config)
    train_vae(cfg, out, resume=a.resume, max_steps=a.steps, stop_at=a.stop_at, init_from=a.init)


def cmd_train_dit(a):
    from .train.train_dit import train_dit
    cfg = _config(a)
    pkg = _load_pkg(a.channel) if a.channel else None
    base = a.base
    out = a.out
    default = _default_out(a.config)
    if pkg is not None and base is None:
        cand = os.path.join(default, "config.json")
        if os.path.exists(cand):
            with open(cand, encoding="utf-8") as f:
                if not json.load(f).get("base"):
                    base = default
    if out is None:
        out = os.path.join("runs", f"canal-{pkg.slug}") if (pkg is not None and base) else default
    train_dit(cfg, out, vae_dir=a.vae, resume=a.resume, max_steps=a.steps, channel_pkg=pkg, base_dir=base,
              stop_at=a.stop_at, init_from=a.init)


def _res_size(res: str | None):
    from .pipeline import RES_SIZES
    if not res or res == "modelo":
        return None
    if res in RES_SIZES:
        return RES_SIZES[res]
    w, _, h = res.lower().partition("x")
    return int(w), int(h)


def cmd_generate(a):
    from .pipeline import VisionPipeline
    pipe = VisionPipeline.from_checkpoint(a.model, a.device)
    out = a.out or os.path.join("out", "gerado", f"video-{int(time.time())}.mp4")
    shots = []
    for i, prompt in enumerate(a.prompt):
        g = a.genre[i] if a.genre and i < len(a.genre) else (a.genre[-1] if a.genre else None)
        shots.append({"prompt": prompt, "genre": g, "seconds": a.seconds})
    res = pipe.generate_shots(shots, out=out, steps=a.steps, cfg=a.cfg, seed=a.seed, channel=a.channel,
                              method=a.method, context=a.context, out_size=_res_size(a.res), hls=a.hls,
                              fps_out=a.fps_out)
    _p(f"Pronto: {res['mp4']} · {res['seconds']} s · {res['frames']} quadros a {res['fps']:g} qps "
       f"(gravado a {res['fps_out']:g}) · {res['size'][0]}x{res['size'][1]} · semente {res['seed']} · {res['time_s']} s")
    if res["hls"]:
        _p(f"HLS: {res['hls']}")


def cmd_worker(a):
    from .channel.worker import ChannelWorker
    pkg = _load_pkg(a.channel)
    if not a.dry_run and not a.model:
        _p("Informe a pasta do modelo com --model (ex.: runs/canal-" + pkg.slug + ") ou use --dry-run para simular.")
        sys.exit(2)
    w = ChannelWorker(pkg, a.out, a.model, a.device, dry_run=a.dry_run, steps=a.steps, plan=a.plan)
    now = time.time() * 1000
    rows = w.upcoming(now)
    _p(f"Canal {pkg.channel['name']} · a IA gera cada episódio {pkg.lead_min // 60} h antes de ir ao ar.")
    if rows:
        _p("Próximos episódios:")
        for r in rows:
            _p(f"  {r['exibe']:>16s}  {r['programa']} — {r['titulo']} · {r['duracao_min']} min · "
               f"{r['creditos']} créditos · {r['status']}")
    else:
        _p("Nenhum episódio nas próximas 26 horas.")
    try:
        if a.once or a.dry_run:
            s = w.run_once(now)
            c = s["creditos"]
            _p(f"Volta concluída{' (simulação, nada foi gasto)' if s['dry_run'] else ''}: {len(s['gerados'])} episódio(s), "
               f"{len(s['spots'])} spot(s), {len(s['sem_creditos'])} sem créditos, {len(s['erros'])} com falha · "
               f"saldo {c['saldo']} · janela {c['janela_usada_pct']}% · emergência {c['emergencia_restante']}")
            return
        w.run_forever(a.interval)
    except (RuntimeError, FileNotFoundError) as e:
        _p(f"Erro: {e}")
        sys.exit(2)


def cmd_credits(a):
    from . import credits as CR
    if a.ledger:
        acc = CR.CreditAccount.load(a.ledger)
        s = acc.summary()
        _p(json.dumps(s, ensure_ascii=False, indent=2))
        _p("Registro íntegro." if s["registro_integro"] and not s["congelado"] else
           "Registro ALTERADO: créditos congelados.")
        return
    beta = CR.PLANS_CFG["beta"]
    _p(f"Planos do VisionPlay {beta['version']} ({beta['codename']}) · pagamentos "
       f"{'ligados' if beta['payments_enabled'] else 'desligados no Beta'}")
    _p("1 crédito = 10 s de vídeo em 480p · 720p custa o dobro")
    for pid in CR.PLAN_ORDER:
        p = CR.PLANS[pid]
        price = "Grátis" if not p["price_brl"] else f"R$ {p['price_brl']:.2f}/mês".replace(".", ",")
        mark = " <" if pid == a.plan else ""
        _p(f"  {p['name']:7s} {price:>15s} · {p['credits']:5d} créditos por {'mês' if p['period'] == 'month' else 'semana'}"
           f" · janela {p['window_hours']} h (teto {CR.window_cap(p)}) · emergência {p['emergency_week']}/semana"
           f" · até {p['max_res']}{mark}")
    if a.simulate:
        pkg = _load_pkg(a.simulate)
        sim = CR.simulate_week(pkg, a.plan)
        _p(f"\nSimulação da semana de {sim['semana']} de {pkg.channel['name']} no plano {sim['plano']}:")
        for r in sim["linhas"]:
            _p(f"  {r['dia']}  {r['programa']:28s} {r['creditos']:4d} créditos · {r['resultado']}")
        _p(f"Episódios: {sim['episodios']} · gerados {sim['gerados']} (emergência {sim['com_emergencia']}) · "
           f"viram reprise {sim['viram_reprise']}")
        _p(f"O canal precisa de {sim['precisa_por_semana']} créditos por semana; o plano dá cerca de "
           f"{sim['plano_por_semana']} por semana, com teto de {sim['teto_da_janela']} por janela.")
        for w in CR.plan_issues(pkg, a.plan):
            _p(f"Aviso: {w}")


def cmd_manifest(a):
    from . import jsonschema_lite
    from .config import schema_path
    from .data import build_manifest, merge_manifests
    try:
        man = build_manifest(a.folder, a.license, a.genre, a.caption, a.channel or "")
    except ValueError as e:
        _p(f"Recusado: {e}")
        sys.exit(2)
    found, added = len(man["items"]), len(man["items"])
    if a.append and os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            try:
                man, added = merge_manifests(json.load(f), man)
            except (ValueError, KeyError) as e:
                _p(f"Não consegui juntar com {a.out}: {e}")
                sys.exit(2)
    errs = jsonschema_lite.validate(man, jsonschema_lite.load_schema(schema_path("dataset.schema.json")))
    if errs:
        _p("Manifesto inválido:\n  " + "\n  ".join(errs[:10]))
        sys.exit(2)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    lic = man["items"][-1]["license"] if man["items"] else a.license
    if a.append:
        _p(f"Manifesto {a.out}: {found} clipe(s) de {a.genre} na pasta, {added} novo(s) · {len(man['items'])} no total.")
    else:
        _p(f"Manifesto salvo em {a.out}: {found} clipe(s) de {a.genre}, licença {lic}.")
    if not found:
        _p("Nenhum vídeo encontrado na pasta (aceita .mp4, .mov, .mkv, .webm, .avi, .m4v).")


def cmd_dataset(a):
    from .data import fontes
    srcs = tuple(x.strip() for x in a.sources.split(",") if x.strip())
    recs = fontes.build_cinema(a.out, srcs, a.max_gb, nasa=a.nasa, prelinger=a.prelinger, wikimedia=a.wikimedia,
                               say=_p)
    _p("Por fonte: " + ", ".join(f"{k} {v}" for k, v in sorted(fontes.by_kind(recs).items())))
    _p(f"Créditos em {os.path.join(a.out, 'CREDITOS.md')}.")
    if a.no_prep or not recs:
        return
    from .data import prep
    man = prep.prepare(a.out, say=_p, workers=a.workers)
    _p(f"Manifesto pronto: {man} (use em data.manifest com data.source=manifest).")


def cmd_example(a):
    from .channel import package
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(package.example(), f, ensure_ascii=False, indent=2)
    _p(f"Pacote de exemplo salvo em {a.out}.")


def cmd_kernels(a):
    from . import kernels
    if a.build:
        from .kernels import cuda_ext
        _p("Compilando a extensão C++/CUDA (pode levar alguns minutos na primeira vez)…")
        mod = cuda_ext.load_extension(verbose=True)
        _p(f"Extensão pronta: {mod.__name__} · CUDA {'sim' if mod.has_cuda() else 'não'}")
    _p(json.dumps(kernels.status(), ensure_ascii=False, indent=2))


def cmd_smoke(a):
    from .smoke import run_smoke
    run_smoke(a.out, keep=not a.clean, worker=not a.no_worker)


# ---------- parser ----------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m visionengine",
                                 description=f"VisionEngine {__version__} ({CODENAME}): IA de vídeo do VisionPlay, do zero.")
    sub = ap.add_subparsers(dest="cmd", metavar="comando")

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(fn=fn)
        return sp

    add("info", cmd_info, "versão, kernels e pastas")
    sp = add("gpu", cmd_gpu, "descobre a GPU e recomenda a configuração de treino")
    sp.add_argument("--path", default=".", help="pasta para medir o espaço livre")
    sp.add_argument("--json", action="store_true")

    sp = add("validate", cmd_validate, "confere o pacote do canal exportado pelo VisionStudio")
    sp.add_argument("channel", help="canal-<endereço>.json")

    sp = add("schedule", cmd_schedule, "mostra a grade de 24 horas do canal")
    sp.add_argument("channel")
    sp.add_argument("--date", help="AAAAMMDD, hoje ou amanhã (padrão: hoje)")
    sp.add_argument("--days", type=int, default=1)
    sp.add_argument("--out", default="out", help="pasta do worker (para as reprises)")

    sp = add("rundown", cmd_rundown, "mostra o espelho de um episódio (matérias, blocos, capítulos)")
    sp.add_argument("channel")
    sp.add_argument("--date")
    sp.add_argument("--program", help="id ou nome do programa")
    sp.add_argument("--prompts", action="store_true", help="mostra o roteiro que a IA segue")

    sp = add("train-tokenizer", cmd_train_tokenizer, "treina o tokenizer BPE próprio")
    sp.add_argument("--out", default="runs/tokenizer.json")
    sp.add_argument("--vocab", type=int, default=8192)
    sp.add_argument("--text", action="append", help="arquivo .txt com um texto por linha (pode repetir)")
    sp.add_argument("--manifest", help="manifesto de clipes (usa as legendas)")
    sp.add_argument("--channel", help="pacote do canal (usa instruções e roteiros)")

    for name, fn, help_ in (("train-vae", cmd_train_vae, "treina o VAE de vídeo"),
                            ("train-dit", cmd_train_dit, "treina o DiT (ou o ajuste fino LoRA de um canal)")):
        sp = add(name, fn, help_)
        sp.add_argument("--config", required=True, help="ex.: configs/train/vae_gpu8gb.yaml")
        sp.add_argument("--out", help="pasta do treino (padrão: runs/<nome da config>)")
        sp.add_argument("--resume", action="store_true", help="continua de onde parou")
        sp.add_argument("--steps", type=int, help="troca o número de passos")
        sp.add_argument("--stop-at", type=int, metavar="N",
                        help="para no passo N e salva (treino em etapas; continue com --resume)")
        sp.add_argument("--init", metavar="PASTA",
                        help="começa dos pesos de outro treino (ex.: o da CPU, em resolução menor)")
        sp.add_argument("--set", action="append", metavar="CHAVE=VALOR", help="ajuste da config, ex.: train.lr=1e-4")
        if name == "train-dit":
            sp.add_argument("--vae", help="pasta do VAE treinado (padrão: vae_dir da config)")
            sp.add_argument("--channel", help="pacote do canal para o ajuste fino")
            sp.add_argument("--base", help="modelo base para o LoRA (padrão: runs/<nome da config>, se existir)")

    sp = add("generate", cmd_generate, "gera um vídeo a partir de texto")
    sp.add_argument("--model", required=True, help="pasta do modelo (saída do train-dit)")
    sp.add_argument("--prompt", action="append", required=True, help="texto do plano (repita para vários planos)")
    sp.add_argument("--genre", action="append", help="gênero de cada plano: telejornal, esportes, documentario...")
    sp.add_argument("--seconds", type=float, default=4.0, help="duração de cada plano")
    sp.add_argument("--steps", type=int, default=30)
    sp.add_argument("--cfg", type=float, default=4.5, help="força da guia pelo texto")
    sp.add_argument("--method", choices=["euler", "heun"], default="heun")
    sp.add_argument("--context", type=int, default=2, help="quadros latentes de contexto entre janelas")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--channel", help="endereço do canal (estilo aprendido no LoRA)")
    sp.add_argument("--res", default="480p", help="480p, 720p, LxA ou 'modelo' (tamanho do treino); "
                                                   "formato diferente do modelo ganha tarjas pretas")
    sp.add_argument("--fps-out", type=float, help="quadros por segundo gravados (ex.: 24; o FFmpeg cria os do meio). "
                                                  "Padrão: o do modelo")
    sp.add_argument("--out", help="arquivo .mp4")
    sp.add_argument("--hls", action="store_true", help="também empacota em HLS")
    sp.add_argument("--device", default="auto")

    sp = add("worker", cmd_worker, "liga o canal 24 horas: gera cada episódio 2 horas antes")
    sp.add_argument("channel")
    sp.add_argument("--model", help="pasta do modelo treinado")
    sp.add_argument("--out", default="out")
    sp.add_argument("--dry-run", action="store_true", help="só simula: mostra o que geraria, sem gastar créditos")
    sp.add_argument("--once", action="store_true", help="faz uma volta e sai")
    sp.add_argument("--interval", type=float, default=60.0, help="segundos entre as voltas")
    sp.add_argument("--steps", type=int, default=30)
    sp.add_argument("--plan", help="plano da conta de créditos (padrão: o do pacote)")
    sp.add_argument("--device", default="auto")

    sp = add("credits", cmd_credits, "planos, simulação de uma semana e conferência do registro")
    sp.add_argument("--plan", default="free", choices=["free", "plus", "pro", "studio"])
    sp.add_argument("--simulate", metavar="CANAL.json", help="simula 7 dias do canal no plano")
    sp.add_argument("--ledger", metavar="credits.json", help="confere um registro de créditos do worker")

    sp = add("manifest", cmd_manifest, "cria o manifesto de uma pasta de clipes com licença")
    sp.add_argument("folder")
    sp.add_argument("--license", required=True, help="own, licensed, cc-by, cc-by-sa, cc0")
    sp.add_argument("--genre", required=True, choices=["telejornal", "esportes", "documentario", "entretenimento",
                                                       "comercial", "chamada"])
    sp.add_argument("--caption", default="", help="legenda comum (padrão: nome do arquivo)")
    sp.add_argument("--channel", help="endereço do canal")
    sp.add_argument("--out", default="dados/manifest.json")
    sp.add_argument("--append", action="store_true", help="junta ao manifesto que já existe (uma pasta por gênero)")

    sp = add("dataset", cmd_dataset, "baixa e prepara vídeos com licença livre para treinar (receita cinema)")
    sp.add_argument("nome", choices=["cinema"], help="base de vídeos")
    sp.add_argument("--out", default="dados/cinema")
    sp.add_argument("--max-gb", type=float, default=6.0, help="espaço máximo da base")
    sp.add_argument("--sources", default="blender,nasa,prelinger,wikimedia", help="fontes separadas por vírgula")
    sp.add_argument("--nasa", type=int, default=3, help="vídeos por busca na NASA")
    sp.add_argument("--prelinger", type=int, default=20, help="filmes do acervo Prelinger")
    sp.add_argument("--wikimedia", type=int, default=4, help="vídeos por categoria da Wikimedia")
    sp.add_argument("--workers", type=int, default=2, help="vídeos analisados ao mesmo tempo")
    sp.add_argument("--no-prep", action="store_true", help="só baixa, sem preparar as cenas")
    sp = add("example-channel", cmd_example, "salva um pacote de canal de exemplo")
    sp.add_argument("--out", default="canal-exemplo.json")

    sp = add("kernels", cmd_kernels, "mostra os kernels em uso (e compila a extensão C++/CUDA)")
    sp.add_argument("--build", action="store_true")

    sp = add("smoke", cmd_smoke, "teste completo na CPU: treina, gera MP4 e HLS e roda o worker")
    sp.add_argument("--out", default="runs/smoke")
    sp.add_argument("--clean", action="store_true", help="apaga os arquivos do teste no final")
    sp.add_argument("--no-worker", action="store_true", help="pula o teste do worker")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if not getattr(a, "fn", None):
        ap.print_help()
        return 0
    try:
        a.fn(a)
    except KeyboardInterrupt:
        _p("\nInterrompido. Para continuar um treino, use --resume.")
        return 130
    return 0
