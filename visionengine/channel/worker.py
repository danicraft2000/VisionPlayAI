"""Worker 24 horas do canal: gera cada episódio 2 horas antes de ir ao ar.

A cada volta ele:
  1. gera os spots novos do canal (comerciais e chamadas), uma vez só;
  2. procura episódios cuja hora de gerar (exibição - 2 h) já chegou;
  3. confere os créditos do plano (janela de uso, emergência semanal);
  4. monta o espelho (matérias, blocos, capítulos), gera o vídeo plano por
     plano e publica em HLS: out/<canal>/<episódio>/index.m3u8;
  5. grava a grade do dia (inéditos, reprises, intervalos e vitrine).
Sem créditos, o horário vira reprise, como no VisionPlay. Se a geração
falhar (memória da GPU, FFmpeg...), os créditos voltam e o worker tenta de
novo na volta seguinte, até 3 vezes, sem derrubar o canal.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

from .. import credits as CR
from . import jsport, rundown, scheduler

DAY = 24 * 3600 * 1000
MAX_TRIES = 3


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


class ChannelWorker:
    def __init__(self, pkg, out_root: str = "out", model_dir: Optional[str] = None, device: str = "auto",
                 dry_run: bool = False, steps: int = 30, cfg: float = 4.5, method: str = "heun",
                 plan: Optional[str] = None, quiet: bool = False, say=print):
        self.pkg = pkg
        self.out = os.path.join(out_root, pkg.slug)
        self.model_dir, self.device = model_dir, device
        self.dry_run, self.steps, self.cfg, self.method = dry_run, steps, cfg, method
        self.quiet = quiet
        self.say = (lambda *a, **k: None) if quiet else say
        self.state_path = os.path.join(self.out, "state.json")
        self.state = self._load_state()
        self.credits_path = os.path.join(self.out, "credits.json")
        if os.path.exists(self.credits_path):
            self.credits = CR.CreditAccount.load(self.credits_path)
        else:
            self.credits = CR.CreditAccount(plan or pkg.plan, device_id=f"worker:{pkg.channel['id']}")
            if not dry_run:
                self.credits.save(self.credits_path)
        self.pipe = None

    # ---------- estado ----------
    def _load_state(self) -> dict:
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                st = json.load(f)
            st["current"] = None  # uma geração interrompida não continua sozinha
            return st
        return {"schema": "visionengine.worker/1", "channel": self.pkg.channel["id"], "episodes": {}, "spots": {},
                "sec_per_frame": None, "current": None}

    def save(self) -> None:
        if self.dry_run:
            return
        _write_json(self.state_path, self.state)
        self.credits.save(self.credits_path)

    def generated_ids(self) -> List[str]:
        return [k for k, v in self.state["episodes"].items() if v.get("status") == "pronto"]

    @staticmethod
    def _settled(entry: Optional[dict], now: float) -> bool:
        """True se o item já foi resolvido e não precisa de outra tentativa.

        Falhou na geração: tenta até 3 vezes. Sem créditos por janela, saldo ou
        velocidade: tenta de novo a cada volta até a hora de ir ao ar (a janela
        pode renovar antes). Pronto, expirado, acima do teto ou congelado: resolvido.
        """
        if not entry:
            return False
        st = entry.get("status")
        if st == "erro":
            return entry.get("tentativas", 1) >= MAX_TRIES
        if st == "sem_creditos" and entry.get("motivo") in ("janela", "saldo", "robo"):
            return now >= entry.get("air_start", float("inf"))
        return True

    def _pipeline(self):
        if self.pipe is None:
            if not self.model_dir:
                raise RuntimeError("informe a pasta do modelo treinado com --model (ou use --dry-run)")
            from ..pipeline import VisionPipeline
            self.say(f"Carregando o modelo de {self.model_dir}…")
            self.pipe = VisionPipeline.from_checkpoint(self.model_dir, self.device)
        return self.pipe

    def ctx(self, now: float) -> rundown.Context:
        return rundown.Context.from_package(self.pkg, now_ms=now)

    # ---------- o que fazer agora ----------
    def due(self, now: float) -> List[dict]:
        """Episódios cuja hora de gerar chegou (e que ainda não foram tratados)."""
        ctx = self.ctx(now)
        tz = ctx.tz
        today = jsport.key_of_ms(now, tz)
        out = []
        for p in self.pkg.programs:
            for d in (-1, 0, 1):
                dk = jsport.add_days(today, d)
                if not rundown.exists_on(p, dk, tz):
                    continue
                eid = rundown.ep_id(p["id"], dk)
                if self._settled(self.state["episodes"].get(eid), now):
                    continue
                gen_at = rundown.start_ms(p, dk, tz) - self.pkg.lead_min * 60000
                if now < gen_at:
                    continue
                out.append({"id": eid, "program": p, "dk": dk, "gen_at": gen_at, "expired": now - gen_at > DAY})
        return sorted(out, key=lambda e: e["gen_at"])

    def upcoming(self, now: float, hours: float = 26) -> List[dict]:
        ctx = self.ctx(now)
        eps = scheduler.episodes_between(ctx, now - 3 * 3600 * 1000, now + hours * 3600 * 1000)
        rows = []
        for e in eps:
            st = self.state["episodes"].get(e["id"], {})
            if st.get("status") == "pronto":
                status = "pronto"
            elif st.get("status") == "erro":
                status = f"falhou ({st.get('tentativas', 1)} de {MAX_TRIES} tentativas)"
            elif st.get("status") == "sem_creditos":
                status = "sem créditos: reprise"
            elif st:
                status = st.get("status", "?")
            elif now < e["gen_at"]:
                status = f"na fila · gera às {jsport.hm(e['gen_at'], ctx.tz)}"
            else:
                status = "gerar agora"
            rows.append({"id": e["id"], "programa": e["program_name"], "titulo": e["title"],
                         "exibe": f"{jsport.day_label(e['dk'], now, ctx.tz)} {jsport.hm(e['air_start'], ctx.tz)}",
                         "gera": jsport.hm(e["gen_at"], ctx.tz), "duracao_min": e["dur"] // 60,
                         "creditos": CR.cost(e["dur"], e["res"]), "status": status})
        return rows

    # ---------- uma volta ----------
    def run_once(self, now: Optional[float] = None) -> dict:
        now = float(now if now is not None else time.time() * 1000)
        acc = CR.CreditAccount.from_dict(self.credits.to_dict()) if self.dry_run else self.credits
        summary = {"gerados": [], "sem_creditos": [], "expirados": [], "spots": [], "erros": [],
                   "dry_run": self.dry_run}
        ctx = self.ctx(now)

        for sp in self.pkg.spots:
            prev = self.state["spots"].get(sp["id"])
            if self._settled(prev, now):
                continue
            if not self.dry_run:
                self._pipeline()  # modelo errado ou ausente: para aqui, antes de gastar
            c = CR.cost(sp["secs"], sp.get("res", "480p"))
            note = f"Spot gerado: {sp['name']}"
            r = acc.spend(c, note, now=int(now))
            if not r.ok:
                if not prev or prev.get("status") != "sem_creditos":  # avisa uma vez, não a cada volta
                    self.say(f"Spot {sp['name']}: {r.text(acc)}")
                if not self.dry_run:
                    self.state["spots"][sp["id"]] = {"status": "sem_creditos", "motivo": r.reason, "ts": int(now)}
                continue
            if self.dry_run:
                self.say(f"[simulação] geraria o spot {sp['name']} ({sp['secs']} s, {c} créditos)")
                summary["spots"].append(sp["id"])
                continue
            try:
                info = self._render(rundown.spot_shots(sp, ctx), os.path.join(self.out, "spots", sp["id"]),
                                    sp.get("res", "480p"), f"Spot {sp['name']}")
            except Exception as e:  # noqa: BLE001 - qualquer falha da geração devolve os créditos
                self.state["spots"][sp["id"]] = self._failed(prev, e, acc, c, note, r.emergency, now)
                summary["erros"].append(sp["id"])
                self.save()
                continue
            self.state["spots"][sp["id"]] = {"status": "pronto", "creditos": c, **info}
            summary["spots"].append(sp["id"])
            self.save()

        for item in self.due(now):
            p, dk, eid = item["program"], item["dk"], item["id"]
            prev = self.state["episodes"].get(eid)
            if item["expired"]:
                if not self.dry_run:
                    self.state["episodes"][eid] = {"status": "expirado", "ts": int(now)}
                summary["expirados"].append(eid)
                continue
            ep = rundown.episode(p, dk, ctx)
            if not self.dry_run:
                self._pipeline()
            c = CR.cost(ep["dur"], ep["res"])
            note = f"IA gerou {p['name']} de {jsport.fmt_day(dk)}"
            r = acc.spend(c, note, now=int(now))
            if not r.ok:
                first = not prev or prev.get("status") != "sem_creditos"
                if first:  # avisa uma vez; as novas tentativas (até a hora de ir ao ar) ficam quietas
                    retry = " Tento de novo até a hora de ir ao ar." if r.reason in ("janela", "saldo", "robo") else ""
                    self.say(f"{p['name']} de {jsport.fmt_day(dk)}: {r.text(acc)} Sem o episódio, entra uma reprise."
                             f"{retry}")
                    summary["sem_creditos"].append(eid)
                if not self.dry_run:
                    self.state["episodes"][eid] = {"status": "sem_creditos", "motivo": r.reason,
                                                   "ts": prev["ts"] if not first else int(now),
                                                   "air_start": ep["air_start"]}
                continue
            shots = rundown.shots(ep, ctx)
            when = f"{jsport.day_label(dk, now, ctx.tz)} {jsport.hm(ep['air_start'], ctx.tz)}"
            if self.dry_run:
                self.say(f"[simulação] geraria {p['name']} — {ep['title']} · {len(ep['parts'])} partes, "
                         f"{len(shots)} planos, {ep['dur'] // 60} min, {c} créditos{' (emergência)' if r.emergency else ''} · "
                         f"exibe {when}")
                summary["gerados"].append(eid)
                continue
            self._warn_if_late(ep, now)
            ep_dir = os.path.join(self.out, eid)
            try:
                info = self._render(shots, ep_dir, ep["res"], f"{p['name']} ({jsport.fmt_day(dk)})", eid)
            except Exception as e:  # noqa: BLE001
                self.state["episodes"][eid] = self._failed(prev, e, acc, c, note, r.emergency, now)
                summary["erros"].append(eid)
                self.save()
                continue
            meta = {"schema": "visionengine.episode/1", **{k: v for k, v in ep.items()}, "shots": shots,
                    "creditos": c, "emergencia": r.emergency, "gerado_em": int(time.time() * 1000), **info}
            _write_json(os.path.join(ep_dir, "episode.json"), meta)
            self.state["episodes"][eid] = {"status": "pronto", "creditos": c, "air_start": ep["air_start"],
                                           "hls": info.get("hls"), "mp4": info.get("mp4")}
            summary["gerados"].append(eid)
            self.save()

        if not self.dry_run:
            self.write_grades(now)
            self.save()
        summary["creditos"] = acc.summary()
        return summary

    def _failed(self, prev: Optional[dict], err: Exception, acc, amount: int, note: str, emergency: bool,
                now: float) -> dict:
        tries = (prev or {}).get("tentativas", 0) + 1 if (prev or {}).get("status") == "erro" else 1
        acc.refund(amount, note, emergency=emergency, now=int(now))
        self.state["current"] = None
        msg = f"{type(err).__name__}: {err}"[:300]
        again = "Tenta de novo na próxima volta." if tries < MAX_TRIES else "Desisti depois de 3 tentativas."
        self.say(f"Falha ao gerar ({msg}). Os {amount} créditos voltaram. {again}")
        return {"status": "erro", "erro": msg, "tentativas": tries, "ts": int(now)}

    def _warn_if_late(self, ep: dict, now: float) -> None:
        spf = self.state.get("sec_per_frame")
        if not spf:
            return
        fps = self._pipeline().fps
        eta = spf * ep["dur"] * fps
        if now + eta * 1000 > ep["air_start"]:
            self.say(f"Atenção: pela velocidade desta GPU, {ep['program_name']} deve ficar pronto "
                     f"{int((now + eta * 1000 - ep['air_start']) / 60000)} min depois do horário. "
                     "Diminua os passos (--steps) ou a duração do programa.")

    def _render(self, shots: List[dict], out_dir: str, res: str, label: str, eid: str = "") -> dict:
        from ..pipeline import RES_SIZES
        pipe = self._pipeline()
        os.makedirs(out_dir, exist_ok=True)
        last = [0.0]

        def on_progress(done: int, total: int) -> None:
            pct = int(100 * done / max(1, total))
            if pct - last[0] >= 5 or done == total:
                last[0] = pct
                self.state["current"] = {"id": eid or label, "pct": pct, "frames_done": done, "frames_total": total,
                                         "ts": int(time.time() * 1000)}
                _write_json(self.state_path, self.state)

        t0 = time.monotonic()
        res_info = pipe.generate_shots(shots, out=os.path.join(out_dir, "video.mp4"), steps=self.steps, cfg=self.cfg,
                                       method=self.method, seed=jsport.fnv1a(out_dir) % (2 ** 31),
                                       out_size=RES_SIZES.get(res), hls=True, hls_dir=out_dir, quiet=self.quiet,
                                       progress_cb=on_progress, label=f"Gerando {label}")
        frames = max(1, res_info["frames"])
        self.state["sec_per_frame"] = round((time.monotonic() - t0) / frames, 4)
        self.state["current"] = None
        rel = lambda x: os.path.relpath(x, self.out).replace(os.sep, "/") if x else None  # noqa: E731
        return {"mp4": rel(res_info["mp4"]), "hls": rel(res_info["hls"]), "thumb": rel(res_info["thumb"]), "frames": frames,
                "segundos": res_info["seconds"], "fps": res_info["fps"], "tamanho": res_info["size"],
                "seed": res_info["seed"]}

    def write_grades(self, now: float) -> List[str]:
        ctx = self.ctx(now)
        today = jsport.key_of_ms(now, ctx.tz)
        paths = []
        for dk in (today, jsport.add_days(today, 1)):
            slots = scheduler.day_slots(ctx, dk, self.generated_ids())
            for s in slots:
                eid = s.get("ep_id")
                st = self.state["episodes"].get(eid or "", {})
                if s["kind"] == "programa" and st.get("status") != "pronto":
                    s["nota"] = {None: "episódio ainda não gerado", "sem_creditos": "sem créditos: reprise no ar",
                                 "erro": "a geração falhou: reprise no ar",
                                 "expirado": "não foi gerado a tempo"}.get(st.get("status"), "episódio ainda não gerado")
                if st.get("hls"):
                    s["hls"] = st["hls"]
            path = os.path.join(self.out, f"grade-{dk}.json")
            _write_json(path, {"schema": "visionengine.grade/1", "channel": self.pkg.channel["id"], "dk": dk,
                               "slots": slots, "spots": {k: v["hls"] for k, v in self.state["spots"].items()
                                                         if v.get("hls")}})
            paths.append(path)
        return paths

    def run_forever(self, interval: float = 60.0) -> None:
        self.say(f"Worker do canal {self.pkg.channel['name']} ligado. Gera cada episódio "
                 f"{self.pkg.lead_min // 60} h antes. Ctrl+C para parar.")
        while True:
            s = self.run_once()
            if s["gerados"] or s["sem_creditos"] or s["erros"]:
                self.say(f"Volta concluída: {len(s['gerados'])} gerado(s), {len(s['sem_creditos'])} sem créditos, "
                         f"{len(s['erros'])} com falha.")
            time.sleep(interval)
