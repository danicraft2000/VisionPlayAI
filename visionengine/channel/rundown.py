"""Espelho de cada episódio (matérias, blocos, capítulos, quadros) e o roteiro
que a IA segue, plano por plano.

É a mesma lógica do site (docs/js/brain.js), com o mesmo aleatório: a mesma
data gera o mesmo episódio no VisionPlay e no motor. O acervo de pautas vem de
acervo.json, copiado do site por scripts/sync_acervo.js.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional

from . import jsport
from .jsport import clamp, js_round, mulberry32, pick, shuffle

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "acervo.json"), encoding="utf-8") as _f:
    ACERVO = json.load(_f)
NEWS, NOTES, REPORTERS, GUESTS = ACERVO["NEWS"], ACERVO["NOTES"], ACERVO["REPORTERS"], ACERVO["GUESTS"]
CITIES, TEAMS, ADS = ACERVO["CITIES"], ACERVO["TEAMS"], ACERVO["ADS"]
DOC_SERIES, DOC_GENERIC, DOC_PARTS = ACERVO["DOC_SERIES"], ACERVO["DOC_GENERIC"], ACERVO["DOC_PARTS"]
QUADROS, COZINHA, QUIZ = ACERVO["QUADROS"], ACERVO["COZINHA"], ACERVO["QUIZ"]
TOPIC_WORDS = [(re.compile(src, re.I), v) for src, v in ACERVO["TOPIC_WORDS"]]

SLOT = {"telejornal", "esportes", "documentario", "entretenimento"}
PARTS = {"materia", "entrevista", "capitulo", "quadro", "jogo", "destaques", "analise", "tabela", "tempo", "nota"}
DEFAULT_CREATED = date(2026, 9, 1)


@dataclass
class Context:
    """O que o espelho precisa saber do canal (o mesmo que VP.data no site)."""
    channel: dict
    programs: List[dict]           # programas de grade do canal, na ordem do site
    spots: List[dict] = field(default_factory=list)
    tz: object = None
    lead_min: int = 120
    now_ms: Optional[float] = None  # para o texto "Hoje, 20h" das chamadas

    @classmethod
    def from_package(cls, pkg, now_ms: Optional[float] = None) -> "Context":
        return cls(pkg.channel, pkg.programs, pkg.spots, pkg.tz, pkg.lead_min, now_ms)

    def program(self, pid: str) -> Optional[dict]:
        return next((p for p in self.programs + self.spots if p["id"] == pid), None)

    def now(self) -> float:
        if self.now_ms is not None:
            return self.now_ms
        import time
        return time.time() * 1000


# ---------- datas dos episódios ----------
def ep_id(pid: str, dk: str) -> str:
    return f"ep-{pid}-{dk}"


def parse_ep_id(eid: str):
    m = re.match(r"^ep-(.+)-(\d{8})$", eid or "")
    return {"pid": m.group(1), "dk": m.group(2)} if m else None


def start_ms(p: dict, dk: str, tz) -> int:
    return jsport.at_min(dk, jsport.hm_to_min(p["start"]), tz)


def exists_on(p: dict, dk: str, tz) -> bool:
    return jsport.weekday_of(dk) in p["days"] and not (p.get("createdAt") and start_ms(p, dk, tz) < p["createdAt"])


def ep_number(p: dict, dk: str, tz) -> int:
    d0 = jsport.ms_to_local(p["createdAt"], tz).date() if p.get("createdAt") else DEFAULT_CREATED
    days = (jsport.key_to_date(dk) - d0).days
    if days < 0:
        return 1
    total = days + 1
    full, extra = total // 7, total % 7
    n = full * len(p["days"])
    wd0 = (d0.weekday() + 1) % 7
    for i in range(extra):
        if (wd0 + i) % 7 in p["days"]:
            n += 1
    return max(1, n)


def next_airing(p: dict, ms: float, tz) -> Optional[dict]:
    k0 = jsport.key_of_ms(ms, tz)
    for i in range(9):
        dk = jsport.add_days(k0, i)
        if not exists_on(p, dk, tz):
            continue
        st = start_ms(p, dk, tz)
        if st > ms:
            return {"dk": dk, "ms": st}
    return None


def when_text(ms: float, now: float, tz) -> str:
    d = jsport.ms_to_local(ms, tz)
    h = f"{d.hour}h{d.minute:02d}" if d.minute else f"{d.hour}h"
    return f"{jsport.day_label(jsport.date_key(d), now, tz)}, {h}"


# ---------- cores (inkFor do site) ----------
def _hex_to_rgb(hexs: str):
    h = str(hexs).replace("#", "")
    if len(h) == 3:
        h = "".join(c + c for c in h)
    m = re.match(r"^[0-9a-fA-F]+", h)
    n = int(m.group(0), 16) if m else 0
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255]


def ink_for(hexs: str) -> str:
    def lin(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(v) for v in _hex_to_rgb(hexs))
    return "#06141a" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.3 else "#ffffff"


# ---------- montagem de segmentos ----------
def S(type_: str, title: str, dur: float, **extra) -> dict:
    d = {"type": type_, "title": title, "dur": dur}
    d.update(extra)
    return d


def _index_of(segs: list, item: dict) -> int:
    return next(i for i, s in enumerate(segs) if s is item)


def distribute(segs: List[dict], total: int) -> List[dict]:
    """Reparte a duração entre os segmentos flexíveis e fecha a soma exatamente em `total`."""
    MIN = 45

    def fixed_sum():
        return sum(s["dur"] for s in segs if not s.get("flex"))

    flex = [s for s in segs if s.get("flex")]
    rest = total - fixed_sum()
    while rest < MIN * max(1, len(flex)):
        opt = next((i for i, s in enumerate(segs) if s.get("optional")), -1)
        if opt >= 0:
            segs.pop(opt)
            rest = total - fixed_sum()
            continue
        if len(flex) > 1:
            f = flex.pop()
            segs.pop(_index_of(segs, f))
            continue
        break
    W = sum(s["flex"] for s in flex) or 1
    acc = 0
    for i, s in enumerate(flex):
        s["dur"] = max(10, rest - acc) if i == len(flex) - 1 else max(MIN, js_round(rest * s["flex"] / W))
        acc += s["dur"]
    for s in segs:
        s.pop("flex", None)
        s.pop("optional", None)
    tot = sum(s["dur"] for s in segs)
    if tot != total:
        k = total / tot
        for s in segs:
            s["dur"] = max(3, math.floor(s["dur"] * k))
        tot = sum(s["dur"] for s in segs)
        big = segs[0]
        for s in segs:
            if s["dur"] > big["dur"]:
                big = s
        big["dur"] += total - tot
    t = 0
    for s in segs:
        s["start"] = t
        t += s["dur"]
    return segs


def promo_spot(p: Optional[dict], ch: dict, dur: float, ctx: Context, mine: int = 0) -> Optional[dict]:
    if not p:
        return None
    now = ctx.now()
    nx = next_airing(p, now, ctx.tz)
    return {"kind": "promo", "program": p["name"], "format": p["format"],
            "when": when_text(nx["ms"], now, ctx.tz) if nx else "", "color": ch["color"], "dur": dur,
            "mine": 1 if mine else 0}


def spot_list(r: Callable, ch: dict, length: float, ctx: Context) -> List[dict]:
    """Comerciais e chamadas de um intervalo."""
    mine = ctx.spots
    progs = ctx.programs
    spots: List[dict] = []
    t, guard = 0, 0
    while t < length:
        guard += 1
        if guard > 400:
            break
        x = r()
        if mine and x < 0.45:
            p = pick(r, mine)
            if p["format"] == "comercial":
                color = p.get("color") or "#20323a"
                sp = {"kind": "ad", "brand": p.get("brand") or p["name"], "line": p.get("line") or "", "color": color,
                      "ink": ink_for(color), "shape": p.get("shape") or "box", "dur": p.get("secs") or 30, "mine": 1}
            else:
                sp = promo_spot(ctx.program(p.get("target", "")) or (progs[0] if progs else None), ch,
                                p.get("secs") or 20, ctx, 1)
        elif progs and x < 0.7:
            sp = promo_spot(pick(r, progs), ch, 20, ctx)
        else:
            sp = dict({"kind": "ad", "dur": 30}, **pick(r, ADS))
        if not sp:
            sp = dict({"kind": "ad", "dur": 30}, **pick(r, ADS))
        sp = dict(sp, dur=min(sp["dur"], length - t), at=t)
        spots.append(sp)
        t += sp["dur"]
    return spots


def intervalo(r: Callable, ch: dict, dur: float, ctx: Context) -> dict:
    return S("intervalo", "Intervalo comercial", dur, spots=spot_list(r, ch, dur, ctx))


# ---------- espelhos por formato ----------
def news_pool(r: Callable, p: dict) -> list:
    want = []
    txt = f"{p.get('topics') or ''} {p.get('instructions') or ''}"
    for rx, v in TOPIC_WORDS:
        if rx.search(txt):
            want.append(v)
    pool = shuffle(r, NEWS)
    if not want:
        return pool
    return [n for n in pool if n[1] in want] + [n for n in pool if n[1] not in want]


def news_rundown(r, p, ch, total, dk, n, ctx):
    topics = news_pool(r, p)
    blocks = 3 if total >= 2400 else 2 if total >= 1200 else 1
    segs = [S("vinheta", "Abertura", 12), S("escalada", "Escalada", 45, heads=[x[0] for x in topics[:3]])]
    ti = 0
    for b in range(blocks):
        k = clamp(math.floor(total / 240), 1, 4) if blocks == 1 else 3
        for _ in range(k):
            t, v = topics[ti % len(topics)]
            ti += 1
            reporter = pick(r, REPORTERS)
            segs.append(S("materia", t, 0, variant=v, reporter=reporter, flex=1 + r()))
        if b == 0 and r() < 0.75:
            segs.append(S("nota", pick(r, NOTES), 35, optional=1))
        if b == 1 and total >= 1800:
            g = pick(r, GUESTS)
            segs.append(S("entrevista", "Entrevista: " + g, 0, guest=g, flex=1.7))
        if b == blocks - 1:
            cities = []
            for c in shuffle(r, CITIES)[:4]:
                temp = 18 + math.floor(r() * 16)
                cities.append([c, temp, pick(r, ["sol", "nuvem", "chuva", "sol"])])
            segs.append(S("tempo", "Previsão do tempo", 75, optional=1, cities=cities))
        if b < blocks - 1:
            segs.append(intervalo(r, ch, 120, ctx))
    segs.append(S("encerramento", "Encerramento", 30))
    mats = [s for s in segs if s["type"] == "materia"]
    summary = f"Nesta edição: {'; '.join(m['title'].lower() for m in mats[:2])}{' e mais' if len(mats) > 2 else ''}."
    return {"segs": distribute(segs, total), "title": f"Edição de {jsport.fmt_day(dk)}", "summary": summary}


def make_match(r, A, Bt, live=False):
    ga = math.floor(r() * 3.3)
    gb = math.floor(r() * 2.8)
    ev = []
    for _ in range(ga):
        ev.append({"min": 3 + math.floor(r() * 86), "side": 0})
    for _ in range(gb):
        ev.append({"min": 3 + math.floor(r() * 86), "side": 1})
    ev.sort(key=lambda e: e["min"])
    return {"a": A, "b": Bt, "ga": ga, "gb": gb, "ev": ev, "live": bool(live)}


def table(r, dk):
    rnd = 10 + (jsport.key_to_date(dk).day % 9)
    rows = []
    for t in shuffle(r, TEAMS):
        pts = math.floor(rnd * (0.6 + r() * 1.6))
        sg = math.floor(r() * 21) - 8
        rows.append({"t": t, "j": rnd, "pts": pts, "sg": sg})
    return sorted(rows, key=lambda x: (-x["pts"], -x["sg"]))


def sports_rundown(r, p, ch, total, dk, n, ctx):
    teams = shuffle(r, TEAMS)
    matches = [make_match(r, teams[i], teams[i + 1]) for i in range(0, len(teams) - 1, 2)]
    live = bool(re.search("ao vivo", p["name"], re.I)) or total >= 5400
    segs = [S("vinheta", "Abertura", 10)]
    if live:
        m = make_match(r, matches[0]["a"], matches[0]["b"], True)
        segs.append(S("destaques", "Pré-jogo e escalações", 0, matches=matches[1:], flex=0.5))
        segs.append(S("jogo", f"Primeiro tempo: {m['a'][1]} x {m['b'][1]}", 0, match=m, half=0, flex=2.2))
        segs.append(intervalo(r, ch, 180, ctx))
        segs.append(S("jogo", f"Segundo tempo: {m['a'][1]} x {m['b'][1]}", 0, match=m, half=1, flex=2.2))
        segs.append(S("entrevista", "Entrevistas na saída do campo", 0, guest=f"Técnico do {m['a'][0]}", flex=0.5))
    else:
        segs.append(S("destaques", "Gols da rodada", 0, matches=matches, flex=1.4))
        segs.append(S("jogo", f"Melhores momentos: {matches[0]['a'][1]} x {matches[0]['b'][1]}", 0, match=matches[0],
                      half=-1, flex=1.3))
        segs.append(S("analise", "Análise tática", 0, flex=1))
        if total >= 1500:
            segs.append(intervalo(r, ch, 120, ctx))
        guest = f"Técnico do {pick(r, teams)[0]}"
        segs.append(S("entrevista", "Coletiva", 0, guest=guest, flex=0.8, optional=1))
    segs.append(S("tabela", "Classificação", 50, table=table(r, dk), optional=1))
    segs.append(S("encerramento", "Encerramento", 20))
    a, b = matches[0]["a"][0], matches[0]["b"][0]
    return {"segs": distribute(segs, total),
            "title": f"Jogo: {a} x {b}" if live else f"Edição de {jsport.fmt_day(dk)}",
            "summary": (f"{a} e {b} lance a lance, com pré-jogo e entrevistas." if live
                        else f"Gols da rodada, melhores momentos de {a} x {b} e a tabela atualizada.")}


def theme_of(p: dict) -> str:
    if p.get("theme"):
        return p["theme"]
    t = f"{p['name']} {p.get('desc') or ''}"
    if re.search("mar|oceano|rio|praia|água", t, re.I):
        return "ocean"
    if re.search("cidade|metr|urban|ci[eê]ncia", t, re.I):
        return "city"
    return "land"


def doc_rundown(r, p, ch, total, dk, n, ctx):
    theme = theme_of(p)
    series = DOC_SERIES.get(p["id"]) or DOC_GENERIC[theme]
    chapter = series[(n - 1) % len(series)]
    parts = DOC_PARTS[theme]
    k = clamp(js_round(total / 720), 2, 5)
    segs = [S("vinheta", "Abertura", 15, theme=theme)]
    for i in range(k):
        segs.append(S("capitulo", f"Parte {i + 1}: {parts[i % len(parts)]}", 0, theme=theme, idx=i, chapter=chapter,
                      flex=1))
        if total >= 2400 and i == math.floor(k / 2) - 1:
            segs.append(intervalo(r, ch, 90, ctx))
    segs.append(S("creditos", "Créditos", 30, theme=theme))
    return {"segs": distribute(segs, total), "title": f"Capítulo {n}: {chapter}",
            "summary": f"{chapter}. Narração de {ch.get('presenter') or 'IA do canal'}, em {k} partes."}


def ent_rundown(r, p, ch, total, dk, n, ctx):
    if re.search("cozinha|receita|chef", p["name"], re.I):
        pool = COZINHA
    elif re.search("quiz", p["name"], re.I):
        pool = QUIZ
    else:
        pool = shuffle(r, QUADROS)
    k = clamp(js_round(total / 600), 2, 5)
    segs = [S("vinheta", "Abertura", 12),
            S("quadro", f"Abertura com {ch.get('presenter') or 'a apresentadora'}", 40, variant="plateia")]
    for i in range(k):
        t, v = pool[i % len(pool)]
        segs.append(S("quadro", t, 0, variant=v, flex=1))
        if total >= 1800 and i % 2 == 1 and i < k - 1:
            segs.append(intervalo(r, ch, 120, ctx))
    segs.append(S("encerramento", "Final do programa", 30))
    q = [s for s in segs if s["type"] == "quadro"][1:]
    title = f"Rodada {n}" if re.search("quiz", p["name"], re.I) else f"Programa de {jsport.fmt_day(dk)}"
    return {"segs": distribute(segs, total), "title": title,
            "summary": f"Hoje: {', '.join(x['title'].lower() for x in q)}."}


RUNDOWN = {"telejornal": news_rundown, "esportes": sports_rundown, "documentario": doc_rundown,
           "entretenimento": ent_rundown}


def episode(p: dict, dk: str, ctx: Context) -> dict:
    """O episódio do programa p no dia dk (AAAAMMDD), igual ao do site."""
    ch = ctx.channel
    air = start_ms(p, dk, ctx.tz)
    n = ep_number(p, dk, ctx.tz)
    r = mulberry32(f"{p['id']}|{dk}|{p.get('v') or 0}")
    built = RUNDOWN.get(p["format"], news_rundown)(r, p, ch, p["dur"] * 60, dk, n, ctx)
    return {"id": ep_id(p["id"], dk), "program": p["id"], "program_name": p["name"], "format": p["format"],
            "channel": ch["id"], "dk": dk, "n": n, "air_start": air, "air_end": air + p["dur"] * 60000,
            "gen_at": air - ctx.lead_min * 60000, "dur": p["dur"] * 60, "res": p.get("res", "480p"),
            "segs": built["segs"], "title": built["title"], "summary": built["summary"],
            "parts": [s for s in built["segs"] if s["type"] in PARTS]}


# ---------- roteiro para a IA: um plano por segmento (e por spot no intervalo) ----------
WEATHER = {"sol": "sol", "nuvem": "nublado", "chuva": "chuva"}
VARIANT = {"rain": "ruas alagadas e chuva", "traffic": "trânsito e ônibus na avenida", "tech": "feira de tecnologia",
           "market": "feira e mercado com preços", "school": "escola e alunos", "health": "hospital e posto de saúde",
           "city": "ruas e obras da cidade", "culture": "teatro e festival", "weather": "céu e termômetro de rua",
           "nature": "praia, rio e mata", "plateia": "plateia animada", "musical": "palco com banda e luzes",
           "sofa": "entrevista no sofá do estúdio", "cozinha": "bancada de cozinha com ingredientes",
           "quiz": "painel de perguntas com placar"}
THEME = {"land": "serras, campos e florestas", "ocean": "mar, rios e recifes", "city": "cidade, ruas e prédios"}
SHAPE = {"cup": "copo de café", "can": "lata", "shoe": "tênis", "box": "caixa de pizza", "glasses": "óculos",
         "card": "cartão", "bag": "sacola", "phones": "fone de ouvido"}


def _style(ctx: Context, prog: dict) -> str:
    ch = ctx.channel
    bits = [f"canal {ch['name']}"]
    if ch.get("tone"):
        bits.append(f"tom {ch['tone'].lower()}")
    if ch.get("pace"):
        bits.append(f"ritmo {ch['pace'].lower()}")
    if prog.get("instructions"):
        bits.append(prog["instructions"][:90])
    if ch.get("instructions"):
        bits.append(ch["instructions"][:90])
    return "; ".join(bits)


def _seg_prompt(seg: dict, ep: dict, prog: dict, ctx: Context) -> str:
    ch, t = ctx.channel, seg["type"]
    pres = ch.get("presenter") or "apresentadora virtual"
    g = prog["format"]
    if t == "vinheta":
        return f"{g}: vinheta de abertura do programa {prog['name']}, logotipo do canal na cor {ch['color']}, grafismos rápidos"
    if t == "escalada":
        return f"telejornal: {pres} na bancada do estúdio lendo as manchetes: " + "; ".join(seg.get("heads", []))
    if t == "materia":
        return (f"telejornal: reportagem '{seg['title']}', repórter {seg.get('reporter', '')} na rua, "
                f"imagens de {VARIANT.get(seg.get('variant'), 'apoio')}")
    if t == "nota":
        return f"telejornal: nota coberta '{seg['title']}', {pres} no estúdio com tela ao fundo"
    if t == "entrevista":
        return f"{g}: entrevista no estúdio com {seg.get('guest', 'convidado')}, dois planos alternados"
    if t == "tempo":
        cities = ", ".join(f"{c} {temp} graus {WEATHER.get(w, w)}" for c, temp, w in seg.get("cities", []))
        return f"telejornal: previsão do tempo com mapa e temperaturas: {cities}"
    if t == "encerramento":
        return f"{g}: encerramento, {pres} se despede, logotipo do programa {prog['name']}"
    if t == "destaques":
        ms = seg.get("matches", [])
        jogos = "; ".join(f"{m['a'][0]} {m['ga']} x {m['gb']} {m['b'][0]}" for m in ms[:4])
        return f"esportes: gols da rodada, lances rápidos: {jogos}"
    if t == "jogo":
        m = seg["match"]
        fase = {0: "primeiro tempo", 1: "segundo tempo"}.get(seg.get("half"), "melhores momentos")
        return f"esportes: futebol {m['a'][0]} x {m['b'][0]}, {fase}, câmera aberta do estádio, placar na tela"
    if t == "analise":
        return "esportes: análise tática com prancheta, setas e jogadores em campo"
    if t == "tabela":
        return "esportes: tabela de classificação do campeonato na tela, times e pontos"
    if t == "capitulo":
        return (f"documentário: {seg.get('chapter', '')}, {seg['title']}, imagens de "
                f"{THEME.get(seg.get('theme'), 'natureza')}, câmera calma, narração de {pres}")
    if t == "creditos":
        return f"documentário: créditos finais sobre imagens de {THEME.get(seg.get('theme'), 'natureza')}"
    if t == "quadro":
        return f"entretenimento: {seg['title']}, {VARIANT.get(seg.get('variant'), 'auditório')}, {pres} no palco"
    return f"{g}: {seg['title']}"


def _spot_prompt(sp: dict) -> tuple:
    if sp["kind"] == "promo":
        return "chamada", f"chamada: não perca {sp['program']}, {sp.get('when') or 'em breve'}, faixas e título na tela"
    shape = SHAPE.get(sp.get("shape"), "produto")
    return "comercial", f"comercial de {sp.get('brand', '')}: {sp.get('line', '')}, {shape} girando sobre fundo {sp.get('color', '')}"


def shots(ep: dict, ctx: Context) -> List[dict]:
    """Planos que a IA gera para o episódio. Cada plano começa com corte seco."""
    prog = ctx.program(ep["program"]) or {"name": ep["program_name"], "format": ep["format"], "instructions": ""}
    style = _style(ctx, prog)
    out = []
    for i, seg in enumerate(ep["segs"]):
        if seg["type"] == "intervalo":
            for sp in seg.get("spots", []):
                genre, prompt = _spot_prompt(sp)
                out.append({"seg": i, "type": f"spot-{sp['kind']}", "title": sp.get("brand") or sp.get("program", ""),
                            "genre": genre, "prompt": prompt, "start": seg["start"] + sp["at"], "seconds": sp["dur"],
                            "cut": True})
            continue
        out.append({"seg": i, "type": seg["type"], "title": seg["title"], "genre": prog["format"],
                    "prompt": f"{_seg_prompt(seg, ep, prog, ctx)} | {style}", "start": seg["start"],
                    "seconds": seg["dur"], "cut": True})
    return out


def spot_shots(spot: dict, ctx: Context) -> List[dict]:
    """Planos de um spot do canal (comercial ou chamada), gerado uma vez e reprisado nos intervalos."""
    if spot["format"] == "comercial":
        sp = {"kind": "ad", "brand": spot.get("brand") or spot["name"], "line": spot.get("line", ""),
              "color": spot.get("color") or "#20323a", "shape": spot.get("shape") or "box"}
    else:
        target = ctx.program(spot.get("target", "")) or (ctx.programs[0] if ctx.programs else None)
        sp = promo_spot(target, ctx.channel, spot["secs"], ctx, 1) or {"kind": "promo", "program": spot["name"]}
    genre, prompt = _spot_prompt(sp)
    return [{"seg": 0, "type": f"spot-{sp['kind']}", "title": spot["name"], "genre": genre,
             "prompt": f"{prompt} | {_style(ctx, {'instructions': ''})}", "start": 0, "seconds": spot["secs"],
             "cut": True}]
