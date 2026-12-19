"""Grade de 24 horas do canal: programas inéditos, reprises, intervalos e vitrine.

Mesma regra do site (B.daySlots em docs/js/brain.js): a grade cobre o dia
inteiro, de 00:00 a 24:00, sem buracos. Onde não há programa entra uma
reprise do que a IA já gerou; sem reprise, a vitrine do canal; buracos
menores que 20 minutos viram intervalo com chamadas.
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from . import jsport
from .rundown import SLOT, Context, ep_id, episode, exists_on, parse_ep_id, start_ms


def _mk_slot(kind: str, start: int, end: int, dk: str, tz, **extra) -> dict:
    d = {"kind": kind, "start": start, "end": end, "dk": dk, "start_ms": jsport.at_min(dk, start, tz),
         "end_ms": jsport.at_min(dk, end, tz), "id": f"{kind}-{dk}-{start}"}
    d.update(extra)
    return d


def reprise_source(ctx: Context, dk: str, generated_ids: Iterable[str]) -> List[dict]:
    """Episódios que a IA já gerou antes do dia dk, do mais novo para o mais velho (até 12)."""
    out = []
    for eid in generated_ids:
        x = parse_ep_id(eid)
        p = x and ctx.program(x["pid"])
        if p and p.get("channelId") == ctx.channel["id"] and p["format"] in SLOT and x["dk"] < dk:
            out.append({"program": p, "ep_id": eid, "dk": x["dk"]})
    # o site ordena com um comparador que inverte a ordem dos empates; aqui fazemos igual
    out = [o for _, o in sorted(enumerate(out), key=lambda io: (io[1]["dk"], io[0]), reverse=True)]
    return out[:12]


def _fill_gap(slots: list, dk: str, a: int, b: int, reps: list, tz) -> None:
    t = a
    while b - t > 0:
        gap = b - t
        if gap >= 20 and reps:
            rep = reps.pop(0)
            reps.append(rep)
            ln = min(rep["program"]["dur"], gap)
            slots.append(_mk_slot("reprise", t, t + ln, dk, tz, program=rep["program"]["id"], ep_id=rep["ep_id"],
                                  title=rep["program"]["name"]))
            t += ln
        elif gap >= 20:
            ln = min(60, gap)
            slots.append(_mk_slot("vitrine", t, t + ln, dk, tz, title="Vitrine do canal"))
            t += ln
        else:
            slots.append(_mk_slot("intervalo", t, b, dk, tz, title="Intervalo e chamadas"))
            t = b


def day_slots(ctx: Context, dk: str, generated_ids: Iterable[str] = ()) -> List[dict]:
    """A grade do dia dk (AAAAMMDD), cobrindo 0 a 1440 minutos."""
    tz = ctx.tz
    progs = [p for p in ctx.programs if exists_on(p, dk, tz)]
    items = sorted(({"s": jsport.hm_to_min(p["start"]), "e": min(1440, jsport.hm_to_min(p["start"]) + p["dur"]), "p": p}
                    for p in progs), key=lambda it: it["s"])
    reps = reprise_source(ctx, dk, list(generated_ids))
    slots: List[dict] = []
    cur = 0
    for it in items:
        s = max(it["s"], cur)
        if s >= it["e"]:
            continue
        if s > cur:
            _fill_gap(slots, dk, cur, s, reps, tz)
        slots.append(_mk_slot("programa", s, it["e"], dk, tz, program=it["p"]["id"], ep_id=ep_id(it["p"]["id"], dk),
                              title=it["p"]["name"], cut=s - it["s"]))
        cur = it["e"]
    if cur < 1440:
        _fill_gap(slots, dk, cur, 1440, reps, tz)
    return slots


def slot_at(ctx: Context, ms: float, generated_ids: Iterable[str] = ()) -> Optional[dict]:
    d = jsport.ms_to_local(ms, ctx.tz)
    minute = d.hour * 60 + d.minute + d.second / 60
    return next((s for s in day_slots(ctx, jsport.date_key(d), generated_ids) if s["start"] <= minute < s["end"]), None)


def episodes_between(ctx: Context, from_ms: float, to_ms: float) -> List[dict]:
    """Episódios inéditos que começam entre from_ms e to_ms, em ordem de exibição."""
    tz = ctx.tz
    first = jsport.add_days(jsport.key_of_ms(from_ms, tz), -1)
    last = jsport.key_of_ms(to_ms, tz)
    out = []
    for p in ctx.programs:
        for dk in jsport.days_between(first, last):
            if not exists_on(p, dk, tz):
                continue
            st = start_ms(p, dk, tz)
            if from_ms <= st < to_ms:
                out.append(episode(p, dk, ctx))
    return sorted(out, key=lambda e: e["air_start"])


def coverage_ok(slots: List[dict]) -> bool:
    """Confere que a grade cobre o dia inteiro, sem buracos nem sobreposição."""
    t = 0
    for s in slots:
        if s["start"] != t or s["end"] <= s["start"]:
            return False
        t = s["end"]
    return t == 1440


def format_grade(slots: List[dict]) -> str:
    names = {"programa": "INÉDITO ", "reprise": "REPRISE ", "vitrine": "VITRINE ", "intervalo": "INTERVALO"}
    lines = []
    for s in slots:
        lines.append(f"{s['start'] // 60:02d}:{s['start'] % 60:02d}–{(s['end'] // 60) % 24:02d}:{s['end'] % 60:02d}  "
                     f"{names.get(s['kind'], s['kind']):9s}  {s.get('title', '')}")
    return "\n".join(lines)
