"""Funções idênticas às do site (docs/js/core.js), para o motor e o VisionPlay
montarem exatamente os mesmos episódios e a mesma grade.

- fnv1a / mulberry32: o mesmo aleatório determinístico do JavaScript;
- js_round: Math.round do JavaScript (o round do Python arredonda diferente);
- datas no fuso do canal, com dia da semana no padrão JS (0 = domingo).
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, tzinfo
from typing import Callable, List, Optional, Sequence

M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    """Math.imul: multiplicação de 32 bits com sinal."""
    r = ((a & M32) * (b & M32)) & M32
    return r - 0x100000000 if r & 0x80000000 else r


def _i32(x: int) -> int:
    x &= M32
    return x - 0x100000000 if x & 0x80000000 else x


def fnv1a(s: str) -> int:
    """hashStr do site: FNV-1a 32 bits sobre as unidades UTF-16 (charCodeAt)."""
    h = 0x811C9DC5
    data = s.encode("utf-16-le")
    for i in range(0, len(data), 2):
        h ^= data[i] | (data[i + 1] << 8)
        h = _imul(h, 0x01000193)
    return h & M32


def mulberry32(seed) -> Callable[[], float]:
    """rng do site: devolve uma função que gera números em [0, 1)."""
    a = (seed if isinstance(seed, int) else fnv1a(str(seed))) & M32
    state = [_i32(a)]

    def r() -> float:
        state[0] = _i32(state[0] + 0x6D2B79F5)
        a_ = state[0]
        t = _imul(a_ ^ ((a_ & M32) >> 15), 1 | a_)
        t = _i32(_i32(t + _imul(t ^ ((t & M32) >> 7), 61 | t)) ^ t)
        return ((t ^ ((t & M32) >> 14)) & M32) / 4294967296

    return r


def pick(r: Callable[[], float], arr: Sequence):
    return arr[math.floor(r() * len(arr)) % len(arr)]


def shuffle(r: Callable[[], float], arr: Sequence) -> list:
    a = list(arr)
    for i in range(len(a) - 1, 0, -1):
        j = math.floor(r() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


def clamp(x, a, b):
    return max(a, min(b, x))


# ---------- datas (horário local do canal) ----------
WEEK = ["Dom", "Seg", "Ter", "Qua", "Qui", "Sex", "Sáb"]
MONTHS = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def get_tz(name: Optional[str]) -> Optional[tzinfo]:
    """Fuso do canal (ex.: America/Sao_Paulo). None = horário local desta máquina."""
    if not name:
        return None
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # sem base de fusos (Windows sem tzdata): usa o horário local
        return None


def key_to_date(k: str) -> date:
    return date(int(k[:4]), int(k[4:6]), int(k[6:8]))


def date_key(d) -> str:
    return f"{d.year:04d}{d.month:02d}{d.day:02d}"


def add_days(k: str, n: int) -> str:
    return date_key(key_to_date(k) + timedelta(days=n))


def weekday_of(k: str) -> int:
    """0 = domingo ... 6 = sábado (como Date.getDay())."""
    return (key_to_date(k).weekday() + 1) % 7


def hm_to_min(s: str) -> int:
    parts = str(s).split(":")
    try:
        h = int(parts[0]) if parts[0] else 0
        m = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    except ValueError:
        return 0
    return h * 60 + m


def at_min(k: str, minutes: float, tz: Optional[tzinfo]) -> int:
    """Milissegundos (época Unix) do minuto `minutes` do dia k, no fuso do canal.

    Igual a new Date(ano, mês, dia, 0, minutos) do JavaScript: soma no relógio local.
    """
    d = key_to_date(k)
    naive = datetime(d.year, d.month, d.day) + timedelta(minutes=minutes)
    if tz is None:
        return int(round(naive.astimezone().timestamp() * 1000))
    return int(round(naive.replace(tzinfo=tz).timestamp() * 1000))


def ms_to_local(ms: float, tz: Optional[tzinfo]) -> datetime:
    dt = datetime.fromtimestamp(ms / 1000, tz=tz) if tz else datetime.fromtimestamp(ms / 1000)
    return dt


def key_of_ms(ms: float, tz: Optional[tzinfo]) -> str:
    return date_key(ms_to_local(ms, tz))


def fmt_day(k: str) -> str:
    d = key_to_date(k)
    return f"{d.day:02d}/{d.month:02d}"


def day_label(k: str, now_ms: float, tz: Optional[tzinfo]) -> str:
    today = key_of_ms(now_ms, tz)
    if k == today:
        return "Hoje"
    if k == add_days(today, -1):
        return "Ontem"
    if k == add_days(today, 1):
        return "Amanhã"
    d = key_to_date(k)
    return f"{WEEK[weekday_of(k)]}, {d.day} {MONTHS[d.month - 1]}"


def hm(ms: float, tz: Optional[tzinfo]) -> str:
    d = ms_to_local(ms, tz)
    return f"{d.hour:02d}:{d.minute:02d}"


def days_between(k_from: str, k_to: str) -> List[str]:
    out, k = [], k_from
    while k <= k_to:
        out.append(k)
        k = add_days(k, 1)
    return out
