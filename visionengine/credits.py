"""Créditos de IA: planos, janela de uso, emergência semanal e registro à prova de alteração.

Mesma regra do site (Cr em docs/js/app.js), com os valores de configs/plans.yaml:
  - 1 crédito = 10 s de vídeo em 480p; 720p custa o dobro;
  - Free renova por mês; Plus, Pro e Studio por semana;
  - cada janela de uso (5 a 10 h) tem um teto: uma porcentagem dos créditos;
  - créditos de emergência por semana, quando o saldo ou a janela acabam;
  - cada movimento entra num registro encadeado por SHA-256; se alguém
    mexer no arquivo, os créditos congelam.
Pagamentos estão desligados no Beta.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

import yaml

from .config import CONFIGS

HOUR = 3600 * 1000
DAY = 24 * HOUR


def _load(name: str) -> dict:
    with open(os.path.join(CONFIGS, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


PLANS_CFG = _load("plans.yaml")
FRAUD_CFG = _load("fraud.yaml")
PLANS = PLANS_CFG["plans"]
PLAN_ORDER = ["free", "plus", "pro", "studio"]


def cost(seconds: float, res: str = "480p") -> int:
    c = PLANS_CFG["cost"]
    return math.ceil(seconds / c["seconds_per_credit"]) * int(c["resolution_multiplier"].get(res, 1))


def window_cap(plan: dict) -> int:
    return math.ceil(plan["credits"] * plan["window_pct"] / 100)


def now_ms() -> int:
    return int(time.time() * 1000)


def week_key(ms: int) -> str:
    """Segunda-feira da semana (horário local), como AAAAMMDD."""
    d = datetime.fromtimestamp(ms / 1000)
    monday = d.date() - timedelta(days=d.weekday())
    return f"{monday.year:04d}{monday.month:02d}{monday.day:02d}"


def _add_month(ms: int) -> int:
    """Como Date.setMonth(+1) do JavaScript: 31/01 + 1 mês vira 03/03 (ou 02/03)."""
    d = datetime.fromtimestamp(ms / 1000)
    y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    first = d.replace(year=y, month=m, day=1)
    return int((first + timedelta(days=d.day - 1)).timestamp() * 1000)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SpendResult:
    ok: bool
    reason: str = ""          # saldo | janela | teto | frozen | robo
    emergency: bool = False

    def text(self, acc: "CreditAccount") -> str:
        if self.ok:
            return "ok (emergência)" if self.emergency else "ok"
        return reason_text(self.reason, acc)


def reason_text(reason: str, acc: "CreditAccount") -> str:
    if reason == "frozen":
        return "Créditos congelados: o registro de uso foi alterado."
    if reason == "janela":
        reset = datetime.fromtimestamp(acc.window_reset() / 1000).strftime("%H:%M")
        return f"A janela de uso encheu. Ela renova às {reset}."
    if reason == "robo":
        return "Gasto rápido demais, parece um robô. Espere um minuto."
    if reason == "teto":
        return f"O episódio custa mais que o teto da janela do plano {acc.plan['name']} ({acc.cap()} créditos)."
    return "Créditos insuficientes neste período."


class CreditAccount:
    """Conta de créditos de um canal, salva em JSON (ex.: out/<canal>/credits.json)."""

    def __init__(self, plan: str = "free", device_id: str = "motor", now: Optional[int] = None,
                 auto_emergency: bool = True):
        if plan not in PLANS:
            raise ValueError(f"plano desconhecido: {plan} (use {', '.join(PLAN_ORDER)})")
        now = now_ms() if now is None else now
        p = PLANS[plan]
        self.plan_id = plan
        self.device_id = device_id
        self.auto_emergency = auto_emergency
        self.balance = p["credits"]
        self.period_start = now
        self.win = {"start": 0, "used": 0}
        self.em = {"week": week_key(now), "used": 0}
        self.ledger: List[dict] = []
        self.frozen = False
        self.sim_at = 0
        self._spent_minute: List[tuple] = []
        self._ledger("grant", p["credits"], f"Créditos do plano {p['name']}", now)

    # ---------- plano ----------
    @property
    def plan(self) -> dict:
        return PLANS[self.plan_id]

    def cap(self) -> int:
        return window_cap(self.plan)

    def _add_period(self, ms: int) -> int:
        return _add_month(ms) if self.plan["period"] == "month" else ms + 7 * DAY

    def next_renew(self) -> int:
        return self._add_period(self.period_start)

    def window_pct(self) -> int:
        return min(100, round(100 * self.win["used"] / self.cap()))

    def window_reset(self) -> int:
        return self.win["start"] + self.plan["window_hours"] * HOUR if self.win["start"] else 0

    def emergency_left(self) -> int:
        return max(0, self.plan["emergency_week"] - self.em["used"])

    # ---------- registro encadeado ----------
    def _ledger(self, kind: str, amount: int, note: str, ts: Optional[int] = None) -> dict:
        prev = self.ledger[-1]["hash"] if self.ledger else f"genesis:{self.device_id}"
        e = {"ts": int(ts if ts is not None else now_ms()), "kind": kind, "amount": int(amount), "bal": int(self.balance),
             "note": str(note)[:140], "prev": prev}
        e["hash"] = sha256_hex("|".join([e["prev"], str(e["ts"]), e["kind"], str(e["amount"]), str(e["bal"]), e["note"]]))
        self.ledger.append(e)
        return e

    def verify(self) -> bool:
        """Confere a corrente de hashes e se o saldo bate com o último movimento."""
        for i, e in enumerate(self.ledger):
            if i > 0 and e["prev"] != self.ledger[i - 1]["hash"]:
                return False
            if i == 0 and e["prev"] != f"genesis:{self.device_id}":
                return False
            h = sha256_hex("|".join([e["prev"], str(e["ts"]), e["kind"], str(e["amount"]), str(e["bal"]), e["note"]]))
            if h != e["hash"]:
                return False
        return not self.ledger or self.ledger[-1]["bal"] == self.balance

    # ---------- renovação e gasto ----------
    def refresh(self, now: Optional[int] = None) -> bool:
        now = now_ms() if now is None else now
        changed = False
        if now >= self.next_renew():
            ps, guard = self.period_start, 0
            while self._add_period(ps) <= now and guard < 400:
                ps = self._add_period(ps)
                guard += 1
            self.period_start = ps
            self.balance = self.plan["credits"]
            self._ledger("grant", self.plan["credits"], f"Renovação do plano {self.plan['name']}", now)
            changed = True
        if self.win["start"] and now - self.win["start"] >= self.plan["window_hours"] * HOUR:
            self.win = {"start": 0, "used": 0}
            changed = True
        wk = week_key(now)
        if self.em["week"] != wk:
            self.em = {"week": wk, "used": 0}
            changed = True
        return changed

    def _too_fast(self, amount: int, now: int) -> bool:
        limit = FRAUD_CFG["limits"]["max_spend_per_minute"]
        self._spent_minute = [(t, a) for t, a in self._spent_minute if now - t < 60_000]
        return sum(a for _, a in self._spent_minute) + amount > limit

    def spend(self, amount: int, note: str, emergency: Optional[bool] = None, now: Optional[int] = None) -> SpendResult:
        now = now_ms() if now is None else now
        self.refresh(now)
        if self.frozen or not self.verify():
            self.frozen = True
            return SpendResult(False, "frozen")
        if amount <= 0 or int(amount) != amount:
            raise ValueError("o valor gasto precisa ser um número inteiro positivo")
        if self._too_fast(amount, now):
            return SpendResult(False, "robo")
        use_em = self.auto_emergency if emergency is None else emergency
        if self.balance >= amount and self.cap() - self.win["used"] >= amount:
            self.balance -= amount
            if not self.win["start"]:
                self.win["start"] = now
            self.win["used"] += amount
            self._ledger("spend", -amount, note, now)
            self._spent_minute.append((now, amount))
            return SpendResult(True)
        reason = "teto" if amount > self.cap() else "saldo" if self.balance < amount else "janela"
        if use_em and self.emergency_left() >= amount:
            self.em["used"] += amount
            self._ledger("emerg", -amount, f"{note} (emergência)", now)
            self._spent_minute.append((now, amount))
            return SpendResult(True, reason, emergency=True)
        return SpendResult(False, reason)

    def refund(self, amount: int, note: str, emergency: bool = False, now: Optional[int] = None) -> None:
        """Devolve um gasto que não virou vídeo (a geração falhou). Nunca passa do saldo do plano."""
        now = now_ms() if now is None else now
        if emergency:
            self.em["used"] = max(0, self.em["used"] - amount)
            self._ledger("refund", amount, f"{note} (emergência devolvida)", now)
            return
        self.balance = min(self.plan["credits"], self.balance + amount)
        self.win["used"] = max(0, self.win["used"] - amount)
        self._ledger("refund", amount, f"{note} (devolvido)", now)

    def switch_plan(self, plan: str, now: Optional[int] = None) -> tuple:
        """Simula a troca de plano (pagamentos desligados no Beta), com o intervalo antifraude."""
        now = now_ms() if now is None else now
        if plan not in PLANS:
            return False, f"plano desconhecido: {plan}"
        cool = FRAUD_CFG["limits"]["plan_switch_cooldown_min"] * 60_000
        if self.sim_at and now - self.sim_at < cool:
            left = math.ceil((cool - (now - self.sim_at)) / 60_000)
            return False, f"Antifraude: espere {left} min para trocar de plano de novo."
        self.plan_id = plan
        self.sim_at = now
        self.balance = self.plan["credits"]
        self.period_start = now
        self.win = {"start": 0, "used": 0}
        self.em = {"week": week_key(now), "used": 0}
        self._ledger("grant", self.plan["credits"], f"Simulação do plano {self.plan['name']}", now)
        return True, f"Plano {self.plan['name']} simulado. Nada foi cobrado."

    # ---------- arquivo ----------
    def to_dict(self) -> dict:
        return {"schema": "visionengine.credits/1", "plan": self.plan_id, "device_id": self.device_id,
                "auto_emergency": self.auto_emergency, "balance": self.balance, "period_start": self.period_start,
                "win": self.win, "em": self.em, "frozen": self.frozen, "sim_at": self.sim_at, "ledger": self.ledger}

    @classmethod
    def from_dict(cls, d: dict) -> "CreditAccount":
        acc = cls.__new__(cls)
        acc.plan_id = d["plan"]
        acc.device_id = d.get("device_id", "motor")
        acc.auto_emergency = d.get("auto_emergency", True)
        acc.balance = d["balance"]
        acc.period_start = d["period_start"]
        acc.win = dict(d["win"])
        acc.em = dict(d["em"])
        acc.frozen = bool(d.get("frozen"))
        acc.sim_at = d.get("sim_at", 0)
        acc.ledger = list(d.get("ledger", []))
        acc._spent_minute = []
        if not acc.verify():
            acc.frozen = True
        return acc

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CreditAccount":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def load_or_create(cls, path: str, plan: str = "free") -> "CreditAccount":
        if os.path.exists(path):
            return cls.load(path)
        acc = cls(plan)
        acc.save(path)
        return acc

    def summary(self) -> dict:
        return {"plano": self.plan["name"], "saldo": self.balance, "creditos_do_plano": self.plan["credits"],
                "periodo": "mês" if self.plan["period"] == "month" else "semana",
                "janela_horas": self.plan["window_hours"], "janela_usada_pct": self.window_pct(),
                "teto_da_janela": self.cap(), "emergencia_restante": self.emergency_left(),
                "registro_integro": self.verify(), "congelado": self.frozen, "movimentos": len(self.ledger)}


# ---------- regras de cadastro (para o servidor do VisionPlay) ----------
def check_signup(email: str, device_hash: str, free_accounts_on_device: int, plan: str = "free") -> List[str]:
    """Problemas que impedem um cadastro. Lista vazia = pode cadastrar."""
    problems = []
    domain = (email or "").rsplit("@", 1)[-1].lower().strip()
    if "@" not in (email or "") or "." not in domain:
        problems.append("e-mail inválido")
    elif domain in FRAUD_CFG["disposable_email_domains"]:
        problems.append("e-mail descartável não é aceito")
    if not device_hash:
        problems.append("aparelho sem impressão: não dá para conferir contas repetidas")
    if plan == "free" and free_accounts_on_device >= FRAUD_CFG["limits"]["free_accounts_per_device"]:
        problems.append("já existe uma conta Free neste aparelho")
    return problems


def check_sessions(active_devices: int, plan: str) -> Optional[str]:
    if plan != "free" and active_devices > FRAUD_CFG["limits"]["paid_devices_at_once"]:
        return "conta paga aberta em aparelhos demais ao mesmo tempo: sessão bloqueada"
    return None


# ---------- regras do plano para um canal ----------
RES_ORDER = {"480p": 1, "720p": 2}


def plan_issues(pkg, plan: Optional[str] = None) -> List[str]:
    """O que o canal faz que o plano não permite (as mesmas regras do formulário do VisionStudio)."""
    plan = plan or pkg.plan
    p = PLANS[plan]
    cap = window_cap(p)
    out = []
    n = len(pkg.programs) + len(pkg.spots)
    if n > p["programs"]:
        out.append(f"o plano {p['name']} permite {p['programs']} programas e spots por canal (o canal tem {n})")
    for prog in pkg.programs + pkg.spots:
        if RES_ORDER.get(prog.get("res", "480p"), 1) > RES_ORDER[p["max_res"]]:
            out.append(f"{prog['name']}: o plano {p['name']} gera até {p['max_res']}")
    for prog in pkg.programs:
        c = cost(prog["dur"] * 60, prog.get("res", "480p"))
        if c > cap:
            out.append(f"{prog['name']}: cada episódio custa {c} créditos, acima do teto da janela ({cap}). "
                       "Diminua a duração ou suba de plano")
    need = sum(cost(x["dur"] * 60, x.get("res", "480p")) * len(x["days"]) for x in pkg.programs)
    weekly = p["credits"] * (7 / 30 if p["period"] == "month" else 1) + p["emergency_week"]
    if need > weekly:
        out.append(f"o canal precisa de {need} créditos por semana e o plano {p['name']} dá cerca de "
                   f"{round(weekly)} (com emergência): parte dos horários vai virar reprise")
    return out


# ---------- simulação de uma semana do canal ----------
def simulate_week(pkg, plan: str, start_ms: Optional[int] = None) -> dict:
    """Simula a próxima semana do canal (segunda a domingo) no plano dado, gerando cada
    episódio 2 h antes, como o worker. A semana começa na segunda porque é quando a
    emergência renova; se hoje já é segunda, começa hoje."""
    from .channel import jsport, rundown

    tz = pkg.tz
    if start_ms is None:
        start_ms = now_ms()
    k0 = jsport.key_of_ms(start_ms, tz)
    k0 = jsport.add_days(k0, (7 - (jsport.weekday_of(k0) + 6) % 7) % 7)  # a próxima segunda-feira
    t0 = jsport.at_min(k0, 0, tz)
    acc = CreditAccount(plan, now=t0)
    events = []
    for dk in jsport.days_between(k0, jsport.add_days(k0, 6)):
        for p in pkg.programs:
            if not rundown.exists_on(dict(p, createdAt=0), dk, tz):
                continue
            air = rundown.start_ms(p, dk, tz)
            events.append((air - pkg.lead_min * 60000, p, dk))
    events.sort(key=lambda e: e[0])
    ok = em = fail = 0
    spent = 0
    rows = []
    for gen_at, p, dk in events:
        c = cost(p["dur"] * 60, p.get("res", "480p"))
        r = acc.spend(c, f"IA gerou {p['name']} de {jsport.fmt_day(dk)}", now=gen_at)
        if r.ok:
            ok += 1
            em += int(r.emergency)
            spent += c
        else:
            fail += 1
        rows.append({"dia": jsport.fmt_day(dk), "programa": p["name"], "creditos": c,
                     "resultado": ("emergência" if r.emergency else "gerado") if r.ok else f"reprise ({r.reason})"})
    spots = sum(cost(s["secs"], s.get("res", "480p")) for s in pkg.spots)
    weekly = PLANS[plan]["credits"] * (7 / 30 if PLANS[plan]["period"] == "month" else 1)
    return {"plano": PLANS[plan]["name"], "semana": f"{jsport.fmt_day(k0)} a {jsport.fmt_day(jsport.add_days(k0, 6))}",
            "episodios": len(events), "gerados": ok, "com_emergencia": em,
            "viram_reprise": fail, "creditos_gastos": spent, "spots_uma_vez": spots,
            "precisa_por_semana": sum(cost(p["dur"] * 60, p.get("res", "480p")) * len(p["days"]) for p in pkg.programs),
            "plano_por_semana": round(weekly), "teto_da_janela": window_cap(PLANS[plan]), "linhas": rows}
