import json

import pytest

from conftest import needs_node, run_node
from visionengine import credits as CR

H = 3600 * 1000
T0 = 1797714000000  # 19/12/2026


def test_cost_and_caps():
    assert CR.cost(10) == 1 and CR.cost(11) == 2 and CR.cost(300) == 30 and CR.cost(300, "720p") == 60
    caps = {k: CR.window_cap(p) for k, p in CR.PLANS.items()}
    assert caps == {"free": 30, "plus": 120, "pro": 300, "studio": 800}


@needs_node
def test_plans_match_the_site():
    site = json.loads(run_node("console.log(JSON.stringify(VP.PLANS))"))
    for pid, p in CR.PLANS.items():
        s = site[pid]
        assert (s["credits"], s["period"], s["window"], s["windowPct"], s["emergency"], s["channels"], s["programs"],
                s["maxRes"]) == (p["credits"], p["period"], p["window_hours"], p["window_pct"], p["emergency_week"],
                                 p["channels"], p["programs"], p["max_res"])
        assert abs(s["price"] - p["price_brl"]) < 1e-9
    assert json.loads(run_node("console.log(JSON.stringify([VP.cost(125,'480p'), VP.cost(125,'720p')]))")) == \
        [CR.cost(125), CR.cost(125, "720p")]


def test_spend_window_emergency_and_reasons():
    acc = CR.CreditAccount("plus", now=T0, auto_emergency=False)
    assert acc.balance == 400 and acc.cap() == 120
    assert acc.spend(100, "a", now=T0).ok
    r = acc.spend(30, "b", now=T0 + 60_000)
    assert not r.ok and r.reason == "janela"
    assert acc.spend(130, "c", now=T0 + 120_000).reason == "teto"
    r = acc.spend(30, "b", emergency=True, now=T0 + 180_000)
    assert r.ok and r.emergency and acc.emergency_left() == 10
    assert acc.spend(20, "d", now=T0 + 8 * H).ok          # a janela de 8 h renovou
    assert acc.balance == 280 and acc.verify()


def test_balance_runs_out_and_renews_weekly():
    acc = CR.CreditAccount("pro", now=T0, auto_emergency=False)
    t = T0
    while acc.balance >= 300:
        assert acc.spend(300, "x", now=t).ok
        t += 7 * H
    assert acc.spend(300, "x", now=t).reason == "saldo"
    acc.refresh(T0 + 7 * 24 * H)
    assert acc.balance == 1200


def test_free_plan_is_monthly_like_javascript():
    acc = CR.CreditAccount("free", now=T0)
    nxt = acc.next_renew()
    assert 28 * 24 * H <= nxt - T0 <= 31 * 24 * H + H


def test_ledger_tampering_freezes(tmp_path):
    acc = CR.CreditAccount("plus", now=T0)
    acc.spend(30, "IA gerou", now=T0)
    path = tmp_path / "c.json"
    acc.save(str(path))
    back = CR.CreditAccount.load(str(path))
    assert back.verify() and not back.frozen and back.balance == 370
    d = json.loads(path.read_text())
    d["balance"] = 99999  # alguém tentou se dar créditos
    path.write_text(json.dumps(d))
    hacked = CR.CreditAccount.load(str(path))
    assert hacked.frozen
    assert hacked.spend(10, "x", now=T0 + 1000).reason == "frozen"
    d = json.loads(path.read_text())
    d["balance"] = 370
    d["ledger"][1]["amount"] = -1  # mexer no registro também congela
    path.write_text(json.dumps(d))
    assert CR.CreditAccount.load(str(path)).frozen


def test_plan_switch_cooldown():
    acc = CR.CreditAccount("free", now=T0)
    ok, _ = acc.switch_plan("studio", now=T0)
    assert ok and acc.balance == 4000 and acc.verify()
    ok, msg = acc.switch_plan("pro", now=T0 + 60_000)
    assert not ok and "espere 4 min" in msg
    ok, msg = acc.switch_plan("pro", now=T0 + 5 * 60_000)
    assert ok and "Nada foi cobrado" in msg
    assert acc.plan_id == "pro" and acc.balance == 1200 and acc.verify()


def test_bot_speed_limit():
    acc = CR.CreditAccount("studio", now=T0)
    for i in range(2):
        assert acc.spend(800, "a", now=T0 + i * 1000).ok
        acc.win = {"start": 0, "used": 0}  # a janela não entra no hash: aqui isolamos só a regra do robô
    r = acc.spend(800, "c", now=T0 + 2000)
    assert not r.ok and r.reason == "robo"
    assert acc.spend(800, "c", now=T0 + 61_000).ok  # passou um minuto
    assert acc.balance == 4000 - 3 * 800 and acc.verify()


@needs_node
@pytest.mark.parametrize("tz", ["America/Sao_Paulo", "UTC", "Asia/Tokyo", "America/New_York"])
def test_month_and_week_match_javascript(tz):
    import os
    import subprocess
    import sys
    from conftest import ROOT
    # dia 31 de janeiro (vira março), virada do ano, 31/03, meio de fevereiro e a troca de horário nos EUA
    stamps = [T0, 1801407600000, 1798684200000, 1806534000000, 1802606400000, 1824958800000]
    js = ("const out = %s.map(ms => { const d = new Date(ms); d.setMonth(d.getMonth() + 1);"
          " return [d.getTime(), VP.u.weekKey(ms)]; }); console.log(JSON.stringify(out));" % json.dumps(stamps))
    from_js = json.loads(run_node(js, env={"TZ": tz}))
    py = ("import json, sys; from visionengine import credits as CR; "
          "print(json.dumps([[CR._add_month(ms), CR.week_key(ms)] for ms in %s]))" % json.dumps(stamps))
    env = dict(os.environ, TZ=tz, PYTHONPATH=ROOT)
    from_py = json.loads(subprocess.run([sys.executable, "-c", py], capture_output=True, text=True, check=True,
                                        env=env, cwd=ROOT).stdout)
    assert from_py == from_js


def test_signup_rules():
    assert CR.check_signup("ana@mailinator.com", "abc", 0) == ["e-mail descartável não é aceito"]
    assert "já existe uma conta Free neste aparelho" in CR.check_signup("ana@exemplo.com.br", "abc", 1)
    assert CR.check_signup("ana@exemplo.com.br", "abc", 1, plan="plus") == []
    assert CR.check_sessions(5, "pro") and CR.check_sessions(5, "free") is None


def test_simulate_week_and_plan_issues(example_pkg):
    sim = CR.simulate_week(example_pkg, "pro", start_ms=T0)  # sábado, 19/12: simula a próxima semana
    assert sim["semana"] == "21/12 a 27/12" and sim["linhas"][0]["dia"] == "21/12"
    assert sim["episodios"] == 7 and sim["gerados"] == 7 and sim["precisa_por_semana"] == 960
    assert CR.plan_issues(example_pkg, "pro") == []
    issues = CR.plan_issues(example_pkg, "free")
    assert any("teto da janela" in i for i in issues) and any("programas e spots" in i for i in issues)
    sim = CR.simulate_week(example_pkg, "free", start_ms=T0)
    assert sim["gerados"] == 0 and sim["viram_reprise"] == 7
