"""Worker 24 horas: a renderização é trocada por uma falsa (sem modelo, sem GPU)."""
import json
import os

import pytest

from visionengine import credits as CR
from visionengine.channel import jsport, package, rundown
from visionengine.channel.worker import ChannelWorker

WED = "20261223"  # quarta-feira


@pytest.fixture
def pkg():
    return package.from_dict(package.example())


@pytest.fixture
def renders(monkeypatch):
    calls = []

    def fake_render(self, shots, out_dir, res, label, eid=""):
        os.makedirs(out_dir, exist_ok=True)
        for name in ("video.mp4", "index.m3u8", "video.jpg"):
            open(os.path.join(out_dir, name), "wb").close()
        secs = sum(s["seconds"] for s in shots)
        calls.append({"label": label, "eid": eid, "shots": shots, "res": res, "seconds": secs})
        rel = lambda n: os.path.relpath(os.path.join(out_dir, n), self.out).replace(os.sep, "/")  # noqa: E731
        return {"mp4": rel("video.mp4"), "hls": rel("index.m3u8"), "thumb": rel("video.jpg"), "frames": int(secs * 8),
                "segundos": secs, "fps": 8, "tamanho": [854, 480], "seed": 1}

    monkeypatch.setattr(ChannelWorker, "_render", fake_render)
    monkeypatch.setattr(ChannelWorker, "_pipeline", lambda self: object())  # "modelo carregado"
    return calls


def _now(pkg, dk=WED, hhmm="17:30"):
    return jsport.at_min(dk, jsport.hm_to_min(hhmm), pkg.tz)


def _account(tmp_path, pkg, plan, now):
    path = tmp_path / pkg.slug / "credits.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    CR.CreditAccount(plan, device_id=f"worker:{pkg.channel['id']}", now=now).save(str(path))


def test_generates_due_episode_two_hours_before(tmp_path, pkg, renders):
    assert jsport.weekday_of(WED) == 3
    now = _now(pkg)
    _account(tmp_path, pkg, "pro", now)
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)
    s = w.run_once(now)
    today, yesterday, tomorrow = (rundown.ep_id("p-jornal", d) for d in (WED, jsport.add_days(WED, -1),
                                                                          jsport.add_days(WED, 1)))
    assert s["gerados"] == [today]                # 19:00 - 2 h = 17:00, já passou
    assert s["expirados"] == [yesterday]          # ficou mais de 24 h sem gerar
    assert sorted(s["spots"]) == ["s-cafe", "s-cham"]
    assert tomorrow not in w.state["episodes"]    # amanhã só gera às 17:00
    # créditos: spots 3 + 2, jornal de 20 min = 120
    assert w.credits.balance == 1200 - 3 - 2 - 120 and w.credits.verify()

    base = tmp_path / pkg.slug
    meta = json.loads((base / today / "episode.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "visionengine.episode/1" and meta["creditos"] == 120
    assert meta["gen_at"] == meta["air_start"] - 120 * 60000 and meta["mp4"] == f"{today}/video.mp4"
    assert sum(sh["seconds"] for sh in meta["shots"]) == meta["dur"] == 20 * 60
    ep_call = [c for c in renders if c["eid"] == today][0]
    assert ep_call["seconds"] == 1200 and ep_call["res"] == "480p"

    st = json.loads((base / "state.json").read_text(encoding="utf-8"))
    assert st["episodes"][today]["hls"] == f"{today}/index.m3u8" and st["episodes"][yesterday]["status"] == "expirado"
    assert not os.path.isabs(st["spots"]["s-cafe"]["mp4"])

    grade = json.loads((base / f"grade-{WED}.json").read_text(encoding="utf-8"))
    slot = [x for x in grade["slots"] if x.get("ep_id") == today][0]
    assert slot["kind"] == "programa" and slot["hls"] == f"{today}/index.m3u8" and "nota" not in slot
    assert set(grade["spots"]) == {"s-cafe", "s-cham"}
    assert (base / f"grade-{jsport.add_days(WED, 1)}.json").exists()

    rows = {r["id"]: r for r in w.upcoming(now)}
    assert rows[today]["status"] == "pronto" and rows[tomorrow]["status"] == "na fila · gera às 17:00"


def test_second_run_does_not_regenerate(tmp_path, pkg, renders):
    now = _now(pkg)
    _account(tmp_path, pkg, "pro", now)
    ChannelWorker(pkg, str(tmp_path), quiet=True).run_once(now)
    n, bal = len(renders), json.loads((tmp_path / pkg.slug / "credits.json").read_text())["balance"]
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)  # reinicia: lê state.json e credits.json
    s = w.run_once(now + 10 * 60000)
    assert s["gerados"] == [] and s["spots"] == [] and len(renders) == n and w.credits.balance == bal
    s = w.run_once(_now(pkg, jsport.add_days(WED, 1), "17:05"))  # quinta: o jornal de quinta entra
    assert s["gerados"] == [rundown.ep_id("p-jornal", jsport.add_days(WED, 1))]


def test_without_credits_the_slot_becomes_a_rerun(tmp_path, pkg, renders):
    now = _now(pkg)
    _account(tmp_path, pkg, "free", now)  # teto da janela do Free: 30 créditos; o jornal custa 120
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)
    s = w.run_once(now)
    today = rundown.ep_id("p-jornal", WED)
    assert s["sem_creditos"] == [today] and s["gerados"] == []
    st = w.state["episodes"][today]
    assert st["status"] == "sem_creditos" and st["motivo"] == "teto"
    assert w.run_once(now + 60_000)["sem_creditos"] == []  # acima do teto não adianta tentar de novo
    assert [c["eid"] for c in renders] == ["", ""]  # só os dois spots
    grade = json.loads((tmp_path / pkg.slug / f"grade-{WED}.json").read_text(encoding="utf-8"))
    slot = [x for x in grade["slots"] if x.get("ep_id") == today][0]
    assert slot["nota"] == "sem créditos: reprise no ar"


def test_dry_run_spends_and_writes_nothing(tmp_path, pkg, renders):
    now = _now(pkg)
    w = ChannelWorker(pkg, str(tmp_path), dry_run=True, quiet=True)
    s = w.run_once(now)
    assert s["dry_run"] and s["gerados"] == [rundown.ep_id("p-jornal", WED)] and len(s["spots"]) == 2
    assert s["creditos"]["saldo"] < 1200            # a simulação mostra o gasto…
    assert w.credits.balance == 1200 and renders == []  # …mas a conta de verdade não muda
    assert not (tmp_path / pkg.slug).exists()


H = 3600 * 1000


@pytest.mark.parametrize("filled_at,renews_before_air", [("10:00", True), ("16:30", False)])
def test_full_window_is_retried_until_air_time(tmp_path, pkg, renders, filled_at, renews_before_air):
    now = _now(pkg)  # 17:30; o jornal vai ao ar às 19:00
    path = tmp_path / pkg.slug / "credits.json"
    path.parent.mkdir(parents=True)
    acc = CR.CreditAccount("plus", device_id="worker:test", now=now - 8 * H)
    assert acc.spend(100, "outro programa", now=_now(pkg, WED, filled_at)).ok  # janela do Plus: 100 de 120
    acc.save(str(path))
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)
    today = rundown.ep_id("p-jornal", WED)
    assert w.run_once(now)["sem_creditos"] == [today]
    assert w.state["episodes"][today]["motivo"] == "janela"
    assert w.run_once(now + 10 * 60000)["sem_creditos"] == []  # tenta de novo em silêncio
    if renews_before_air:  # janela das 10:00 renova às 18:00
        assert w.run_once(_now(pkg, WED, "18:05"))["gerados"] == [today]
        assert w.state["episodes"][today]["status"] == "pronto"
    else:  # janela das 16:30 só renova 00:30: às 19:00 o horário já foi para a reprise
        assert [i["id"] for i in w.due(_now(pkg, WED, "18:59"))] == [today]
        assert w.due(_now(pkg, WED, "19:00")) == []


def test_failed_render_refunds_and_retries(tmp_path, pkg, monkeypatch):
    now = _now(pkg)
    _account(tmp_path, pkg, "pro", now)
    monkeypatch.setattr(ChannelWorker, "_pipeline", lambda self: object())

    def broken(self, shots, out_dir, res, label, eid=""):
        raise MemoryError("CUDA out of memory")  # (exemplo) a GPU ficou sem memória
    monkeypatch.setattr(ChannelWorker, "_render", broken)
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)
    today = rundown.ep_id("p-jornal", WED)
    for attempt in (1, 2, 3):
        s = w.run_once(now + attempt * 60000)
        assert today in s["erros"] and len(s["erros"]) == 3  # 2 spots + o jornal
        st = w.state["episodes"][today]
        assert st["status"] == "erro" and st["tentativas"] == attempt and "out of memory" in st["erro"]
        assert w.credits.balance == 1200 and w.credits.win["used"] == 0 and w.credits.verify()
    assert w.run_once(now + 10 * 60000)["erros"] == []  # desistiu depois de 3 tentativas
    kinds = [e["kind"] for e in w.credits.ledger]
    assert kinds.count("spend") == kinds.count("refund") == 9
    back = CR.CreditAccount.load(str(tmp_path / pkg.slug / "credits.json"))
    assert back.verify() and not back.frozen and back.balance == 1200
    assert {r["id"]: r for r in w.upcoming(now)}[today]["status"] == "falhou (3 de 3 tentativas)"


def test_missing_model_stops_before_spending(tmp_path, pkg):
    now = _now(pkg)
    _account(tmp_path, pkg, "pro", now)
    w = ChannelWorker(pkg, str(tmp_path), quiet=True)
    with pytest.raises(RuntimeError, match="--model"):
        w.run_once(now)
    assert w.credits.balance == 1200 and len(w.credits.ledger) == 1
