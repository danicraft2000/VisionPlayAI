"""Linha de comando: os comandos que não precisam de modelo treinado."""
import json

import pytest

from visionengine import cli
from visionengine import credits as CR


@pytest.fixture
def canal(tmp_path, capsys):
    path = tmp_path / "canal-horizonte.json"
    assert cli.main(["example-channel", "--out", str(path)]) == 0
    assert "Pacote de exemplo salvo" in capsys.readouterr().out
    return path


def run(capsys, *args):
    assert cli.main([str(a) for a in args]) == 0
    return capsys.readouterr().out


def fails(capsys, *args):
    with pytest.raises(SystemExit) as e:
        cli.main([str(a) for a in args])
    assert e.value.code == 2
    return capsys.readouterr().out


def test_info_and_help(capsys):
    out = run(capsys, "info")
    assert "VisionEngine 0.5.0" in out and "Kernels" in out
    assert "comando" in run(capsys)


def test_gpu_report_as_json(capsys, tmp_path):
    import os
    from visionengine import gpu
    from visionengine.cli import ROOT
    rep = json.loads(run(capsys, "gpu", "--json", "--path", tmp_path))
    assert rep["recommendation"]["config"].startswith("configs/train/") and rep["disk_free_gb"] > 0
    tiers = {v: gpu.recommend(v)["tier"] for v in (None, 4, 8, 12, 16, 24)}
    assert tiers == {None: "cpu", 4: "pequena", 8: "gpu8gb", 12: "gpu12gb", 16: "gpu12gb", 24: "gpu24gb"}
    for v in (None, 4, 8, 12, 24):  # as configs recomendadas existem
        r = gpu.recommend(v)
        assert os.path.exists(os.path.join(ROOT, r["config"])) and os.path.exists(os.path.join(ROOT, r["dit"]))


def test_validate(capsys, canal, tmp_path):
    out = run(capsys, "validate", canal)
    assert "Pacote válido: Canal Horizonte (@horizonte)" in out and "120 créditos por episódio" in out
    assert "960 créditos por semana" in out and "Aviso" not in out
    bad = json.loads(canal.read_text(encoding="utf-8"))
    bad["programs"][0]["start"] = "23:50"
    (tmp_path / "ruim.json").write_text(json.dumps(bad), encoding="utf-8")
    assert "meia-noite" in fails(capsys, "validate", tmp_path / "ruim.json")
    assert "não encontrado" in fails(capsys, "validate", tmp_path / "nao-existe.json")


def test_schedule_and_rundown(capsys, canal, tmp_path):
    out = run(capsys, "schedule", canal, "--date", "20261223", "--days", "2", "--out", tmp_path / "out")
    assert out.count("Grade de Canal Horizonte") == 2 and "ERRO" not in out
    assert "a IA gera às 17:00" in out
    out = run(capsys, "rundown", canal, "--date", "2026-12-23", "--prompts")
    assert "Jornal da Serra" in out and "Roteiro para a IA" in out and "[telejornal]" in out
    out = run(capsys, "rundown", canal, "--date", "20261226", "--program", "p-doc")
    assert "Serras do Brasil" in out
    assert "Nenhum episódio" in run(capsys, "rundown", canal, "--date", "20261226", "--program", "p-jornal")


def test_credits(capsys, canal, tmp_path):
    out = run(capsys, "credits")
    assert "pagamentos desligados no Beta" in out and "R$ 24,90/mês" in out and "teto 800" in out
    out = run(capsys, "credits", "--plan", "pro", "--simulate", canal)
    assert "Simulação da semana de" in out and "gerados 7" in out and "Aviso" not in out
    out = run(capsys, "credits", "--plan", "free", "--simulate", canal)
    assert "viram reprise 7" in out and "Aviso" in out
    ledger = tmp_path / "credits.json"
    acc = CR.CreditAccount("plus")
    acc.spend(12, "teste")
    acc.save(str(ledger))
    assert "Registro íntegro." in run(capsys, "credits", "--ledger", ledger)
    d = json.loads(ledger.read_text())
    d["balance"] += 500
    ledger.write_text(json.dumps(d))
    assert "Registro ALTERADO" in run(capsys, "credits", "--ledger", ledger)


def test_manifest_accepts_only_licensed_video(capsys, tmp_path):
    folder = tmp_path / "videos"
    (folder / "jogos").mkdir(parents=True)
    for name in ("abertura.mp4", "jogos/gol_1.mov", "leia-me.txt"):
        (folder / name).write_bytes(b"")
    out_path = tmp_path / "manifest.json"
    out = run(capsys, "manifest", folder, "--license", "own", "--genre", "esportes", "--out", out_path)
    assert "2 clipe(s) de esportes" in out
    man = json.loads(out_path.read_text(encoding="utf-8"))
    assert [i["path"] for i in man["items"]] == ["abertura.mp4", "jogos/gol_1.mov"]
    assert "Recusado" in fails(capsys, "manifest", folder, "--license", "gravei da TV", "--genre", "esportes",
                               "--out", tmp_path / "x.json")
    news = tmp_path / "jornal"
    news.mkdir()
    (news / "escalada.mp4").write_bytes(b"")
    out = run(capsys, "manifest", news, "--license", "cc-by", "--genre", "telejornal", "--out", out_path, "--append")
    assert "1 novo(s) · 3 no total" in out
    out = run(capsys, "manifest", news, "--license", "cc-by", "--genre", "telejornal", "--out", out_path, "--append")
    assert "0 novo(s) · 3 no total" in out  # rodar de novo não duplica
    man = json.loads(out_path.read_text(encoding="utf-8"))
    paths = [i["path"] for i in man["items"]]
    assert paths[:2] == ["abertura.mp4", "jogos/gol_1.mov"] and paths[2].endswith("jornal/escalada.mp4")
    assert [i["genre"] for i in man["items"]] == ["esportes", "esportes", "telejornal"]


def test_worker_dry_run_and_missing_model(capsys, canal, tmp_path):
    out = run(capsys, "worker", canal, "--dry-run", "--out", tmp_path / "out")
    assert "gera cada episódio 2 h antes" in out and "simulação, nada foi gasto" in out
    assert not (tmp_path / "out").exists()
    assert "--model" in fails(capsys, "worker", canal, "--out", tmp_path / "out")
