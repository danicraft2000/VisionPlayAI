import copy
import json
import os
import random
import subprocess

import pytest

from conftest import ROOT, needs_node, run_node
from visionengine.channel import jsport, package, rundown, scheduler


def _big_package() -> dict:
    d = package.example()
    d["programs"] += [
        {"id": "p-futebol", "name": "Futebol ao vivo", "format": "esportes", "days": [0, 3], "start": "16:00",
         "duration_min": 120, "resolution": "720p", "rev": 2, "created_at": 1765000000000},
        {"id": "p-gols", "name": "Gols da Tarde", "format": "esportes", "days": [1, 2, 4, 5], "start": "12:30",
         "duration_min": 25},
        {"id": "p-quiz", "name": "Quiz da Noite", "format": "entretenimento", "days": [6], "start": "22:00",
         "duration_min": 45},
        {"id": "p-show", "name": "Show de Sábado", "format": "entretenimento", "days": [6], "start": "14:00",
         "duration_min": 90, "rev": 1},
        {"id": "p-manha", "name": "Bom Dia Serra", "format": "telejornal", "days": [1, 2, 3, 4, 5, 6], "start": "06:00",
         "duration_min": 60, "topics": "saúde, escola, cultura"},
        {"id": "p-curto", "name": "Plantão", "format": "telejornal", "days": [0, 1, 2, 3, 4, 5, 6], "start": "23:50",
         "duration_min": 10},
        {"id": "p-mar", "name": "Vida no Mar", "format": "documentario", "description": "o oceano", "days": [2],
         "start": "21:00", "duration_min": 60},
    ]
    return d


def test_example_package_loads(example_pkg):
    assert example_pkg.slug == "horizonte" and len(example_pkg.programs) == 2 and len(example_pkg.spots) == 2
    assert example_pkg.tz is not None


@pytest.mark.parametrize("mutate,frag", [
    (lambda d: d["programs"][0].update(start="23:50"), "meia-noite"),
    (lambda d: d["programs"].append(dict(d["programs"][0], id="p-outro", name="Outro jornal")), "choca"),
    (lambda d: d["spots"][1].update(target="p-nao-existe"), "não está no pacote"),
    (lambda d: d["spots"].append(dict(d["spots"][0])), "repetidos"),
])
def test_package_business_rules(mutate, frag):
    d = package.example()
    mutate(d)
    with pytest.raises(package.PackageError) as e:
        package.from_dict(d)
    assert frag in str(e.value)


def test_references_without_license_are_left_out():
    d = package.example()
    d["channel"]["references"].append({"title": "Jornal de outra emissora", "category": "telejornal",
                                       "kind": "Vídeo", "license": "Gravei da TV aberta"})
    with pytest.raises(package.PackageError):
        package.from_dict(d)  # o esquema recusa
    pkg = package.from_dict(d, strict=False)  # sem o esquema, a referência fica fora do treino
    assert len(pkg.channel["refs"]) == 1
    assert any("fora do treino" in w for w in pkg.warnings)


@needs_node
def test_rng_and_sha256_match_the_site():
    import hashlib
    cases = ["", "abc", "p-x1|20261219|0", "Canal Ação ☀️😀"]
    out = json.loads(run_node(f"const cs = {json.dumps(cases)};"
                              "console.log(JSON.stringify(cs.map(s => { const r = VP.u.rng(s);"
                              " return [VP.u.hashStr(s), r(), r(), r(), VP.u.sha256(s)]; })));"))
    for s, (h, a, b, c, sha) in zip(cases, out):
        r = jsport.mulberry32(s)
        assert jsport.fnv1a(s) == h and [r(), r(), r()] == [a, b, c]
        assert hashlib.sha256(s.encode()).hexdigest() == sha


@needs_node
def test_acervo_is_in_sync_with_the_site():
    r = subprocess.run(["node", os.path.join(ROOT, "scripts/sync_acervo.js"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@needs_node
def test_episodes_and_grades_match_the_site(tmp_path):
    pkg = package.from_dict(_big_package())
    now = 1797714000000
    dates = jsport.days_between("20261213", "20261224")
    generated = ["ep-p-jornal-20261214", "ep-p-doc-20261213", "ep-p-jornal-20261215", "ep-p-gols-20261215",
                 "ep-p-manha-20261216", "ep-p-quiz-20261219"]
    inp = {"channel": pkg.channel, "programs": pkg.programs, "spots": pkg.spots, "now": now, "dates": dates,
           "generated": generated}
    path = tmp_path / "in.json"
    path.write_text(json.dumps(inp, ensure_ascii=False))
    env = dict(os.environ, TZ=pkg.tz_name)
    js = json.loads(subprocess.run(["node", os.path.join(ROOT, "tests/js_brain_harness.js"), str(path)],
                                   capture_output=True, text=True, check=True, env=env).stdout)
    ctx = rundown.Context.from_package(pkg, now_ms=now)
    py = []
    for dk in dates:
        for p in pkg.programs:
            if rundown.exists_on(p, dk, ctx.tz):
                e = rundown.episode(p, dk, ctx)
                py.append({k: e[k] for k in ("id", "n", "title", "summary", "segs")} |
                          {"air_start": e["air_start"], "gen_at": e["gen_at"], "dur": e["dur"]})
    assert len(py) == len(js["episodes"]) > 40
    for a, b in zip(js["episodes"], py):
        assert a == b, a["id"]
    for dk in dates:
        mine = [{k: s.get(k) for k in ("kind", "start", "end", "start_ms", "id", "title", "ep_id", "cut")}
                for s in scheduler.day_slots(ctx, dk, generated)]
        assert mine == js["slots"][dk], dk


def test_rundown_sums_and_shots_cover_the_episode():
    pkg = package.from_dict(_big_package())
    ctx = rundown.Context.from_package(pkg, now_ms=1797714000000)
    for p in pkg.programs:
        for dur in (5, 12, 25, 30, 45, 60, 95, 120, 240):
            q = dict(p, dur=dur)
            for dk in ("20261219", "20261220", "20261221"):
                ep = rundown.episode(q, dk, ctx)
                assert sum(s["dur"] for s in ep["segs"]) == dur * 60, (p["name"], dur)
                assert all(s["dur"] > 0 for s in ep["segs"])
                t = 0
                for s in ep["segs"]:
                    assert s["start"] == t
                    t += s["dur"]
                shots = rundown.shots(ep, ctx)
                assert abs(sum(sh["seconds"] for sh in shots) - dur * 60) < 1e-6
                assert all(sh["prompt"] and sh["genre"] for sh in shots)


def test_grade_covers_24h_for_random_channels():
    rnd = random.Random(7)
    for trial in range(30):
        d = package.example()
        progs, used = [], []
        for i in range(rnd.randint(0, 6)):
            dur = rnd.choice([5, 15, 30, 45, 60, 90, 120])
            start = rnd.randrange(0, 1440 - dur)
            days = sorted(rnd.sample(range(7), rnd.randint(1, 7)))
            if any(set(days) & set(u[2]) and start < u[0] + u[1] and u[0] < start + dur for u in used):
                continue
            used.append((start, dur, days))
            progs.append({"id": f"p-{trial}-{i}", "name": f"Programa {i}", "format": rnd.choice(sorted(rundown.SLOT)),
                          "days": days, "start": f"{start // 60:02d}:{start % 60:02d}", "duration_min": dur})
        d["programs"] = progs
        d["spots"] = [s for s in d["spots"] if s["format"] == "comercial"]
        pkg = package.from_dict(d)
        ctx = rundown.Context.from_package(pkg, now_ms=1797714000000)
        gen = [rundown.ep_id(p["id"], "20261218") for p in pkg.programs]
        for dk in ("20261219", "20261220", "20261221", "20261222"):
            slots = scheduler.day_slots(ctx, dk, gen)
            assert scheduler.coverage_ok(slots), (trial, dk)


def test_upcoming_order_and_lead_time(example_pkg):
    ctx = rundown.Context.from_package(example_pkg, now_ms=1797714000000)
    eps = scheduler.episodes_between(ctx, 1797714000000, 1797714000000 + 3 * 86400000)
    assert eps == sorted(eps, key=lambda e: e["air_start"])
    for e in eps:
        assert e["air_start"] - e["gen_at"] == 120 * 60000
