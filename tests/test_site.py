"""O site (docs/): sintaxe do JavaScript e as regras de página do artefato."""
import glob
import json
import os
import re
import shutil
import subprocess

import pytest

from conftest import ROOT, needs_node

DOCS = os.path.join(ROOT, "docs")
JS = sorted(glob.glob(os.path.join(DOCS, "js", "*.js")))
FORBIDDEN_ROUTES = ("settings", "sidebar", "customize", "upgrade", "downloads")


@needs_node
@pytest.mark.parametrize("path", JS, ids=os.path.basename)
def test_javascript_syntax(path):
    r = subprocess.run(["node", "--check", path], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_index_html_rules():
    html = open(os.path.join(DOCS, "index.html"), encoding="utf-8").read()
    assert html.startswith("<!DOCTYPE html>") and "<title>VisionPlay</title>" in html
    meta = re.search(r'<meta name="claude:search" content="([^"]*)"', html).group(1)
    assert 0 < len(meta) <= 600
    scripts = re.findall(r'<script src="([^"]+)"', html)
    assert scripts == ["js/core.js", "js/brain.js", "js/tv.js", "js/app.js"]  # scripts clássicos, nesta ordem
    for s in scripts + re.findall(r'<link rel="stylesheet" href="(css/[^"]+)"', html):
        assert os.path.exists(os.path.join(DOCS, s)), s
    assert os.path.exists(os.path.join(DOCS, ".nojekyll"))


def test_javascript_follows_page_rules():
    src = {os.path.basename(p): open(p, encoding="utf-8").read() for p in JS}
    for name, code in src.items():
        assert not re.search(r"(?<![\w.])(alert|confirm|prompt)\s*\(", code), f"{name}: sem alert/confirm/prompt"
        for m in re.finditer(r"localStorage\.\w+\(", code):  # sempre dentro de try
            line = code[code.rfind("\n", 0, m.start()) + 1: code.find("\n", m.end())]
            assert "try" in line, f"{name}: {line.strip()}"
    routes = re.findall(r"\[/\^([a-z-]+)", src["app.js"])
    assert "inicio" in routes and "studio-planos" in routes
    for r in routes:
        assert r not in FORBIDDEN_ROUTES and not r.startswith("comment-"), r
    hrefs = set(re.findall(r'href="#([a-z-]+)', "".join(src.values()) + open(os.path.join(DOCS, "index.html")).read()))
    for h in hrefs:
        assert h not in FORBIDDEN_ROUTES and not h.startswith("comment-"), h


def _has_playwright() -> bool:
    if not shutil.which("node"):
        return False
    return subprocess.run(["node", "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(not _has_playwright(), reason="precisa do Playwright (Node) para abrir o site")
def test_package_exported_by_the_site_works_in_the_engine(tmp_path):
    from visionengine import credits as CR
    from visionengine.channel import package, rundown, scheduler
    r = subprocess.run(["node", os.path.join(ROOT, "tests", "site_export.js"), DOCS, str(tmp_path)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["errors"] == [] and os.path.basename(res["file"]) == "canal-testeserra.json"
    pkg = package.load(res["file"])  # passa no esquema visionplay.channel/1 e nas regras do motor
    assert pkg.slug == "testeserra" and pkg.tz_name == "America/Sao_Paulo" and pkg.plan == "free"
    assert [p["format"] for p in pkg.programs] == ["telejornal"]
    assert sorted(s["format"] for s in pkg.spots) == ["chamada", "comercial"]
    ctx = rundown.Context.from_package(pkg)
    slots = scheduler.day_slots(ctx, "20261223", [])
    assert scheduler.coverage_ok(slots)
    ep = rundown.episode(pkg.programs[0], "20261223", ctx)
    assert sum(sh["seconds"] for sh in rundown.shots(ep, ctx)) == ep["dur"] == 5 * 60
    assert CR.simulate_week(pkg, "free")["episodios"] == 5
