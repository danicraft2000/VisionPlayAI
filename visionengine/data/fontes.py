"""Fontes de vídeos com licença livre para treinar a IA (receita "cinema").

Só entra vídeo cuja licença está escrita na própria fonte:
  - filmes abertos da Blender (Creative Commons BY), pelo Internet Archive;
  - acervo Prelinger do Internet Archive (domínio público);
  - NASA (domínio público nos EUA; itens com crédito de terceiros ficam fora);
  - Wikimedia Commons (CC0, domínio público, CC BY, CC BY-SA). Funciona da sua
    internet; de servidores compartilhados a Wikimedia costuma limitar os pedidos.
Licenças NC (não comercial) e ND (sem derivados) são recusadas. Cada vídeo
baixado entra em fontes.json e em CREDITOS.md, com autor, licença e link.
Sem bibliotecas extras: só a biblioteca padrão do Python.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from ..progress import Progress

UA = "VisionEngine-dataset-builder/0.5 (open-source video research tool)"
VIDEO_EXT = (".mp4", ".ogv", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".mpeg", ".mpg")
MB = 1024 * 1024

BLENDER = [
    {"id": "BigBuckBunny_124", "title": "Big Buck Bunny", "author": "Blender Foundation", "year": 2008,
     "desc": "animação 3D, comédia: um coelho gigante e bichos travessos numa floresta ensolarada"},
    {"id": "ElephantsDream", "title": "Elephants Dream", "author": "Orange Open Movie Project (Blender Foundation)",
     "year": 2006, "desc": "animação 3D, ficção surreal: dois homens num mundo de máquinas e corredores"},
    {"id": "Sintel", "title": "Sintel", "author": "Blender Foundation", "year": 2010,
     "desc": "animação 3D, fantasia: uma jovem guerreira procura um dragão entre neve, florestas e cidades antigas"},
    {"id": "Tears-of-Steel", "title": "Tears of Steel", "author": "Blender Foundation", "year": 2012,
     "desc": "ficção científica com atores e efeitos visuais: robôs gigantes em Amsterdã"},
    {"id": "CosmosLaundromatFirstCycle", "title": "Cosmos Laundromat", "author": "Blender Foundation", "year": 2015,
     "desc": "animação 3D, fantasia: uma ovelha numa ilha deserta e um vendedor misterioso"},
]

NASA_QUERIES = [
    ("earth views international space station", "a Terra vista da estação espacial"),
    ("earth from space time lapse", "a Terra vista do espaço em time-lapse"),
    ("aurora from space", "aurora vista do espaço"),
    ("rocket launch", "lançamento de foguete"),
    ("space shuttle launch", "lançamento do ônibus espacial"),
    ("solar dynamics observatory sun", "o Sol visto por um telescópio espacial"),
    ("hurricane from space", "furacão visto do espaço"),
    ("moon flyover", "voo sobre a superfície da Lua"),
    ("mars landscape", "paisagem de Marte"),
    ("galaxy visualization", "galáxias e nebulosas no espaço"),
]
NASA_SKIP = ("briefing", "conference", "interview", "replay", "coverage", "hangout", "panel", "q&a", "webinar",
             "live shot", "media day", "town hall", "remarks", "testimony", "update", "talk")

WIKIMEDIA_CATEGORIES = [
    ("Category:Time-lapse videos of clouds", "nuvens em time-lapse"),
    ("Category:Aerial videos", "imagens aéreas"),
    ("Category:Videos of sunsets", "pôr do sol"),
    ("Category:Videos of sea waves", "ondas do mar"),
    ("Category:Videos of waterfalls", "cachoeira"),
    ("Category:Videos of forests", "floresta"),
    ("Category:Night videos", "cena noturna"),
    ("Category:Videos of cities", "cidade"),
    ("Category:Videos of rivers", "rio"),
    ("Category:Videos of mountains", "montanhas"),
]


# ---------- licenças ----------
def license_from_url(url: str) -> Tuple[bool, str]:
    """Licença pelo link (Internet Archive, Creative Commons). Devolve (aceita, id ou motivo)."""
    u = (url or "").lower()
    if not u:
        return False, "sem licença informada"
    if "-nc" in u or "-nd" in u or "/nc" in u or "/nd" in u:
        return False, "licença não comercial ou sem derivados"
    if "publicdomain/zero" in u:
        return True, "cc0"
    if "publicdomain" in u:
        return True, "public-domain"
    if "/by-sa/" in u:
        return True, "cc-by-sa"
    if "/by/" in u:
        return True, "cc-by"
    return False, f"licença não aceita: {url}"


def license_from_name(name: str) -> Tuple[bool, str]:
    """Licença pelo nome curto (Wikimedia: 'CC BY-SA 4.0', 'CC0', 'Public domain')."""
    n = (name or "").lower().replace("_", " ")
    if not n:
        return False, "sem licença informada"
    if "nc" in n.split("-") or " nc" in n or "-nc" in n or "-nd" in n or " nd" in n:
        return False, "licença não comercial ou sem derivados"
    if n.startswith("cc0") or "cc-zero" in n:
        return True, "cc0"
    if "public domain" in n or n.startswith("pd") or "domínio público" in n:
        return True, "public-domain"
    if re.search(r"cc[ -]by[ -]sa", n):
        return True, "cc-by-sa"
    if re.search(r"cc[ -]by(\b|[ -]\d)", n):
        return True, "cc-by"
    return False, f"licença não aceita: {name}"


# ---------- rede ----------
def user_agent() -> str:
    """Identificação nos pedidos. A Wikimedia pede um contato no User-Agent e recusa (erro 429)
    quem não tem: defina VISIONENGINE_CONTACT (seu e-mail ou site) na SUA máquina para incluí-lo."""
    contact = os.environ.get("VISIONENGINE_CONTACT", "").strip()
    return f"{UA[:-1]}; {contact})" if contact else UA


def _request(url: str, method: str = "GET", headers: Optional[dict] = None, timeout: float = 60):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": user_agent(), **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def http_json(url: str, tries: int = 3) -> dict:
    last = None
    for i in range(tries):
        try:
            with _request(url) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (403, 404):
                break
            time.sleep(2 * (i + 1) + (10 if e.code == 429 else 0))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"não consegui ler {url}: {last}")


def _quote_url(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((p.scheme or "https", p.netloc, urllib.parse.quote(urllib.parse.unquote(p.path)),
                                    p.query, p.fragment))


def remote_size(url: str) -> Optional[int]:
    try:
        with _request(_quote_url(url), method="HEAD", timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:  # noqa: BLE001 - tamanho é só uma dica
        return None


def download(url: str, dest: str, label: str = "", say: Callable = print, tries: int = 4) -> int:
    """Baixa com retomada (Range) e progresso "XX% pronto". Devolve o tamanho em bytes."""
    if os.path.exists(dest):
        return os.path.getsize(dest)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    url = _quote_url(url)
    last = None
    for attempt in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with _request(url, headers=headers, timeout=60) as r:
                if have and r.status != 206:  # o servidor ignorou o Range: começa de novo
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                prog = Progress(max(1, total // MB), f"Baixando {label or os.path.basename(dest)}", unit="MB",
                                every=3.0, quiet=False)
                prog.set(have // MB)
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        prog.set(have // MB)
                prog.close()
            os.replace(part, dest)
            return have
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            say(f"  falha ao baixar ({e}); tentando de novo…")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"não consegui baixar {url}: {last}")


# ---------- Internet Archive ----------
_FORMAT_RANK = {"h.264": 0, "mpeg4": 1, "ogg video": 2, "512kb mpeg4": 3, "webm": 4, "matroska": 5, "quicktime": 6}
_SKIP_NAMES = ("documentary", "making", "trailer", "teaser", "sample", "preview")


def pick_archive_file(files: List[dict]) -> Optional[dict]:
    """Escolhe o arquivo de vídeo mais perto de 360p (bom para treinar e leve para baixar)."""
    best, best_key = None, None
    for f in files:
        name = f.get("name", "")
        low = name.lower()
        if not low.endswith(VIDEO_EXT) or any(s in low for s in _SKIP_NAMES):
            continue
        try:
            h = int(float(f.get("height") or 0))
        except ValueError:
            h = 0
        rank = _FORMAT_RANK.get((f.get("format") or "").lower(), 9)
        if h and h < 200:
            rank += 20
        key = (abs((h or 480) - 360) // 60, rank, int(f.get("size") or 1 << 40))
        if best_key is None or key < best_key:
            best, best_key = f, key
    return best


def fetch_archive_item(identifier: str, out_dir: str, kind: str, genre: str, desc: str = "", title: str = "",
                       author: str = "", year=None, max_mb: float = 400, say: Callable = print) -> Optional[dict]:
    meta = http_json(f"https://archive.org/metadata/{urllib.parse.quote(identifier)}")
    m = meta.get("metadata", {})
    ok, lic = license_from_url(m.get("licenseurl", ""))
    if not ok:
        say(f"  {identifier}: fora ({lic})")
        return None
    f = pick_archive_file(meta.get("files", []))
    if not f:
        say(f"  {identifier}: nenhum arquivo de vídeo")
        return None
    size = int(f.get("size") or 0)
    if size > max_mb * MB:
        say(f"  {identifier}: arquivo grande demais ({size // MB} MB)")
        return None
    ext = os.path.splitext(f["name"])[1].lower()
    rel = f"{kind}/{re.sub(r'[^A-Za-z0-9_.-]+', '_', identifier)}{ext}"
    url = f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(f['name'])}"
    t = title or str(m.get("title") or identifier)
    download(url, os.path.join(out_dir, rel), t, say)
    creator = m.get("creator")
    if isinstance(creator, list):
        creator = ", ".join(creator)
    return {"file": rel, "kind": kind, "genre": genre, "title": t, "author": author or creator or "Internet Archive",
            "year": year or m.get("year") or (str(m.get("date") or "")[:4] or None), "license": lic,
            "license_url": m.get("licenseurl"), "source": f"https://archive.org/details/{identifier}", "url": url,
            "desc": desc, "keywords": []}


def search_archive(query: str, rows: int = 50) -> List[dict]:
    q = urllib.parse.urlencode({"q": query, "fl[]": ["identifier", "title", "year", "licenseurl", "downloads"],
                                "sort[]": "downloads desc", "rows": rows, "output": "json"}, doseq=True)
    return http_json(f"https://archive.org/advancedsearch.php?{q}")["response"]["docs"]


# ---------- NASA ----------
def fetch_nasa(query: str, desc_pt: str, n: int, out_dir: str, seen: set, max_mb: float = 150,
               say: Callable = print) -> List[dict]:
    q = urllib.parse.urlencode({"q": query, "media_type": "video", "page_size": max(10, n * 4)})
    items = http_json(f"https://images-api.nasa.gov/search?{q}")["collection"]["items"]
    out = []
    for it in items:
        if len(out) >= n:
            break
        d = (it.get("data") or [{}])[0]
        nid, title = d.get("nasa_id", ""), d.get("title", "")
        text = " ".join([title, d.get("description", ""), d.get("secondary_creator", ""),
                         d.get("photographer", "")]).lower()
        if not nid or nid in seen or any(s in title.lower() for s in NASA_SKIP):
            continue
        if any(s in text for s in ("©", "copyright", "courtesy", "cortesia")):
            continue  # conteúdo de terceiros
        try:
            files = http_json(_quote_url(it["href"]))
        except RuntimeError:
            continue
        pick = None
        for suffix in ("~small.mp4", "~preview.mp4", "~mobile.mp4"):  # 640x360, 480x270, 320x180
            url = next((u for u in files if isinstance(u, str) and u.endswith(suffix)), None)
            size = remote_size(url) if url else None
            if url and size and size <= max_mb * MB:
                pick = url
                break
        if not pick:
            continue
        seen.add(nid)
        rel = f"nasa/{re.sub(r'[^A-Za-z0-9_.-]+', '_', nid)[:80]}.mp4"
        try:
            download(pick, os.path.join(out_dir, rel), title[:60], say)
        except RuntimeError as e:
            say(f"  {nid}: {e}")
            continue
        out.append({"file": rel, "kind": "nasa", "genre": "documentario", "title": title,
                    "author": f"NASA ({d.get('center', 'NASA')})", "year": str(d.get("date_created", ""))[:4] or None,
                    "license": "public-domain", "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
                    "source": f"https://images.nasa.gov/details/{urllib.parse.quote(nid)}", "url": pick,
                    "desc": desc_pt, "keywords": list(d.get("keywords") or [])[:12]})
    return out


# ---------- Wikimedia Commons ----------
def _strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", s or "")).strip()


def fetch_wikimedia(category: str, desc_pt: str, n: int, out_dir: str, max_mb: float = 120,
                    say: Callable = print) -> List[dict]:
    q = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "categorymembers",
                                "gcmtitle": category, "gcmtype": "file", "gcmlimit": max(10, n * 3),
                                "prop": "imageinfo|videoinfo", "iiprop": "url|size|mime|extmetadata",
                                "viprop": "derivatives"})
    pages = http_json(f"https://commons.wikimedia.org/w/api.php?{q}").get("query", {}).get("pages", {})
    out = []
    for p in pages.values():
        if len(out) >= n:
            break
        info = (p.get("imageinfo") or [{}])[0]
        if not str(info.get("mime", "")).startswith("video/"):
            continue
        em = info.get("extmetadata", {})
        ok, lic = license_from_name(em.get("LicenseShortName", {}).get("value", ""))
        if not ok:
            continue
        ders = (p.get("videoinfo") or [{}])[0].get("derivatives", [])
        pick = None
        for key in ("360p.webm", "360p.vp9.webm", "480p.webm", "480p.vp9.webm", "240p.webm"):
            pick = next((d["src"] for d in ders if d.get("transcodekey") == key), None)
            if pick:
                break
        pick = pick or info.get("url")
        if not pick or (info.get("size") and not ders and info["size"] > max_mb * MB):
            continue
        name = p.get("title", "").replace("File:", "")
        rel = f"wikimedia/{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)[:90]}.webm"
        try:
            download(pick, os.path.join(out_dir, rel), name[:60], say)
        except RuntimeError as e:
            say(f"  {name}: {e}")
            continue
        out.append({"file": rel, "kind": "wikimedia", "genre": "documentario", "title": name,
                    "author": _strip_html(em.get("Artist", {}).get("value", "")) or "Wikimedia Commons",
                    "year": None, "license": lic, "license_url": em.get("LicenseUrl", {}).get("value"),
                    "source": info.get("descriptionurl") or "https://commons.wikimedia.org", "url": pick,
                    "desc": desc_pt, "keywords": []})
    return out


# ---------- base "cinema" ----------
def _total_bytes(out_dir: str, recs: List[dict]) -> int:
    return sum(os.path.getsize(os.path.join(out_dir, r["file"])) for r in recs
               if os.path.exists(os.path.join(out_dir, r["file"])))


def write_credits(out_dir: str, recs: List[dict]) -> str:
    names = {"cc-by": "CC BY", "cc-by-sa": "CC BY-SA", "cc0": "CC0", "public-domain": "Domínio público"}
    lines = ["# Créditos dos vídeos de treino", "",
             "Vídeos usados para treinar a IA do VisionPlay (receita cinema). Todos têm licença livre,",
             "conferida na própria fonte. Obras CC BY e CC BY-SA pedem atribuição: ela fica aqui.", ""]
    for r in sorted(recs, key=lambda r: (r["kind"], r["title"].lower())):
        year = f" ({r['year']})" if r.get("year") else ""
        lines.append(f"- **{r['title']}**{year} — {r['author']} · {names.get(r['license'], r['license'])}"
                     f" · {r['source']}")
    path = os.path.join(out_dir, "CREDITOS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def build_cinema(out_dir: str = "dados/cinema", sources=("blender", "nasa", "prelinger", "wikimedia"),
                 max_gb: float = 6.0, nasa: int = 3, prelinger: int = 20, wikimedia: int = 4,
                 say: Callable = print) -> List[dict]:
    """Baixa a base de vídeos com licença livre. Pode rodar de novo: o que já baixou fica."""
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, "fontes.json")
    recs: List[dict] = []
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            recs = json.load(f).get("items", [])
    have = {r["source"] for r in recs}
    budget = max_gb * 1024 * MB

    def full() -> bool:
        return _total_bytes(out_dir, recs) >= budget

    def keep(rec: Optional[dict]) -> None:
        if rec and rec["source"] not in have:
            recs.append(rec)
            have.add(rec["source"])
            _save(idx_path, recs)
            write_credits(out_dir, recs)
            say(f"  ok: {rec['title']} · {rec['license']} · base com {len(recs)} vídeo(s), "
                f"{_total_bytes(out_dir, recs) // MB} MB")

    if "blender" in sources:
        say("Filmes abertos da Blender (CC BY), pelo Internet Archive:")
        for b in BLENDER:
            if full():
                break
            src = f"https://archive.org/details/{b['id']}"
            if src in have:
                continue
            try:
                keep(fetch_archive_item(b["id"], out_dir, "blender", "entretenimento", b["desc"], b["title"],
                                        b["author"], b["year"], say=say))
            except RuntimeError as e:
                say(f"  {b['title']}: {e}")
    if "nasa" in sources and not full():
        say("NASA (domínio público):")
        seen = {urllib.parse.unquote(r["source"].rsplit("/", 1)[-1]) for r in recs if r["kind"] == "nasa"}
        for query, desc in NASA_QUERIES:
            if full():
                break
            try:
                for rec in fetch_nasa(query, desc, nasa, out_dir, seen, say=say):
                    keep(rec)
            except RuntimeError as e:
                say(f"  NASA '{query}': {e}")
    if "prelinger" in sources and not full():
        say("Acervo Prelinger do Internet Archive (domínio público):")
        try:
            docs = search_archive('collection:prelinger AND mediatype:movies AND '
                                  'licenseurl:"http://creativecommons.org/licenses/publicdomain/"', rows=prelinger * 3)
        except RuntimeError as e:
            docs = []
            say(f"  busca falhou: {e}")
        got = sum(1 for r in recs if r["kind"] == "prelinger")
        for d in docs:
            if got >= prelinger or full():
                break
            src = f"https://archive.org/details/{d['identifier']}"
            if src in have:
                continue
            try:
                rec = fetch_archive_item(d["identifier"], out_dir, "prelinger", "documentario",
                                         "filme antigo do acervo Prelinger", max_mb=180, say=say)
            except RuntimeError as e:
                say(f"  {d['identifier']}: {e}")
                continue
            if rec:
                keep(rec)
                got += 1
    if "wikimedia" in sources and not full():
        say("Wikimedia Commons (CC0, domínio público, CC BY, CC BY-SA):")
        for cat, desc in WIKIMEDIA_CATEGORIES:
            if full():
                break
            try:
                for rec in fetch_wikimedia(cat, desc, wikimedia, out_dir, say=say):
                    keep(rec)
            except RuntimeError as e:
                say(f"  Wikimedia indisponível daqui ({e}). Rode de novo da sua internet para incluir.")
                break
    _save(idx_path, recs)
    write_credits(out_dir, recs)
    say(f"Base cinema: {len(recs)} vídeo(s), {_total_bytes(out_dir, recs) // MB} MB em {out_dir}.")
    return recs


def _save(path: str, recs: List[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"schema": "visionengine.sources/1", "items": recs}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def by_kind(recs: List[dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in recs:
        out[r["kind"]] = out.get(r["kind"], 0) + 1
    return out
