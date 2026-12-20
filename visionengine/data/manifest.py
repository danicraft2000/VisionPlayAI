"""Manifesto de clipes de treino (sem PyTorch: roda em qualquer máquina).

Cada item diz de onde veio o vídeo e com que licença. Só entram no treino
vídeos próprios, licenciados ou Creative Commons / domínio público.
"""
from __future__ import annotations

import os

from . import licenses

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


def build_manifest(folder: str, license: str, genre: str, caption: str = "", channel: str = "") -> dict:
    ok, lic = licenses.check(license)
    if not ok:
        raise ValueError(lic)
    items = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXT):
                items.append({"path": os.path.relpath(os.path.join(root, f), folder).replace(os.sep, "/"),
                              "caption": caption or os.path.splitext(f)[0].replace("_", " "),
                              "genre": genre, "channel": channel, "license": lic, "source": "próprio"})
    return {"schema": "visionengine.dataset/1", "root": os.path.abspath(folder), "items": items}


def merge_manifests(old: dict, new: dict) -> tuple:
    """Junta um manifesto novo a um existente (ex.: uma pasta por gênero num manifesto só).

    Itens de outra pasta raiz ganham caminho absoluto; o mesmo arquivo (ou a mesma
    cena: arquivo + início + fim) listado de novo é atualizado (legenda, gênero,
    licença). Devolve (manifesto, quantos novos).
    """
    if old.get("schema") != "visionengine.dataset/1":
        raise ValueError("o arquivo existente não é um manifesto visionengine.dataset/1")
    old_root = old.get("root") or ""

    def absolute(path: str, root: str) -> str:
        return os.path.normpath(path if os.path.isabs(path) else os.path.join(root, path))

    same_root = os.path.normpath(old_root) == os.path.normpath(new["root"])

    def key_of(it: dict, root: str) -> tuple:
        return absolute(it["path"], root), it.get("start"), it.get("end")

    by_path = {key_of(it, old_root): it for it in old.get("items", [])}
    added = 0
    for it in new["items"]:
        key = key_of(it, new["root"])
        item = dict(it) if same_root else dict(it, path=key[0].replace(os.sep, "/"))
        if key not in by_path:
            added += 1
        by_path[key] = item
    return {"schema": "visionengine.dataset/1", "root": old_root or new["root"], "items": list(by_path.values())}, added
