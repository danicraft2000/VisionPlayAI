"""Pacote do canal (visionplay.channel/1): o arquivo que o VisionStudio exporta.

Carrega, valida contra schemas/channel.schema.json e converte para o mesmo
formato interno que o site usa, para que o motor monte os mesmos episódios.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .. import jsonschema_lite
from ..config import schema_path
from ..data import licenses
from . import jsport

SLOT_FORMATS = ("telejornal", "esportes", "documentario", "entretenimento")
SPOT_FORMATS = ("comercial", "chamada")


class PackageError(ValueError):
    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__("pacote do canal inválido:\n  - " + "\n  - ".join(errors[:20]))


@dataclass
class ChannelPackage:
    raw: dict
    channel: dict                      # campos com os nomes do site (desc, refs...)
    programs: List[dict]               # programas de grade (slot), na ordem do site
    spots: List[dict]                  # comerciais e chamadas
    plan: str = "free"
    lead_min: int = 120
    tz_name: str = ""
    path: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def tz(self):
        return jsport.get_tz(self.tz_name)

    @property
    def slug(self) -> str:
        return self.channel.get("handle") or self.channel["id"]

    def program(self, pid: str) -> Optional[dict]:
        return next((p for p in self.programs + self.spots if p["id"] == pid), None)

    def references_by_category(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in self.channel.get("refs", []):
            out[r["cat"]] = out.get(r["cat"], 0) + 1
        return out


def validate_dict(data: Any) -> List[str]:
    schema = jsonschema_lite.load_schema(schema_path("channel.schema.json"))
    errs = jsonschema_lite.validate(data, schema)
    if errs or not isinstance(data, dict):
        return errs
    # regras que o JSON Schema não expressa
    progs = data.get("programs", [])
    ids = [p["id"] for p in progs] + [s["id"] for s in data.get("spots", [])]
    if len(ids) != len(set(ids)):
        errs.append("$: ids de programas e spots repetidos")
    for i, p in enumerate(progs):
        s0 = jsport.hm_to_min(p["start"])
        if s0 + p["duration_min"] > 1440:
            errs.append(f"$.programs[{i}]: {p['name']} precisa terminar até meia-noite")
    for i, a in enumerate(progs):
        for b in progs[i + 1:]:
            if set(a["days"]) & set(b["days"]):
                a0, b0 = jsport.hm_to_min(a["start"]), jsport.hm_to_min(b["start"])
                if a0 < b0 + b["duration_min"] and b0 < a0 + a["duration_min"]:
                    errs.append(f"$.programs: {a['name']} choca com {b['name']}")
    prog_ids = {p["id"] for p in progs}
    for i, s in enumerate(data.get("spots", [])):
        if s["format"] == "chamada" and s.get("target") and s["target"] not in prog_ids:
            errs.append(f"$.spots[{i}]: a chamada divulga um programa que não está no pacote ({s['target']})")
    return errs


def from_dict(data: dict, path: str = "", strict: bool = True) -> ChannelPackage:
    errs = validate_dict(data)
    if errs and strict:
        raise PackageError(errs)
    c = data["channel"]
    warnings: List[str] = []
    refs = []
    for r in c.get("references", []):
        ok, why = licenses.check(r.get("license", ""))
        if not ok:
            warnings.append(f"referência fora do treino: {r.get('title')} ({why})")
            continue
        refs.append({"title": r["title"], "cat": r["category"], "kind": r.get("kind", ""), "license": why,
                     "url": r.get("url", "")})
    channel = {"id": c["id"], "name": c["name"], "handle": c.get("handle", ""), "desc": c.get("description", ""),
               "color": c.get("color") or "#4aa8ff", "initials": c.get("initials", ""),
               "presenter": c.get("presenter", ""), "tone": c.get("tone", ""), "pace": c.get("pace", ""),
               "audience": c.get("audience", ""), "instructions": c.get("instructions", ""), "refs": refs}
    programs = [{"id": p["id"], "channelId": c["id"], "name": p["name"], "format": p["format"],
                 "desc": p.get("description", ""), "days": list(p["days"]), "start": p["start"],
                 "dur": int(p["duration_min"]), "res": p.get("resolution", "480p"), "topics": p.get("topics", ""),
                 "instructions": p.get("instructions", ""), "theme": p.get("theme", ""), "v": int(p.get("rev", 0)),
                 "createdAt": int(p.get("created_at", 0))} for p in data.get("programs", [])]
    spots = [{"id": s["id"], "channelId": c["id"], "name": s["name"], "format": s["format"],
              "secs": int(s["seconds"]), "perday": int(s.get("per_day", 1)), "res": s.get("resolution", "480p"),
              "brand": s.get("brand", ""), "line": s.get("line", ""), "color": s.get("color", ""),
              "shape": s.get("shape", ""), "target": s.get("target", ""), "createdAt": int(s.get("created_at", 0))}
             for s in data.get("spots", [])]
    if not programs:
        warnings.append("o canal ainda não tem programas: a grade fica com vitrine")
    return ChannelPackage(raw=data, channel=channel, programs=programs, spots=spots, plan=data.get("plan", "free"),
                          lead_min=int(data.get("lead_time_min", 120)), tz_name=data.get("timezone", ""),
                          path=path, warnings=warnings)


def load(path: str, strict: bool = True) -> ChannelPackage:
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise PackageError([f"JSON inválido: {e}"]) from None
    return from_dict(data, os.path.abspath(path), strict)


def example() -> dict:
    """Pacote de exemplo (o mesmo formato que o VisionStudio exporta)."""
    return {
        "schema": "visionplay.channel/1", "app_version": "0.5.0", "exported_at": "2026-12-19T12:00:00.000Z",
        "plan": "pro", "lead_time_min": 120, "timezone": "America/Sao_Paulo",
        "channel": {"id": "c-exemplo", "name": "Canal Horizonte", "handle": "horizonte",
                    "description": "Notícias e histórias da serra.", "color": "#4aa8ff", "initials": "HZ",
                    "presenter": "Lara Prates (IA)", "tone": "Sério e direto", "pace": "Médio",
                    "audience": "Livre para todos",
                    "instructions": "Linguagem simples. Sempre fechar com a previsão do tempo.",
                    "references": [{"title": "Abertura do nosso jornal", "category": "telejornal", "kind": "Vídeo",
                                    "license": "Própria (eu gravei ou criei)", "url": ""}]},
        "programs": [
            {"id": "p-jornal", "name": "Jornal da Serra", "format": "telejornal", "description": "As notícias do dia.",
             "days": [1, 2, 3, 4, 5], "start": "19:00", "duration_min": 20, "resolution": "480p",
             "topics": "trânsito, clima, economia", "instructions": "Abrir com o trânsito.", "theme": "", "rev": 0,
             "created_at": 0},
            {"id": "p-doc", "name": "Serras do Brasil", "format": "documentario", "description": "Série sobre a natureza.",
             "days": [0, 6], "start": "21:00", "duration_min": 30, "resolution": "480p", "topics": "",
             "instructions": "", "theme": "land", "rev": 0, "created_at": 0},
        ],
        "spots": [
            {"id": "s-cafe", "name": "Comercial do café", "format": "comercial", "seconds": 30, "per_day": 6,
             "resolution": "480p", "brand": "Café da Serra", "line": "Torrado na montanha", "color": "#6b3a24",
             "shape": "cup", "target": "", "created_at": 0},
            {"id": "s-cham", "name": "Chamada: Jornal da Serra", "format": "chamada", "seconds": 20, "per_day": 6,
             "resolution": "480p", "brand": "", "line": "", "color": "", "shape": "", "target": "p-jornal",
             "created_at": 0},
        ],
    }
