"""Configurações em YAML com herança (`inherit:`) e ajustes pela linha de comando."""
from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Dict, Iterable

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "configs")
SCHEMAS = os.path.join(ROOT, "schemas")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(path: str, base_dir: str | None = None) -> str:
    """Procura o arquivo como foi dado, relativo ao YAML que o cita e em configs/."""
    for cand in (path, os.path.join(base_dir or "", path), os.path.join(CONFIGS, path), os.path.join(ROOT, path)):
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"configuração não encontrada: {path}")


_SCI = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _numify(v: Any) -> Any:
    """O YAML 1.1 lê '5e-5' como texto; aqui vira número (e o mesmo dentro de listas e mapas)."""
    if isinstance(v, str) and _SCI.match(v.strip()):
        return float(v)
    if isinstance(v, dict):
        return {k: _numify(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_numify(x) for x in v]
    return v


def load_yaml(path: str, _seen: tuple = ()) -> Dict[str, Any]:
    path = os.path.abspath(resolve_path(path))
    if path in _seen:
        raise ValueError(f"herança circular em {path}")
    with open(path, encoding="utf-8") as f:
        data = _numify(yaml.safe_load(f) or {})
    if not isinstance(data, dict):
        raise ValueError(f"{path}: o YAML precisa ser um mapa")
    parents = data.pop("inherit", None)
    if parents:
        merged: Dict[str, Any] = {}
        for p in [parents] if isinstance(parents, str) else parents:
            merged = deep_merge(merged, load_yaml(resolve_path(p, os.path.dirname(path)), _seen + (path,)))
        data = deep_merge(merged, data)
    return data


def _parse_value(text: str) -> Any:
    try:
        return _numify(yaml.safe_load(text))
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Aplica ajustes como 'train.lr=1e-4' ou 'data.frames=17'."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"ajuste sem '=': {item}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"{key}: {p} não é um mapa")
        node[parts[-1]] = _parse_value(val)
    return cfg


def load_config(path: str, overrides: Iterable[str] = ()) -> dict:
    return apply_overrides(load_yaml(path), overrides)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def schema_path(name: str) -> str:
    return os.path.join(SCHEMAS, name)
