"""Validador de JSON Schema enxuto, escrito do zero (sem dependências).

Cobre o que os esquemas do VisionEngine usam: type, enum, const, required,
properties, additionalProperties, items, min/maxItems, uniqueItems,
min/maxLength, pattern, minimum/maximum (e exclusivos), $ref local
(#/definitions/... e #/$defs/...), anyOf, oneOf, allOf e format (date-time,
uri, color).
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, List

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _fmt_ok(fmt: str, v: str) -> bool:
    if fmt == "date-time":
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
            return True
        except ValueError:
            return False
    if fmt == "uri":
        return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$", v))
    if fmt == "color":
        return bool(re.match(r"^#[0-9a-fA-F]{6}$", v))
    return True


def _resolve(root: dict, ref: str) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"só $ref locais são aceitos: {ref}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def validate(instance: Any, schema: dict, root: dict | None = None, path: str = "$") -> List[str]:
    """Devolve a lista de erros (vazia quando válido)."""
    root = root if root is not None else schema
    errs: List[str] = []
    if "$ref" in schema:
        return validate(instance, _resolve(root, schema["$ref"]), root, path)
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES[x](instance) for x in types):
            return [f"{path}: esperado {'/'.join(types)}"]
    if "enum" in schema and instance not in schema["enum"]:
        errs.append(f"{path}: valor fora da lista permitida")
    if "const" in schema and instance != schema["const"]:
        errs.append(f"{path}: precisa ser {json.dumps(schema['const'], ensure_ascii=False)}")
    if isinstance(instance, str):
        if len(instance) < schema.get("minLength", 0):
            errs.append(f"{path}: texto curto demais")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errs.append(f"{path}: texto longo demais")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errs.append(f"{path}: formato inválido")
        if "format" in schema and not _fmt_ok(schema["format"], instance):
            errs.append(f"{path}: formato {schema['format']} inválido")
    if _TYPES["number"](instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errs.append(f"{path}: menor que {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errs.append(f"{path}: maior que {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errs.append(f"{path}: precisa ser maior que {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errs.append(f"{path}: precisa ser menor que {schema['exclusiveMaximum']}")
    if isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0):
            errs.append(f"{path}: itens de menos")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errs.append(f"{path}: itens demais")
        if schema.get("uniqueItems"):
            seen = [json.dumps(x, sort_keys=True) for x in instance]
            if len(seen) != len(set(seen)):
                errs.append(f"{path}: itens repetidos")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(instance):
                errs += validate(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(instance, dict):
        for k in schema.get("required", []):
            if k not in instance:
                errs.append(f"{path}: falta o campo obrigatório '{k}'")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props:
                errs += validate(v, props[k], root, f"{path}.{k}")
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    errs.append(f"{path}: campo não permitido '{k}'")
                elif isinstance(extra, dict):
                    errs += validate(v, extra, root, f"{path}.{k}")
    for sub in schema.get("allOf", []):
        errs += validate(instance, sub, root, path)
    if "anyOf" in schema and not any(not validate(instance, s, root, path) for s in schema["anyOf"]):
        errs.append(f"{path}: não combina com nenhuma opção")
    if "oneOf" in schema:
        n = sum(1 for s in schema["oneOf"] if not validate(instance, s, root, path))
        if n != 1:
            errs.append(f"{path}: precisa combinar com exatamente uma opção (combinou com {n})")
    return errs


def load_schema(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
