"""Licenças aceitas para treinar a IA. Programação de emissoras sem licença é recusada."""
from __future__ import annotations

# id -> rótulo em português (o mesmo texto que o VisionStudio mostra)
ALLOWED = {
    "own": "Própria (eu gravei ou criei)",
    "licensed": "Licenciada (tenho contrato)",
    "cc-by": "Creative Commons BY",
    "cc-by-sa": "Creative Commons BY-SA",
    "cc0": "CC0 / domínio público",
    "public-domain": "CC0 / domínio público",
    "synthetic": "Gerado pelo próprio VisionEngine",
}
_BY_LABEL: dict = {}
for _k, _v in ALLOWED.items():  # o primeiro id de cada rótulo vale (CC0 / domínio público -> cc0)
    _BY_LABEL.setdefault(_v.lower(), _k)
REFUSED_HINTS = ("tv aberta", "emissora", "broadcast", "all rights reserved", "todos os direitos", "desconhecida",
                 "unknown", "youtube", "globoplay", "pirata")


def normalize(value: str) -> str | None:
    """Aceita o id ('cc-by') ou o rótulo do site; devolve o id ou None."""
    v = (value or "").strip().lower()
    if v in ALLOWED:
        return v
    return _BY_LABEL.get(v)


def check(value: str) -> tuple[bool, str]:
    lic = normalize(value)
    if lic:
        return True, lic
    low = (value or "").lower()
    if any(h in low for h in REFUSED_HINTS):
        return False, "conteúdo de terceiros sem licença não pode treinar a IA"
    return False, f"licença não reconhecida: {value!r}"
