"""Gêneros que a IA aprende (os mesmos formatos do VisionStudio). Sem dependências."""
from __future__ import annotations

GENRES = ["telejornal", "esportes", "documentario", "entretenimento", "comercial", "chamada"]
GENRE_ID = {g: i + 1 for i, g in enumerate(GENRES)}  # 0 = sem gênero (usado no CFG)
LABELS = {"telejornal": "Telejornais", "esportes": "Esportes", "documentario": "Documentários",
          "entretenimento": "Entretenimento", "comercial": "Comerciais", "chamada": "Chamadas"}


def genre_id(name: str) -> int:
    return GENRE_ID.get((name or "").lower(), 0)
