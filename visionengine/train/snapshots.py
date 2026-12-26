"""Checkpoints completos para volumes persistentes (por exemplo, o Drive no Colab).

A pasta de trabalho é local e descartável. Só arquivos de uma mesma gravação
concluída são publicados juntos. Duas gerações por etapa permitem recuperação.
"""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import torch

from ..safetensors_io import read_header

INFERENCE = ("config.json", "tokenizer.json", "vae.safetensors", "text_encoder.safetensors", "dit.safetensors")
FILES = {
    "vae": ("config.json", "vae.safetensors", "disc.safetensors"),
    "dit": (*INFERENCE, "dit_train.safetensors"),
}


def check_state(folder: Path, stage: str, step: int) -> dict:
    """Confere passo do Adam, pesos e dispositivo antes de publicar."""
    state = torch.load(folder / "trainer_state.pt", map_location="cpu", weights_only=True)
    updates = max(int(p["step"]) for p in state["opts"][0]["state"].values())
    if step != state["step"] or step != updates:
        raise ValueError("O passo salvo difere das atualizações reais do AdamW")
    for name in FILES[stage]:
        if not name.endswith(".safetensors") or (stage == "dit" and name == "vae.safetensors"):
            continue
        if int(read_header(folder / name)["__metadata__"]["step"]) != step:
            raise ValueError(f"Passo inconsistente em {name}")
    if stage == "dit" and json.loads((folder / "config.json").read_text())["train_step"] != step:
        raise ValueError("Passo inconsistente no config.json do DiT")
    return dict(state["extra"], updates=updates)


class Snapshots:
    def __init__(self, store: Path, stage: str, local: Path):
        self.store, self.stage, self.local = store, stage, local
        self.required = (*FILES[stage], "trainer_state.pt")
        local.mkdir(parents=True, exist_ok=True)

    def _archives(self):
        return sorted(self.store.glob(self.stage + "-" + "[0-9]" * 9 + ".zip"), reverse=True)

    def save(self, step: int):
        check_state(self.local, self.stage, step)
        dest = self.store / f"{self.stage}-{step:09d}.zip"
        tmp = dest.with_suffix(".partial")
        with ZipFile(tmp, "w") as z:
            for name in self.required:
                z.write(self.local / name, name)
            if (self.local / "log.jsonl").exists():
                z.write(self.local / "log.jsonl", "log.jsonl")
        tmp.replace(dest)
        for old in self._archives()[2:]:
            old.unlink()
        print(f"Checkpoint salvo em {dest.name}", flush=True)

    def restore(self) -> int:
        archives = self._archives()
        for path in archives:
            try:
                step = int(path.stem.split("-")[-1])
                with ZipFile(path) as z:
                    # Lista fechada. A leitura até o fim confere o CRC de cada arquivo.
                    for name in self.required:
                        with z.open(name) as src, (self.local / name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    if "log.jsonl" in z.namelist():
                        (self.local / "log.jsonl").write_bytes(z.read("log.jsonl"))
                    else:
                        (self.local / "log.jsonl").unlink(missing_ok=True)
                check_state(self.local, self.stage, step)
                print(f"Recuperado {path.name}", flush=True)
                return step
            except (BadZipFile, KeyError, EOFError, ValueError) as e:
                warnings.warn(f"Ignorando checkpoint incompleto {path.name}: {e}")
        if archives:
            raise RuntimeError("Nenhum checkpoint íntegro. Preserve esta pasta e escolha outra para reiniciar.")
        return 0
