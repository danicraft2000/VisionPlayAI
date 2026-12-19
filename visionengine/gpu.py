"""Descobre a GPU, a memória e o disco desta máquina e recomenda a configuração de treino.

Funciona sem PyTorch (usa o nvidia-smi) e explica o que fazer em cada caso.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Optional


def _nvidia_smi() -> list:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                mem = float(parts[1]) / 1024
            except ValueError:
                continue
            gpus.append({"name": parts[0], "vram_gb": round(mem, 1), "driver": parts[2] if len(parts) > 2 else "",
                         "capability": parts[3] if len(parts) > 3 else ""})
    return gpus


def _torch_gpus() -> tuple:
    try:
        import torch
    except ImportError:
        return None, []
    info = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_ok": torch.cuda.is_available()}
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"name": p.name, "vram_gb": round(p.total_memory / 1024 ** 3, 1),
                         "capability": f"{p.major}.{p.minor}", "bf16": p.major >= 8})
    return info, gpus


def _ram_gb() -> Optional[float]:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError):
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MS()
            m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.total / 1024 ** 3, 1)
        except Exception:
            return None
    return None


def recommend(vram_gb: Optional[float]) -> dict:
    """Configuração de treino pela memória de vídeo."""
    if not vram_gb:
        return {"tier": "cpu", "config": "configs/train/smoke_cpu.yaml", "dit": "configs/train/smoke_cpu.yaml",
                "text": "Sem GPU NVIDIA: dá para testar tudo (smoke), mas treinar de verdade precisa de GPU."}
    if vram_gb < 6:
        return {"tier": "pequena", "config": "configs/train/vae_gpu8gb.yaml", "dit": "configs/train/dit_gpu8gb.yaml",
                "text": f"{vram_gb:.0f} GB é pouco: use a config de 8 GB com batch 1 e resolução menor "
                        "(data.size=[192,112]). Funciona, só que devagar."}
    if vram_gb < 10:
        return {"tier": "gpu8gb", "config": "configs/train/vae_gpu8gb.yaml", "dit": "configs/train/dit_gpu8gb.yaml",
                "text": "Boa para começar: treina em 256x144 e o FFmpeg amplia para 480p na saída."}
    if vram_gb < 20:
        return {"tier": "gpu12gb", "config": "configs/train/vae_gpu12gb.yaml", "dit": "configs/train/dit_gpu12gb.yaml",
                "text": "Treina em 512x288 com um DiT maior. Bom equilíbrio para um canal."}
    return {"tier": "gpu24gb", "config": "configs/train/vae_gpu24gb.yaml", "dit": "configs/train/dit_gpu24gb.yaml",
            "text": "Treina direto em 480p (848x480) com o DiT base."}


def report(path: str = ".") -> dict:
    tinfo, tg = _torch_gpus()
    sg = _nvidia_smi()
    gpus = tg or sg
    vram = max((g["vram_gb"] for g in gpus), default=None)
    disk = shutil.disk_usage(os.path.abspath(path))
    rep = {"system": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
           "torch": tinfo, "gpus": gpus, "nvidia_smi": bool(shutil.which("nvidia-smi")), "ram_gb": _ram_gb(),
           "disk_free_gb": round(disk.free / 1024 ** 3, 1), "recommendation": recommend(vram)}
    notes = []
    if sg and tinfo and not tinfo["cuda_ok"]:
        notes.append("A GPU aparece no nvidia-smi, mas o PyTorch instalado não usa CUDA. Instale o PyTorch com "
                     "CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu124")
    if not gpus and platform.system() == "Windows":
        notes.append("Para ver o modelo da GPU no Windows: Gerenciador de Tarefas > Desempenho > GPU, "
                     "ou rode nvidia-smi no Prompt de Comando.")
    if platform.system() == "Windows":
        notes.append("Os kernels Triton rodam melhor no WSL2 (Ubuntu). No Windows puro o motor usa os kernels "
                     "em PyTorch ou a extensão C++/CUDA (precisa do Visual Studio Build Tools).")
    if rep["ram_gb"] and rep["ram_gb"] < 15:
        notes.append("Menos de 16 GB de RAM: use data.workers=0 ou 1.")
    if rep["disk_free_gb"] < 50:
        notes.append("Pouco espaço livre: cada hora de vídeo em HLS 480p ocupa cerca de 0,5 a 1 GB.")
    for g in gpus:
        try:
            cap = float(g.get("capability") or 0)
        except ValueError:
            cap = 0
        if cap and cap < 7.5:
            notes.append(f"{g['name']}: arquitetura antiga (capacidade {g['capability']}); "
                         "a extensão CUDA mira RTX 20 em diante (sm_75+).")
    rep["notes"] = notes
    return rep


def print_report(rep: dict) -> None:
    print(f"Sistema: {rep['system']} · Python {rep['python']}")
    if rep["torch"]:
        t = rep["torch"]
        print(f"PyTorch {t['torch']} · CUDA {'sim' if t['cuda_ok'] else 'não'}"
              f"{' (build ' + t['cuda_build'] + ')' if t['cuda_build'] else ''}")
    else:
        print("PyTorch não instalado (pip install -r requirements.txt)")
    if rep["gpus"]:
        for g in rep["gpus"]:
            print(f"GPU: {g['name']} · {g['vram_gb']} GB de memória de vídeo"
                  f"{' · capacidade ' + g['capability'] if g.get('capability') else ''}")
    else:
        print("GPU NVIDIA: não encontrada")
    print(f"RAM: {rep['ram_gb'] or '?'} GB · disco livre aqui: {rep['disk_free_gb']} GB")
    r = rep["recommendation"]
    print(f"\nRecomendado ({r['tier']}): {r['text']}")
    print(f"  python -m visionengine train-vae --config {r['config']}")
    print(f"  python -m visionengine train-dit --config {r['dit']}")
    for n in rep["notes"]:
        print(f"• {n}")
