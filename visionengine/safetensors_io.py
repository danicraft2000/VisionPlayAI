"""Leitor e gravador do formato SafeTensors, escrito do zero.

Formato: 8 bytes (u64 little-endian) com o tamanho N do cabeçalho, N bytes de
JSON e depois os dados brutos. Cada tensor no JSON tem dtype, shape e
data_offsets [início, fim) relativos ao começo dos dados. "__metadata__"
guarda texto livre (str -> str). Não executa código ao carregar, ao contrário
de pickle: por isso é o formato dos checkpoints do VisionEngine.

Funciona com tensores PyTorch ou arrays NumPy. PyTorch é opcional.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import struct
from typing import Any, Dict, Optional

import numpy as np

MAX_HEADER = 100 * 1024 * 1024  # 100 MiB: cabeçalhos maiores são recusados

# dtype safetensors -> (bytes por elemento, dtype numpy ou None quando o NumPy não tem)
DTYPES = {
    "F64": (8, np.float64), "F32": (4, np.float32), "F16": (2, np.float16), "BF16": (2, None),
    "I64": (8, np.int64), "I32": (4, np.int32), "I16": (2, np.int16), "I8": (1, np.int8),
    "U8": (1, np.uint8), "BOOL": (1, np.bool_),
}
_NP_TO_ST = {np.dtype(v[1]).str: k for k, v in DTYPES.items() if v[1] is not None}


class SafeTensorsError(ValueError):
    pass


def _torch():
    try:
        import torch
        return torch
    except ImportError:  # pragma: no cover - torch é opcional
        return None


def _torch_maps(torch):
    to_st = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
             torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
             torch.uint8: "U8", torch.bool: "BOOL"}
    return to_st, {v: k for k, v in to_st.items()}


def _tensor_bytes(t) -> tuple[str, list, bytes]:
    """Devolve (dtype, shape, bytes little-endian) de um tensor torch ou array numpy."""
    torch = _torch()
    if torch is not None and isinstance(t, torch.Tensor):
        to_st, _ = _torch_maps(torch)
        if t.dtype not in to_st:
            raise SafeTensorsError(f"dtype {t.dtype} não suportado")
        t = t.detach().to("cpu").contiguous()
        shape = list(t.shape)
        if t.dtype == torch.bfloat16:  # NumPy não conhece bf16: grava os 16 bits como int16
            data = t.view(torch.int16).numpy().astype("<i2", copy=False).tobytes()
        else:
            arr = t.numpy()
            data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        return to_st[t.dtype], shape, data
    arr = np.ascontiguousarray(t)
    key = arr.dtype.newbyteorder("<").str if arr.dtype.byteorder not in ("|",) else arr.dtype.str
    st = _NP_TO_ST.get(key) or _NP_TO_ST.get(arr.dtype.str)
    if st is None:
        raise SafeTensorsError(f"dtype numpy {arr.dtype} não suportado")
    return st, list(arr.shape), arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()


def serialize(tensors: Dict[str, Any], metadata: Optional[Dict[str, str]] = None) -> bytes:
    """Monta o arquivo inteiro em memória."""
    header: Dict[str, Any] = {}
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise SafeTensorsError("__metadata__ precisa ser um dicionário de texto para texto")
        header["__metadata__"] = dict(metadata)
    blobs = []
    offset = 0
    for name in sorted(tensors):
        if name == "__metadata__":
            raise SafeTensorsError("nome de tensor reservado: __metadata__")
        dtype, shape, data = _tensor_bytes(tensors[name])
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * ((8 - len(head) % 8) % 8)  # alinha os dados em 8 bytes
    return struct.pack("<Q", len(head)) + head + b"".join(blobs)


def save_file(tensors: Dict[str, Any], path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    data = serialize(tensors, metadata)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)  # troca atômica: nunca deixa um checkpoint pela metade


def _parse_header(buf, total_size: int) -> tuple[dict, int]:
    if total_size < 8:
        raise SafeTensorsError("arquivo curto demais")
    (n,) = struct.unpack("<Q", bytes(buf[:8]))
    if n > MAX_HEADER or 8 + n > total_size:
        raise SafeTensorsError("tamanho de cabeçalho inválido")
    try:
        header = json.loads(bytes(buf[8:8 + n]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SafeTensorsError(f"cabeçalho JSON inválido: {e}") from None
    if not isinstance(header, dict):
        raise SafeTensorsError("cabeçalho precisa ser um objeto JSON")
    data_size = total_size - 8 - n
    spans = []
    for name, info in header.items():
        if name == "__metadata__":
            if not isinstance(info, dict) or not all(isinstance(v, str) for v in info.values()):
                raise SafeTensorsError("__metadata__ inválido")
            continue
        if not isinstance(info, dict) or info.get("dtype") not in DTYPES:
            raise SafeTensorsError(f"{name}: dtype inválido")
        shape, offs = info.get("shape"), info.get("data_offsets")
        if not isinstance(shape, list) or not all(isinstance(s, int) and s >= 0 for s in shape):
            raise SafeTensorsError(f"{name}: shape inválido")
        if not (isinstance(offs, list) and len(offs) == 2 and all(isinstance(o, int) for o in offs)):
            raise SafeTensorsError(f"{name}: data_offsets inválido")
        b, e = offs
        if not 0 <= b <= e <= data_size:
            raise SafeTensorsError(f"{name}: dados fora do arquivo")
        if e - b != math.prod(shape) * DTYPES[info["dtype"]][0]:
            raise SafeTensorsError(f"{name}: tamanho não bate com shape e dtype")
        spans.append((b, e, name))
    spans.sort()
    for (b1, e1, n1), (b2, e2, n2) in zip(spans, spans[1:]):
        if b2 < e1:
            raise SafeTensorsError(f"{n1} e {n2} se sobrepõem")
    return header, 8 + n


def read_header(path: str) -> dict:
    """Só o cabeçalho (rápido, não lê os dados)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        first = f.read(8)
        if len(first) < 8:
            raise SafeTensorsError("arquivo curto demais")
        (n,) = struct.unpack("<Q", first)
        if n > MAX_HEADER or 8 + n > size:
            raise SafeTensorsError("tamanho de cabeçalho inválido")
        buf = first + f.read(n)
    # valida offsets com o tamanho real do arquivo
    header, _ = _parse_header(_HeaderView(buf, size), size)
    return header


class _HeaderView:
    """Fatia só o início do arquivo; usado para validar sem carregar os dados."""

    def __init__(self, buf: bytes, size: int):
        self.buf, self.size = buf, size

    def __getitem__(self, s):
        return self.buf[s]


def load_metadata(path: str) -> Dict[str, str]:
    return dict(read_header(path).get("__metadata__", {}))


def _to_numpy(raw: bytes, dtype: str, shape: list):
    size, npd = DTYPES[dtype]
    if npd is None:  # BF16 -> float32 (bits altos)
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype=np.dtype(npd).newbyteorder("<")).reshape(shape).copy()


def load_file(path: str, device: str = "cpu", framework: str = "pt") -> Dict[str, Any]:
    """Carrega todos os tensores. framework='pt' (PyTorch) ou 'np' (NumPy)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if size else b""
        try:
            header, start = _parse_header(mm, size)
            out: Dict[str, Any] = {}
            torch = _torch() if framework == "pt" else None
            if framework == "pt" and torch is None:
                raise SafeTensorsError("PyTorch não está instalado: use framework='np'")
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                b, e = info["data_offsets"]
                raw = bytes(mm[start + b:start + e])
                if torch is not None:
                    _, from_st = _torch_maps(torch)
                    dt = from_st[info["dtype"]]
                    if e == b:
                        t = torch.empty(info["shape"], dtype=dt)
                    else:
                        t = torch.frombuffer(bytearray(raw), dtype=dt).reshape(info["shape"])
                    out[name] = t.to(device) if device != "cpu" else t
                else:
                    out[name] = _to_numpy(raw, info["dtype"], info["shape"])
            return out
        finally:
            if size:
                mm.close()


def summarize(path: str) -> dict:
    """Resumo para o comando `info`: número de tensores, parâmetros e bytes por dtype."""
    header = read_header(path)
    params, by_dtype = 0, {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        n = math.prod(info["shape"])
        params += n
        by_dtype[info["dtype"]] = by_dtype.get(info["dtype"], 0) + n * DTYPES[info["dtype"]][0]
    return {"tensors": len(header) - ("__metadata__" in header), "params": params, "bytes": by_dtype,
            "metadata": header.get("__metadata__", {})}
