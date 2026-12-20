"""Vídeo com FFmpeg: ler quadros, gravar MP4 (H.264) e empacotar em HLS.

Os quadros passam por pipe em RGB cru, sem arquivos temporários. Toda
gravação mostra a porcentagem ("XX% pronto") com quadros feitos e restantes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Iterable, Optional, Sequence

import numpy as np

from ..progress import Progress


def ffmpeg_bin() -> str:
    path = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    if not path:
        raise RuntimeError("FFmpeg não encontrado. Instale (ffmpeg.org) e deixe no PATH.")
    return path


def ffprobe_bin() -> str:
    path = shutil.which(os.environ.get("FFPROBE", "ffprobe"))
    if not path:
        raise RuntimeError("ffprobe não encontrado (vem junto com o FFmpeg).")
    return path


def probe(path: str) -> dict:
    out = subprocess.run([ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError(f"{path}: nenhuma faixa de vídeo")
    num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    dur = float(info.get("format", {}).get("duration") or v.get("duration") or 0.0)
    frames = int(v.get("nb_frames") or round(dur * fps))
    return {"width": int(v["width"]), "height": int(v["height"]), "fps": fps, "duration": dur, "frames": frames,
            "codec": v.get("codec_name")}


def read_frames(path: str, size: tuple[int, int], fps: Optional[float] = None, start: float = 0.0,
                max_frames: Optional[int] = None, crop: Optional[Sequence[int]] = None,
                anchor: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Lê quadros RGB uint8 [T, H, W, 3] já redimensionados (corta para preencher, sem distorcer).

    crop = (largura, altura, x, y) recorta o vídeo antes (ex.: tira as tarjas pretas);
    anchor diz onde fica o corte de preenchimento (0,5 = centro; 0 = esquerda/topo).
    """
    w, h = size
    ax, ay = (min(1.0, max(0.0, float(v))) for v in anchor)
    vf = [f"scale={w}:{h}:force_original_aspect_ratio=increase",
          f"crop={w}:{h}:(in_w-{w})*{ax:.3f}:(in_h-{h})*{ay:.3f}"]
    if fps:
        vf.insert(0, f"fps={fps}")
    if crop:
        cw, ch, cx, cy = (int(v) for v in crop)
        vf.insert(0, f"crop={cw}:{ch}:{cx}:{cy}")
    cmd = [ffmpeg_bin(), "-v", "error", "-ss", f"{start:.3f}", "-i", path, "-vf", ",".join(vf)]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)


def fit_size(src: Sequence[int], dst: Sequence[int]) -> tuple[int, int]:
    """Maior tamanho (par) com o formato de src que cabe em dst."""
    k = min(dst[0] / src[0], dst[1] / src[1])
    return max(2, int(round(src[0] * k / 2)) * 2), max(2, int(round(src[1] * k / 2)) * 2)


def resize_filters(src: Sequence[int], dst: Optional[Sequence[int]] = None, fps_in: Optional[float] = None,
                   fps_out: Optional[float] = None) -> list[str]:
    """Filtros do FFmpeg para gravar quadros de tamanho src em dst, sem nunca distorcer.

    Mesmo formato: só amplia. Formato diferente (ex.: cinema 2,4:1 numa tela 16:9):
    amplia até caber e completa com tarjas pretas. fps_out maior que fps_in cria os
    quadros do meio por compensação de movimento (ex.: 12 -> 24 qps, como no cinema).
    """
    vf = []
    if fps_in and fps_out and fps_out > fps_in:
        vf.append(f"minterpolate=fps={fps_out:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    if dst and tuple(dst) != tuple(src):
        dw, dh = int(dst[0]), int(dst[1])
        if abs((src[0] / src[1]) / (dw / dh) - 1) <= 0.02:
            vf.append(f"scale={dw}:{dh}:flags=lanczos")
        else:
            fw, fh = fit_size(src, (dw, dh))
            vf += [f"scale={fw}:{fh}:flags=lanczos", f"pad={dw}:{dh}:{(dw - fw) // 2}:{(dh - fh) // 2}:black"]
    return vf


class VideoWriter:
    """Grava quadros RGB uint8 [H, W, 3] num MP4 H.264 pelo stdin do FFmpeg."""

    def __init__(self, path: str, size: tuple[int, int], fps: float = 24.0, crf: int = 20, preset: str = "medium",
                 total_frames: Optional[int] = None, label: str = "Gravando vídeo", quiet: bool = False,
                 out_size: Optional[tuple[int, int]] = None, fps_out: Optional[float] = None):
        """size é o tamanho dos quadros que chegam; out_size (opcional) amplia na gravação (ex.: 854x480),
        com tarjas pretas se o formato for outro; fps_out (opcional) interpola até essa taxa (ex.: 24)."""
        self.w, self.h = size
        ow, oh = out_size or size
        if ow % 2 or oh % 2:
            raise ValueError("largura e altura precisam ser pares para H.264")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.out_size = (ow, oh)
        self.fps = fps_out if fps_out and fps_out > fps else fps
        filters = resize_filters(size, (ow, oh), fps, fps_out)
        vf = ["-vf", ",".join(filters)] if filters else []
        self.proc = subprocess.Popen(
            [ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
             "-r", f"{fps}", "-i", "-", *vf, "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.count = 0
        self.progress = Progress(total_frames, label, unit="quadros", quiet=quiet) if total_frames else None

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.h, self.w, 3) or frame.dtype != np.uint8:
            raise ValueError(f"quadro precisa ser uint8 {(self.h, self.w, 3)}, veio {frame.dtype} {frame.shape}")
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1
        if self.progress:
            self.progress.update(1)

    def write_many(self, frames: Iterable[np.ndarray]) -> None:
        for f in frames:
            self.write(f)

    def close(self) -> str:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"FFmpeg falhou: {err.strip()[-400:]}")
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            self.proc.kill()


def write_video(frames: Iterable[np.ndarray], path: str, fps: float = 24.0, total_frames: Optional[int] = None,
                crf: int = 20, quiet: bool = False) -> str:
    it = iter(frames)
    first = next(it)
    with VideoWriter(path, (first.shape[1], first.shape[0]), fps, crf, total_frames=total_frames, quiet=quiet) as vw:
        vw.write(first)
        vw.write_many(it)
    return path


def to_hls(mp4_path: str, out_dir: str, segment_seconds: int = 4, quiet: bool = False) -> str:
    """Empacota o MP4 em HLS (index.m3u8 + pedaços .ts) para o player do VisionPlay."""
    os.makedirs(out_dir, exist_ok=True)
    duration = max(0.001, probe(mp4_path)["duration"])
    playlist = os.path.join(out_dir, "index.m3u8")
    proc = subprocess.Popen(
        [ffmpeg_bin(), "-v", "error", "-y", "-i", mp4_path, "-c", "copy", "-f", "hls", "-hls_time", str(segment_seconds),
         "-hls_playlist_type", "vod", "-hls_segment_filename", os.path.join(out_dir, "seg_%04d.ts"),
         "-progress", "pipe:1", "-nostats", playlist],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    prog = Progress(1000, "Empacotando HLS", unit="milésimos", quiet=quiet)
    for line in proc.stdout:
        key, _, val = line.strip().partition("=")
        if key in ("out_time_us", "out_time_ms") and val.isdigit():  # out_time_ms também vem em microssegundos
            prog.set(min(1000, int(int(val) / 1e6 / duration * 1000)))
        elif key == "progress" and val == "end":
            prog.set(1000)
    err = proc.stderr.read()
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg (HLS) falhou: {err.strip()[-400:]}")
    prog.close()
    return playlist


def write_image(frame: np.ndarray, path: str, size: Optional[tuple[int, int]] = None) -> str:
    """Grava um quadro RGB uint8 [H, W, 3] como imagem (JPG ou PNG pela extensão), ampliando se pedir
    (com tarjas pretas se o formato for outro)."""
    h, w = frame.shape[:2]
    filters = resize_filters((w, h), size)
    vf = ["-vf", ",".join(filters)] if filters else []
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-i", "-", *vf, "-frames:v", "1", path], input=np.ascontiguousarray(frame).tobytes(),
                   check=True, capture_output=True)
    return path


def tensor_to_frames(video) -> np.ndarray:
    """Tensor [3, T, H, W] em [-1, 1] -> quadros uint8 [T, H, W, 3]."""
    v = video.detach().float().clamp(-1, 1).add(1).mul(127.5).round().byte()
    return v.permute(1, 2, 3, 0).cpu().numpy()
