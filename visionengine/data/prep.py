"""Prepara os vídeos baixados para o treino: tarjas, cortes de cena e legendas.

Para cada vídeo, o FFmpeg entrega quadros pequenos (6 por segundo) e o numpy mede:
  - tarjas pretas (formato cinema dentro de 16:9): vira um recorte, para a IA
    aprender a imagem e não as faixas;
  - cortes de cena: o treino nunca mistura duas cenas no mesmo clipe;
  - trechos escuros, quase parados ou de letreiro (créditos): ficam fora;
  - uma legenda em português por cena, com o que dá para medir na imagem: luz,
    contraste, cor (quente, fria, preto e branco), movimento da câmera
    (parada, panorâmica, subindo ou descendo) e a fonte (animação 3D, NASA...).
Saída: manifest.json com um item por cena (início, fim e recorte). A análise de
cada vídeo fica guardada em cenas/, então rodar de novo só analisa os novos.
"""
from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..media.ffmpeg_io import ffmpeg_bin, probe

AW = 128           # largura dos quadros de análise
AFPS = 6.0         # quadros por segundo na análise
MIN_SCENE = 1.6    # segundos: um pouco mais que um clipe de treino (17 quadros a 12 qps)
MAX_SCENE = 10.0   # cenas longas viram pedaços de até 10 s (a legenda acompanha o movimento)
VERSION = 4        # muda quando a análise muda (refaz o cache)
# Peso de cada fonte no sorteio dos clipes: os filmes da Blender e as imagens aéreas
# da Wikimedia são os mais "de cinema", mas são poucos minutos perto dos filmes do
# Prelinger (P&B 4:3) e da NASA. Peso 3 = cada cena entra 3 vezes; 0,6 = 60% das cenas.
KIND_WEIGHT = {"blender": 3.0, "wikimedia": 3.0, "nasa": 1.0, "prelinger": 0.6}


# ---------- leitura ----------
def _raw_frames(cmd: List[str], w: int, h: int, ch: int, limit: Optional[int] = None):
    size = w * h * ch
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = 0
    try:
        while limit is None or n < limit:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            n += 1
            yield np.frombuffer(buf, np.uint8).reshape(h, w, ch)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def detect_bars(path: str, src_w: int, src_h: int, max_frames: int = 160) -> Optional[Tuple[int, int, int, int]]:
    """Tarjas pretas pelos quadros-chave. Devolve o recorte (w, h, x, y) em pixels do vídeo, ou None."""
    h = max(2, int(round(AW * src_h / src_w / 2)) * 2)
    cmd = [ffmpeg_bin(), "-v", "error", "-skip_frame", "nokey", "-i", path, "-vf", f"scale={AW}:{h}",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    bright_rows = np.zeros(h)
    bright_cols = np.zeros(AW)
    n = 0
    for fr in _raw_frames(cmd, AW, h, 1, max_frames):
        y = fr[..., 0].astype(np.float32) / 255.0
        bright_rows += (y.max(axis=1) > 0.10)
        bright_cols += (y.max(axis=0) > 0.10)
        n += 1
    if n < 3:
        return None
    rows = bright_rows / n > 0.15   # linha com imagem em pelo menos 15% dos quadros
    cols = bright_cols / n > 0.15
    if rows.sum() < h * 0.3 or cols.sum() < AW * 0.3:
        return None
    top, bottom = int(np.argmax(rows)), int(h - np.argmax(rows[::-1]))
    left, right = int(np.argmax(cols)), int(AW - np.argmax(cols[::-1]))
    if top <= 1 and h - bottom <= 1 and left <= 1 and AW - right <= 1:
        return None
    sy, sx = src_h / h, src_w / AW
    # meia linha de folga só do lado que tem tarja (a borda da imagem fica inteira)
    y0 = 0 if top == 0 else int(np.ceil((top + 0.5) * sy))
    y1 = src_h if bottom == h else int(np.floor((bottom - 0.5) * sy))
    x0 = 0 if left == 0 else int(np.ceil((left + 0.5) * sx))
    x1 = src_w if right == AW else int(np.floor((right - 0.5) * sx))
    cw, chh = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if cw < src_w * 0.5 or chh < src_h * 0.4:
        return None
    return cw, chh, x0, y0


# ---------- medidas por quadro ----------
def _phase_shift(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Deslocamento (dx, dy) de b em relação a a, por correlação de fase com ajuste subpixel."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    r = fa.conj() * fb
    r /= np.abs(r) + 1e-6
    c = np.fft.irfft2(r, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)

    def sub(cm, c0, cp):  # parábola pelos vizinhos do pico
        den = cm - 2 * c0 + cp
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5))
    H, W = c.shape
    fy = sub(c[(iy - 1) % H, ix], c[iy, ix], c[(iy + 1) % H, ix])
    fx = sub(c[iy, (ix - 1) % W], c[iy, ix], c[iy, (ix + 1) % W])
    dy = (iy - H if iy > H // 2 else iy) + fy
    dx = (ix - W if ix > W // 2 else ix) + fx
    return float(dx), float(dy), float(c.max())


MOTION_GAP = 2     # o movimento é medido entre quadros a 1/3 s de distância


def analyze_video(path: str) -> dict:
    """Uma passada pelo vídeo: recorte, cortes de cena e medidas de cada quadro de análise."""
    info = probe(path)
    sw, sh = info["width"], info["height"]
    crop = detect_bars(path, sw, sh)
    cw, chh = (crop[0], crop[1]) if crop else (sw, sh)
    h = max(2, int(round(AW * chh / cw / 2)) * 2)
    vf = ([f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}"] if crop else []) + [f"fps={AFPS}", f"scale={AW}:{h}"]
    cmd = [ffmpeg_bin(), "-v", "error", "-i", path, "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    feats, prev_hist, grays = [], None, []
    lum = np.array([0.299, 0.587, 0.114], np.float32)
    for fr in _raw_frames(cmd, AW, h, 3):
        f = fr.astype(np.float32) / 255.0
        gray = f @ lum
        mx, mn = f.max(axis=2), f.min(axis=2)
        lit = mx > 0.2                      # saturação só onde há luz (no escuro ela é ruído)
        sat = float(((mx - mn) / (mx + 1e-4))[lit].mean()) if lit.mean() > 0.05 else 0.0
        q = (fr // 64).reshape(-1, 3).astype(np.int32)
        hist = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64) / q.shape[0]
        tv = diff = dx = dy = resid = 0.0
        if prev_hist is not None:
            tv = 0.5 * float(np.abs(hist - prev_hist).sum())
            diff = float(np.abs(gray - grays[-1]).mean())
        if len(grays) >= MOTION_GAP:
            ref = grays[-MOTION_GAP]
            dx, dy, _ = _phase_shift(ref, gray)
            shifted = np.roll(ref, (int(round(dy)), int(round(dx))), axis=(0, 1))
            m = min(4 + int(abs(round(dx))), AW // 4)
            n = min(4 + int(abs(round(dy))), h // 4)
            resid = float(np.abs(gray - shifted)[n:h - n, m:AW - m].mean())
        feats.append([float(gray.mean()), float(gray.std()), sat, float(f[..., 0].mean() - f[..., 2].mean()),
                      float((gray < 0.06).mean()), tv, diff, dx / AW, dy / h, resid])
        prev_hist = hist
        grays.append(gray)
        if len(grays) > MOTION_GAP:
            grays.pop(0)
    return {"version": VERSION, "path": path, "width": sw, "height": sh, "duration": info["duration"],
            "fps": info["fps"], "crop": list(crop) if crop else None, "aspect": round(cw / chh, 3),
            "afps": AFPS, "feats": np.round(np.array(feats, np.float32), 4).tolist()}


# ---------- cenas ----------
F_Y, F_STD, F_SAT, F_WARM, F_DARK, F_TV, F_DIFF, F_DX, F_DY, F_RES = range(10)


def _lasting_change(f: np.ndarray, i: int) -> float:
    """Quanto luz, contraste e cor mudaram de vez no quadro i (3 quadros antes x 3 depois), comparado com a
    variação dentro de cada lado. Um corte muda de vez; um clarão ou um tremor da película, não."""
    cols = [F_Y, F_STD, F_SAT, F_WARM, F_DARK]
    before, after = f[max(0, i - 3):i][:, cols], f[i:i + 3][:, cols]
    if len(before) < 2 or len(after) < 2:
        return 0.0
    jump = float(np.abs(after.mean(0) - before.mean(0)).sum())
    inside = float(np.abs(np.diff(before, axis=0)).sum(1).mean() + np.abs(np.diff(after, axis=0)).sum(1).mean()) / 2
    return jump / (inside + 1e-3)


def find_cuts(f: np.ndarray) -> np.ndarray:
    """Cortes: um salto na diferença entre quadros bem acima da vizinhança, ou uma troca forte de cores.

    Em cena de ação a diferença entre quadros já é alta o tempo todo e o corte não se
    destaca nela. Por isso vale também uma troca de cores bem acima da vizinhança,
    com a imagem mudando junto e a mudança ficando (não é um clarão).
    """
    d, tv = f[:, F_DIFF], f[:, F_TV]
    n = len(d)
    cut = np.zeros(n, bool)
    for i in range(1, n):
        lo, hi = max(1, i - 6), min(n, i + 7)
        around = np.concatenate([d[lo:i], d[i + 1:hi]])
        base = float(np.median(around)) if len(around) else 0.0
        around_tv = np.concatenate([tv[lo:i], tv[i + 1:hi]])
        base_tv = float(np.median(around_tv)) if len(around_tv) else 0.0
        cut[i] = ((d[i] > 0.07 and d[i] > 3.0 * base + 0.02) or (tv[i] > 0.5 and d[i] > 0.05)
                  or (tv[i] > 0.3 and tv[i] > 2.5 * base_tv + 0.05 and d[i] > 1.3 * base + 0.03
                      and _lasting_change(f, i) > 2.0))
    return cut


def scenes(an: dict, min_dur: float = MIN_SCENE, max_dur: float = MAX_SCENE) -> List[dict]:
    """Cenas úteis: entre cortes, sem quadros pretos ou vazios, com pelo menos min_dur segundos."""
    f = np.asarray(an["feats"], np.float32)
    if len(f) < 2:
        return []
    step = 1.0 / an["afps"]
    bad = ((f[:, F_DARK] > 0.92) & (f[:, F_Y] < 0.06)) | (f[:, F_STD] < 0.02)  # tela preta, letreiro, quadro liso
    cuts = set(np.where(find_cuts(f))[0].tolist())
    gap = MOTION_GAP / an["afps"]
    out, start = [], 0
    for i in range(1, len(f) + 1):
        if i == len(f) or i in cuts or bad[i] != bad[start]:
            if not bad[start]:
                t0, t1 = start * step, i * step
                n = max(1, int(np.ceil((t1 - t0) / max_dur)))  # cenas longas viram pedaços de até max_dur
                for k in range(n):
                    a, b = t0 + (t1 - t0) * k / n, t0 + (t1 - t0) * (k + 1) / n
                    if b - a < min_dur:
                        continue
                    ia, ib = int(round(a / step)), max(int(round(a / step)) + 1, int(round(b / step)))
                    mo = f[min(ib - 1, ia + MOTION_GAP):ib]  # medidas de movimento só dentro da cena
                    out.append({"start": round(a, 2), "end": round(min(b, an["duration"]), 2),
                                "stats": f[ia:ib].mean(axis=0).tolist(),
                                "pan": float(np.median(mo[:, F_DX]) / gap) if len(mo) else 0.0,
                                "tilt": float(np.median(mo[:, F_DY]) / gap) if len(mo) else 0.0,
                                "resid": float(np.median(mo[:, F_RES])) if len(mo) else 0.0})
            start = i
    return out


# Limites medidos nos filmes da base (cenas do Sintel, Big Buck Bunny, Tears of Steel,
# Prelinger e NASA): saturação de filme P&B fica abaixo de 0,03 e a de filme colorido
# perto de 0,3; o resíduo de movimento tem mediana ~0,03 (p10 ~0,01, p90 ~0,08).
BW_SAT, SOFT_SAT, VIVID_SAT = 0.05, 0.15, 0.45
PAN_MIN, STILL_MAX = 0.03, 0.008       # fração do quadro por segundo
BUSY_RES, CALM_RES = 0.075, 0.015


def describe(sc: dict, aspect: float) -> List[str]:
    """Termos de cinema medidos na cena (em português)."""
    s = sc["stats"]
    tags = []
    y, std, sat, warm, res = s[F_Y], s[F_STD], s[F_SAT], s[F_WARM], sc.get("resid", s[F_RES])
    tags.append("cena escura" if y < 0.2 else "meia-luz" if y < 0.35 else "cena clara" if y > 0.55 else "luz equilibrada")
    if std > 0.26:
        tags.append("alto contraste")
    elif std < 0.12:
        tags.append("contraste suave")
    if sat < BW_SAT:
        tags.append("preto e branco")
    else:
        if warm > 0.08:
            tags.append("tons quentes")
        elif warm < -0.05:
            tags.append("tons frios azulados")
        if sat < SOFT_SAT:
            tags.append("cores suaves")
        elif sat > VIVID_SAT:
            tags.append("cores vivas")
    pan, tilt = sc["pan"], sc["tilt"]  # o conteúdo se move: a câmera vai para o lado oposto
    if abs(pan) > PAN_MIN and abs(pan) >= abs(tilt):
        tags.append("câmera panorâmica para a " + ("direita" if pan < 0 else "esquerda"))
    elif abs(tilt) > PAN_MIN:
        tags.append("câmera subindo" if tilt > 0 else "câmera descendo")
    elif abs(pan) < STILL_MAX and abs(tilt) < STILL_MAX:
        tags.append("câmera parada")
    if res > BUSY_RES:
        tags.append("muito movimento")
    elif res < CALM_RES:
        tags.append("movimento lento")
    if aspect >= 2.1:
        tags.append("formato widescreen de cinema")
    return tags


def _source_text(rec: dict) -> str:
    desc = rec.get("desc", "")
    if rec["kind"] == "blender":
        desc = desc.split(":")[0]  # "animação 3D, fantasia" (o resto é do filme todo, não da cena)
    year = str(rec.get("year") or "")
    decade = f", anos {year[:3]}0" if rec["kind"] == "prelinger" and year[:3].isdigit() else ""
    return f"{desc}{decade}; {rec['title']}"


def caption(sc: dict, rec: dict, aspect: float) -> str:
    return "cinematográfico, " + ", ".join(describe(sc, aspect)) + "; " + _source_text(rec)


# ---------- manifesto ----------
def prepare(base: str = "dados/cinema", say: Callable = print, workers: int = 2) -> str:
    with open(os.path.join(base, "fontes.json"), encoding="utf-8") as f:
        recs = json.load(f)["items"]
    cache_dir = os.path.join(base, "cenas")
    os.makedirs(cache_dir, exist_ok=True)

    def one(rec: dict) -> Optional[dict]:
        cpath = os.path.join(cache_dir, rec["file"].replace("/", "__") + ".json")
        if os.path.exists(cpath):
            with open(cpath, encoding="utf-8") as fh:
                an = json.load(fh)
            if an.get("version") == VERSION:
                return an
        try:
            an = analyze_video(os.path.join(base, rec["file"]))
        except Exception as e:  # noqa: BLE001 - um vídeo ruim não para a base
            say(f"  {rec['title']}: não consegui analisar ({e})")
            return None
        an["path"] = rec["file"]
        with open(cpath, "w", encoding="utf-8") as fh:
            json.dump(an, fh)
        return an

    items, done = [], 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for rec, an in zip(recs, ex.map(one, recs)):
            done += 1
            if not an:
                continue
            scs = scenes(an)
            for sc in scs:
                items.append({"path": rec["file"], "start": sc["start"], "end": sc["end"], "crop": an["crop"],
                              "caption": caption(sc, rec, an["aspect"]), "genre": rec["genre"],
                              "license": rec["license"], "author": rec["author"], "title": rec["title"],
                              "source": rec["source"], "channel": "",
                              "weight": KIND_WEIGHT.get(rec["kind"], 1.0)})
            kept = sum(sc["end"] - sc["start"] for sc in scs)
            say(f"Preparando a base: {int(100 * done / len(recs))}% pronto · vídeos feitos {done} de {len(recs)} · "
                f"{rec['title'][:40]}: {len(scs)} cenas, {kept / 60:.1f} min aproveitados de "
                f"{an['duration'] / 60:.1f}{' · tarjas cortadas' if an['crop'] else ''}")
    man = {"schema": "visionengine.dataset/1", "root": os.path.abspath(base), "items": items}
    path = os.path.join(base, "manifest.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    total = sum(it["end"] - it["start"] for it in items)
    say(f"{len(items)} cenas, {total / 3600:.1f} h de vídeo para treinar.")
    return path
