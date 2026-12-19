"""Progresso legível: "XX% pronto · feitos N de M, faltam K · ETA mm:ss"."""
from __future__ import annotations

import sys
import time


def fmt_eta(seconds: float) -> str:
    if seconds != seconds or seconds == float("inf"):
        return "--:--"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Progress:
    """Barra de progresso em texto, sem dependências.

    unit é o nome do que está sendo contado (frames, passos, segmentos).
    callback, se dado, recebe (feitos, total, pct, eta_s) a cada atualização.
    """

    def __init__(self, total: int, label: str = "", unit: str = "itens", stream=None,
                 every: float = 0.5, callback=None, quiet: bool = False):
        self.total = max(1, int(total))
        self.label = label
        self.unit = unit
        self.stream = stream if stream is not None else sys.stderr
        self.every = every
        self.callback = callback
        self.quiet = quiet
        self.done = 0
        self.t0 = time.monotonic()
        self._last_print = 0.0
        self._last_pct = -1

    @property
    def pct(self) -> int:
        return min(100, int(100 * self.done / self.total))

    def eta(self) -> float:
        if self.done <= 0:
            return float("inf")
        rate = self.done / max(1e-9, time.monotonic() - self.t0)
        return (self.total - self.done) / rate

    def line(self) -> str:
        left = max(0, self.total - self.done)
        head = f"{self.label}: " if self.label else ""
        return (f"{head}{self.pct}% pronto · {self.unit} feitos {self.done} de {self.total}, "
                f"faltam {left} · ETA {fmt_eta(self.eta())}")

    def update(self, n: int = 1) -> None:
        self.done = min(self.total, self.done + n)
        now = time.monotonic()
        pct = self.pct
        if self.callback:
            self.callback(self.done, self.total, pct, self.eta())
        if self.quiet:
            return
        if pct != self._last_pct and (now - self._last_print >= self.every or self.done == self.total):
            self._last_print = now
            self._last_pct = pct
            print(self.line(), file=self.stream, flush=True)

    def set(self, done: int) -> None:
        self.update(int(done) - self.done)

    def close(self) -> None:
        if self.done < self.total:
            self.set(self.total)
