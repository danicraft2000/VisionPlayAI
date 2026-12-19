"""Tokenizer BPE em nível de byte, escrito do zero.

Treina as fusões (merges) a partir de um corpus de texto próprio, codifica e
decodifica qualquer texto UTF-8 sem token desconhecido. Salvo em JSON.

Vocabulário: tokens especiais (0..3), os 256 bytes (4..259) e as fusões.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from typing import Iterable, List, Sequence

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|sep|>"]
PAD, BOS, EOS, SEP = range(4)
BYTE0 = len(SPECIALS)
# Separa o texto em pedaços (palavras, números, pontuação, espaços) antes do BPE.
CHUNK_RE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+")


class BPETokenizer:
    def __init__(self, merges: Sequence[Sequence[int]] = ()):
        self.merges: List[tuple] = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.pieces: List[bytes] = [s.encode() for s in SPECIALS] + [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self._cache: dict = {}

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    # ---------- treino ----------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8192, min_freq: int = 2, progress=None) -> "BPETokenizer":
        """Aprende fusões até chegar em vocab_size (ou até nada repetir min_freq vezes)."""
        freq = Counter()
        for text in texts:
            for chunk in CHUNK_RE.findall(text):
                freq[chunk] += 1
        words = [[BYTE0 + b for b in w.encode("utf-8")] for w in freq]
        counts = list(freq.values())
        pairs: Counter = Counter()
        where = defaultdict(set)  # par -> índices das palavras que o contêm
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pairs[p] += counts[i]
                where[p].add(i)
        merges = []
        target = max(0, vocab_size - BYTE0 - 256)
        heap = [(-c, p) for p, c in pairs.items()]  # fila de prioridade com invalidação preguiçosa
        heapq.heapify(heap)
        while len(merges) < target:
            best = None
            while heap:
                negc, p = heapq.heappop(heap)
                if pairs.get(p, 0) == -negc:
                    best, n = p, -negc
                    break
            if best is None or n < min_freq:
                break
            new_id = BYTE0 + 256 + len(merges)
            merges.append(best)
            changed = set()
            for i in list(where.pop(best, ())):
                w, c = words[i], counts[i]
                for p in zip(w, w[1:]):  # tira os pares antigos desta palavra
                    pairs[p] -= c
                    changed.add(p)
                out, j = [], 0
                while j < len(w):
                    if j + 1 < len(w) and (w[j], w[j + 1]) == best:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(w[j])
                        j += 1
                words[i] = out
                for p in zip(out, out[1:]):  # e põe os novos
                    pairs[p] += c
                    where[p].add(i)
                    changed.add(p)
            for p in changed:
                if pairs.get(p, 0) > 0:
                    heapq.heappush(heap, (-pairs[p], p))
                else:
                    pairs.pop(p, None)
            pairs.pop(best, None)
            if progress:
                progress(len(merges), target)
        return cls(merges)

    # ---------- codificação ----------
    def _encode_chunk(self, chunk: str) -> List[int]:
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = [BYTE0 + b for b in chunk.encode("utf-8")]
        while len(ids) > 1:
            best = min(((self.ranks.get(p, 1 << 30), k) for k, p in enumerate(zip(ids, ids[1:]))), default=None)
            if best is None or best[0] == 1 << 30:
                break
            rank, k = best
            ids = ids[:k] + [BYTE0 + 256 + rank] + ids[k + 2:]
        if len(self._cache) < 50000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        out = [BOS] if add_bos else []
        for chunk in CHUNK_RE.findall(text):
            out.extend(self._encode_chunk(chunk))
        if add_eos:
            out.append(EOS)
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            i = int(i)
            if i < BYTE0 and skip_special:
                continue
            if 0 <= i < len(self.pieces):
                parts.append(self.pieces[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def batch(self, texts: Sequence[str], max_len: int = 77):
        """Lista de textos -> (ids [B, L], máscara [B, L]) como listas, com BOS/EOS e PAD."""
        ids, mask = [], []
        for t in texts:
            x = self.encode(t, add_bos=True, add_eos=True)[:max_len]
            if x and x[-1] != EOS and len(x) == max_len:
                x[-1] = EOS
            ids.append(x + [PAD] * (max_len - len(x)))
            mask.append([1] * len(x) + [0] * (max_len - len(x)))
        return ids, mask

    # ---------- arquivo ----------
    def to_dict(self) -> dict:
        return {"type": "visionengine-bpe", "version": 1, "specials": SPECIALS, "merges": [list(m) for m in self.merges]}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("type") != "visionengine-bpe" or d.get("specials") != SPECIALS:
            raise ValueError("arquivo de tokenizer incompatível")
        merges = d.get("merges", [])
        for k, m in enumerate(merges):  # cada fusão só pode usar ids que já existem
            if len(m) != 2 or not all(isinstance(x, int) and 0 <= x < BYTE0 + 256 + k for x in m):
                raise ValueError(f"fusão inválida na posição {k}")
        return cls(merges)
