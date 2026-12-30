"""Shared draws: which chunks are scored at each step.

The draws are a pure function of (seed, chat, step, chunk), so every policy,
baseline and replay sees the same ones and runs differ only in their decisions.
"""
from __future__ import annotations

import hashlib

import numpy as np

_SCALE = float(2 ** 64)


def drawn(chat_id: str, step: int, chunk_index: int, *, seed: int = 17, rate: float = 0.05) -> bool:
    """True if chunk `chunk_index` is drawn at step `step` of this chat."""
    h = hashlib.blake2b(f"{seed}|{chat_id}|{step}|{chunk_index}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / _SCALE < rate


class Schedule:
    def __init__(self, seed: int = 17, rate: float = 0.05):
        self.seed, self.rate = seed, rate
        self._first: dict[tuple[str, int], np.ndarray] = {}

    def drawn(self, chat_id: str, step: int, chunk_index: int) -> bool:
        return drawn(chat_id, step, chunk_index, seed=self.seed, rate=self.rate)

    def first_draws(self, chat_id: str, n_chunks: int) -> np.ndarray:
        """For each chunk, the first step at which it is drawn, or -1 if never.

        Chunk j can be drawn at steps j .. n_chunks - 1 (it arrives at step j).
        """
        key = (chat_id, n_chunks)
        if key not in self._first:
            first = np.full(n_chunks, -1, dtype=np.int64)
            for j in range(n_chunks):
                for t in range(j, n_chunks):
                    if self.drawn(chat_id, t, j):
                        first[j] = t
                        break
            self._first[key] = first
        return self._first[key]
