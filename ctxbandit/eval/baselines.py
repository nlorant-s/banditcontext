"""Baselines at matched token savings: random, sliding window, longest-first.

Each returns the chunks to delete in one chat. Deletion continues until the
tokens removed reach the target, so the total is matched to within one chunk.
Random and longest-first choose among the chunks drawn at least once, and each
deletion takes effect at the chunk's first draw; the caller handles the timing.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _take_until(order: Iterable[int], tok: Sequence[int], target: float) -> list[int]:
    out, removed = [], 0.0
    for j in order:
        if removed >= target:
            break
        out.append(int(j))
        removed += tok[j]
    return out


def random_targets(candidates: Sequence[int], tok: Sequence[int], target: float,
                   rng: np.random.Generator) -> list[int]:
    """The drawn chunks in a random order, deleted until the target is reached."""
    cand = np.array(sorted(candidates), dtype=np.int64)
    return _take_until(rng.permutation(cand), tok, target) if len(cand) and target > 0 else []


def longest_first_targets(candidates: Sequence[int], tok: Sequence[int], target: float) -> list[int]:
    """The longest drawn chunks first."""
    order = sorted(candidates, key=lambda j: (-tok[j], j))
    return _take_until(order, tok, target) if target > 0 else []


def sliding_window_targets(n_chunks: int, tok: Sequence[int], target: float) -> list[int]:
    """The oldest chunks first. This baseline does not follow the draws."""
    return _take_until(range(n_chunks), tok, target) if target > 0 else []


def baseline_seed(seed: int, chat_id: str) -> np.random.Generator:
    return np.random.default_rng([seed, *chat_id.encode()])
