"""Bootstrap intervals and ranking metrics. Whole chats are resampled, never chunks."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata


def bootstrap(per_chat: Sequence, stat: Callable[[list], float], n: int = 2000, seed: int = 0,
              level: float = 0.95) -> tuple[float, float, float]:
    """(estimate, lower, upper) of `stat` over chats, resampling chats with replacement."""
    items = list(per_chat)
    est = float(stat(items))
    if len(items) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, len(items), size=len(items))
        draws[b] = stat([items[i] for i in idx])
    lo, hi = np.nanpercentile(draws, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return est, float(lo), float(hi)


def bootstrap_mean(values: Sequence[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Fast path for a plain mean over chats."""
    v = np.asarray(list(values), dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def excludes_zero(lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    scores, positive = np.asarray(scores, dtype=np.float64), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, positive: np.ndarray) -> float:
    scores, positive = np.asarray(scores, dtype=np.float64), np.asarray(positive, dtype=bool)
    if positive.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    hits = positive[order]
    precision = np.cumsum(hits) / (np.arange(len(hits)) + 1)
    return float(precision[hits].mean())
