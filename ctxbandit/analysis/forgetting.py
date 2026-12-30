"""Forgetting analysis: does what the controller retains follow what the benchmark needs?

Adds no reader calls. Evidence flags are read by this analysis code only.

What this cannot show (design doc): a learned recency effect (the model has no
age input), a retention function (its shape over age comes from the 5% sampling)
or frequency of need (one question per chat).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ..core import Arm
from ..data.gold import Gold
from ..data.lme import Chat
from ..features.encoder import EmbeddingStore, cosine_matrix
from ..policy.schedule import Schedule
from ..reward.train import ChatLabels


# ------------------------------------------------------------- measures ----

def _cross_session_similarity(chat: Chat, store: EmbeddingStore) -> tuple[np.ndarray, np.ndarray]:
    sim = cosine_matrix(store.raw_many([c.text for c in chat.chunks]))
    sess = np.array([c.session_index for c in chat.chunks])
    return sim, sess


def similarity_threshold(chats: Iterable[Chat], store: EmbeddingStore, percentile: float = 99.9) -> float:
    """tau: a percentile of the similarity between chunks from different sessions
    of the same training chat."""
    vals = []
    for chat in chats:
        sim, sess = _cross_session_similarity(chat, store)
        iu = np.triu_indices(len(sess), k=1)
        cross = sess[iu[0]] != sess[iu[1]]
        vals.append(sim[iu][cross].astype(np.float32))
    return float(np.percentile(np.concatenate(vals), percentile)) if vals else float("nan")


def frequency(chat: Chat, store: EmbeddingStore, tau: float) -> np.ndarray:
    """For each chunk: the number of other sessions in the chat holding at least
    one chunk whose similarity to it exceeds tau."""
    sim, sess = _cross_session_similarity(chat, store)
    out = np.zeros(len(sess), dtype=np.int64)
    for j in range(len(sess)):
        hit = (sim[j] > tau) & (sess != sess[j])
        out[j] = len(set(sess[hit].tolist()))
    return out


def recency(chat: Chat) -> tuple[np.ndarray, np.ndarray]:
    """The number of chunks, and of sessions, between each chunk and the question."""
    n = len(chat.chunks)
    return (np.array([n - 1 - c.index for c in chat.chunks]),
            np.array([chat.n_sessions - 1 - c.session_index for c in chat.chunks]))


def need(chat: Chat, gold: Gold, labels: ChatLabels | None = None) -> np.ndarray:
    """1 if the measured answer change for delete is -1, 0 if it is 0. Where no
    label was measured, as in every online chat, the evidence flag. Filler is 0."""
    out = np.array(gold.evidence, dtype=np.float64)
    if labels is not None:
        for lab in labels.labels:
            if lab.arm == Arm.DELETE and gold.evidence[lab.chunk_index] and lab.reader_answer is not None:
                out[lab.chunk_index] = 1.0 if lab.answer_change == -1.0 else 0.0
    return out


def chunk_table(chats: dict[str, Chat], gold: dict[str, Gold], store: EmbeddingStore, tau: float,
                labels: dict[str, ChatLabels] | None = None, ids: Iterable[str] | None = None) -> list[dict]:
    """One record per chunk with its need, recency and frequency."""
    rows = []
    for cid in (ids if ids is not None else chats):
        chat = chats[cid]
        nd = need(chat, gold[cid], (labels or {}).get(cid))
        rc, rs = recency(chat)
        fq = frequency(chat, store, tau)
        for c in chat.chunks:
            rows.append({"chat_id": cid, "chunk": c.index, "need": float(nd[c.index]),
                         "recency_chunks": int(rc[c.index]), "recency_sessions": int(rs[c.index]),
                         "frequency": int(fq[c.index])})
    return rows


# ---------------------------------------------------------- environment ----

def _odds(p: float) -> float:
    return p / (1 - p) if 0 < p < 1 else (float("nan") if p >= 1 else 0.0)


def need_odds_curve(rows: list[dict], key: str, n_bins: int = 8) -> list[dict]:
    """Need odds against recency or frequency, in log-spaced bins (Anderson and
    Schooler's Figures 6 and 7 plot these in log-log form)."""
    x = np.array([r[key] for r in rows], dtype=np.float64)
    y = np.array([r["need"] for r in rows], dtype=np.float64)
    if len(x) == 0:
        return []
    edges = np.unique(np.round(np.logspace(0, np.log10(x.max() + 2), n_bins + 1) - 1))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x < hi)
        if sel.any():
            p = float(y[sel].mean())
            out.append({"lo": float(lo), "hi": float(hi), "x_mean": float(x[sel].mean()),
                        "n": int(sel.sum()), "need_probability": p, "need_odds": _odds(p)})
    return out


def environment(rows: list[dict]) -> dict:
    """Recency should be flat (LongMemEval shuffles evidence sessions into random
    positions); frequency is unknown and the plot decides."""
    return {"recency_chunks": need_odds_curve(rows, "recency_chunks"),
            "recency_sessions": need_odds_curve(rows, "recency_sessions"),
            "frequency": need_odds_curve(rows, "frequency"),
            "n_chunks": len(rows), "need_rate": float(np.mean([r["need"] for r in rows])) if rows else float("nan")}


def plot_environment(env: dict, path: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    keys = [("recency_chunks", "chunks between chunk and question"),
            ("recency_sessions", "sessions between chunk and question"),
            ("frequency", "other sessions with a similar chunk")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (k, label) in zip(axes, keys):
        pts = [(b["x_mean"] + 1, b["need_odds"]) for b in env[k] if b["need_odds"] and b["need_odds"] > 0]
        if pts:
            ax.loglog(*zip(*pts), "o-")
        ax.set_xlabel(f"{label} (+1)")
        ax.set_ylabel("need odds")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ----------------------------------------------------------- controller ----

def controller_table(base: list[dict], records: list[dict], decisions: list[dict] | None,
                     schedule: Schedule, chats: dict[str, Chat]) -> list[dict]:
    """Join the chunk table with one run's outcome, for chunks drawn at least once.

    Retention: whether the chunk is still in context when the chat ends. Edited
    chunks count as retained and are also flagged.
    """
    final = {r["chat_id"]: r["final_context"] for r in records}
    est = {}
    for d in decisions or []:                 # estimated need: -mu for delete, at the first draw
        key = (d["chat_id"], d["chunk"])
        if key not in est and d.get("mu") is not None:
            est[key] = (-float(d["mu"][int(Arm.DELETE)]), d["step"])
    out = []
    for r in base:
        cid = r["chat_id"]
        if cid not in final:
            continue
        first = schedule.first_draws(cid, len(chats[cid].chunks))[r["chunk"]]
        if first < 0:
            continue
        ch = final[cid].get(str(r["chunk"]))
        row = {**r, "retained": ch != "deleted", "edited": ch is not None and ch != "deleted",
               "first_draw_age": int(first - r["chunk"])}
        if (cid, r["chunk"]) in est:
            row["estimated_need"] = est[(cid, r["chunk"])][0]
        out.append(row)
    return out


def _log_odds_ratio(rows: list[dict]) -> float:
    """log odds of retention for needed against not-needed chunks (Haldane correction)."""
    a = sum(r["retained"] and r["need"] == 1 for r in rows) + 0.5
    b = sum((not r["retained"]) and r["need"] == 1 for r in rows) + 0.5
    c = sum(r["retained"] and r["need"] == 0 for r in rows) + 0.5
    d = sum((not r["retained"]) and r["need"] == 0 for r in rows) + 0.5
    return float(np.log(a * d / (b * c)))


def retention_by_need(main: list[dict], random_runs: list[list[dict]], n_boot: int = 2000,
                      seed: int = 0) -> dict:
    """The main test, and it can fail: the odds of retention for needed against
    not-needed chunks, compared with the random run on the same draws."""
    chat_ids = sorted({r["chat_id"] for r in main})
    by_main = {c: [r for r in main if r["chat_id"] == c] for c in chat_ids}
    by_rand = [{c: [r for r in run if r["chat_id"] == c] for c in chat_ids} for run in random_runs]

    def stat(ids):
        m = _log_odds_ratio([r for c in ids for r in by_main[c]])
        rnd = [_log_odds_ratio([r for c in ids for r in by[c]]) for by in by_rand]
        return m, (float(np.mean(rnd)) if rnd else float("nan"))
    m, rnd = stat(chat_ids)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot if len(chat_ids) > 1 else 0):
        ids = [chat_ids[i] for i in rng.integers(0, len(chat_ids), len(chat_ids))]
        a, b = stat(ids)
        diffs.append(a - b)
    lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (float("nan"), float("nan")))
    rate = lambda rows, nd: (float(np.mean([r["retained"] for r in rows if r["need"] == nd]))
                             if any(r["need"] == nd for r in rows) else float("nan"))
    return {"log_odds_ratio_main": m, "log_odds_ratio_random": rnd,
            "difference": m - rnd, "lo": float(lo), "hi": float(hi),
            "passed": bool(m - rnd > 0 and lo > 0),
            "retention_needed_main": rate(main, 1), "retention_not_needed_main": rate(main, 0),
            "edited_share_of_retained_main": float(np.mean([r["edited"] for r in main if r["retained"]]))
            if any(r["retained"] for r in main) else float("nan"),
            "n_needed": sum(r["need"] == 1 for r in main), "n_chunks": len(main)}


def binned(rows: list[dict], x: str, y: str, n_bins: int = 5, log: bool = False) -> list[dict]:
    rows = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    if not rows:
        return []
    xv = np.array([float(r[x]) for r in rows])
    yv = np.array([float(r[y]) for r in rows])
    if log:
        edges = np.unique(np.round(np.logspace(0, np.log10(xv.max() + 2), n_bins + 1) - 1))
    else:
        edges = np.unique(np.quantile(xv, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return [{"lo": float(xv.min()), "hi": float(xv.max()), "n": len(xv),
                 "x_mean": float(xv.mean()), "y_mean": float(yv.mean())}]
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (xv >= lo) & ((xv <= hi) if i == len(edges) - 2 else (xv < hi))
        if sel.any():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(sel.sum()),
                        "x_mean": float(xv[sel].mean()), "y_mean": float(yv[sel].mean())})
    return out


def controller_report(main: list[dict], random_runs: list[list[dict]], n_boot: int = 2000,
                      seed: int = 0) -> dict:
    return {
        "1_retention_by_need": retention_by_need(main, random_runs, n_boot, seed),        # main test
        "2_estimated_vs_observed_need": binned(main, "estimated_need", "need"),
        "3_frequency": {"retention": binned(main, "frequency", "retained", log=True),     # second test
                        "estimated_need": binned(main, "frequency", "estimated_need", log=True),
                        "environment_need": binned(main, "frequency", "need", log=True)},
        "4_recency": {"retention_by_recency": binned(main, "recency_chunks", "retained", log=True),
                      "retention_random": binned([r for run in random_runs for r in run],
                                                 "recency_chunks", "retained", log=True),
                      "note": "reported, not tests: the model has no age input and the shape "
                              "over age comes from the sampling"}}
