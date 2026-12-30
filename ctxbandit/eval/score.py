"""Results tables for the online runs. Gold answers are used here for reporting only."""
from __future__ import annotations

import numpy as np

from ..clients.base import EVALUATION, pmap
from ..clients.roles import Judge
from ..data.gold import Gold
from ..data.lme import Chat
from .bootstrap import bootstrap_mean


def _finite_mean(v: np.ndarray):
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else None


def gold_verdicts(records: list[dict], chats: dict[str, Chat], gold: dict[str, Gold],
                  judge: Judge, workers: int = 1) -> dict[str, bool]:
    def one(rec):
        g, c = gold[rec["chat_id"]], chats[rec["chat_id"]]
        return judge.gold(c.question, g.answer, rec["final_answer"], question_type=g.question_type,
                          abstention=g.is_abstention, kind=EVALUATION, purpose="gold_judge_report")
    return {r["chat_id"]: v for r, v in zip(records, pmap(one, records, workers))}


def score_runs(runs: dict[str, list[dict]], chats: dict[str, Chat], gold: dict[str, Gold],
               judge: Judge, cfg: dict, main: str = "main", workers: int = 1) -> dict:
    """Per run: accuracy against gold, tokens, the share of changed answers and the chat reward.

    Runs named `random:<seed>` are averaged into one `random` row. Accuracy is a
    paired difference from each other run, with an interval. Abstention chats
    are reported separately, because deleting everything can make abstention
    look perfect.
    """
    verdict = {name: gold_verdicts(recs, chats, gold, judge, workers) for name, recs in runs.items()}
    ids = sorted(next(iter(runs.values())), key=lambda r: r["chat_id"])
    ids = [r["chat_id"] for r in ids]
    ans_ids = [c for c in ids if not gold[c].is_abstention]
    abs_ids = [c for c in ids if gold[c].is_abstention]

    groups: dict[str, list[str]] = {}
    for name in runs:
        groups.setdefault(name.split(":")[0] if name.startswith("random:") else name, []).append(name)

    def per_chat(group: str, field, chat_ids):
        """Mean over the group's runs of a per-chat value."""
        vals = []
        for name in groups[group]:
            by = {r["chat_id"]: r for r in runs[name]}
            vals.append([field(name, by[c]) for c in chat_ids])
        if not chat_ids:
            return np.zeros(0)
        arr = np.array(vals, dtype=np.float64)
        ok = np.isfinite(arr)
        return np.where(ok.any(axis=0), np.where(ok, arr, 0.0).sum(axis=0) / np.maximum(ok.sum(axis=0), 1), np.nan)

    correct = lambda name, r: float(verdict[name][r["chat_id"]])
    nb, seed = cfg["eval"]["bootstrap"], cfg["data"]["seed"]
    table = {}
    for g in groups:
        acc = per_chat(g, correct, ans_ids)
        f = lambda key: (lambda name, r: float("nan") if r.get(key) is None else float(r[key]))
        row = {
            "runs": groups[g],
            "accuracy_answerable": float(acc.mean()) if len(acc) else float("nan"),
            "accuracy_abstention": float(per_chat(g, correct, abs_ids).mean()) if abs_ids else float("nan"),
            "final_tokens_mean": float(per_chat(g, f("tokens_final"), ids).mean()),
            "tokens_in_context_mean_over_steps": _finite_mean(per_chat(g, f("mean_tokens_in_context"), ids)),
            "share_answers_changed": float(1.0 - per_chat(g, f("agreed"), ids).mean()),
            "chat_reward_sum": float(per_chat(g, f("chat_reward"), ids).sum()),
        }
        learn = [r for name in groups[g] for r in runs[name] if "triggered" in r]
        if learn:
            row.update(chats_triggered=sum(r["triggered"] for r in learn),
                       unprobed_chunks=sum(len(r["unprobed"]) for r in learn),
                       unexplained_chats=sum(bool(r["unexplained"]) and r["triggered"] for r in learn),
                       counterfactual_calls=sum(r["counterfactual_calls"] for r in learn))
        table[g] = row
    if main in groups:
        acc_main = per_chat(main, correct, ans_ids)
        for g in groups:
            if g == main:
                continue
            est, lo, hi = bootstrap_mean(acc_main - per_chat(g, correct, ans_ids), nb, seed)
            table[g]["accuracy_main_minus_this"] = {"estimate": est, "lo": lo, "hi": hi}
    return {"table": table, "n_answerable": len(ans_ids), "n_abstention": len(abs_ids),
            "verdicts": verdict,
            "note": "Intervals are 95% bootstrap over chats. Do not claim 'no accuracy loss'; "
                    "a tie between main, greedy and frozen is no detectable difference."}
