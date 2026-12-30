"""Pilot check, reader check, filler check and cost projection.

Changing all filler at once tests the cumulative effect, which is what the
policy produces.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from ..clients.base import CONTROLLER, EVALUATION, CallLog, pmap
from ..clients.roles import Editor, EditResult, Judge, Reader
from ..core import Arm
from ..data.gold import Gold
from ..data.lme import Chat
from ..data.render import DELETED
from ..reward.train import ChatLabels
from .bootstrap import bootstrap, excludes_zero


def poisson_upper(k: int, level: float = 0.975) -> float:
    """Exact upper limit on a Poisson mean after seeing k events."""
    return float(chi2.ppf(level, 2 * (k + 1)) / 2)


def _correct(chat: Chat, gold: Gold, judge: Judge, answer: str) -> bool:
    return judge.gold(chat.question, gold.answer, answer, question_type=gold.question_type,
                      abstention=gold.is_abstention, kind=EVALUATION, purpose="gold_judge_pilot")


def filler_delete_flips(ids: list[str], chats, gold, labels, reader: Reader, judge: Judge,
                        workers: int = 1, purpose: str = "filler_check_delete") -> dict:
    """Delete every filler chunk at once; count chats answered correctly before and wrong after."""
    base = [c for c in ids if labels[c].unedited_correct]

    def one(cid):
        chat, g = chats[cid], gold[cid]
        state = {j: DELETED for j, e in enumerate(g.evidence) if not e}
        ans = reader.answer(chat, state, purpose=purpose, kind=EVALUATION)
        return (not _correct(chat, g, judge, ans.text)), len(state)
    res = pmap(one, base, workers)
    flips = sum(f for f, _ in res)
    n_chunks = sum(n for _, n in res)
    return {"asked": len(base), "flips": int(flips), "flipped": [c for c, (f, _) in zip(base, res) if f],
            "filler_chunks": int(n_chunks),
            "flip_rate": flips / max(len(base), 1),
            "flips_upper_95": poisson_upper(int(flips)),
            "harm_per_chunk": flips / max(n_chunks, 1),
            "harm_per_chunk_upper_95": poisson_upper(int(flips)) / max(n_chunks, 1)}


def pilot_filler_sample(chat: Chat, gold: Gold, cfg: dict) -> list:
    """The filler chunks the pilot edits in this chat: a fixed random sample of
    `impl.pilot.filler_edit_sample` of them (all of them if that is null or larger).

    The same chunks give the "Filler, edit" row, the editor row and r-bar.
    """
    filler = [c for c in chat.chunks if not gold.evidence[c.index]]
    n = cfg["impl"]["pilot"].get("filler_edit_sample")
    if n is None or len(filler) <= n:
        return filler
    rng = np.random.default_rng([cfg["data"]["seed"], *chat.chat_id.encode()])
    return [filler[i] for i in sorted(rng.choice(len(filler), size=n, replace=False))]


def pilot_check(pilot_ids: list[str], chats: dict[str, Chat], gold: dict[str, Gold],
                labels: dict[str, ChatLabels], reader: Reader, judge: Judge, editor: Editor,
                cfg: dict, calllog: CallLog | None = None, judge_matches: int | None = None,
                workers: int = 1) -> dict:
    """Every row of the pilot table, the reader check and the pilot's edits."""
    p = cfg["impl"]["pilot"]
    seed, nb = cfg["data"]["seed"], cfg["eval"]["bootstrap"]
    usable = [c for c in pilot_ids if labels[c].usable]
    rows: dict[str, dict] = {}

    # Repeats: three fresh answers per question on the original chat (caching off)
    def repeats(cid):
        chat, g = chats[cid], gold[cid]
        out = []
        for k in range(1, p["repeats"] + 1):
            ans = reader.answer(chat, purpose="pilot_repeat", kind=EVALUATION, repeat=k)
            out.append((ans.text, _correct(chat, g, judge, ans.text)))
        return out
    rep = dict(zip(pilot_ids, pmap(repeats, pilot_ids, workers)))
    n_rep = sum(len(v) for v in rep.values())
    differ = sum(ok != labels[c].unedited_correct for c, v in rep.items() for _, ok in v)
    rows["repeats"] = {"repeats": n_rep, "differ": int(differ), "share": differ / max(n_rep, 1),
                       "pass": differ / max(n_rep, 1) <= p["max_repeat_disagreement"]}

    # Filler, delete
    fd = filler_delete_flips(pilot_ids, chats, gold, labels, reader, judge, workers, "pilot_filler_delete")
    rows["filler_delete"] = {**fd, "pass": fd["flips"] <= p["max_filler_flips"]}

    # Filler, edit: edit the sampled filler chunks at once; a failed edit stays unchanged
    filler_edits: list[EditResult] = []

    def filler_edit(cid):
        chat, g = chats[cid], gold[cid]
        chunks = pilot_filler_sample(chat, g, cfg)
        results = [editor.edit(c, kind=EVALUATION, purpose="pilot_filler_edit") for c in chunks]
        state = {c.index: r.edited for c, r in zip(chunks, results) if r.valid}
        if not labels[cid].unedited_correct:
            return results, None
        ans = reader.answer(chat, state, purpose="pilot_filler_edit_answer", kind=EVALUATION)
        return results, not _correct(chat, g, judge, ans.text)
    fe = pmap(filler_edit, pilot_ids, workers)
    for results, _ in fe:
        filler_edits.extend(results)
    flips = sum(bool(f) for _, f in fe if f is not None)
    rows["filler_edit"] = {"asked": sum(f is not None for _, f in fe), "flips": int(flips),
                           "chunks_edited": len(filler_edits), "sample_per_chat": p.get("filler_edit_sample"),
                           "pass": flips <= p["max_filler_flips"]}

    # Evidence: mean answer change of deleting each evidence chunk, by-chat interval
    per_chat = [[l.answer_change for l in labels[c].labels
                 if l.arm == Arm.DELETE and gold[c].evidence[l.chunk_index]] for c in usable]
    per_chat = [v for v in per_chat if v]
    pooled = lambda items: (sum(sum(v) for v in items) / max(sum(len(v) for v in items), 1))
    est, lo, hi = bootstrap(per_chat, pooled, nb, seed) if per_chat else (float("nan"),) * 3
    rows["evidence"] = {"chunks": sum(len(v) for v in per_chat), "mean_answer_change": est,
                        "lo": lo, "hi": hi,
                        "pass": bool(est <= p["evidence_mean_at_most"] and excludes_zero(lo, hi))}

    # Redundancy: delete together the evidence chunks whose own answer change is 0
    def redundancy(cid):
        chat, g = chats[cid], gold[cid]
        zero = [l.chunk_index for l in labels[cid].labels
                if l.arm == Arm.DELETE and g.evidence[l.chunk_index] and l.answer_change == 0.0]
        if len(zero) < 2:
            return None
        ans = reader.answer(chat, {j: DELETED for j in zero}, purpose="pilot_redundancy", kind=EVALUATION)
        return not _correct(chat, g, judge, ans.text)
    red = [r for r in pmap(redundancy, usable, workers) if r is not None]
    rows["redundancy"] = {"chats": len(red), "flips": int(sum(red)), "pass": None}   # no threshold

    # Editor: all edits made in the pilot
    edits = filler_edits + [e for c in pilot_ids for e in labels[c].edits.values()]
    fails = sum(not e.valid for e in edits)
    rows["editor"] = {"edits": len(edits), "failed": int(fails), "share": fails / max(len(edits), 1),
                      "pass": fails / max(len(edits), 1) <= p["max_edit_fail_rate"]}

    # Judge: 50 gold-judged answers to check by hand
    rng = np.random.default_rng(seed)
    judged = [{"chat_id": c, "question": chats[c].question, "gold_answer": gold[c].answer,
               "response": labels[c].unedited_answer, "judge_says_correct": labels[c].unedited_correct}
              for c in pilot_ids]
    judged += [{"chat_id": c, "question": chats[c].question, "gold_answer": gold[c].answer,
                "response": l.reader_answer, "judge_says_correct": l.verdict}
               for c in usable for l in labels[c].labels if l.reader_answer is not None]
    pick = rng.permutation(len(judged))[:p["judge_handcheck_n"]]
    rows["judge"] = {"to_check": len(pick), "matches": judge_matches,
                     "pass": None if judge_matches is None else judge_matches >= p["judge_handcheck_min"]}

    # Output cap: no reader or editor response cut off by its cap
    cut = [r for r in (calllog.records if calllog else [])
           if r["role"] in ("reader", "editor") and r["finish_reason"] in ("length", "model_length")]
    rows["output_cap"] = {"cut_off": len(cut), "pass": len(cut) == 0}

    extra = {}
    if p.get("agreement_noise_row"):
        # Agreement: each repeat against the first answer to the same unchanged chat.
        # A "no" here is what would trigger counterfactuals online with nothing changed.
        # Report only: it is the one check on the judge the online reward depends on.
        pairs = [(c, text, ok) for c in pilot_ids for text, ok in rep[c]]

        def agrees(item):
            c, text, _ = item
            if text.strip() == labels[c].unedited_answer.strip():
                return True, True                 # identical strings agree without a call
            return judge.agree(chats[c].question, labels[c].unedited_answer, text, kind=EVALUATION,
                               purpose="pilot_agreement_noise"), False
        res = pmap(agrees, pairs, workers)
        no = [(c, ok) for (c, _, ok), (same, _) in zip(pairs, res) if not same]
        extra["agreement_noise"] = {
            "pairs": len(pairs), "identical_strings": sum(ident for _, ident in res),
            "judge_calls": sum(not ident for _, ident in res),
            "judge_said_no": len(no), "share": len(no) / max(len(pairs), 1),
            # "no" although the gold judge marks both answers correct: the judge is stricter than gold
            "said_no_with_both_correct": sum(ok and labels[c].unedited_correct for c, ok in no),
            "chats_with_a_no": len({c for c, _ in no}), "chats": len(pilot_ids), "pass": None}

    reader_check = {"usable": len(usable), "of": len(pilot_ids),
                    "pass": len(usable) >= min(p["reader_check_min_usable"], len(pilot_ids))}
    passes = [r["pass"] for r in rows.values() if r["pass"] is not None]
    return {"rows": rows, "extra": extra, "reader_check": reader_check,
            "passed": all(passes) and rows["judge"]["pass"] is True and reader_check["pass"],
            "pending": [k for k, r in rows.items() if r["pass"] is None and k != "redundancy"],
            "judge_handcheck": [judged[i] for i in pick],
            "filler_edits": filler_edits}


def cost_projection(calllog: CallLog, cfg: dict, n_train: int, n_pilot: int,
                    evidence_per_chat: float) -> dict:
    """Project the full label run from what the pilot's reader calls cost."""
    reader = [r for r in calllog.records if r["role"] == "reader" and r["kind"] == CONTROLLER]
    if not reader:
        return {}
    mean_in = float(np.mean([r["prompt_tokens"] for r in reader]))
    mean_out = float(np.mean([r["completion_tokens"] for r in reader]))
    calls = (n_train - n_pilot) * (1 + 2 * evidence_per_chat)
    price = cfg["impl"]["price_per_mtok"]
    return {"mean_prompt_tokens": mean_in, "mean_completion_tokens": mean_out,
            "projected_reader_calls_upper": calls,
            "projected_cost_usd": calls * (mean_in * price["input"] + mean_out * price["output"]) / 1e6,
            "note": "upper bound: assumes every remaining chat is usable"}
