"""The data report, the embedding report and the label report."""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..analysis.forgetting import frequency, similarity_threshold
from ..core import Arm
from ..data.gold import Gold, session_source
from ..data.lme import ABSTENTION_SUFFIX, ANSWER_PREFIX, Chat, session_set, strip_answer_prefix
from ..data.render import render_prompt
from ..features.encoder import EmbeddingStore, Featurizer
from ..policy.schedule import Schedule
from ..reward.train import ChatLabels


def _stats(v) -> dict:
    v = np.asarray(list(v), dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max())}


def data_report(raws: list[dict], chats: dict[str, Chat], gold: dict[str, Gold],
                splits: dict[str, list[str]], store: EmbeddingStore, schedule: Schedule, cfg: dict) -> dict:
    tok = {cid: [store.tokens(c.text) for c in chat.chunks] for cid, chat in chats.items()}
    chat_tokens = {cid: sum(v) for cid, v in tok.items()}
    longest = max(chat_tokens, key=chat_tokens.get)
    mean_ktok = float(np.mean(list(chat_tokens.values()))) / 1000.0

    by_flag: dict[str, list[int]] = {"evidence": [], "filler": []}
    by_source: dict[str, list[int]] = {}
    one_sided = total = 0
    texts = Counter()
    for cid, chat in chats.items():
        g = gold[cid]
        for c in chat.chunks:
            by_flag["evidence" if g.evidence[c.index] else "filler"].append(tok[cid][c.index])
            by_source.setdefault(g.chunk_source[c.index], []).append(tok[cid][c.index])
            one_sided += c.one_sided
            total += 1
            texts[c.key] += 1

    drawn = sum(int((schedule.first_draws(cid, len(chat.chunks)) >= 0).sum()) for cid, chat in chats.items())

    # shared-session rule, at chunk level (two rows per chunk once labelled)
    train, online = splits["train"], splits["online"]
    blocked = session_set(chats[c] for c in online)
    n = ev = n_removed = ev_removed = 0
    for cid in train:
        g = gold[cid]
        for c in chats[cid].chunks:
            n += 1
            ev += g.evidence[c.index]
            if c.session_id in blocked:
                n_removed += 1
                ev_removed += g.evidence[c.index]
    share_before = ev / max(n, 1)
    share_after = (ev - ev_removed) / max(n - n_removed, 1)
    shift = share_after / share_before if share_before > 0 else float("nan")
    lim = cfg["impl"]["evidence_share_shift_limit"]

    # does a session appear as evidence in one chat and as filler in another?
    as_evidence = {strip_answer_prefix(s) for g in gold.values() for s in g.raw_session_ids
                   if s.startswith(ANSWER_PREFIX)}
    as_filler = {s for g in gold.values() for s in g.raw_session_ids if not s.startswith(ANSWER_PREFIX)}
    session_sources = Counter(session_source(s) for s in
                              {s for g in gold.values() for s in g.raw_session_ids})

    unsorted = sum(list(r["haystack_dates"]) != sorted(r["haystack_dates"]) for r in raws)
    after_question = sum(d > c.question_date for c in chats.values() for d in c.session_dates)
    return {
        "chats": len(chats), "chunks": total,
        "chunks_per_chat": _stats(len(c.chunks) for c in chats.values()),
        "evidence_chunks_per_chat": _stats(sum(gold[c].evidence) for c in chats if not gold[c].is_abstention),
        "evidence_chunks_per_training_chat": _stats(sum(gold[c].evidence) for c in train),
        "chunk_tokens_by_evidence_flag": {k: _stats(v) for k, v in by_flag.items()},
        "chunk_tokens_by_source": {k: _stats(v) for k, v in sorted(by_source.items())},
        "one_sided_chunks": int(one_sided),
        "longest_reader_prompt": {"chat_id": longest, "chunk_tokens": chat_tokens[longest],
                                  "prompt_tokens": store.encoder.count_tokens(render_prompt(chats[longest]))},
        "mean_chat_ktok": mean_ktok, "lambda_bound": 1.0 / mean_ktok if mean_ktok > 0 else float("nan"),
        "share_drawn_at_least_once": drawn / max(total, 1),
        "shared_session_rule": {
            "training_chunks": n, "removed": n_removed, "evidence_chunks": int(ev),
            "evidence_removed": int(ev_removed), "evidence_share_before": share_before,
            "evidence_share_after": share_after, "shift": shift,
            "stop_and_ask": bool(np.isfinite(shift) and (shift > lim or shift < 1 / lim))},
        "share_exact_text_copies": 1.0 - len(texts) / max(total, 1),
        "sessions_by_source": dict(session_sources),
        "sessions_evidence_in_one_chat_and_filler_in_another": len(as_evidence & as_filler),
        "question_types": dict(Counter(g.question_type for g in gold.values())),
        "abstention_ids": {"suffix_abs": sum(c.endswith(ABSTENTION_SUFFIX) for c in chats),
                           "contains_abs": sum(ABSTENTION_SUFFIX in c for c in chats)},
        "chats_listed_out_of_timestamp_order_in_file": int(unsorted),    # sorted on load
        "sessions_dated_after_the_question": int(after_question),
        "splits": {k: len(v) for k, v in splits.items()},
        "token_counter": store.encoder.name}


def embedding_report(chats: dict[str, Chat], train_ids: list[str], store: EmbeddingStore,
                     featurizer: Featurizer, cfg: dict) -> dict:
    texts = sorted({c.text for cid in train_ids for c in chats[cid].chunks})
    _, norms = featurizer.many(texts)
    tau = similarity_threshold((chats[c] for c in train_ids), store,
                               cfg["forgetting"]["threshold_percentile"])
    freq = np.concatenate([frequency(chats[c], store, tau) for c in train_ids]) if train_ids else np.zeros(0)
    limit = cfg["features"]["max_tokens"] - int(getattr(store.encoder, "n_special", 0))
    distinct = {c.key: c.text for chat in chats.values() for c in chat.chunks}
    cut = sum(store.tokens(t) > limit for t in distinct.values())
    q = lambda v: {str(p): float(np.percentile(v, p)) for p in (0, 1, 5, 25, 50, 75, 95, 99, 100)} if len(v) else {}
    return {"distinct_training_chunks": len(texts),
            "distinct_chunks": len(distinct),
            "chunks_cut_at_max_tokens": int(cut),        # distinct texts, all chats
            "max_tokens": cfg["features"]["max_tokens"],
            "pre_normalization_norm_percentiles": q(norms),
            "norms_below_1e-3": int((norms < 1e-3).sum()),
            "variance_kept_by_pca": featurizer.projector.explained,
            "tau": tau, "frequency_distribution": dict(sorted(Counter(freq.tolist()).items())),
            "encoder": store.encoder.name}


def label_report(chats: dict[str, Chat], gold: dict[str, Gold], labels: dict[str, ChatLabels],
                 filler_check: dict | None = None, cfg: dict | None = None) -> dict:
    usable = [c for c in labels if labels[c].usable]
    by_type: dict[str, list[float]] = {}
    by_pos: dict[str, list[float]] = {"first": [], "middle": [], "last": [], "only": []}
    arm_change: dict[str, list[float]] = {"delete": [], "edit": []}
    failed_edits = 0
    for cid in usable:
        g = gold[cid]
        ev = g.evidence_chunks
        failed_edits += sum(not e.valid for e in labels[cid].edits.values())
        for lab in labels[cid].labels:
            if not g.evidence[lab.chunk_index]:
                continue
            arm_change["delete" if lab.arm == Arm.DELETE else "edit"].append(lab.answer_change)
            if lab.arm != Arm.DELETE:
                continue
            by_type.setdefault(g.question_type, []).append(lab.answer_change)
            pos = ("only" if len(ev) == 1 else "first" if lab.chunk_index == ev[0]
                   else "last" if lab.chunk_index == ev[-1] else "middle")
            by_pos[pos].append(lab.answer_change)
    d = arm_change["delete"]
    out = {
        "training_chats": len(labels), "usable_chats": len(usable),
        "usable_by_question_type": dict(Counter(gold[c].question_type for c in usable)),
        "rows": sum(len(labels[c].labels) for c in usable),
        "evidence_delete_rows": len(d), "evidence_edit_rows": len(arm_change["edit"]),
        "evidence_edits_failed": int(failed_edits),
        "mean_answer_change": {k: (float(np.mean(v)) if v else None) for k, v in arm_change.items()},
        "delete_answer_change_by_question_type": {k: {"n": len(v), "mean": float(np.mean(v))}
                                                  for k, v in sorted(by_type.items())},
        "delete_answer_change_by_position": {k: {"n": len(v), "mean": float(np.mean(v))}
                                             for k, v in by_pos.items() if v},
        "share_evidence_chunks_with_answer_change_0": float(np.mean(np.array(d) == 0.0)) if d else None}
    if filler_check is not None:
        limit = (cfg or {}).get("impl", {}).get("filler_check_max_flip_rate", 0.05)
        out["filler_check"] = {**filler_check, "stop_and_ask": filler_check["flip_rate"] > limit}
    return out
