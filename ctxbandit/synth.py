"""A small synthetic dataset in LongMemEval's record format, for tests and dry runs.

It reproduces the structure that matters: evidence sessions under `answer_`
ids with `has_answer` turns, filler from ShareGPT-like and UltraChat-like
pools, simulated-pool sessions that are evidence in one chat and unflagged
filler (under the bare id) in others, abstention questions, one-sided chunks,
redundant evidence, edits that lose a fact, edits that fail, and questions the
reader gets wrong on the full chat.
"""
from __future__ import annotations

import numpy as np

from .clients.mock import Fact

TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
         "temporal-reasoning", "knowledge-update", "multi-session"]
GENERIC = [f"gen{i}" for i in range(300)]
PERSONAL = ["my", "i", "remember", "favorite", "bought", "named", "birthday", "moved", "started",
            "visited", "family", "plan", "weekend", "job", "hobby", "pet"]
FACTUAL = [f"fact{i}" for i in range(12)]      # the vocabulary of fact-carrying turns


def _words(rng, vocab, n) -> str:
    return " ".join(rng.choice(vocab, size=n).tolist())


def _generic_session(rng, exchanges: int) -> list[dict]:
    out = []
    for _ in range(exchanges):
        out.append({"role": "user", "content": _words(rng, GENERIC, int(rng.integers(8, 20)))})
        out.append({"role": "assistant", "content": _words(rng, GENERIC, int(rng.integers(25, 70)))})
    return out


def _personal_turn(rng, n: int) -> str:
    return _words(rng, PERSONAL, max(n // 2, 1)) + " " + _words(rng, GENERIC, max(n // 2, 1))


def make_dataset(n_answerable: int = 40, n_abstention: int = 4, sessions_per_chat: int = 10,
                 pool: int = 40, seed: int = 0, unusable_every: int = 6) -> tuple[list[dict], dict[str, Fact]]:
    """Returns (records in LongMemEval format, the facts the mock reader needs)."""
    rng = np.random.default_rng(seed)
    sharegpt = {f"sharegpt_{i}": _generic_session(rng, int(rng.integers(2, 5))) for i in range(pool)}
    ultrachat = {f"ultrachat_{i}": _generic_session(rng, int(rng.integers(2, 5))) for i in range(pool)}
    simfill = {}                                # simulated-pool sessions that carry no fact
    for i in range(pool):
        turns = []
        for _ in range(int(rng.integers(2, 4))):
            turns += [{"role": "user", "content": _personal_turn(rng, 12)},
                      {"role": "assistant", "content": _personal_turn(rng, 30)}]
        simfill[f"simfill{i:03d}"] = turns

    # evidence sessions: the simulated pool
    evidence: dict[int, list[tuple[str, list[dict], str]]] = {}
    facts: dict[str, Fact] = {}
    questions: dict[int, str] = {}
    for q in range(n_answerable):
        questions[q] = f"What is fact number {q}?"
        n_ev = 1 + q % 3
        redundant = q % 5 == 4                      # the fact is stated twice: either copy is enough
        markers = [f"FACT-{q}-{k}" for k in range(n_ev)]
        if redundant:
            markers.append(f"COPY-{q}-{n_ev - 1}")
        sessions = []
        for k, marker in enumerate(markers):
            late = (q + k) % 2 == 1                 # a late marker is lost by the mock editor
            body = _words(rng, FACTUAL, 8) + " " + _words(rng, PERSONAL, 6)
            content = f"{body} {marker} {_personal_turn(rng, 2)}" if late else f"{marker} {body}"
            if q % 11 == 3 and k == 0:              # an evidence chunk whose edit fails
                content += " UNEDITABLE"
            turns = []
            if (q + k) % 7 == 0:                    # a leading assistant message: one-sided chunk
                turns.append({"role": "assistant", "content": _personal_turn(rng, 10)})
            turns += [{"role": "user", "content": _personal_turn(rng, 12)},
                      {"role": "assistant", "content": _personal_turn(rng, 30)},
                      {"role": "user", "content": content, "has_answer": True},
                      {"role": "assistant", "content": _personal_turn(rng, 30)}]
            if (q + k) % 5 == 0:                    # a trailing user message: one-sided chunk
                turns.append({"role": "user", "content": _personal_turn(rng, 8)})
            sessions.append((f"sim{q:03d}_{k + 1}", turns, marker))
        evidence[q] = sessions
        if redundant:               # either copy of the last fact is enough
            fact = Fact(answer=f"answer-{q}", need_all=markers[:n_ev - 1], need_any=[markers[n_ev - 1:]])
        else:
            fact = Fact(answer=f"answer-{q}", need_all=list(markers))
        if unusable_every and q % unusable_every == unusable_every - 1:
            fact.need_all = fact.need_all + ["NEVER-PRESENT"]   # the reader gets this one wrong
        facts[questions[q]] = fact

    sim_ids = [(q, i) for q in evidence for i in range(len(evidence[q]))]

    def strip_flags(turns):
        return [{"role": t["role"], "content": t["content"]} for t in turns]

    records = []
    for q in range(n_answerable + n_abstention):
        is_abs = q >= n_answerable
        own = [] if is_abs else evidence[q]
        sessions = [(f"answer_{sid}", turns) for sid, turns, _ in own]
        # one or two evidence sessions of other questions, as unflagged filler under the bare id
        others = [x for x in sim_ids if x[0] != q]
        for idx in rng.choice(len(others), size=min(1 + q % 2, len(others)), replace=False):
            oq, oi = others[idx]
            sid, turns, _ = evidence[oq][oi]
            sessions.append((sid, strip_flags(turns)))
        pools = [simfill, sharegpt, ultrachat]
        j = 0
        while len(sessions) < sessions_per_chat:
            src = pools[j % 3]
            j += 1
            sid = list(src)[int(rng.integers(0, len(src)))]
            if sid not in [x for x, _ in sessions]:
                sessions.append((sid, [dict(t) for t in src[sid]]))
        if q % 9 == 2:                                          # a filler chunk whose edit fails
            sessions[-1] = (sessions[-1][0], [dict(t) for t in sessions[-1][1]])
            sessions[-1][1][0]["content"] += " UNEDITABLE"
        order = rng.permutation(len(sessions))
        sessions = [sessions[i] for i in order]
        dates = [f"2023/05/{d + 1:02d} (Mon) 10:{d:02d}" for d in range(len(sessions))]
        if q % 2:             # like the released file: listed out of timestamp order, sorted on load
            shuffle = np.random.default_rng([seed, q]).permutation(len(sessions))
            sessions, dates = [sessions[i] for i in shuffle], [dates[i] for i in shuffle]
        qid = f"q{q:03d}" + ("_abs" if is_abs else "")
        question = f"What is fact number {q}?"
        records.append({
            "question_id": qid, "question_type": TYPES[q % len(TYPES)], "question": question,
            "answer": "The information is not in the chats." if is_abs else f"answer-{q}",
            "question_date": "2023/06/01 (Thu) 09:00",
            "haystack_session_ids": [s for s, _ in sessions], "haystack_dates": dates,
            "haystack_sessions": [t for _, t in sessions],
            "answer_session_ids": [s for s, _ in sessions if s.startswith("answer_")]})
    return records, facts
