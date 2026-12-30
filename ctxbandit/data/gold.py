"""Gold answers, evidence flags, raw session ids and question types.

Imported only by training labels, evaluation and analysis. The policy and
`reward/online.py` must run with this module absent (there is a test).
"""
from __future__ import annotations

from dataclasses import dataclass

from .lme import ABSTENTION_SUFFIX, ANSWER_PREFIX, Chat, load_raw, ordered_sessions

SOURCES = ("evidence_session", "simulated_filler", "sharegpt", "ultrachat")


@dataclass(frozen=True)
class Gold:
    chat_id: str
    answer: str
    question_type: str
    is_abstention: bool
    evidence: tuple[bool, ...]            # per chunk
    raw_session_ids: tuple[str, ...]      # with the answer_ prefix where present
    answer_session_ids: tuple[str, ...]
    chunk_source: tuple[str, ...]         # per chunk, one of SOURCES

    @property
    def evidence_chunks(self) -> list[int]:
        return [i for i, e in enumerate(self.evidence) if e]


def session_source(raw_session_id: str) -> str:
    """Where a session came from, read off its id.

    LongMemEval's compilation script prefixes evidence sessions with `answer_`
    and leaves ShareGPT and UltraChat ids unchanged, so those are found by
    substring. Anything else is from the simulated pool.
    """
    if raw_session_id.startswith(ANSWER_PREFIX):
        return "evidence_session"
    low = raw_session_id.lower()
    if "sharegpt" in low:
        return "sharegpt"
    if "ultrachat" in low:
        return "ultrachat"
    return "simulated_filler"


def build_gold(raw: dict, chat: Chat) -> Gold:
    sids, _dates, sessions = ordered_sessions(raw)      # the same order as the chat's chunks
    is_abs = raw["question_id"].endswith(ABSTENTION_SUFFIX)
    answer_sessions = set(raw.get("answer_session_ids") or [])
    flagged = [any(bool(sessions[c.session_index][k].get("has_answer")) for k in c.turn_idx)
               for c in chat.chunks]
    if is_abs:
        evidence = [False] * len(chat.chunks)      # abstention chats have no evidence chunks
    elif any(flagged):
        evidence = flagged
    else:                                          # no flagged turns: whole answer sessions
        evidence = [sids[c.session_index] in answer_sessions for c in chat.chunks]
    return Gold(
        chat_id=raw["question_id"], answer=str(raw["answer"]),
        question_type=raw["question_type"], is_abstention=is_abs,
        evidence=tuple(evidence), raw_session_ids=tuple(sids),
        answer_session_ids=tuple(sorted(answer_sessions)),
        chunk_source=tuple(session_source(sids[c.session_index]) for c in chat.chunks))


def load_gold(path, chats: dict[str, Chat]) -> dict[str, Gold]:
    return {r["question_id"]: build_gold(r, chats[r["question_id"]]) for r in load_raw(path)}
