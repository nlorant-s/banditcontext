"""Load LongMemEval chats, build chunks, make splits, apply the shared-session rule.

Nothing here exposes gold answers, evidence flags, question types or raw
session ids to the objects the policy sees. `make_splits` reads the question
type and the `_abs` suffix from the raw records, but returns only chat ids.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

ANSWER_PREFIX = "answer_"
ABSTENTION_SUFFIX = "_abs"


def strip_answer_prefix(session_id: str) -> str:
    return session_id[len(ANSWER_PREFIX):] if session_id.startswith(ANSWER_PREFIX) else session_id


def format_chunk(user: str, assistant: str) -> str:
    """The text that is embedded, counted and sent to the editor.

    `User: {user}\\nAssistant: {assistant}`; an empty side is not printed.
    """
    lines = []
    if user:
        lines.append(f"User: {user}")
    if assistant:
        lines.append(f"Assistant: {assistant}")
    return "\n".join(lines)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class Chunk:
    """One user message plus the assistant reply that follows it."""
    chat_id: str
    index: int                    # position in the chat; the step at which it arrives
    session_index: int
    pos: int                      # position within its session
    session_id: str               # answer_ prefix stripped
    date: str
    turns: tuple[tuple[str, str], ...]   # the original (role, content) turns, for exact rendering
    turn_idx: tuple[int, ...]            # their indices within the session
    user: str                     # merged user message, "" if this side is empty
    assistant: str                # merged assistant message, "" if this side is empty

    @property
    def text(self) -> str:
        return format_chunk(self.user, self.assistant)

    @property
    def key(self) -> str:
        return text_key(self.text)

    @property
    def one_sided(self) -> bool:
        return not (self.user and self.assistant)


@dataclass(frozen=True)
class Chat:
    """What the policy and the online reward code may see of one chat."""
    chat_id: str
    question: str
    question_date: str
    session_ids: tuple[str, ...]  # answer_ prefix stripped
    session_dates: tuple[str, ...]
    chunks: tuple[Chunk, ...]

    @property
    def n_sessions(self) -> int:
        return len(self.session_ids)


def _merge_same_role(session: list[dict]) -> list[tuple[str, str, list[int]]]:
    """Merge consecutive turns from the same role into one message."""
    merged: list[tuple[str, list[str], list[int]]] = []
    for i, turn in enumerate(session):
        role = turn["role"]
        content = turn["content"].strip()
        if merged and merged[-1][0] == role:
            merged[-1][1].append(content)
            merged[-1][2].append(i)
        else:
            merged.append((role, [content], [i]))
    return [(role, "\n\n".join(p for p in parts if p), idx) for role, parts, idx in merged]


def build_chunks(chat_id: str, sessions: list[list[dict]], session_ids: list[str],
                 dates: list[str]) -> list[Chunk]:
    """Chunks in the order the sessions are given; a chunk never crosses a session."""
    chunks: list[Chunk] = []
    for s, session in enumerate(sessions):
        messages = _merge_same_role(session)
        pos = 0
        i = 0
        while i < len(messages):
            role, text, idx = messages[i]
            user = assistant = ""
            if role == "user":
                user = text
                if i + 1 < len(messages) and messages[i + 1][0] != "user":
                    assistant = messages[i + 1][1]
                    idx = idx + messages[i + 1][2]
                    i += 1
            else:                 # a leading assistant message: user side empty
                assistant = text
            i += 1
            chunks.append(Chunk(
                chat_id=chat_id, index=len(chunks), session_index=s, pos=pos,
                session_id=strip_answer_prefix(session_ids[s]), date=dates[s],
                turns=tuple((session[k]["role"], session[k]["content"]) for k in idx),
                turn_idx=tuple(idx), user=user, assistant=assistant))
            pos += 1
    return chunks


def ordered_sessions(raw: dict) -> tuple[list[str], list[str], list[list[dict]]]:
    """A record's (session ids, dates, sessions) sorted by timestamp.

    The released file is sorted by day but not by time within the day, so this
    applies the benchmark's own rule: `run_generation.py` sorts the sessions by
    their date string before it numbers them. The sort is stable, so sessions
    with the same date keep the file's order. Every reader of a raw record goes
    through here, so session indices mean the same thing everywhere.
    """
    sids, dates, sessions = raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"]
    if not (len(sids) == len(dates) == len(sessions)):
        raise ValueError(f"{raw['question_id']}: session ids, dates and sessions differ in length")
    order = sorted(range(len(dates)), key=lambda i: dates[i])
    return [sids[i] for i in order], [dates[i] for i in order], [sessions[i] for i in order]


def build_chat(raw: dict) -> Chat:
    cid = raw["question_id"]
    sids, dates, sessions = ordered_sessions(raw)
    return Chat(
        chat_id=cid, question=raw["question"], question_date=raw["question_date"],
        session_ids=tuple(strip_answer_prefix(s) for s in sids),
        session_dates=tuple(dates),
        chunks=tuple(build_chunks(cid, sessions, sids, dates)))


def load_raw(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_chats(path: str | Path) -> dict[str, Chat]:
    return {r["question_id"]: build_chat(r) for r in load_raw(path)}


# ---------------------------------------------------------------- splits ----

def _largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Allocate `total` across strata in proportion to their sizes."""
    n = sum(sizes.values())
    if total > n:
        raise ValueError(f"cannot draw {total} from {n}")
    exact = {k: total * v / n for k, v in sizes.items()}
    out = {k: int(np.floor(e)) for k, e in exact.items()}
    left = total - sum(out.values())
    for k in sorted(sizes, key=lambda k: (-(exact[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def _stratified_draw(by_type: dict[str, list[str]], total: int,
                     rng: np.random.Generator) -> list[str]:
    alloc = _largest_remainder({k: len(v) for k, v in by_type.items()}, total)
    out: list[str] = []
    for k in sorted(by_type):
        ids = sorted(by_type[k])
        pick = rng.choice(len(ids), size=alloc[k], replace=False)
        out.extend(ids[i] for i in sorted(pick))
    return out


def make_splits(raws: Iterable[dict], *, train: int = 300, online_answerable: int = 170,
                online_abstention: int = 30, pilot: int = 30, seed: int = 17,
                strict: bool = True) -> dict[str, list[str]]:
    """Split by question, stratified by question type.

    Abstention questions (id ends in `_abs`) all go online. The pilot is drawn
    from the training chats, stratified the same way. With `strict`, the counts
    must match the file exactly.
    """
    raws = list(raws)
    abst = sorted(r["question_id"] for r in raws if r["question_id"].endswith(ABSTENTION_SUFFIX))
    by_type: dict[str, list[str]] = {}
    for r in raws:
        if not r["question_id"].endswith(ABSTENTION_SUFFIX):
            by_type.setdefault(r["question_type"], []).append(r["question_id"])
    n_ans = sum(len(v) for v in by_type.values())
    if strict and (n_ans != train + online_answerable or len(abst) != online_abstention):
        raise ValueError(
            f"split sizes do not match the file: {n_ans} answerable and {len(abst)} abstention "
            f"chats, config wants {train}+{online_answerable} and {online_abstention}")
    rng = np.random.default_rng(seed)
    train_ids = _stratified_draw(by_type, train, rng)
    tset = set(train_ids)
    online_ids = sorted(q for v in by_type.values() for q in v if q not in tset) + abst
    train_by_type = {k: [q for q in v if q in tset] for k, v in by_type.items()}
    train_by_type = {k: v for k, v in train_by_type.items() if v}
    pilot_ids = _stratified_draw(train_by_type, min(pilot, len(train_ids)), rng)
    return {"train": sorted(train_ids), "online": online_ids, "pilot": sorted(pilot_ids)}


# -------------------------------------------------- shared-session rule ----

def session_set(chats: Iterable[Chat]) -> set[str]:
    """Session ids (prefix stripped) that appear in any of the chats."""
    return {s for c in chats for s in c.session_ids}


def drop_shared(rows: list, blocked: set[str]) -> tuple[list, list]:
    """Remove rows whose session also appears in a blocked chat.

    Works on anything with a `session_id` attribute. Returns (kept, removed).
    Every copy of a chunk text that survives is kept.
    """
    kept, removed = [], []
    for r in rows:
        (removed if r.session_id in blocked else kept).append(r)
    return kept, removed
