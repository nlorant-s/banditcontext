"""Reader prompts, and how deleted and edited chunks are rendered.

The reader template and the session layout follow LongMemEval's
`src/generation/run_generation.py` (MIT licence, Wu et al.): full history,
natural-language format, direct-answer variant. An unchanged chat renders to
exactly the benchmark's prompt, because sessions are sorted by date as the
benchmark sorts them and unchanged chunks print their original turns. Two things differ from the benchmark by design: no prompt is cut, and
sessions keep their original numbers after a deletion, so an original and a
counterfactual prompt differ only at the one chunk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

from .lme import Chat, Chunk, format_chunk

READER_TEMPLATE = (
    "I will give you several history chats between you and a user. Please answer the "
    "question based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\n"
    "Current Date: {}\nQuestion: {}\nAnswer:")
SESSION_TEMPLATE = "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n"
TURN_TEMPLATE = "\n\n{}: {}"


class _Deleted:
    def __repr__(self) -> str:
        return "DELETED"


DELETED = _Deleted()


@dataclass(frozen=True)
class Edited:
    """A shorter rewrite that replaces a chunk in place."""
    user: str
    assistant: str

    @property
    def text(self) -> str:
        return format_chunk(self.user, self.assistant)


Change = Union[_Deleted, Edited]
State = Mapping[int, Change]      # chunk index -> its change; absent means unchanged


def _chunk_body(chunk: Chunk, change: Change | None) -> str:
    if change is DELETED:
        return ""                 # a deleted chunk leaves nothing behind
    if isinstance(change, Edited):
        body = ""
        if change.user:           # an empty side is not printed
            body += TURN_TEMPLATE.format("user", change.user.strip())
        if change.assistant:
            body += TURN_TEMPLATE.format("assistant", change.assistant.strip())
        return body
    return "".join(TURN_TEMPLATE.format(role, content.strip()) for role, content in chunk.turns)


def render_history(chat: Chat, state: State | None = None) -> str:
    state = state or {}
    by_session: dict[int, list[Chunk]] = {}
    for c in chat.chunks:
        by_session.setdefault(c.session_index, []).append(c)
    out = ""
    for s in range(chat.n_sessions):
        chunks = by_session.get(s, [])
        if chunks and all(state.get(c.index) is DELETED for c in chunks):
            continue              # a session with no chunks left loses its header too
        body = "".join(_chunk_body(c, state.get(c.index)) for c in chunks)
        out += SESSION_TEMPLATE.format(s + 1, chat.session_dates[s], body)
    return out


def render_prompt(chat: Chat, state: State | None = None) -> str:
    """The full reader prompt. The question goes on this throwaway copy only."""
    return READER_TEMPLATE.format(render_history(chat, state), chat.question_date, chat.question)
