"""Online reward: agreement judging, triggered counterfactuals, online rows.

Reads the question, the reader's answers and token counts. Never reads gold
answers, evidence flags, session sources, question types or abstention ids, so
every online chat is treated alike. This module must import without
`data/gold.py` (there is a test).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..clients.base import CONTROLLER, EVALUATION
from ..clients.roles import Judge, Reader
from ..core import ONLINE_AGREED_ZERO, ONLINE_COUNTERFACTUAL, Row
from ..data.lme import Chat, text_key
from ..data.render import Edited
from ..policy.ucb import ChangedChunk


class BudgetExceeded(RuntimeError):
    """The hard limit on counterfactual calls for a learning run was reached."""


class CounterfactualBudget:
    def __init__(self, limit: int = 2000):
        self.limit, self.used = limit, 0

    def spend(self, n: int) -> None:
        if self.used + n > self.limit:
            raise BudgetExceeded(f"counterfactual calls would reach {self.used + n} > {self.limit}")
        self.used += n


@dataclass
class OnlineReward:
    agreed: bool
    triggered: bool = False
    rows: list[Row] = field(default_factory=list)
    probed: list[int] = field(default_factory=list)
    unprobed: list[int] = field(default_factory=list)
    unexplained: bool = False
    counterfactual_calls: int = 0
    records: list[dict] = field(default_factory=list)     # for the label/reward log


def answers_agree(chat: Chat, reference: str, answer: str, judge: Judge, *, kind: str) -> bool:
    """The agreement judge; identical strings agree without a call."""
    if answer.strip() == reference.strip():
        return True
    return judge.agree(chat.question, reference, answer, kind=kind)


def _row(chat: Chat, ch: ChangedChunk, answer_change: float, source: str,
         versions: dict[str, str]) -> Row:
    chunk = chat.chunks[ch.chunk]
    edited = ch.change if isinstance(ch.change, Edited) else None
    return Row(chat_id=chat.chat_id, session_id=chunk.session_id, chunk_index=ch.chunk,
               split="online", arm=ch.arm, x=[float(v) for v in ch.x], pre_norm=ch.pre_norm,
               answer_change=answer_change, source=source, judged_against="unedited_answer",
               savings_ktok=ch.savings_ktok, original_ref=chunk.key,
               edited_ref=text_key(edited.text) if edited else None, versions=dict(versions))


def reward_rows(chat: Chat, changed: list[ChangedChunk], answer: str, unedited_answer: str, *,
                reader: Reader, judge: Judge, max_counterfactuals: int = 10,
                budget: CounterfactualBudget | None = None,
                versions: dict[str, str] | None = None) -> OnlineReward:
    """Rewards for one finished chat. They arrive when the chat ends.

    If the reported answer agrees with the unedited answer, every changed chunk
    adds one row of 0 for the arm taken and no reader call is made. If they
    differ, up to `max_counterfactuals` changed chunks, those with the highest
    estimated need for the arm taken at decision time, are probed on the
    ORIGINAL chat with only that chunk changed. Restoring one chunk in the
    edited chat would hide the harm when two needed chunks are gone.
    """
    versions = versions or {}
    agreed = answers_agree(chat, unedited_answer, answer, judge, kind=EVALUATION)
    out = OnlineReward(agreed=agreed)
    if not changed:
        return out                # a chat with no changed chunk adds no rows
    if agreed:
        for ch in changed:
            out.rows.append(_row(chat, ch, 0.0, ONLINE_AGREED_ZERO, versions))
            out.records.append({"chat_id": chat.chat_id, "chunk": ch.chunk, "arm": int(ch.arm),
                                "source": ONLINE_AGREED_ZERO, "answer_change": 0.0,
                                "judged_against": "unedited_answer"})
        return out

    out.triggered = True
    # estimated need for the arm taken is -mu: the lowest mu first
    ranked = sorted(changed, key=lambda ch: (ch.mu, ch.chunk))
    probe, rest = ranked[:max_counterfactuals], ranked[max_counterfactuals:]
    if budget is not None:
        budget.spend(len(probe))
    any_harm = False
    for ch in probe:
        cf = reader.answer(chat, {ch.chunk: ch.change}, purpose="online_counterfactual",
                           kind=CONTROLLER)
        same = answers_agree(chat, unedited_answer, cf.text, judge, kind=CONTROLLER)
        y = 0.0 if same else -1.0
        any_harm |= not same
        out.counterfactual_calls += 1
        out.probed.append(ch.chunk)
        out.rows.append(_row(chat, ch, y, ONLINE_COUNTERFACTUAL, versions))
        out.records.append({"chat_id": chat.chat_id, "chunk": ch.chunk, "arm": int(ch.arm),
                            "source": ONLINE_COUNTERFACTUAL, "answer_change": y,
                            "judged_against": "unedited_answer", "reader_answer": cf.text,
                            "verdict": same})
    out.unprobed = [ch.chunk for ch in rest]             # these add no row
    out.unexplained = not any_harm                       # no probed chunk gives -1
    return out
