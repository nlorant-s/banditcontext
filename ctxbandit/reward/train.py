"""Training labels: counterfactual chats, gold-judged answer changes, the lambda*S offset.

This is the only reward code that reads gold answers and evidence flags.

    y_j(a) = s(H^{j->a}, q) - s(H, q)        on full chats, one chunk changed

Labels come only from usable chats (answerable, and answered correctly on the
full original chat), so y is 0 or -1. Filler chunks get 0 for both arms with
no reader call; the pilot and the filler check test that assumption.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from ..clients.base import CONTROLLER
from ..clients.roles import Editor, EditResult, Judge, Reader
from ..core import TRAIN_ASSUMED_ZERO, TRAIN_MEASURED, Arm, Row, td_error
from ..data.gold import Gold
from ..data.lme import Chat, text_key
from ..data.render import DELETED


@dataclass
class Label:
    """One measured or assumed answer change for one (chunk, arm)."""
    chat_id: str
    session_id: str
    chunk_index: int
    arm: Arm
    answer_change: float
    source: str
    judged_against: str
    savings_ktok: float           # realized; nan for an edit that was never made
    tokens: int
    original_ref: str
    edited_ref: str | None = None
    edited_text: str | None = None
    reader_answer: str | None = None
    verdict: bool | None = None


@dataclass
class ChatLabels:
    chat_id: str
    usable: bool
    unedited_answer: str
    unedited_correct: bool
    labels: list[Label] = field(default_factory=list)
    edits: dict[int, EditResult] = field(default_factory=dict)   # evidence chunk -> edit result

    def get(self, chunk: int, arm: Arm) -> Label | None:
        for lab in self.labels:
            if lab.chunk_index == chunk and lab.arm == arm:
                return lab
        return None


def label_chat(chat: Chat, gold: Gold, reader: Reader, judge: Judge, editor: Editor,
               tokens: Callable[[str], int]) -> ChatLabels:
    """Steps 1-4 of "Training labels" for one chat: at most 1 + 2E reader calls."""
    def correct(answer: str) -> bool:
        return judge.gold(chat.question, gold.answer, answer, question_type=gold.question_type,
                          abstention=gold.is_abstention, kind=CONTROLLER)

    unedited = reader.answer(chat, purpose="train_unedited", kind=CONTROLLER)
    ok = correct(unedited.text)
    out = ChatLabels(chat.chat_id, usable=ok and not gold.is_abstention,
                     unedited_answer=unedited.text, unedited_correct=ok)
    if not out.usable:
        return out                # a chat that is not usable gives no rows

    for c in chat.chunks:
        tok = tokens(c.text)
        base = dict(chat_id=chat.chat_id, session_id=c.session_id, chunk_index=c.index,
                    tokens=tok, original_ref=c.key)
        if not gold.evidence[c.index]:
            for arm, saved in ((Arm.DELETE, tok / 1000.0), (Arm.EDIT, float("nan"))):
                out.labels.append(Label(arm=arm, answer_change=0.0, source=TRAIN_ASSUMED_ZERO,
                                        judged_against="none", savings_ktok=saved, **base))
            continue
        ans = reader.answer(chat, {c.index: DELETED}, purpose="train_delete", kind=CONTROLLER)
        good = correct(ans.text)
        out.labels.append(Label(arm=Arm.DELETE, answer_change=float(good) - 1.0,
                                source=TRAIN_MEASURED, judged_against="gold",
                                savings_ktok=tok / 1000.0, reader_answer=ans.text, verdict=good,
                                **base))
        res = editor.edit(c, kind=CONTROLLER, purpose="train_edit")
        out.edits[c.index] = res
        if not res.valid:
            continue              # an evidence chunk whose edit failed: the delete row only
        ans = reader.answer(chat, {c.index: res.edited}, purpose="train_edit_answer", kind=CONTROLLER)
        good = correct(ans.text)
        out.labels.append(Label(arm=Arm.EDIT, answer_change=float(good) - 1.0,
                                source=TRAIN_MEASURED, judged_against="gold",
                                savings_ktok=(res.tokens_before - res.tokens_after) / 1000.0,
                                edited_ref=text_key(res.edited.text), edited_text=res.edited.text,
                                reader_answer=ans.text, verdict=good, **base))
    return out


def compression_ratio(edits: Iterable[EditResult]) -> float:
    """r-bar: total tokens after / total tokens before, over the valid edits."""
    before = after = 0
    for e in edits:
        if e.valid:
            before += e.tokens_before
            after += e.tokens_after
    if before == 0:
        raise ValueError("no valid edits: the compression ratio is undefined")
    return after / before


def rows_from_labels(labels: Iterable[Label], chats: dict[str, Chat], featurize_many,
                     versions: dict[str, str] | None = None, split: str = "train") -> list[Row]:
    """Turn labels into model rows. Every row is unweighted."""
    labels = list(labels)
    texts = [chats[l.chat_id].chunks[l.chunk_index].text for l in labels]
    X, norms = featurize_many(texts)
    return [Row(chat_id=l.chat_id, session_id=l.session_id, chunk_index=l.chunk_index, split=split,
                arm=l.arm, x=X[i].tolist(), pre_norm=float(norms[i]),
                answer_change=l.answer_change, source=l.source, judged_against=l.judged_against,
                savings_ktok=l.savings_ktok, original_ref=l.original_ref, edited_ref=l.edited_ref,
                versions=dict(versions or {}))
            for i, l in enumerate(labels)]


def label_td_error(label: Label, lam: float, rbar: float | None = None) -> float:
    """r = lambda * S + y. An edit that was never made uses the predicted saving."""
    s = label.savings_ktok
    if np.isnan(s):
        if rbar is None:
            raise ValueError("this edit was never made; pass rbar for its predicted saving")
        s = label.tokens * (1.0 - rbar) / 1000.0
    return td_error(lam, s, label.answer_change)
