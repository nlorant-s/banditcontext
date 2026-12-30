"""Reader, judge and editor: the prompts and the scoring rules.

Gold-judge prompts follow LongMemEval's `src/evaluation/evaluate_qa.py` (MIT
licence, Wu et al.). This module never imports gold data: callers that hold
gold pass the answer, question type and abstention flag in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from ..data.lme import Chat, Chunk, format_chunk
from ..data.render import Edited, State, render_prompt
from .base import Completion, LLM

_GOLD_BASE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer "
    "yes if the response contains the correct answer. Otherwise, answer no. If the response is "
    "equivalent to the correct answer or contains all the intermediate steps to get the correct "
    "answer, you should also answer yes. If the response only contains a subset of the "
    "information required by the answer, answer no. ")
_GOLD_TAIL = ("\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
              "Is the model response correct? Answer yes or no only.")
GOLD_TEMPLATES = {
    "single-session-user": _GOLD_BASE + _GOLD_TAIL,
    "single-session-assistant": _GOLD_BASE + _GOLD_TAIL,
    "multi-session": _GOLD_BASE + _GOLD_TAIL,
    "temporal-reasoning": _GOLD_BASE + (
        "In addition, do not penalize off-by-one errors for the number of days. If the question "
        "asks for the number of days/weeks/months, etc., and the model makes off-by-one errors "
        "(e.g., predicting 19 days when the answer is 18), the model's response is still "
        "correct. ") + _GOLD_TAIL,
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. Please "
        "answer yes if the response contains the correct answer. Otherwise, answer no. If the "
        "response contains some previous information along with an updated answer, the response "
        "should be considered as correct as long as the updated answer is the required answer."
        + _GOLD_TAIL),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response "
        "from a model. Please answer yes if the response satisfies the desired response. "
        "Otherwise, answer no. The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal "
        "information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."),
}
ABSTENTION_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. The model "
    "could say that the information is incomplete, or some other information is given but the "
    "asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? Answer yes or no only.")

# One fixed prompt for every chat: no question type, gold answer or abstention id.
AGREEMENT_TEMPLATE = (
    "I will give you a question, a reference answer, and a response from a model.\n"
    "Please answer yes if the response gives the same answer to the question as\n"
    "the reference answer. Otherwise, answer no. If the two say the same thing in\n"
    "different words, answer yes. If the response leaves out or changes any part\n"
    "of the reference answer, answer no.\n\n"
    "Question: {question}\n\n"
    "Reference Answer: {reference}\n\n"
    "Model Response: {answer}\n\n"
    "Do the two answers agree? Answer yes or no only.")

EDIT_TEMPLATE = (
    "Rewrite the exchange below as briefly as possible. Keep every fact, name,\n"
    "number, date, preference and decision. Add nothing. Reply in the same\n"
    "format: {fmt}.\n\n{body}")
_FMT_BOTH = 'one line starting "User:" and one line starting "Assistant:"'
_FMT_USER = 'one line starting "User:"'
_FMT_ASSISTANT = 'one line starting "Assistant:"'


def says_yes(text: str, words: int = 10) -> bool:
    """True if the first `words` words of the visible output contain "yes"."""
    return "yes" in " ".join(text.split()[:words]).lower()


def gold_prompt(question: str, gold_answer: str, response: str, question_type: str,
                abstention: bool) -> str:
    if abstention:
        return ABSTENTION_TEMPLATE.format(question, gold_answer, response)
    if question_type not in GOLD_TEMPLATES:
        raise NotImplementedError(f"no judge prompt for question type {question_type!r}")
    return GOLD_TEMPLATES[question_type].format(question, gold_answer, response)


def edit_prompt(chunk: Chunk) -> str:
    fmt = _FMT_BOTH if chunk.user and chunk.assistant else (_FMT_USER if chunk.user else _FMT_ASSISTANT)
    return EDIT_TEMPLATE.format(fmt=fmt, body=format_chunk(chunk.user, chunk.assistant))


_BOTH = re.compile(r"^User:[ \t]*(.*?)\s*\n\s*Assistant:[ \t]*(.*)$", re.S)
_USER = re.compile(r"^User:[ \t]*(.*)$", re.S)
_ASSISTANT = re.compile(r"^Assistant:[ \t]*(.*)$", re.S)


def parse_edit(text: str, has_user: bool, has_assistant: bool) -> Edited | None:
    """Parse an editor reply into the same sides as the original; None if it does not fit."""
    text = text.strip()
    if has_user and has_assistant:
        m = _BOTH.match(text)
        if not m:
            return None
        user, assistant = m.group(1).strip(), m.group(2).strip()
        return Edited(user, assistant) if user and assistant else None
    if has_user:
        m = _USER.match(text)
        if not m or re.search(r"^\s*Assistant:", text, re.M):
            return None
        return Edited(m.group(1).strip(), "") if m.group(1).strip() else None
    m = _ASSISTANT.match(text)
    if not m or re.search(r"^\s*User:", text, re.M):
        return None
    return Edited("", m.group(1).strip()) if m.group(1).strip() else None


@dataclass
class Answer:
    text: str
    completion: Completion


class Reader:
    def __init__(self, llm: LLM):
        self.llm = llm

    def answer(self, chat: Chat, state: State | None = None, *, purpose: str, kind: str,
               repeat: int = 0) -> Answer:
        c = self.llm.call(render_prompt(chat, state), purpose=purpose, kind=kind, repeat=repeat,
                          meta={"chat_id": chat.chat_id})
        return Answer(c.text.strip(), c)


class Judge:
    def __init__(self, llm: LLM, visible_words: int = 10):
        self.llm, self.visible_words = llm, visible_words

    def gold(self, question: str, gold_answer: str, response: str, *, question_type: str,
             abstention: bool, kind: str, purpose: str = "gold_judge") -> bool:
        """Used for training labels and reported accuracy only."""
        c = self.llm.call(gold_prompt(question, gold_answer, response, question_type, abstention),
                          purpose=purpose, kind=kind)
        return says_yes(c.text, self.visible_words)

    def agree(self, question: str, reference: str, response: str, *, kind: str,
              purpose: str = "agreement_judge") -> bool:
        c = self.llm.call(AGREEMENT_TEMPLATE.format(question=question, reference=reference,
                                                    answer=response), purpose=purpose, kind=kind)
        return says_yes(c.text, self.visible_words)


@dataclass
class EditResult:
    valid: bool
    edited: Edited | None
    tokens_before: int
    tokens_after: int
    cut_off: bool
    reason: str = ""


class Editor:
    """Rewrites one chunk. A valid edit parses into the same sides, has no empty
    side and has strictly fewer tokens than the original."""

    def __init__(self, llm: LLM, count_tokens: Callable[[str], int], reasoning_allowance: int = 2000):
        self.llm, self.count_tokens = llm, count_tokens
        self.reasoning_allowance = reasoning_allowance
        self._memo: dict[str, EditResult] = {}

    def edit(self, chunk: Chunk, *, kind: str, purpose: str = "edit") -> EditResult:
        if chunk.key in self._memo:
            return self._memo[chunk.key]
        before = self.count_tokens(chunk.text)
        if before == 0:           # nothing to rewrite: a failed edit, with no call
            self._memo[chunk.key] = EditResult(False, None, 0, 0, False, "empty")
            return self._memo[chunk.key]
        # The visible cap (the original's length) is enforced by the validity rule
        # below; the API cap also has to leave room for the model's reasoning.
        c = self.llm.call(edit_prompt(chunk), purpose=purpose, kind=kind,
                          max_tokens=2 * before + self.reasoning_allowance)
        edited = parse_edit(c.text, bool(chunk.user), bool(chunk.assistant))
        if edited is None:
            res = EditResult(False, None, before, before, c.cut_off, "unparsed")
        else:
            after = self.count_tokens(edited.text)
            if after < before:
                res = EditResult(True, edited, before, after, c.cut_off)
            else:
                res = EditResult(False, None, before, after, c.cut_off, "not_shorter")
        self._memo[chunk.key] = res
        return res
