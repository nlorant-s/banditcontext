"""Mock reader, judge and editor for tests and dry runs. No network.

The mock reader answers a question correctly only if every fact marker the
question needs is still in the prompt. The mock editor keeps the first words
of each side, so a marker placed late in a chunk is lost by an edit.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .base import Completion

DONT_KNOW = "I don't know."


@dataclass
class Fact:
    """What the mock reader needs to answer one question."""
    answer: str
    need_all: list[str] = field(default_factory=list)       # every marker must be present
    need_any: list[list[str]] = field(default_factory=list)  # for each group, at least one


class MockReader:
    model = "mock-reader"

    def __init__(self, facts: dict[str, Fact], default: str = DONT_KNOW):
        self.facts, self.default, self.calls = facts, default, 0

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Completion:
        self.calls += 1
        m = re.search(r"\nQuestion: (.*)\nAnswer:$", prompt, re.S)
        question = m.group(1) if m else ""
        fact = self.facts.get(question)
        text = self.default
        if fact is not None:
            history = prompt[:m.start()]
            ok = all(k in history for k in fact.need_all) and all(
                any(k in history for k in group) for group in fact.need_any)
            text = fact.answer if ok else self.default
        return Completion(text=text, finish_reason="stop",
                          prompt_tokens=len(prompt.split()), completion_tokens=len(text.split()),
                          model=self.model)


class MockJudge:
    """Says yes when the response equals the reference (or abstains, for abstention prompts)."""
    model = "mock-judge"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Completion:
        self.calls += 1
        m = re.search(r"\n\n(Correct Answer|Rubric|Explanation|Reference Answer): (.*?)\n\n"
                      r"Model Response: (.*?)\n\n[^\n]*$", prompt, re.S)
        if not m:
            text = "no"
        elif m.group(1) == "Explanation":
            text = "yes" if m.group(3).strip() == DONT_KNOW else "no"
        else:
            text = "yes" if m.group(2).strip() == m.group(3).strip() else "no"
        return Completion(text=text, finish_reason="stop", prompt_tokens=len(prompt.split()),
                          completion_tokens=1, model=self.model)


class MockEditor:
    """Keeps the first `keep` share of the words on each side. A chunk containing
    `fail_marker` gets an unparseable reply, which is a failed edit."""
    model = "mock-editor"

    def __init__(self, keep: float = 0.5, fail_marker: str = "UNEDITABLE"):
        self.keep, self.fail_marker, self.calls = keep, fail_marker, 0

    def _shorten(self, text: str) -> str:
        words = text.split()
        return " ".join(words[:max(1, math.floor(len(words) * self.keep))])

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Completion:
        self.calls += 1
        body = prompt.split("\n\n", 1)[1]
        if self.fail_marker in body:
            text = "Sorry, I cannot rewrite this."
        else:
            m = re.match(r"^(?:User:[ \t]*(?P<u>.*?))?(?:\n?Assistant:[ \t]*(?P<a>.*))?$", body, re.S)
            lines = []
            if m and m.group("u"):
                lines.append("User: " + self._shorten(m.group("u")))
            if m and m.group("a"):
                lines.append("Assistant: " + self._shorten(m.group("a")))
            text = "\n".join(lines)
        return Completion(text=text, finish_reason="stop", prompt_tokens=len(prompt.split()),
                          completion_tokens=len(text.split()), model=self.model)
