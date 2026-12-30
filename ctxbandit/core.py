"""Core types shared by every module (design doc, "Core interfaces")."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np


class Arm(IntEnum):
    DELETE = 0
    EDIT = 1                      # noop is never a model arm


NOOP = None                       # the action "keep the chunk unchanged"


def action_name(a: Arm | None) -> str:
    return "noop" if a is None else a.name.lower()


# Row.source values
TRAIN_MEASURED = "train_measured"
TRAIN_ASSUMED_ZERO = "train_assumed_zero"
ONLINE_AGREED_ZERO = "online_agreed_zero"
ONLINE_COUNTERFACTUAL = "online_counterfactual"


@dataclass
class Row:                        # one observation of the answer change for one (chunk, arm)
    chat_id: str
    session_id: str               # with any answer_ prefix stripped
    chunk_index: int
    split: str                    # train | online
    arm: Arm
    x: list[float]                # 32 dims, chunk only
    pre_norm: float
    answer_change: float          # 0 or -1
    source: str                   # train_measured | train_assumed_zero | online_agreed_zero | online_counterfactual
    judged_against: str           # gold | unedited_answer | none
    savings_ktok: float           # realized (nan where no edit was made: assumed-zero edit rows)
    original_ref: str
    edited_ref: str | None
    versions: dict[str, str] = field(default_factory=dict)  # reader, judge, editor, encoder, PCA, config


class RewardGP(Protocol):
    def fit(self, rows: list[Row]) -> None: ...
    def condition(self, rows: list[Row]) -> None: ...        # parameters fixed
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # mean[2], sd[2] of the answer change


def td_error(lam: float, savings_ktok: float, answer_change: float) -> float:
    """One-step TD error against the null policy: r = lambda * S + y."""
    return lam * savings_ktok + answer_change
