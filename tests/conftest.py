"""Shared fixtures: a hand-built tiny chat, and one full synthetic pipeline run."""
from __future__ import annotations

import numpy as np
import pytest

from ctxbandit import pipeline as pl
from ctxbandit.clients.base import LLM, CallLog
from ctxbandit.clients.mock import Fact, MockEditor, MockJudge, MockReader
from ctxbandit.clients.roles import Editor, Judge, Reader
from ctxbandit.config import load_config
from ctxbandit.data.gold import build_gold
from ctxbandit.data.lme import build_chat
from ctxbandit.features.encoder import EmbeddingStore, HashEncoder

QUESTION = "What colour is the boat?"


def filler_words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def tiny_raw(question_id: str = "t001", late_b: bool = True) -> dict:
    """Three sessions. The answer needs FACT-A and FACT-B, in two chunks of one session.

    FACT-A opens its message (an edit keeps it); FACT-B closes its message when
    `late_b` (the mock editor drops it). One filler session is a single chunk.
    """
    b = (filler_words("b", 12) + " FACT-B") if late_b else ("FACT-B " + filler_words("b", 12))
    return {
        "question_id": question_id, "question_type": "multi-session", "question": QUESTION,
        "answer": "blue", "question_date": "2023/06/01 (Thu) 09:00",
        "haystack_session_ids": ["sharegpt_1", "answer_s1", "ultrachat_9"],
        "haystack_dates": ["2023/05/01 (Mon) 10:00", "2023/05/02 (Tue) 10:00", "2023/05/03 (Wed) 10:00"],
        "haystack_sessions": [
            [{"role": "user", "content": filler_words("u", 10)},
             {"role": "assistant", "content": filler_words("v", 30)},
             {"role": "user", "content": filler_words("w", 10)},
             {"role": "assistant", "content": filler_words("x", 30)}],
            [{"role": "user", "content": "FACT-A " + filler_words("a", 12), "has_answer": True},
             {"role": "assistant", "content": filler_words("c", 20)},
             {"role": "user", "content": b, "has_answer": True},
             {"role": "assistant", "content": filler_words("d", 20)},
             {"role": "user", "content": filler_words("e", 10)},
             {"role": "assistant", "content": filler_words("f", 20)}],
            [{"role": "user", "content": filler_words("y", 10)},
             {"role": "assistant", "content": filler_words("z", 30)}]],
        "answer_session_ids": ["answer_s1"]}


class Kit:
    """Mock reader, judge and editor with a call log, around one fact."""

    def __init__(self, facts=None, editor=None):
        self.encoder = HashEncoder(64)
        self.store = EmbeddingStore(self.encoder)
        self.calllog = CallLog()
        self.reader_client = MockReader(facts if facts is not None else
                                        {QUESTION: Fact("blue", need_all=["FACT-A", "FACT-B"])})
        self.judge_client = MockJudge()
        self.editor_client = editor or MockEditor()
        mk = lambda c, role: LLM(c, role=role, max_tokens=2000, calllog=self.calllog)
        self.reader = Reader(mk(self.reader_client, "reader"))
        self.judge = Judge(mk(self.judge_client, "judge"))
        self.editor = Editor(mk(self.editor_client, "editor"), self.store.tokens)

    @property
    def tokens(self):
        return self.store.tokens


@pytest.fixture
def kit():
    return Kit()


@pytest.fixture
def tiny():
    raw = tiny_raw()
    chat = build_chat(raw)
    return raw, chat, build_gold(raw, chat)


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """Every build step once, on synthetic data. Reused by the tests that need a full run."""
    ws = pl.demo_workspace(tmp_path_factory.mktemp("demo"), load_config(), n_answerable=48,
                           n_abstention=4, seed=1)
    out = {"ws": ws}
    out["data_report"] = pl.stage_data_report(ws)
    out["embedding_report"] = pl.stage_embed(ws)
    out["pilot"] = pl.stage_pilot(ws, judge_matches=50)
    out["labels"] = pl.stage_labels(ws)
    data = pl.build_train_data(ws)
    from ctxbandit.eval.cv import cv_folds
    folds = cv_folds(data)
    out["data"], out["folds"] = data, folds
    out["model_check"] = pl.stage_model_check(ws, data, folds)
    out["replay"] = pl.stage_replay(ws, data, folds)
    assert out["replay"]["passed"], "the synthetic replay check should pass"
    ws.cfg["policy"]["lambda_per_ktok"] = out["replay"]["chosen_lambda"]
    ws.cfg["policy"]["beta"] = out["replay"]["chosen_beta"]
    out["online"] = pl.stage_online(ws, data)
    out["forgetting"] = pl.stage_forgetting(ws, data)
    return out


@pytest.fixture
def rng():
    return np.random.default_rng(0)
