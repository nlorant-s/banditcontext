"""Online runs and baselines. No gold here: accuracy is scored in `eval/score.py`.

Each decision is made before its reward is seen. Every run uses the same
chats, and every run that samples uses the same draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..clients.base import CONTROLLER, EVALUATION, pmap
from ..clients.roles import Editor, Judge, Reader
from ..core import Arm
from ..data.lme import Chat
from ..data.render import DELETED, Edited
from ..features.encoder import Featurizer
from ..log.writers import RunLog
from ..policy.schedule import Schedule
from ..policy.ucb import (ChatRun, UCBPolicy, make_apply, run_chat, target_decider, ucb_decider)
from ..reward.online import CounterfactualBudget, answers_agree, reward_rows
from .baselines import (baseline_seed, longest_first_targets, random_targets,
                        sliding_window_targets)


class PauseRun(RuntimeError):
    """Too many of the first chats triggered counterfactuals: pause and report."""


@dataclass
class Bench:
    """What an online run may touch. It holds no gold."""
    reader: Reader
    judge: Judge
    editor: Editor
    featurizer: Featurizer
    schedule: Schedule
    tokens: Callable[[str], int]
    cfg: dict
    versions: dict


def online_order(chat_ids: list[str], seed: int) -> list[str]:
    """One fixed random order, shared by the learning runs."""
    ids = sorted(chat_ids)
    return [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]


def _state_record(run: ChatRun) -> dict:
    return {str(j): ("deleted" if ch is DELETED else ch.text) for j, ch in sorted(run.state.items())}


def _chat_record(name: str, chat: Chat, run: ChatRun, answer: str, unedited: str, agreed: bool,
                 lam: float, **extra) -> dict:
    removed = run.full_tokens - run.final_tokens
    return {"run": name, "chat_id": chat.chat_id, "final_answer": answer, "unedited_answer": unedited,
            "agreed": agreed, "tokens_full": run.full_tokens, "tokens_final": run.final_tokens,
            "tokens_removed": removed, "mean_tokens_in_context": run.mean_tokens_in_context,
            "n_deleted": sum(ch is DELETED for ch in run.state.values()),
            "n_edited": sum(isinstance(ch, Edited) for ch in run.state.values()),
            "failed_edits": list(run.failed_edits),
            # lambda x thousands of tokens removed, minus 1 if the answer differs
            "chat_reward": lam * removed / 1000.0 - (0.0 if agreed else 1.0),
            "final_context": _state_record(run), **extra}


def _log_run(log: RunLog | None, run: ChatRun, rec: dict) -> None:
    if log is None:
        return
    for d in run.decisions:
        log.decision(d)
    for c in run.context:
        log.write("context", c)
    log.write("chats", rec)


def run_noop(chats: list[Chat], bench: Bench, log: RunLog | None = None,
             workers: int = 1) -> tuple[dict[str, str], list[dict]]:
    """Always noop: the full chat. It also supplies the unedited answers, so it runs first.
    One unedited answer per online chat is a controller call."""
    answers = pmap(lambda c: bench.reader.answer(c, purpose="unedited_answer", kind=CONTROLLER).text,
                   chats, workers)
    unedited, records = {}, []
    for chat, ans in zip(chats, answers):
        unedited[chat.chat_id] = ans
        full = sum(bench.tokens(c.text) for c in chat.chunks)
        rec = {"run": "noop", "chat_id": chat.chat_id, "final_answer": ans, "unedited_answer": ans,
               "agreed": True, "tokens_full": full, "tokens_final": full, "tokens_removed": 0,
               "mean_tokens_in_context": None, "n_deleted": 0, "n_edited": 0, "failed_edits": [],
               "chat_reward": 0.0, "final_context": {}}
        records.append(rec)
        if log is not None:
            log.write("chats", rec)
    return unedited, records


def run_policy(name: str, chats: list[Chat], gp, lam: float, beta: float, rbar: float, *,
               update: bool, bench: Bench, unedited: dict[str, str], log: RunLog | None = None,
               ignore_pause: bool = False) -> list[dict]:
    """A policy run over the chats in the given order.

    update=True  : rewards arrive when each chat ends and the posterior is
                   updated once per chat, parameters fixed (main, greedy with updates).
    update=False : the posterior never changes (frozen).
    """
    cfg = bench.cfg
    policy = UCBPolicy(gp, lam, beta, rbar)
    decide = ucb_decider(policy, bench.featurizer, bench.tokens)
    apply = make_apply(bench.editor, bench.tokens, kind=EVALUATION)
    budget = CounterfactualBudget(cfg["impl"]["counterfactual_hard_limit"])
    window, limit = cfg["impl"]["pause_window_chats"], cfg["online_reward"]["pause_if_trigger_rate_above"]
    records, triggers = [], 0
    if log is not None:
        log.posterior(0, gp.snapshot())
    for i, chat in enumerate(chats):
        run = run_chat(chat, decide, apply, bench.schedule, bench.tokens, n_chats_seen=i)
        answer = bench.reader.answer(chat, run.state, purpose="reported_answer", kind=EVALUATION).text
        ref = unedited[chat.chat_id]
        extra: dict = {"n_chats_seen": i}
        if update:
            rw = reward_rows(chat, run.changed, answer, ref, reader=bench.reader, judge=bench.judge,
                             max_counterfactuals=cfg["online_reward"]["max_counterfactuals"],
                             budget=budget, versions=bench.versions)
            gp.condition(rw.rows)                     # rewards arrive now
            agreed = rw.agreed
            triggers += int(rw.triggered)
            extra.update(triggered=rw.triggered, probed=rw.probed, unprobed=rw.unprobed,
                         unexplained=rw.unexplained, counterfactual_calls=rw.counterfactual_calls,
                         rows_added=len(rw.rows))
            if log is not None:
                for r in rw.records:
                    log.write("rewards", {"run": name, **r,
                                          "td_error": lam * next(c.savings_ktok for c in run.changed
                                                                 if c.chunk == r["chunk"]) + r["answer_change"]})
                log.posterior(i + 1, gp.snapshot())
        else:
            agreed = answers_agree(chat, ref, answer, bench.judge, kind=EVALUATION)
        rec = _chat_record(name, chat, run, answer, ref, agreed, lam, **extra)
        records.append(rec)
        _log_run(log, run, rec)
        if update and not ignore_pause and i + 1 == window and triggers / window > limit:
            raise PauseRun(f"{name}: {triggers} of the first {window} chats triggered "
                           f"counterfactuals (limit {limit:.0%}): pause and report")
    return records


def run_baseline(name: str, chats: list[Chat], target_tokens: dict[str, float], *, bench: Bench,
                 unedited: dict[str, str], lam: float, log: RunLog | None = None,
                 seed: int = 0, workers: int = 1) -> list[dict]:
    """random | sliding_window | longest_first, matched per chat to `target_tokens`."""
    kind = name.split(":")[0]

    def plan(chat: Chat) -> ChatRun:
        tok = [bench.tokens(c.text) for c in chat.chunks]
        target = float(target_tokens.get(chat.chat_id, 0.0))
        if kind == "sliding_window":      # does not follow the draws
            run = ChatRun(full_tokens=sum(tok))
            for j in sliding_window_targets(len(tok), tok, target):
                run.state[j] = DELETED
            run.final_tokens = run.full_tokens - sum(tok[j] for j in run.state)
            run.mean_tokens_in_context = float("nan")
            return run
        cand = np.flatnonzero(bench.schedule.first_draws(chat.chat_id, len(tok)) >= 0)
        if kind == "random":
            targets = random_targets(cand, tok, target, baseline_seed(seed, chat.chat_id))
        elif kind == "longest_first":
            targets = longest_first_targets(cand, tok, target)
        else:
            raise ValueError(f"unknown baseline {name!r}")
        # each deletion takes effect at the chunk's first draw
        return run_chat(chat, target_decider(set(targets)), lambda a, c: (DELETED, 0),
                        bench.schedule, bench.tokens)

    def one(chat: Chat) -> tuple[ChatRun, dict]:
        run = plan(chat)
        answer = bench.reader.answer(chat, run.state, purpose=f"baseline_{kind}", kind=EVALUATION).text
        ref = unedited[chat.chat_id]
        agreed = answers_agree(chat, ref, answer, bench.judge, kind=EVALUATION)
        return run, _chat_record(name, chat, run, answer, ref, agreed, lam)

    records = []
    for run, rec in pmap(one, chats, workers):
        records.append(rec)
        _log_run(log, run, rec)
    return records
