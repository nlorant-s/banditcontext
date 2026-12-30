"""The action rule and the sampling pool.

    U_a = lambda * S_hat_a + mu_a(x) + beta * sigma_a(x)
    take argmax_a U_a if it is strictly above 0, otherwise noop; a tie goes to edit.

This module sees chunk text, features and token counts only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core import NOOP, Arm, action_name
from ..data.lme import Chat, Chunk
from ..data.render import DELETED, Change, Edited
from .schedule import Schedule


def predicted_savings(tokens: int | np.ndarray, rbar: float) -> np.ndarray:
    """S_hat in thousands of tokens, [delete, edit]: the chunk's length, and its
    length times (1 - rbar) where rbar is the one measured compression ratio."""
    t = np.asarray(tokens, dtype=np.float64) / 1000.0
    return np.stack([t, t * (1.0 - rbar)], axis=-1)


def best_arm(ucb: np.ndarray) -> Arm | None:
    """NOOP unless the best upper bound is strictly above 0; a tie goes to EDIT."""
    d, e = float(ucb[Arm.DELETE]), float(ucb[Arm.EDIT])
    if max(d, e) <= 0.0:
        return NOOP
    return Arm.EDIT if e >= d else Arm.DELETE


def best_arms(ucb: np.ndarray) -> np.ndarray:
    """Vectorized `best_arm`: -1 for noop, else the arm index. ucb has shape (n, 2)."""
    out = np.where(ucb[:, Arm.EDIT] >= ucb[:, Arm.DELETE], int(Arm.EDIT), int(Arm.DELETE))
    return np.where(ucb.max(axis=1) > 0.0, out, -1)


@dataclass
class Scored:
    action: Arm | None
    mu: np.ndarray
    sd: np.ndarray
    s_hat: np.ndarray
    ucb: np.ndarray


class UCBPolicy:
    def __init__(self, gp, lam: float, beta: float, rbar: float):
        self.gp, self.lam, self.beta, self.rbar = gp, lam, beta, rbar

    def score(self, x: np.ndarray, tokens: int) -> Scored:
        mu, sd = self.gp.predict(x)                    # [delete, edit]
        s_hat = predicted_savings(tokens, self.rbar)
        ucb = self.lam * s_hat + mu + self.beta * sd
        return Scored(best_arm(ucb), mu, sd, s_hat, ucb)


@dataclass
class ChangedChunk:
    """A chunk the policy changed, with what the reward code needs later."""
    chunk: int
    x: np.ndarray
    arm: Arm
    mu: float                     # posterior mean for the arm taken, at decision time
    change: Change
    savings_ktok: float           # realized
    step: int
    pre_norm: float = float("nan")


@dataclass
class ChatRun:
    state: dict[int, Change] = field(default_factory=dict)
    changed: list[ChangedChunk] = field(default_factory=list)
    failed_edits: list[int] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)    # one record per step
    final_tokens: int = 0
    full_tokens: int = 0
    mean_tokens_in_context: float = 0.0


# decide(chunk, step) -> (action, info for the decision log). apply(arm, chunk) -> Change | None,
# where None means the edit failed and the chunk stays unchanged.
Decide = Callable[[Chunk, int], tuple[Arm | None, dict]]
Apply = Callable[[Arm, Chunk], "tuple[Change | None, int]"]


def run_chat(chat: Chat, decide: Decide, apply: Apply, schedule: Schedule,
             tokens: Callable[[str], int], *, n_chats_seen: int = 0) -> ChatRun:
    """One pass over a chat as it grows. Mirrors the pseudocode in "Online run".

    At step t chunk t arrives; every unchanged chunk in the pool is drawn with
    the shared draws and scored. A chunk that is changed, or whose edit failed,
    leaves the pool for the rest of the chat. `apply` returns (change, tokens
    after), with change None for a failed edit.
    """
    run = ChatRun()
    pool: set[int] = set()
    tok = [tokens(c.text) for c in chat.chunks]
    cur = list(tok)                                   # tokens each chunk holds in context now
    in_ctx = 0
    status = {"edited": 0, "deleted": 0}
    series = []
    for t, c in enumerate(chat.chunks):               # step t: chunk t arrives
        pool.add(t)
        in_ctx += tok[t]
        step_changes = []
        for j in sorted(pool):
            if not schedule.drawn(chat.chat_id, t, j):
                continue
            chunk = chat.chunks[j]
            a, info = decide(chunk, t)
            run.decisions.append({
                "chat_id": chat.chat_id, "step": t, "chunk": j, "age": t - j,
                "action": action_name(a), "context_chunks": t + 1 - status["deleted"],
                "context_tokens": in_ctx, "n_chats_seen": n_chats_seen, **info})
            if a is NOOP:
                continue
            pool.remove(j)                            # one change per chunk
            change, after = apply(a, chunk)           # a failed edit returns no change
            if change is None:
                run.failed_edits.append(j)
                run.decisions[-1]["edit_failed"] = True
                continue
            run.state[j] = change
            in_ctx -= cur[j] - after
            saved = (cur[j] - after) / 1000.0
            cur[j] = after
            status["deleted" if change is DELETED else "edited"] += 1
            mu = info.get("mu")
            run.changed.append(ChangedChunk(j, info.get("x"), a,
                                            float(mu[int(a)]) if mu is not None else 0.0,
                                            change, saved, t,
                                            float(info.get("pre_norm", float("nan")))))
            step_changes.append([j, action_name(a), after])
        series.append(in_ctx)
        run.context.append({"chat_id": chat.chat_id, "step": t, "tokens": in_ctx,
                            "edited": status["edited"], "deleted": status["deleted"],
                            "kept": t + 1 - status["edited"] - status["deleted"],
                            "changes": step_changes})
    run.final_tokens, run.full_tokens = in_ctx, sum(tok)
    run.mean_tokens_in_context = float(np.mean(series)) if series else 0.0
    return run


def make_apply(editor, tokens: Callable[[str], int], kind: str) -> Apply:
    """The real `apply`: delete removes the chunk; edit asks the editor."""
    def apply(a: Arm, chunk: Chunk):
        if a is Arm.DELETE:
            return DELETED, 0
        res = editor.edit(chunk, kind=kind, purpose="online_edit")
        if not res.valid:
            return None, tokens(chunk.text)
        return res.edited, res.tokens_after
    return apply


def ucb_decider(policy: UCBPolicy, featurize: Callable[[str], tuple[np.ndarray, float]],
                tokens: Callable[[str], int]) -> Decide:
    def decide(chunk: Chunk, step: int):
        x, pre_norm = featurize(chunk.text)
        s = policy.score(x, tokens(chunk.text))
        return s.action, {"x": x, "mu": s.mu, "sd": s.sd, "s_hat": s.s_hat, "ucb": s.ucb,
                          "pre_norm": pre_norm}
    return decide


def target_decider(targets: set[int]) -> Decide:
    """For baselines that follow the draws: delete a target chunk at its first draw."""
    def decide(chunk: Chunk, step: int):
        return (Arm.DELETE if chunk.index in targets else NOOP), {}
    return decide
