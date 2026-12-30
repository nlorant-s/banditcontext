"""Replay check: the policy replayed on held-out usable chats, with stored labels
and the shared draws, and no new reader calls.

Replay scores each decision with a posterior that never updates. The model is
fixed inside a chat, so a chunk is in effect decided once, at its first draw.
Replay adds one-step labels, so its sums are not accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import Arm
from ..policy.schedule import Schedule
from ..policy.ucb import best_arms, predicted_savings
from .baselines import baseline_seed, longest_first_targets, random_targets
from .bootstrap import bootstrap_mean, excludes_zero
from .cv import Fold, TrainData, cv_folds


@dataclass
class ReplayChat:
    chat_id: str
    tok: np.ndarray               # tokens per chunk
    drawn: np.ndarray             # drawn at least once
    mu: np.ndarray                # (n, 2) from the fold's model
    sd: np.ndarray
    y_del: np.ndarray             # stored answer change for delete
    y_edit: np.ndarray            # nan where there is no edit row (the edit failed)
    evidence: np.ndarray


def build_replay_chats(data: TrainData, folds: list[Fold], schedule: Schedule) -> list[ReplayChat]:
    out = []
    for fold in folds:
        for cid in fold.held_out:
            cl = data.labels.get(cid)
            if cl is None or not cl.usable:
                continue
            chat = data.chats[cid]
            n = len(chat.chunks)
            X, _ = fold.model.featurizer.many([c.text for c in chat.chunks])
            mu, sd = fold.model.gp.predict_many(X)
            y_del, y_edit = np.zeros(n), np.full(n, np.nan)
            for lab in cl.labels:
                (y_del if lab.arm == Arm.DELETE else y_edit)[lab.chunk_index] = lab.answer_change
            out.append(ReplayChat(
                cid, np.array([data.store.tokens(c.text) for c in chat.chunks], dtype=np.float64),
                schedule.first_draws(cid, n) >= 0, mu, sd, y_del, y_edit,
                np.array(data.gold[cid].evidence, dtype=bool)))
    return out


def _actions(rc: ReplayChat, lam: float, beta: float, rbar: float) -> np.ndarray:
    ucb = lam * predicted_savings(rc.tok, rbar) + rc.mu + beta * rc.sd
    return np.where(rc.drawn, best_arms(ucb), -1)


def replay_policy(rc: ReplayChat, lam: float, beta: float, rbar: float) -> dict:
    """One chat's replay. Edits use the predicted saving; a chunk with no edit
    row is scored as noop if the policy edits it."""
    s_hat = predicted_savings(rc.tok, rbar)                       # (n, 2) ktok
    act = _actions(rc, lam, beta, rbar)
    dele = act == int(Arm.DELETE)
    edit = (act == int(Arm.EDIT)) & ~np.isnan(rc.y_edit)
    y_edit = np.nan_to_num(rc.y_edit, nan=0.0)
    r_del = lam * s_hat[:, 0] + rc.y_del
    r_edit = lam * s_hat[:, 1] + y_edit
    taken = np.where(dele, r_del, 0.0) + np.where(edit, r_edit, 0.0)
    best = np.maximum(0.0, np.maximum(r_del, np.where(np.isnan(rc.y_edit), -np.inf, r_edit)))
    greedy = _actions(rc, lam, 0.0, rbar)
    n_drawn = int(rc.drawn.sum())
    acted = dele | edit
    return {
        "td": float(taken.sum()),
        "ktok_removed": float(s_hat[dele, 0].sum() + s_hat[edit, 1].sum()),
        "lost": bool(((rc.y_del == -1) & dele).any() or ((y_edit == -1) & edit).any()),
        "regret": float((best - taken)[rc.drawn].sum()),          # needs both arms: replay only
        "n_drawn": n_drawn,
        "acts_filler": int((acted & ~rc.evidence).sum()), "drawn_filler": int((rc.drawn & ~rc.evidence).sum()),
        "acts_evidence": int((acted & rc.evidence).sum()), "drawn_evidence": int((rc.drawn & rc.evidence).sum()),
        "bonus_changed": int((act != greedy)[rc.drawn].sum())}


def replay_baselines(rc: ReplayChat, lam: float, target_ktok: float, orderings: int, seed: int) -> dict:
    """Random (mean over orderings) and longest-first at the policy's token total."""
    cand = np.flatnonzero(rc.drawn)
    target = target_ktok * 1000.0

    def td(targets):
        t = np.asarray(targets, dtype=np.int64)
        return float((lam * rc.tok[t] / 1000.0 + rc.y_del[t]).sum()) if len(t) else 0.0
    rng = baseline_seed(seed, rc.chat_id)
    rand = [td(random_targets(cand, rc.tok, target, rng)) for _ in range(orderings)]
    return {"random": float(np.mean(rand)) if rand else 0.0,
            "longest_first": td(longest_first_targets(cand, rc.tok, target))}


def sweep(chats: list[ReplayChat], lam: float, beta: float, rbar: float) -> dict:
    per = [replay_policy(rc, lam, beta, rbar) for rc in chats]
    td = np.array([p["td"] for p in per])
    n = max(len(per), 1)
    tot = lambda k: sum(p[k] for p in per)
    return {"lambda": lam, "beta": beta, "per_chat": per, "td": td,
            "mean_td": float(td.mean()) if len(td) else 0.0,
            "se": float(td.std(ddof=1) / np.sqrt(len(td))) if len(td) > 1 else 0.0,
            "lost_chats": int(tot("lost")), "lost_per_100": 100.0 * tot("lost") / n,
            "ktok_removed_per_chat": tot("ktok_removed") / n,
            "regret_per_chat": tot("regret") / n,
            "act_rate_filler": tot("acts_filler") / max(tot("drawn_filler"), 1),
            "act_rate_evidence": tot("acts_evidence") / max(tot("drawn_evidence"), 1),
            "bonus_changed_share": tot("bonus_changed") / max(tot("n_drawn"), 1)}


def choose_beta(results: list[dict]) -> dict:
    """The largest beta whose mean TD error per chat is within one standard error of the best."""
    best = max(results, key=lambda r: r["mean_td"])
    ok = [r for r in results if r["mean_td"] >= best["mean_td"] - best["se"]]
    return max(ok, key=lambda r: r["beta"])


def _summary(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("per_chat", "td")}


def replay_check(data: TrainData, folds: list[Fold] | None = None, schedule: Schedule | None = None,
                 lambda_bound: float | None = None) -> dict:
    """Steps 1-3 of the replay check, the pass condition and its reports.

    Step 4, freezing the config, is done by the caller once this passes.
    """
    cfg = data.cfg
    folds = folds or cv_folds(data)
    schedule = schedule or Schedule(cfg["policy"]["schedule_seed"], cfg["policy"]["sample_rate"])
    chats = build_replay_chats(data, folds, schedule)
    grid = [l for l in cfg["policy"]["lambda_grid"] if lambda_bound is None or l < lambda_bound]
    betas = list(cfg["impl"]["beta_grid"])
    report: dict = {"n_chats": len(chats), "rbar": data.rbar, "lambda_bound": lambda_bound,
                    "lambdas_dropped": [l for l in cfg["policy"]["lambda_grid"] if l not in grid],
                    "by_lambda": [], "beta_grid_extended": False}
    chosen = []
    for lam in grid:
        beta_grid = list(betas)
        while True:               # step 1; if the largest beta is chosen, extend the grid and rerun
            results = [sweep(chats, lam, b, data.rbar) for b in beta_grid]
            pick = choose_beta(results)
            if pick["beta"] < max(beta_grid) or len(beta_grid) >= len(betas) + 4:
                break
            beta_grid.append(max(beta_grid) * (10 / 3 if str(max(beta_grid))[0] == "3" else 3))
            report["beta_grid_extended"] = True
        best = max(results, key=lambda r: r["mean_td"])
        chosen.append(pick)
        report["by_lambda"].append({
            "lambda": lam, "chosen_beta": pick["beta"], "best_beta": best["beta"],
            "beta_at_grid_edge": bool(pick["beta"] >= max(beta_grid)),
            "replay_cost_of_chosen_beta": pick["mean_td"] - best["mean_td"],
            "replay_cost_interval": bootstrap_mean(pick["td"] - best["td"], cfg["eval"]["bootstrap"],
                                                   cfg["data"]["seed"])[1:],
            "chosen": _summary(pick), "betas": [_summary(r) for r in results]})
    # steps 2-3: the largest lambda that loses at most the tolerated chats per 100
    tol = cfg["policy"]["lost_chats_per_100"]
    ok = [r for r in chosen if r["lost_per_100"] <= tol]
    if not ok:
        report.update(chosen_lambda=None, chosen_beta=None, passed=False,
                      stop="no lambda in the grid loses at most "
                           f"{tol} chats per 100: stop and ask")
        return report
    final = max(ok, key=lambda r: r["lambda"])
    lam, beta = final["lambda"], final["beta"]
    base = [replay_baselines(rc, lam, p["ktok_removed"], cfg["eval"]["replay_random_orderings"],
                             cfg["data"]["seed"]) for rc, p in zip(chats, final["per_chat"])]
    td = final["td"]
    rnd = np.array([b["random"] for b in base])
    lng = np.array([b["longest_first"] for b in base])
    nb, seed = cfg["eval"]["bootstrap"], cfg["data"]["seed"]
    tests = {"above_zero": bootstrap_mean(td, nb, seed),
             "above_random": bootstrap_mean(td - rnd, nb, seed),
             "above_longest_first": bootstrap_mean(td - lng, nb, seed)}
    report.update(
        chosen_lambda=lam, chosen_beta=beta,
        beta_at_grid_edge=next(b["beta_at_grid_edge"] for b in report["by_lambda"] if b["lambda"] == lam),
        tests={k: {"estimate": v[0], "lo": v[1], "hi": v[2],
                   "passed": bool(v[0] > 0 and excludes_zero(v[1], v[2]))} for k, v in tests.items()},
        mean_td_random=float(rnd.mean()) if len(rnd) else 0.0,
        mean_td_longest_first=float(lng.mean()) if len(lng) else 0.0,
        bonus_changed_share=final["bonus_changed_share"],
        in_effect_greedy=bool(beta == 0 or final["bonus_changed_share"] < 0.01),
        regret_per_chat=final["regret_per_chat"])
    report["passed"] = all(t["passed"] for t in report["tests"].values())
    return report
