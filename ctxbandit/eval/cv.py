"""Model fitting under the shared-session rule, 5-fold cross-validation by question,
and the model check.

The means, PCA and parameters are refit inside each fold. A fold's training
rows exclude any session that appears in a held-out chat or in an online chat,
so each fold trains on what the final model could train on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Arm, Row
from ..data.gold import Gold
from ..data.lme import Chat, drop_shared, session_set
from ..features.encoder import EmbeddingStore, Featurizer, Projector
from ..models.gp import LinearRewardGP
from ..reward.train import ChatLabels, Label, rows_from_labels
from .bootstrap import auroc, average_precision, bootstrap, excludes_zero


@dataclass
class TrainData:
    """Everything the offline steps share. Holds gold, so it never reaches the policy."""
    chats: dict[str, Chat]
    gold: dict[str, Gold]
    labels: dict[str, ChatLabels]         # training chats only
    store: EmbeddingStore
    train_ids: list[str]
    online_ids: list[str]
    rbar: float
    cfg: dict

    @property
    def usable_ids(self) -> list[str]:
        return [c for c in self.train_ids if c in self.labels and self.labels[c].usable]


@dataclass
class FittedModel:
    projector: Projector
    featurizer: Featurizer
    gp: LinearRewardGP
    n_rows: int
    removed: list[Label] = field(default_factory=list)
    kept: list[Label] = field(default_factory=list)


def new_gp(cfg: dict, dim: int, seed: int = 0) -> LinearRewardGP:
    b, g = cfg["impl"]["gp_bounds"], cfg["gp"]
    return LinearRewardGP(dim, scale_bounds=tuple(b["scale"]), eta_bounds=tuple(b["eta"]),
                          noise_bounds=tuple(b["noise"]),
                          start_scale=cfg["impl"]["gp_start"]["scale"],
                          start_eta=cfg["impl"]["gp_start"]["eta"],
                          restarts=g["restarts"], max_iter=g["max_iter"], seed=seed)


def fit_projector(data: TrainData, train_ids: list[str]) -> Projector:
    """Mean and PCA from the distinct chunk texts of the training-side chats."""
    texts = sorted({c.text for cid in train_ids for c in data.chats[cid].chunks})
    return Projector(data.cfg["features"]["pca_dim"]).fit(data.store.raw_many(texts))


def training_labels(data: TrainData, train_ids: list[str], blocked: set[str]) -> tuple[list[Label], list[Label]]:
    labels = [l for cid in train_ids if cid in data.labels for l in data.labels[cid].labels]
    return drop_shared(labels, blocked)


def fit_model(data: TrainData, train_ids: list[str], blocked: set[str], seed: int = 0,
              versions: dict | None = None) -> FittedModel:
    proj = fit_projector(data, train_ids)
    feat = Featurizer(data.store, proj)
    kept, removed = training_labels(data, train_ids, blocked)
    rows = rows_from_labels(kept, data.chats, feat.many, versions)
    gp = new_gp(data.cfg, proj.dim, seed)
    gp.fit(rows)
    return FittedModel(proj, feat, gp, len(rows), removed, kept)


def fit_final(data: TrainData, versions: dict | None = None) -> FittedModel:
    """The model the online run starts from: all training rows whose session is in no online chat."""
    blocked = session_set(data.chats[c] for c in data.online_ids)
    return fit_model(data, data.train_ids, blocked, seed=data.cfg["data"]["seed"], versions=versions)


def make_folds(chat_ids: list[str], strata: dict[str, str], k: int = 5, seed: int = 17) -> list[list[str]]:
    """k folds by question, stratified by question type."""
    rng = np.random.default_rng(seed)
    folds: list[list[str]] = [[] for _ in range(k)]
    i = 0
    for s in sorted(set(strata[c] for c in chat_ids)):
        ids = sorted(c for c in chat_ids if strata[c] == s)
        for j in rng.permutation(len(ids)):
            folds[i % k].append(ids[j])
            i += 1
    return [sorted(f) for f in folds]


@dataclass
class Fold:
    held_out: list[str]
    model: FittedModel
    train_ids: list[str]


def cv_folds(data: TrainData) -> list[Fold]:
    cfg = data.cfg
    strata = {c: data.gold[c].question_type for c in data.train_ids}
    folds = make_folds(data.train_ids, strata, cfg["impl"]["cv_folds"], cfg["data"]["seed"])
    online_sessions = session_set(data.chats[c] for c in data.online_ids)
    out = []
    for f, held in enumerate(folds):
        hset = set(held)
        train_ids = [c for c in data.train_ids if c not in hset]
        blocked = online_sessions | session_set(data.chats[c] for c in held)
        out.append(Fold(held, fit_model(data, train_ids, blocked, seed=cfg["data"]["seed"] + f), train_ids))
    return out


# ------------------------------------------------------------ model check ----

def _log_tokens(labels: list[Label]) -> np.ndarray:
    return np.log(np.maximum(np.array([l.tokens for l in labels], dtype=np.float64), 1.0))


def _fit_trivial(data: TrainData, kept: list[Label], seed: int):
    """The two trivial models: a constant mean per arm, and linear in standardized log tokens."""
    arms = np.array([int(l.arm) for l in kept])
    y = np.array([l.answer_change for l in kept])
    const = new_gp(data.cfg, 0, seed)
    const.fit_arrays(np.zeros((len(kept), 0)), arms, y)
    lt = _log_tokens(kept)
    m, s = float(lt.mean()), float(lt.std()) or 1.0
    logtok = new_gp(data.cfg, 1, seed)
    logtok.fit_arrays(((lt - m) / s)[:, None], arms, y)
    return const, logtok, (m, s)


def model_check(data: TrainData, folds: list[Fold] | None = None) -> dict:
    """5-fold CV. The linear model passes if its predictive density beats the better
    trivial model, with a paired interval excluding 0."""
    cfg = data.cfg
    folds = folds or cv_folds(data)
    per_chat = []                 # one record per held-out usable chat
    for f, fold in enumerate(folds):
        const, logtok, (m, s) = _fit_trivial(data, fold.model.kept, cfg["data"]["seed"] + f)
        for cid in fold.held_out:
            cl = data.labels.get(cid)
            if cl is None or not cl.usable:
                continue
            labs = cl.labels          # test rows: all rows of held-out usable chats
            chat, gold = data.chats[cid], data.gold[cid]
            X, _ = fold.model.featurizer.many([chat.chunks[l.chunk_index].text for l in labs])
            arms = np.array([int(l.arm) for l in labs])
            y = np.array([l.answer_change for l in labs])
            z = ((_log_tokens(labs) - m) / s)[:, None]
            mu, _sd = fold.model.gp.predict_many(X)
            is_del = arms == int(Arm.DELETE)
            per_chat.append({
                "chat_id": cid, "n": len(labs), "y": y, "arms": arms,
                "mu": mu[np.arange(len(labs)), arms],
                "nlpd_linear": fold.model.gp.nlpd(X, arms, y),
                "nlpd_constant": const.nlpd(np.zeros((len(labs), 0)), arms, y),
                "nlpd_logtok": logtok.nlpd(z, arms, y),
                "need": -mu[is_del, int(Arm.DELETE)],
                "harmful": np.array([l.answer_change == -1.0 for l in labs])[is_del],
                "evidence": np.array([gold.evidence[l.chunk_index] for l in labs])[is_del],
                "source": np.array([gold.chunk_source[l.chunk_index] for l in labs])[is_del]})

    def mean_of(key):
        return lambda items: (sum(float(c[key].sum()) for c in items)
                              / max(sum(c["n"] for c in items), 1))
    nlpd = {k: mean_of(f"nlpd_{k}")(per_chat) for k in ("linear", "constant", "logtok")}
    better = min(("constant", "logtok"), key=lambda k: nlpd[k])

    def paired(items):
        return mean_of(f"nlpd_{better}")(items) - mean_of("nlpd_linear")(items)
    est, lo, hi = bootstrap(per_chat, paired, cfg["eval"]["bootstrap"], cfg["data"]["seed"])

    cat = lambda key: (np.concatenate([c[key] for c in per_chat]) if per_chat else np.zeros(0))
    need, harmful, evidence, source = cat("need"), cat("harmful").astype(bool), cat("evidence").astype(bool), cat("source")

    def ranking(negatives: np.ndarray) -> dict:
        sel = harmful | negatives
        pos = harmful[sel]
        return {"auroc": auroc(need[sel], pos), "auroc_chance": 0.5,
                "average_precision": average_precision(need[sel], pos),
                "average_precision_chance": float(pos.mean()) if sel.any() else float("nan"),
                "n_harmful": int(pos.sum()), "n_negative": int((~pos).sum())}
    filler = ~evidence
    mu_all, y_all = cat("mu"), cat("y")
    calib = []
    if len(mu_all):
        edges = np.quantile(mu_all, np.linspace(0, 1, 6))
        bins = np.clip(np.searchsorted(edges, mu_all, side="right") - 1, 0, 4)
        for b in range(5):
            sel = bins == b
            if sel.any():
                calib.append({"bin": b, "n": int(sel.sum()), "mean_predicted": float(mu_all[sel].mean()),
                              "mean_observed": float(y_all[sel].mean())})
    at_bound = [i for i, f in enumerate(folds) if f.model.gp.fit_info.get("sigma_at_lower_bound")]
    return {
        "sigma_at_lower_bound_folds": at_bound,
        "stop": ("the fitted noise is on its lower bound in fold(s) "
                 f"{at_bound}: stop and report") if at_bound else None,
        "nlpd": nlpd, "better_trivial": better,
        "paired_gain_over_better_trivial": {"estimate": est, "lo": lo, "hi": hi},
        "passed": bool(est > 0 and excludes_zero(lo, hi)),
        "ranking": ranking(filler),
        "ranking_vs_simulated_filler": ranking(filler & (source == "simulated_filler")),
        "ranking_within_evidence_sessions": ranking(filler & (source == "evidence_session")),
        "calibration": calib,
        "test_chats": len(per_chat), "test_rows": int(sum(c["n"] for c in per_chat)),
        "folds": [{"held_out": len(f.held_out), "train_rows": f.model.n_rows,
                   "rows_removed_shared": len(f.model.removed),
                   "params": f.model.gp.params.as_dict(), "means": f.model.gp.means.tolist(),
                   "sigma_at_lower_bound": f.model.gp.fit_info.get("sigma_at_lower_bound"),
                   "pca_variance_kept": f.model.projector.explained} for f in folds]}
