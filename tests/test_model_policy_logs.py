"""Required tests: model, policy and logs. Plus the end-to-end checks on the synthetic run."""
from __future__ import annotations

import json

import numpy as np

from ctxbandit.clients.mistral import visible_text
from ctxbandit.config import config_hash, frozen, load_config
from ctxbandit.core import NOOP, Arm, Row, td_error
from ctxbandit.eval.bootstrap import auroc, average_precision, bootstrap_mean
from ctxbandit.eval.replay import ReplayChat, choose_beta, replay_policy
from ctxbandit.features.encoder import Projector
from ctxbandit.log.writers import load_posteriors, read_jsonl
from ctxbandit.models.gp import LinearRewardGP, Params, predict_from_snapshot
from ctxbandit.policy.ucb import UCBPolicy, best_arm, best_arms, predicted_savings


def unit(rng, n, d):
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_rows(X, arms, y, chat="c"):
    return [Row(chat_id=chat, session_id="s", chunk_index=i, split="train", arm=Arm(int(a)),
                x=X[i].tolist(), pre_norm=1.0, answer_change=float(y[i]), source="train_measured",
                judged_against="gold", savings_ktok=0.1, original_ref="o", edited_ref=None)
            for i, a in enumerate(arms)]


def dense_gp(X, arms, y, means, p: Params, Xs):
    """A plain GP solve with k((x,a),(x',a')) = B[a,a'] x.x'."""
    B = p.B()
    K = B[np.ix_(arms, arms)] * (X @ X.T) + p.sigma ** 2 * np.eye(len(y))
    r = y - means[arms]
    mu, sd = np.zeros((len(Xs), 2)), np.zeros((len(Xs), 2))
    for a in (0, 1):
        ks = B[a][arms][None, :] * (Xs @ X.T)
        mu[:, a] = means[a] + ks @ np.linalg.solve(K, r)
        var = B[a, a] * np.einsum("ij,ij->i", Xs, Xs) - np.einsum("ij,ji->i", ks, np.linalg.solve(K, ks.T))
        sd[:, a] = np.sqrt(np.clip(var, 0, None))
    logdet = 2 * np.log(np.diag(np.linalg.cholesky(K))).sum()
    lml = -0.5 * r @ np.linalg.solve(K, r) - 0.5 * logdet - 0.5 * len(y) * np.log(2 * np.pi)
    return mu, sd, lml


def test_linear_posterior_matches_a_dense_gp_solve(rng):
    d, n = 6, 80
    X, arms = unit(rng, n, d), rng.integers(0, 2, n)
    y = -(rng.random(n) < 0.3).astype(float)
    gp = LinearRewardGP(d)
    gp.fit(make_rows(X, arms, y))
    for params in (gp.params, Params(0.3, 0.07, -0.6, 0.2), Params(0.05, 0.05, 0.5, 0.05)):
        gp.params = params
        gp._refresh()
        Xs = unit(rng, 15, d)
        mu, sd = gp.predict_many(Xs)
        mu_d, sd_d, lml_d = dense_gp(X, arms, y, gp.means, params, Xs)
        assert np.allclose(mu, mu_d, atol=1e-9) and np.allclose(sd, sd_d, atol=1e-8)
        assert abs(gp.log_marginal_likelihood() - lml_d) < 1e-7
        m1, s1 = gp.predict(Xs[0])
        assert np.allclose(m1, mu[0]) and np.allclose(s1, sd[0])
    assert gp.w_cov.shape == (2 * d, 2 * d)
    assert LinearRewardGP(32).w_cov.shape == (64, 64)        # 32 features x 2 arms


def test_updating_chat_by_chat_matches_one_solve_on_all_rows(rng):
    d = 5
    X, arms = unit(rng, 120, d), rng.integers(0, 2, 120)
    y = -(rng.random(120) < 0.2).astype(float)
    rows = make_rows(X, arms, y)
    a = LinearRewardGP(d)
    a.fit(rows[:60])
    params, means = a.params, a.means.copy()
    for start in range(60, 120, 7):                           # one update per "chat"
        a.condition(rows[start:start + 7])
    a.condition([])                                           # a chat with no rows changes nothing
    assert a.params is params and np.array_equal(a.means, means)   # parameters and means stay fixed
    b = LinearRewardGP(d)
    b.means, b.params = means.copy(), params
    b._add(X, arms, y)
    b._refresh()
    Xs = unit(rng, 20, d)
    for u, v in zip(a.predict_many(Xs), b.predict_many(Xs)):
        assert np.allclose(u, v, atol=1e-10)
    mu_d, sd_d, _ = dense_gp(X, arms, y, means, params, Xs)
    assert np.allclose(a.predict_many(Xs)[0], mu_d, atol=1e-9)
    c = LinearRewardGP.from_state(a.state())                  # state round-trips; copies are independent
    assert np.allclose(c.predict_many(Xs)[0], mu_d, atol=1e-9)
    c.condition(rows[:5])
    assert not np.allclose(c.predict_many(Xs)[1], a.predict_many(Xs)[1])


def test_rare_minus_one_labels_with_many_duplicated_zero_rows(rng):
    """The fit recovers the noise within 20% and beats a constant mean."""
    d = 8
    centre_e, centre_f = np.eye(d)[0], np.eye(d)[1]
    near = lambda c, n: (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(c + 0.15 * rng.standard_normal((n, d)))
    Xe = near(centre_e, 60)                                   # "evidence": half flip the answer
    ye = -(rng.random(60) < 0.5).astype(float)
    Xf = np.repeat(near(centre_f, 150), 12, axis=0)           # "filler": 0, each text 12 times over
    X = np.vstack([Xe, Xf])
    y = np.concatenate([ye, np.zeros(len(Xf))])
    arms = np.tile([0, 1], len(y))[:len(y)]
    perm = rng.permutation(len(y))
    X, y, arms = X[perm], y[perm], arms[perm]
    is_e = np.concatenate([np.ones(60, bool), np.zeros(len(Xf), bool)])[perm]
    assert 0.005 < (y == -1).mean() < 0.03                    # rare
    true_noise = np.sqrt(np.mean(np.where(is_e, 0.25, 0.0)))  # rms of y - E[y | x]
    gp = LinearRewardGP(d)
    gp.fit_arrays(X, arms, y)
    assert not gp.fit_info["sigma_at_lower_bound"]
    assert abs(gp.params.sigma - true_noise) / true_noise < 0.20
    const = LinearRewardGP(0)
    const.fit_arrays(np.zeros((len(y), 0)), arms, y)
    Xt = np.vstack([near(centre_e, 200), near(centre_f, 2000)])
    yt = np.concatenate([-(rng.random(200) < 0.5).astype(float), np.zeros(2000)])
    at = rng.integers(0, 2, len(yt))
    assert gp.nlpd(Xt, at, yt).mean() < const.nlpd(np.zeros((len(yt), 0)), at, yt).mean()
    mu, _ = gp.predict_many(np.vstack([centre_e, centre_f]))
    # need is clearly higher for evidence than for filler. It is shrunk below the true 0.5: the
    # duplicated zero rows outweigh the few -1 rows wherever filler varies along the same direction
    assert mu[0].max() < -0.2 and abs(mu[1]).max() < 0.05
    assert len(gp.fit_info["objectives"]) == 5                # five starts, the best kept
    assert gp.fit_info["objective"] == min(gp.fit_info["objectives"])


def test_recovers_a_known_function_and_arm_correlation(rng):
    d, n, eta, s_d, s_e, sigma = 32, 6000, 0.8, 0.3, 0.2, 0.05
    B = np.array([[s_d ** 2, eta * s_d * s_e], [eta * s_d * s_e, s_e ** 2]])
    W = rng.multivariate_normal(np.zeros(2), B, size=d).T     # (2, d): w_d and w_e, correlated
    X, arms = unit(rng, n, d), rng.integers(0, 2, n)
    f = np.einsum("ij,ij->i", X, W[arms])
    y = f + sigma * rng.standard_normal(n)
    gp = LinearRewardGP(d)
    gp.fit_arrays(X, arms, y)
    Xs = unit(rng, 300, d)
    truth = Xs @ W.T
    mu, sd = gp.predict_many(Xs)
    assert np.abs(gp.means).max() < 0.02                      # the label averages, near 0 here
    assert np.sqrt(np.mean((mu - truth) ** 2)) < 0.03         # the known function, to well under sigma
    assert abs(gp.params.sigma - sigma) / sigma < 0.1
    assert abs(gp.params.eta - eta) < 0.2
    assert abs(gp.params.s_d - s_d) / s_d < 0.35 and abs(gp.params.s_e - s_e) / s_e < 0.35
    inside = np.abs(mu - truth) < 3 * sd + 1e-3               # the posterior sd is honest
    assert inside.mean() > 0.95
    # the arm covariance shares information: rows for delete alone move the edit prediction
    one = LinearRewardGP(d)
    one.means, one.params = np.zeros(2), Params(s_d, s_e, eta, sigma)
    sel = arms == 0
    one.condition_arrays(X[sel], arms[sel], f[sel])
    assert np.corrcoef(one.predict_many(Xs)[0][:, 1], truth[:, 1])[0, 1] > 0.6
    zero = LinearRewardGP(d)
    zero.means, zero.params = np.zeros(2), Params(s_d, s_e, 0.0, sigma)
    zero.condition_arrays(X[sel], arms[sel], f[sel])
    assert np.allclose(zero.predict_many(Xs)[0][:, 1], 0.0)


def test_fit_respects_bounds_and_flags_noise_at_its_bound(rng):
    X, arms = unit(rng, 200, 4), rng.integers(0, 2, 200)
    gp = LinearRewardGP(4)
    gp.fit_arrays(X, arms, np.zeros(200))                     # no noise at all: sigma goes to its floor
    p = gp.params
    assert 0.001 <= p.s_d <= 1 and 0.001 <= p.s_e <= 1 and -0.95 <= p.eta <= 0.95 and 0.01 <= p.sigma <= 1
    assert gp.fit_info["sigma_at_lower_bound"]                # "stop and report"
    assert np.array_equal(gp.means, np.zeros(2))
    y = -(rng.random(200) < 0.3).astype(float)
    gp.fit_arrays(X, arms, y)
    assert np.allclose(gp.means, [y[arms == 0].mean(), y[arms == 1].mean()])   # means: the label averages


# ---- policy -----------------------------------------------------------------

def test_noop_has_value_zero_and_the_tie_goes_to_edit():
    assert best_arm(np.array([0.0, 0.0])) is NOOP             # both at 0: not strictly above
    assert best_arm(np.array([-0.1, -0.2])) is NOOP
    assert best_arm(np.array([0.0, -1.0])) is NOOP
    assert best_arm(np.array([1e-12, -1.0])) is Arm.DELETE
    assert best_arm(np.array([-1.0, 1e-12])) is Arm.EDIT
    assert best_arm(np.array([0.3, 0.3])) is Arm.EDIT         # a tie goes to edit
    assert best_arm(np.array([0.31, 0.3])) is Arm.DELETE
    U = np.array([[0.0, 0.0], [-0.1, -0.2], [1e-12, -1.0], [0.3, 0.3], [0.31, 0.3], [-1.0, 0.2]])
    assert best_arms(U).tolist() == [-1, -1, 0, 1, 0, 1]
    assert [(-1 if best_arm(u) is NOOP else int(best_arm(u))) for u in U] == best_arms(U).tolist()
    assert td_error(0.004, 0.5, 0.0) == 0.002 and td_error(0.004, 0.5, -1.0) == -0.998


def test_action_rule_uses_predicted_savings_the_mean_and_the_bonus(rng):
    s = predicted_savings(500, 0.4)
    assert np.allclose(s, [0.5, 0.3])                         # length, and length x (1 - rbar)

    class Fixed:
        def __init__(self, mu, sd):
            self.mu, self.sd = np.array(mu), np.array(sd)

        def predict(self, x):
            return self.mu, self.sd
    x = np.zeros(4)
    # keep a chunk when its estimated need outweighs lambda times its tokens
    assert UCBPolicy(Fixed([-0.01, -0.01], [0, 0]), 0.004, 0.0, 0.4).score(x, 500).action is NOOP
    sc = UCBPolicy(Fixed([-0.001, -0.001], [0, 0]), 0.004, 0.0, 0.4).score(x, 500)
    assert sc.action is Arm.DELETE and np.allclose(sc.ucb, [0.001, 0.0002])
    # the offset matters: with no saving and no bonus nothing is ever done
    assert UCBPolicy(Fixed([0.0, 0.0], [0, 0]), 0.0, 0.0, 0.4).score(x, 500).action is NOOP
    # exploration: the bonus alone can trigger an action
    assert UCBPolicy(Fixed([-0.01, -0.01], [0.0, 0.02]), 0.004, 1.0, 0.4).score(x, 500).action is Arm.EDIT
    # edit wins when deleting is predicted to hurt and editing is not
    assert UCBPolicy(Fixed([-0.5, 0.0], [0, 0]), 0.004, 0.0, 0.4).score(x, 500).action is Arm.EDIT


def test_replay_scoring_rules():
    rc = ReplayChat("c", tok=np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0]),
                    drawn=np.array([True, True, True, True, False]),
                    mu=np.array([[0.0, 0.0], [-1.0, 0.0], [-1.0, -1.0], [-1.0, 0.0], [0.0, 0.0]]),
                    sd=np.zeros((5, 2)),
                    y_del=np.array([0.0, -1.0, -1.0, -1.0, 0.0]),
                    y_edit=np.array([0.0, 0.0, -1.0, np.nan, 0.0]),
                    evidence=np.array([False, True, True, True, False]))
    out = replay_policy(rc, lam=0.1, beta=0.0, rbar=0.5)
    # chunk 0: delete (+0.1). chunk 1: edit, predicted saving (+0.05). chunk 2: noop.
    # chunk 3: the policy edits, but there is no edit row: scored as noop. chunk 4: never drawn.
    assert abs(out["td"] - 0.15) < 1e-12 and abs(out["ktok_removed"] - 1.5) < 1e-12
    assert not out["lost"] and out["acts_filler"] == 1 and out["acts_evidence"] == 1
    assert abs(out["regret"]) < 1e-12 and out["n_drawn"] == 4
    rc.mu[2] = [0.0, -1.0]                                    # now the policy deletes a needed chunk
    lost = replay_policy(rc, lam=0.1, beta=0.0, rbar=0.5)
    assert lost["lost"] and abs(lost["td"] - (0.15 + 0.1 - 1.0)) < 1e-12 and abs(lost["regret"] - 0.9) < 1e-12
    # beta: the largest one within a standard error of the best
    rs = [{"beta": 0, "mean_td": 1.00, "se": 0.05}, {"beta": 1, "mean_td": 0.97, "se": 0.05},
          {"beta": 3, "mean_td": 0.80, "se": 0.05}]
    assert choose_beta(rs)["beta"] == 1


# ---- logs -------------------------------------------------------------------

def test_every_draw_has_a_decision_record_that_recomputes_from_the_logs(demo):
    ws = demo["ws"]
    out = ws.root / "online"
    run_meta = json.loads((out / "main" / "run.json").read_text())
    lam, beta = run_meta["lambda"], run_meta["beta"]
    chunks = {c["key"]: np.array(c["x"]) for c in read_jsonl(out / "chunks" / "chunks.jsonl")}
    for name, b in (("main", beta), ("greedy", 0.0), ("frozen", 0.0)):
        decisions = read_jsonl(out / name / "decisions.jsonl")
        post = load_posteriors(out / name)
        assert len(decisions) > 100
        seen_update = False
        for d in decisions:
            chat = ws.chats[d["chat_id"]]
            x = chunks[chat.chunks[d["chunk"]].key]                    # features from the chunk table
            snap = post[d["n_chats_seen"] if name != "frozen" else 0]  # the logged posterior
            mu, sd = predict_from_snapshot(snap, x)
            assert np.allclose(mu, d["mu"], atol=1e-10) and np.allclose(sd, d["sd"], atol=1e-10)
            ucb = lam * np.array(d["s_hat"]) + mu + b * sd
            arm = best_arm(ucb)
            assert ("noop" if arm is NOOP else arm.name.lower()) == d["action"]
            assert d["age"] == d["step"] - d["chunk"] >= 0
            seen_update |= d["n_chats_seen"] > 0
        assert seen_update
        # every scheduled draw of a chunk still in the pool has a record (checked pair by pair in
        # test_draws_are_a_pure_function...); here: one context record per step
        ctx = read_jsonl(out / name / "context.jsonl")
        assert len(ctx) == sum(len(ws.chats[c].chunks) for c in ws.splits["online"])
    posts = load_posteriors(out / "main")
    assert sorted(posts) == list(range(len(ws.splits["online"]) + 1))  # after each chat, and before the first
    assert posts[0]["w_cov"].shape == (2 * ws.cfg["features"]["pca_dim"],) * 2
    assert not np.allclose(posts[0]["w_mean"], posts[max(posts)]["w_mean"])


def test_logs_cover_every_level_and_keep_gold_apart(demo):
    ws = demo["ws"]
    out = ws.root / "online"
    meta = json.loads((out / "main" / "run.json").read_text())
    for key in ("config", "config_hash", "versions", "lambda", "beta", "seeds", "fitted", "pca",
                "sample_rate", "code_version", "order", "prompts"):
        assert key in meta
    pos = read_jsonl(out / "chunks" / "chunk_positions.jsonl")
    assert {"recency_chunks", "recency_sessions", "frequency", "date", "key"} <= set(pos[0])
    assert len(pos) == sum(len(ws.chats[c].chunks) for c in ws.splits["online"])
    assert meta["config_hash"] == config_hash(ws.cfg) and frozen(ws.cfg)
    chat = read_jsonl(out / "main" / "chats.jsonl")[0]
    for key in ("final_answer", "unedited_answer", "agreed", "tokens_final", "final_context",
                "triggered", "unprobed", "unexplained"):
        assert key in chat
    rewards = read_jsonl(out / "main" / "rewards.jsonl")
    assert rewards and {r["source"] for r in rewards} <= {"online_agreed_zero", "online_counterfactual"}
    assert all({"chat_id", "chunk", "arm", "answer_change", "td_error", "judged_against"} <= set(r) for r in rewards)
    calls = read_jsonl(ws.root / "calls.jsonl")
    assert {c["role"] for c in calls} == {"reader", "judge", "editor"}
    assert all({"purpose", "kind", "prompt_tokens", "latency_s", "cost", "cached"} <= set(c) for c in calls)
    # nothing gold outside the gold directories
    for name in ("main", "greedy", "frozen", "noop", "random_0"):
        for table in ("chats", "decisions", "context", "rewards"):
            for rec in read_jsonl(out / name / f"{table}.jsonl"):
                assert not {"gold_verdict", "evidence", "question_type", "source_session", "raw_session_id"} & set(rec)
    gold_chunks = read_jsonl(out / "chunks" / "gold" / "chunks.jsonl")
    assert gold_chunks and {"evidence", "source", "raw_session_id"} <= set(gold_chunks[0])
    assert read_jsonl(out / "gold_verdicts" / "gold" / "chats.jsonl")


# ---- end to end on the synthetic run ----------------------------------------

def test_pipeline_reports(demo):
    assert demo["pilot"]["passed"] and set(demo["pilot"]["rows"]) == {
        "repeats", "filler_delete", "filler_edit", "evidence", "redundancy", "editor", "judge", "output_cap"}
    assert demo["pilot"]["rows"]["evidence"]["mean_answer_change"] <= -0.3
    lab = demo["labels"]
    assert lab["usable_chats"] < lab["training_chats"] and 0 < lab["compression_ratio"] < 1
    assert not lab["filler_check"]["stop_and_ask"] and lab["filler_check"]["flips"] == 0
    assert 0 < lab["share_evidence_chunks_with_answer_change_0"] < 1      # redundant evidence exists
    mc = demo["model_check"]
    assert mc["passed"] and mc["nlpd"]["linear"] < min(mc["nlpd"]["constant"], mc["nlpd"]["logtok"])
    assert mc["ranking"]["auroc"] > 0.8 and len(mc["calibration"]) == 5
    rp = demo["replay"]
    assert rp["passed"] and rp["chosen_lambda"] < rp["lambda_bound"]
    assert all(t["passed"] for t in rp["tests"].values())
    assert (demo["ws"].root / "frozen.yaml").exists()
    table = demo["online"]["results"]["table"]
    assert {"noop", "main", "random", "sliding_window", "longest_first", "frozen"} <= set(table)
    assert table["random"]["runs"] == ["random:0", "random:1", "random:2"]
    assert table["main"]["final_tokens_mean"] < table["noop"]["final_tokens_mean"]
    assert table["noop"]["share_answers_changed"] == 0.0
    assert "accuracy_main_minus_this" in table["random"] and "accuracy_abstention" in table["main"]
    fg = demo["forgetting"]["controller"]
    assert set(fg) == {"1_retention_by_need", "2_estimated_vs_observed_need", "3_frequency", "4_recency"}
    assert fg["1_retention_by_need"]["n_needed"] > 0


def test_online_refuses_to_run_before_the_config_is_frozen(demo, tmp_path):
    from ctxbandit import pipeline as pl
    ws = pl.demo_workspace(tmp_path, load_config(), n_answerable=12, n_abstention=2)
    assert not frozen(ws.cfg)
    try:
        pl.stage_online(ws, demo["data"])
        raise AssertionError("expected a refusal")
    except RuntimeError as e:
        assert "frozen" in str(e)
    assert ws.reader.llm.client.calls == 0                    # no reader call touched an online chat
    try:
        pl.labels_for(ws, ws.splits["online"][:1])            # online chats are never labelled
        raise AssertionError("expected a refusal")
    except ValueError:
        pass


# ---- small pieces -----------------------------------------------------------

def test_projector_is_mean_pca_then_l2(rng):
    raw = rng.standard_normal((400, 20)) * np.geomspace(3, 0.05, 20)
    p = Projector(5).fit(raw)
    x, norm = p.transform(raw)
    assert x.shape == (400, 5) and np.allclose(np.linalg.norm(x, axis=1), 1.0)
    z = (raw - raw.mean(0)) @ p.components.T
    assert np.allclose(norm, np.linalg.norm(z, axis=1)) and np.allclose(p.components @ p.components.T, np.eye(5))
    var = z.var(axis=0)
    assert np.all(np.diff(var) <= 1e-9) and var[0] / var[-1] > 2            # no whitening
    assert 0 < p.explained < 1
    x0, n0 = p.transform(raw.mean(0))                                       # a chunk at the mean
    assert n0[0] < 1e-9 and np.all(np.isfinite(x0))                         # divided by max(norm, 1e-6)
    q = Projector.from_state(p.state())
    assert np.allclose(q.transform(raw)[0], x)


def test_metrics_and_bootstrap(rng):
    s, pos = np.array([0.9, 0.8, 0.3, 0.1]), np.array([True, False, True, False])
    assert auroc(s, pos) == 0.75 and abs(average_precision(s, pos) - (1 + 2 / 3) / 2) < 1e-12
    v = rng.normal(0.5, 1.0, 400)
    est, lo, hi = bootstrap_mean(v, 2000, 0)
    assert lo < est < hi and abs((hi - lo) / 2 - 1.96 / 20) < 0.02


def test_mistral_response_content_is_reduced_to_visible_text():
    assert visible_text("plain") == "plain" and visible_text(None) == ""
    chunks = [{"type": "thinking", "thinking": [{"type": "text", "text": "hidden"}]},
              {"type": "text", "text": "Yes"}, {"type": "text", "text": "."}]
    assert visible_text(chunks) == "Yes."


def test_default_config_matches_the_design_doc():
    cfg = load_config()
    assert cfg["data"]["split"] == {"train": 300, "online_answerable": 170, "online_abstention": 30}
    assert cfg["models"]["reader"] == cfg["models"]["judge"] == cfg["models"]["editor"] == "mistral-5-0-nano"
    assert cfg["features"] == {"pooling": "native_last_token", "pca_dim": 32, "max_tokens": 8192}
    assert cfg["policy"]["lambda_grid"] == [0.0003, 0.001, 0.002, 0.004, 0.008]
    assert cfg["impl"]["beta_grid"] == [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    assert cfg["policy"]["lambda_per_ktok"] is None and cfg["policy"]["beta"] is None
    assert cfg["online_reward"]["max_counterfactuals"] == 10 and cfg["eval"]["bootstrap"] == 2000
    assert cfg["impl"]["pilot"]["agreement_noise_row"] is True


def test_each_step_waits_for_the_check_before_it(demo):
    """The label run needs a passed pilot and approval; the replay check needs a passed model check."""
    from ctxbandit.cli import gate
    ws = demo["ws"]
    assert gate(ws, "labels", approved=False) and "approval" in gate(ws, "labels", approved=False)
    assert gate(ws, "labels", approved=True) is None
    assert gate(ws, "model-check") is None and gate(ws, "replay") is None
    assert gate(ws, "data-report") is None and gate(ws, "pilot") is None

    saved = {n: (ws.root / n).read_text() for n in ("pilot/report.json", "model_check.json")}
    try:
        ws.save("pilot/report.json", {"passed": False})
        assert "pilot" in gate(ws, "labels", approved=True)
        ws.save("model_check.json", {"passed": True, "stop": "the fitted noise is on its lower bound"})
        assert "noise" in gate(ws, "replay")
        (ws.root / "model_check.json").unlink()
        assert "model check" in gate(ws, "replay")
    finally:
        for n, text in saved.items():
            (ws.root / n).write_text(text)


def test_store_survives_a_stopped_save(tmp_path):
    """A saved store reloads to the same embeddings; a store whose keys and embeddings disagree is refused."""
    import json as _json
    import pytest
    from ctxbandit.features.encoder import EmbeddingStore, HashEncoder
    store = EmbeddingStore(HashEncoder(32), tmp_path)
    texts = ["User: a b c", "User: d e f\nAssistant: g", "Assistant: h"]
    store.add(texts)
    for t in texts:
        store.tokens(t)
    store.save()
    assert not list(tmp_path.glob("*.tmp"))
    again = EmbeddingStore(HashEncoder(32), tmp_path)
    for t in texts:
        assert np.array_equal(again.raw(t), store.raw(t)) and again.tokens(t) == store.tokens(t)
    keys = _json.loads((tmp_path / "keys.json").read_text())
    (tmp_path / "keys.json").write_text(_json.dumps(keys[:-1]))
    with pytest.raises(ValueError, match="cut off"):
        EmbeddingStore(HashEncoder(32), tmp_path)


def test_cut_chunks_are_counted_from_stored_token_counts(demo):
    """The embedding report's cut count does not depend on which process embedded the chunk."""
    from ctxbandit.eval.reports import embedding_report
    from ctxbandit.features.encoder import Featurizer
    ws, cfg = demo["ws"], json.loads(json.dumps(demo["ws"].cfg))
    feat = Featurizer(ws.store, demo["online"]["final"].projector)
    lengths = sorted({ws.store.tokens(c.text) for chat in ws.chats.values() for c in chat.chunks})
    cfg["features"]["max_tokens"] = lengths[len(lengths) // 2]
    rep = embedding_report(ws.chats, ws.splits["train"], ws.store, feat, cfg)
    distinct = {c.key: ws.store.tokens(c.text) for chat in ws.chats.values() for c in chat.chunks}
    assert rep["chunks_cut_at_max_tokens"] == sum(n > cfg["features"]["max_tokens"] for n in distinct.values()) > 0
    assert ws.store.encoder.n_cut == 0
