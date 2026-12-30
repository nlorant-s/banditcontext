"""Required tests: online reward and sampling."""
from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

import ctxbandit
from ctxbandit.clients.mock import Fact, MockEditor
from ctxbandit.core import NOOP, ONLINE_AGREED_ZERO, ONLINE_COUNTERFACTUAL, Arm
from ctxbandit.data.gold import build_gold
from ctxbandit.data.lme import build_chat
from ctxbandit.data.render import DELETED, Edited
from ctxbandit.eval.baselines import (longest_first_targets, random_targets,
                                      sliding_window_targets)
from ctxbandit.eval.replay import build_replay_chats
from ctxbandit.log.writers import read_jsonl
from ctxbandit.policy.schedule import Schedule, drawn
from ctxbandit.policy.ucb import ChangedChunk, make_apply, run_chat, target_decider
from ctxbandit.reward.online import CounterfactualBudget, BudgetExceeded, reward_rows
from ctxbandit.reward.train import label_chat

from conftest import QUESTION, Kit, filler_words, tiny_raw

PKG = Path(ctxbandit.__file__).parent


# ---- gold is out of reach ---------------------------------------------------

def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            out.add("." * node.level + (node.module or ""))
            out.update(f"{'.' * node.level}{node.module or ''}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def test_policy_and_online_reward_never_import_gold():
    """Static: nothing the policy or the online reward code is built from imports gold."""
    files = ([PKG / "reward" / "online.py", PKG / "eval" / "online.py", PKG / "data" / "lme.py",
              PKG / "data" / "render.py", PKG / "core.py"]
             + sorted((PKG / "policy").glob("*.py")) + sorted((PKG / "models").glob("*.py"))
             + sorted((PKG / "features").glob("*.py")) + sorted((PKG / "clients").glob("*.py")))
    for f in files:
        assert not any("gold" in name for name in _imports(f)), f"{f.name} imports gold"
    src = (PKG / "reward" / "online.py").read_text()
    for word in ("question_type", "is_abstention", "evidence[", "_abs"):
        assert word not in src


def test_policy_and_online_reward_run_with_gold_absent(tmp_path):
    """Dynamic: a whole online chat, with updates, in a process where data/gold.py cannot load."""
    script = textwrap.dedent('''
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "ctxbandit.data.gold":
                    raise ImportError("gold is absent")
        sys.meta_path.insert(0, Block())
        import numpy as np
        from ctxbandit.clients.base import LLM
        from ctxbandit.clients.mock import MockEditor, MockJudge, MockReader
        from ctxbandit.clients.roles import Editor, Judge, Reader
        from ctxbandit.data.lme import build_chat
        from ctxbandit.features.encoder import EmbeddingStore, Featurizer, HashEncoder, Projector
        from ctxbandit.models.gp import LinearRewardGP
        from ctxbandit.policy.schedule import Schedule
        from ctxbandit.policy.ucb import UCBPolicy, make_apply, run_chat, ucb_decider
        from ctxbandit.reward.online import reward_rows
        from ctxbandit.synth import make_dataset
        raws, facts = make_dataset(6, 0, seed=2)
        chat = build_chat(raws[0])
        store = EmbeddingStore(HashEncoder(32))
        feat = Featurizer(store, Projector(4).fit(store.raw_many([c.text for c in chat.chunks])))
        gp = LinearRewardGP(4)
        rng = np.random.default_rng(0)
        gp.fit_arrays(rng.standard_normal((40, 4)), rng.integers(0, 2, 40), -(rng.random(40) < 0.1).astype(float))
        llm = lambda c, role: LLM(c, role=role, max_tokens=100)
        reader, judge = Reader(llm(MockReader(facts), "reader")), Judge(llm(MockJudge(), "judge"))
        editor = Editor(llm(MockEditor(), "editor"), store.tokens)
        policy = UCBPolicy(gp, lam=5.0, beta=1.0, rbar=0.5)
        run = run_chat(chat, ucb_decider(policy, feat, store.tokens),
                       make_apply(editor, store.tokens, "evaluation"), Schedule(1, 0.5), store.tokens)
        assert run.changed, "the policy should act at this lambda"
        answer = reader.answer(chat, run.state, purpose="reported", kind="evaluation").text
        unedited = reader.answer(chat, purpose="unedited", kind="controller").text
        rw = reward_rows(chat, run.changed, answer, unedited, reader=reader, judge=judge)
        gp.condition(rw.rows)
        assert "ctxbandit.data.gold" not in sys.modules
        print("ok", len(run.changed), len(rw.rows))
    ''')
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert res.stdout.startswith("ok")


# ---- draws ------------------------------------------------------------------

def test_draws_are_a_pure_function_shared_by_every_policy_baseline_and_replay(demo):
    ws = demo["ws"]
    sched = ws.schedule
    assert drawn("chat", 5, 3, seed=17, rate=0.05) == drawn("chat", 5, 3, seed=17, rate=0.05)
    hits = sum(drawn("c", t, j, seed=17, rate=0.05) for t in range(300) for j in range(100))
    assert abs(hits / 30000 - 0.05) < 0.01
    assert any(drawn("c", t, 0, seed=17, rate=0.5) != drawn("c", t, 0, seed=18, rate=0.5) for t in range(50))
    out = ws.root / "online"
    # runs that sample decide on exactly the scheduled (step, chunk) pairs, minus chunks that left the pool
    for name in ("main", "greedy", "frozen", "random_0", "longest_first"):
        decisions = read_jsonl(out / name / "decisions.jsonl")
        assert decisions
        by_chat: dict = {}
        for d in decisions:
            by_chat.setdefault(d["chat_id"], []).append(d)
        for cid, ds in by_chat.items():
            n = len(ws.chats[cid].chunks)
            gone, expect = set(), []
            acted = {(d["step"], d["chunk"]) for d in ds if d["action"] != "noop"}
            for t in range(n):
                for j in range(t + 1):
                    if j not in gone and sched.drawn(cid, t, j):
                        expect.append((t, j))
                        if (t, j) in acted:
                            gone.add(j)
            assert [(d["step"], d["chunk"]) for d in ds] == expect
    # replay uses the same draws: "drawn at least once" is the schedule's first draw
    for rc in build_replay_chats(demo["data"], demo["folds"], sched)[:5]:
        first = sched.first_draws(rc.chat_id, len(rc.tok))
        assert np.array_equal(rc.drawn, first >= 0)
        for j in np.flatnonzero(first >= 0)[:10]:
            assert sched.drawn(rc.chat_id, int(first[j]), int(j))
            assert not any(sched.drawn(rc.chat_id, t, int(j)) for t in range(int(j), int(first[j])))


def test_a_changed_or_failed_chunk_is_never_drawn_again(kit):
    raw = tiny_raw()
    raw["haystack_sessions"][0][1]["content"] += " UNEDITABLE"      # chunk 0: its edit fails
    chat = build_chat(raw)
    sched = Schedule(seed=3, rate=0.9)
    seen = []

    def decide(chunk, step):
        seen.append((step, chunk.index))
        return {0: Arm.EDIT, 1: Arm.DELETE, 2: Arm.EDIT}.get(chunk.index, NOOP), {}
    run = run_chat(chat, decide, make_apply(kit.editor, kit.tokens, "evaluation"), sched, kit.tokens)
    for j in (0, 1, 2):
        assert sum(1 for _, c in seen if c == j) == 1               # decided once, then out of the pool
    assert sum(1 for _, c in seen if c == 3) > 1                    # a noop chunk keeps being drawn
    # the failed edit left chunk 0 unchanged and added nothing
    assert run.failed_edits == [0] and 0 not in run.state
    assert {c.chunk for c in run.changed} == {1, 2}
    assert run.state[1] is DELETED and isinstance(run.state[2], Edited)
    full = sum(kit.tokens(c.text) for c in chat.chunks)
    assert run.final_tokens == full - kit.tokens(chat.chunks[1].text) - (
        kit.tokens(chat.chunks[2].text) - kit.tokens(run.state[2].text))
    assert run.context[-1]["tokens"] == run.final_tokens and len(run.context) == len(chat.chunks)


def test_with_the_model_fixed_a_noop_chunk_gets_noop_at_every_later_draw(demo):
    ws = demo["ws"]
    seen: dict = {}
    repeats = 0
    for d in read_jsonl(ws.root / "online" / "frozen" / "decisions.jsonl"):
        key = (d["chat_id"], d["chunk"])
        if key in seen:
            repeats += 1
            assert seen[key] == "noop" and d["action"] == "noop"     # redrawn only after a noop
            assert d["ucb"] == seen[(key, "ucb")]
        seen[key] = d["action"]
        seen[(key, "ucb")] = d["ucb"]
    assert repeats > 0
    # and inside one chat of a learning run, where the posterior updates only between chats
    for d in read_jsonl(ws.root / "online" / "main" / "decisions.jsonl"):
        key = ("main", d["chat_id"], d["chunk"])
        assert seen.get(key, "noop") == "noop"
        seen[key] = d["action"]


# ---- online reward ----------------------------------------------------------

def _changed(chat, kit, spec):
    """spec: {chunk: (arm, mu)} -> ChangedChunk list with real changes."""
    out = []
    for j, (arm, mu) in spec.items():
        change = DELETED if arm is Arm.DELETE else kit.editor.edit(chat.chunks[j], kind="evaluation").edited
        out.append(ChangedChunk(j, np.zeros(4), arm, mu, change, 0.01, step=j))
    return out


def test_when_answers_agree_every_changed_chunk_gets_one_zero_row_and_no_reader_call(tiny, kit):
    _, chat, _ = tiny
    changed = _changed(chat, kit, {0: (Arm.DELETE, -0.1), 1: (Arm.EDIT, -0.2), 5: (Arm.DELETE, 0.0)})
    state = {c.chunk: c.change for c in changed}
    unedited = kit.reader.answer(chat, purpose="u", kind="controller").text
    answer = kit.reader.answer(chat, state, purpose="r", kind="evaluation").text
    assert answer == unedited == "blue"
    calls = kit.reader_client.calls
    rw = reward_rows(chat, changed, answer, unedited, reader=kit.reader, judge=kit.judge)
    assert rw.agreed and not rw.triggered and kit.reader_client.calls == calls
    assert [(r.chunk_index, r.arm, r.answer_change, r.source) for r in rw.rows] == [
        (0, Arm.DELETE, 0.0, ONLINE_AGREED_ZERO), (1, Arm.EDIT, 0.0, ONLINE_AGREED_ZERO),
        (5, Arm.DELETE, 0.0, ONLINE_AGREED_ZERO)]
    assert all(r.judged_against == "unedited_answer" and r.split == "online" for r in rw.rows)
    # a chat with no changed chunk adds no rows
    assert reward_rows(chat, [], unedited, unedited, reader=kit.reader, judge=kit.judge).rows == []


def test_when_answers_differ_at_most_ten_counterfactuals_on_the_highest_estimated_need():
    n = 14                                    # 14 single-chunk sessions; the answer needs chunks 3 and 7
    raw = {"question_id": "big", "question_type": "multi-session", "question": QUESTION, "answer": "blue",
           "question_date": "d", "haystack_session_ids": [f"s{i}" for i in range(n)],
           "haystack_dates": [f"2023/05/{i + 1:02d}" for i in range(n)],
           "haystack_sessions": [[{"role": "user", "content": (f"FACT-{i} " if i in (3, 7) else "") + filler_words(f"u{i}x", 8)},
                                  {"role": "assistant", "content": filler_words(f"a{i}x", 12)}] for i in range(n)],
           "answer_session_ids": []}
    chat = build_chat(raw)
    kit = Kit({QUESTION: Fact("blue", need_all=["FACT-3", "FACT-7"])})
    mus = {j: -0.01 * j for j in range(n)}                 # need = -mu: chunk 13 highest, chunk 0 lowest
    changed = _changed(chat, kit, {j: (Arm.DELETE, mus[j]) for j in range(n)})
    unedited = kit.reader.answer(chat, purpose="u", kind="controller").text
    answer = kit.reader.answer(chat, {c.chunk: c.change for c in changed}, purpose="r", kind="evaluation").text
    assert unedited == "blue" and answer != unedited
    calls = kit.reader_client.calls
    budget = CounterfactualBudget(100)
    rw = reward_rows(chat, changed, answer, unedited, reader=kit.reader, judge=kit.judge,
                     max_counterfactuals=10, budget=budget)
    assert rw.triggered and not rw.agreed
    assert kit.reader_client.calls - calls == 10 == rw.counterfactual_calls == budget.used
    assert sorted(rw.probed) == list(range(4, 14))          # the ten highest estimated needs
    assert sorted(rw.unprobed) == [0, 1, 2, 3]              # no row, logged as unprobed
    assert len(rw.rows) == 10 and all(r.source == ONLINE_COUNTERFACTUAL for r in rw.rows)
    by = {r.chunk_index: r.answer_change for r in rw.rows}
    assert by[7] == -1.0 and all(v == 0.0 for j, v in by.items() if j != 7)
    assert not rw.unexplained
    # the counterfactual changes one chunk of the ORIGINAL chat: chunk 3 is still there, so only 7 flips.
    # if no probed chunk gives -1, the chat is logged as unexplained
    few = [c for c in changed if c.chunk in (0, 1, 3, 7)]
    for c in few:
        c.mu = {0: -0.9, 1: -0.8, 3: 0.0, 7: 0.0}[c.chunk]
    rw2 = reward_rows(chat, few, answer, unedited, reader=kit.reader, judge=kit.judge, max_counterfactuals=2)
    assert sorted(rw2.probed) == [0, 1] and rw2.unexplained and sorted(rw2.unprobed) == [3, 7]
    # the hard limit stops the run instead of making calls
    try:
        reward_rows(chat, changed, answer, unedited, reader=kit.reader, judge=kit.judge,
                    budget=CounterfactualBudget(5))
        raise AssertionError("expected BudgetExceeded")
    except BudgetExceeded:
        pass


def test_online_counterfactual_matches_the_training_label_when_the_reader_was_right(tiny, kit):
    """Same chunk, same action: 'still correct' and 'same as the unedited answer' agree."""
    raw, chat, gold = tiny
    cl = label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    assert cl.usable and cl.unedited_correct
    for j in gold.evidence_chunks + [0]:
        for arm in (Arm.DELETE, Arm.EDIT):
            lab = cl.get(j, arm)
            changed = _changed(chat, kit, {j: (arm, -0.5)})
            rw = reward_rows(chat, changed, "something else", cl.unedited_answer,
                             reader=kit.reader, judge=kit.judge)
            assert rw.triggered and len(rw.rows) == 1
            assert rw.rows[0].answer_change == lab.answer_change, (j, arm)


def test_pause_rule_and_reward_bookkeeping(demo):
    res = demo["online"]["results"]["table"]
    main = demo["online"]["runs"]["main"]
    assert res["main"]["chats_triggered"] == sum(r["triggered"] for r in main)
    for r in main:
        assert r["rows_added"] == (0 if r["n_deleted"] + r["n_edited"] == 0 else
                                   (len(r["probed"]) if r["triggered"] else r["n_deleted"] + r["n_edited"]))
        assert len(r["probed"]) <= 10 and r["counterfactual_calls"] == len(r["probed"])
        lam = demo["ws"].cfg["policy"]["lambda_per_ktok"]
        assert abs(r["chat_reward"] - (lam * r["tokens_removed"] / 1000 - (0 if r["agreed"] else 1))) < 1e-12
    from ctxbandit.eval import online as on
    import copy
    ws = demo["ws"]
    cfg = copy.deepcopy(ws.cfg)
    cfg["impl"]["pause_window_chats"] = 2
    cfg["online_reward"]["pause_if_trigger_rate_above"] = -1.0       # any rate is above it
    final = demo["online"]["final"]
    bench = on.Bench(ws.reader, ws.judge, ws.editor, final.featurizer, ws.schedule, ws.store.tokens, cfg, {})
    chats = [ws.chats[c] for c in sorted(ws.splits["online"])]
    unedited = {r["chat_id"]: r["final_answer"] for r in demo["online"]["runs"]["noop"]}
    try:
        on.run_policy("main", chats, final.gp.copy(), 0.4, 0.0, 0.5, update=True, bench=bench, unedited=unedited)
        raise AssertionError("expected PauseRun")
    except on.PauseRun:
        pass


# ---- baselines --------------------------------------------------------------

def test_baselines_match_tokens_to_within_one_chunk(rng):
    tok = rng.integers(20, 200, size=60).tolist()
    cand = sorted(rng.choice(60, size=45, replace=False).tolist())
    for target in (0, 150, 900, 2500):
        for targets in (random_targets(cand, tok, target, np.random.default_rng(1)),
                        longest_first_targets(cand, tok, target),
                        sliding_window_targets(60, tok, target)):
            removed = sum(tok[j] for j in targets)
            if target == 0:
                assert targets == []
                continue
            assert removed >= target and removed - tok[targets[-1]] < target
            assert len(set(targets)) == len(targets)
    assert set(random_targets(cand, tok, 900, np.random.default_rng(1))) <= set(cand)
    lf = longest_first_targets(cand, tok, 900)
    assert [tok[j] for j in lf] == sorted((tok[j] for j in lf), reverse=True)
    assert sliding_window_targets(60, tok, 900) == list(range(len(sliding_window_targets(60, tok, 900))))


def test_online_baselines_are_matched_per_chat_and_delete_at_first_draw(demo):
    ws, runs = demo["ws"], demo["online"]["runs"]
    main = {r["chat_id"]: r for r in runs["main"]}
    for name in ("random:0", "random:1", "random:2", "longest_first", "sliding_window"):
        for r in runs[name]:
            target = main[r["chat_id"]]["tokens_removed"]
            tok = [ws.store.tokens(c.text) for c in ws.chats[r["chat_id"]].chunks]
            deleted = sorted(int(j) for j in r["final_context"])
            assert r["n_edited"] == 0 and r["tokens_removed"] == sum(tok[j] for j in deleted)
            if target == 0:
                assert deleted == []
                continue
            assert r["tokens_removed"] >= target or name != "sliding_window"
            assert r["tokens_removed"] - target < max(tok)             # within one chunk
            if name != "sliding_window":                               # only chunks drawn at least once
                first = ws.schedule.first_draws(r["chat_id"], len(tok))
                assert all(first[j] >= 0 for j in deleted)
    ctx = read_jsonl(ws.root / "online" / "longest_first" / "context.jsonl")
    for c in ctx:                                                      # each deletion at the first draw
        first = ws.schedule.first_draws(c["chat_id"], len(ws.chats[c["chat_id"]].chunks))
        assert all(first[j] == c["step"] for j, _, _ in c["changes"])
