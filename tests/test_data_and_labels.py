"""Required tests: data and labels."""
from __future__ import annotations

import copy
import json

import numpy as np

from ctxbandit.clients.mock import MockEditor
from ctxbandit.clients.roles import edit_prompt, gold_prompt, parse_edit, says_yes
from ctxbandit.core import TRAIN_ASSUMED_ZERO, TRAIN_MEASURED, Arm
from ctxbandit.data.gold import build_gold, session_source
from ctxbandit.data.lme import (build_chat, drop_shared, format_chunk, make_splits, session_set,
                                strip_answer_prefix)
from ctxbandit.data.render import DELETED, Edited, render_history, render_prompt
from ctxbandit.features.encoder import EmbeddingStore, Featurizer, HashEncoder, Projector
from ctxbandit.reward.train import compression_ratio, label_chat, rows_from_labels
from ctxbandit.synth import make_dataset

from conftest import Kit, tiny_raw


# ---- chunks and flags -------------------------------------------------------

def test_chunks_follow_the_six_rules():
    raw = {
        "question_id": "c1", "question_type": "multi-session", "question": "q", "answer": "a",
        "question_date": "d", "haystack_session_ids": ["answer_x", "y"], "haystack_dates": ["d1", "d2"],
        "haystack_sessions": [
            [{"role": "assistant", "content": "lead"},                 # leading assistant: one-sided
             {"role": "user", "content": "u1"}, {"role": "user", "content": "u1b", "has_answer": True},
             {"role": "assistant", "content": "a1"},
             {"role": "user", "content": "tail"}],                     # trailing user: one-sided
            [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]],
        "answer_session_ids": ["answer_x"]}
    chat = build_chat(raw)
    assert [(c.user, c.assistant) for c in chat.chunks] == [
        ("", "lead"), ("u1\n\nu1b", "a1"), ("tail", ""), ("u2", "a2")]
    assert [c.session_index for c in chat.chunks] == [0, 0, 0, 1]      # never across sessions
    assert [c.one_sided for c in chat.chunks] == [True, False, True, False]
    assert chat.session_ids == ("x", "y")                              # answer_ prefix stripped
    gold = build_gold(raw, chat)
    assert gold.evidence == (False, True, False, False)                # any flagged turn
    # no flagged turns: every chunk in the answer sessions is evidence
    for t in raw["haystack_sessions"][0]:
        t.pop("has_answer", None)
    assert build_gold(raw, build_chat(raw)).evidence == (True, True, True, False)
    # abstention chats have no evidence chunks
    raw["question_id"] = "c1_abs"
    assert not any(build_gold(raw, build_chat(raw)).evidence)


def test_session_sources_are_read_off_the_ids():
    assert session_source("answer_abc_1") == "evidence_session"
    assert session_source("sharegpt_yywfIrx_0") == "sharegpt"
    assert session_source("ultrachat_12345") == "ultrachat"
    assert session_source("abc_1") == "simulated_filler"
    assert strip_answer_prefix("answer_abc_1") == "abc_1"


# ---- features ---------------------------------------------------------------

def test_features_depend_only_on_chunk_text():
    """Never on history, age, question or evidence flags."""
    a, b = tiny_raw("t1"), tiny_raw("t2")
    b["question"], b["answer"] = "Something else entirely?", "red"
    b["haystack_sessions"] = [b["haystack_sessions"][2], b["haystack_sessions"][1], b["haystack_sessions"][0]]
    b["haystack_session_ids"] = ["ultrachat_9", "s1", "sharegpt_1"]    # the evidence session as plain filler
    for t in b["haystack_sessions"][1]:
        t.pop("has_answer", None)
    b["answer_session_ids"] = []
    ca, cb = build_chat(a), build_chat(b)
    store = EmbeddingStore(HashEncoder(64))
    texts = sorted({c.text for c in ca.chunks})
    feat = Featurizer(store, Projector(8).fit(store.raw_many(texts)))
    by_text_a = {c.text: feat(c.text)[0] for c in ca.chunks}
    assert {c.text for c in cb.chunks} == set(by_text_a)
    for c in cb.chunks:                    # another chat, position, question and flag: same features
        assert np.array_equal(feat(c.text)[0], by_text_a[c.text])
    # the featurizer's only input is the text, and its output has unit norm
    x, pre = feat(ca.chunks[0].text)
    assert x.shape == (8,) and abs(np.linalg.norm(x) - 1) < 1e-9 and pre > 0
    assert ca.chunks[2].text == format_chunk(ca.chunks[2].user, ca.chunks[2].assistant)
    assert "2023" not in ca.chunks[2].text and a["question"] not in ca.chunks[2].text


# ---- splits and the shared-session rule -------------------------------------

def test_no_question_in_both_splits_and_stratified():
    raws, _ = make_dataset(48, 6, seed=3)
    s = make_splits(raws, train=30, online_answerable=18, online_abstention=6, pilot=6, seed=17)
    assert not set(s["train"]) & set(s["online"])
    assert len(s["train"]) == 30 and len(s["online"]) == 24
    assert set(s["pilot"]) <= set(s["train"]) and len(s["pilot"]) == 6
    assert all(q in s["online"] for q in (r["question_id"] for r in raws) if q.endswith("_abs"))
    qtype = {r["question_id"]: r["question_type"] for r in raws}
    per_type = {}
    for q in s["train"]:
        per_type[qtype[q]] = per_type.get(qtype[q], 0) + 1
    assert max(per_type.values()) - min(per_type.values()) <= 1      # 8 per type, 30 of 48
    assert make_splits(raws, train=30, online_answerable=18, online_abstention=6, pilot=6, seed=17) == s


def test_no_training_row_from_a_session_in_an_online_chat(demo):
    ws, final = demo["ws"], demo["online"]["final"]
    blocked = session_set(ws.chats[c] for c in ws.splits["online"])
    assert final.kept and final.removed                      # the rule did something on this data
    assert not any(l.session_id in blocked for l in final.kept)
    assert all(l.session_id in blocked for l in final.removed)
    assert all(not l.session_id.startswith("answer_") for l in final.kept + final.removed)
    # an evidence session (answer_ id) in a training chat that is filler (bare id) online is removed
    raw_ids = {(cid, c.index): ws.gold[cid].raw_session_ids[c.session_index]
               for cid in ws.splits["train"] for c in ws.chats[cid].chunks}
    assert any(raw_ids[(l.chat_id, l.chunk_index)].startswith("answer_") for l in final.removed)
    # in cross-validation, a fold's training rows share no session with its held-out chats
    for fold in demo["folds"]:
        held = session_set(ws.chats[c] for c in fold.held_out)
        assert not any(l.session_id in held | blocked for l in fold.model.kept)


def test_drop_shared_keeps_every_surviving_copy(tiny, kit):
    raw, chat, gold = tiny
    labels = label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens).labels
    kept, removed = drop_shared(labels, {"sharegpt_1"})
    assert len(kept) + len(removed) == len(labels)
    assert {l.session_id for l in removed} == {"sharegpt_1"}


# ---- training rows ----------------------------------------------------------

def test_row_counts_match_the_training_row_table(demo):
    ws, data = demo["ws"], demo["data"]
    saw_unusable = saw_failed = False
    for cid in ws.splits["train"]:
        cl, g = data.labels[cid], ws.gold[cid]
        if not cl.usable:
            saw_unusable = True
            assert cl.labels == []                           # not usable: no rows
            continue
        n_filler = sum(not e for e in g.evidence)
        failed = sum(not e.valid for e in cl.edits.values())
        saw_failed |= failed > 0
        assert set(cl.edits) == set(g.evidence_chunks)
        assert len(cl.labels) == 2 * n_filler + 2 * len(g.evidence_chunks) - failed
        for lab in cl.labels:
            if g.evidence[lab.chunk_index]:
                assert lab.source == TRAIN_MEASURED and lab.judged_against == "gold"
            else:
                assert (lab.source, lab.answer_change, lab.judged_against) == (TRAIN_ASSUMED_ZERO, 0.0, "none")
            assert lab.answer_change in (0.0, -1.0)
        for j, e in cl.edits.items():                        # edit failed: the delete row only
            assert (cl.get(j, Arm.EDIT) is None) == (not e.valid)
            assert cl.get(j, Arm.DELETE) is not None
    assert saw_unusable and saw_failed


def test_rows_are_unweighted_and_carry_the_interface_fields(tiny, kit):
    raw, chat, gold = tiny
    cl = label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    feat = Featurizer(kit.store, Projector(8).fit(kit.store.raw_many([c.text for c in chat.chunks])))
    rows = rows_from_labels(cl.labels, {chat.chat_id: chat}, feat.many, {"reader": "mock"})
    assert len(rows) == len(cl.labels)
    r = rows[0]
    assert r.split == "train" and len(r.x) == 8 and r.session_id == "sharegpt_1"
    assert not hasattr(r, "weight") and r.versions == {"reader": "mock"}


def test_original_and_counterfactual_prompts_are_full_chats_differing_at_one_chunk(tiny):
    raw, chat, gold = tiny
    original = render_prompt(chat)
    bodies = ["".join(f"\n\n{role}: {content.strip()}" for role, content in c.turns) for c in chat.chunks]
    assert all(original.count(b) == 1 for b in bodies)
    edit = Edited("short user", "short reply")
    for j in range(len(chat.chunks)):
        alone = sum(c.session_index == chat.chunks[j].session_index for c in chat.chunks) == 1
        if not alone:        # the counterfactual is the original with chunk j's text removed, nothing else
            assert render_prompt(chat, {j: DELETED}) == original.replace(bodies[j], "")
        assert render_prompt(chat, {j: edit}) == original.replace(
            bodies[j], "\n\nuser: short user\n\nassistant: short reply")
        for cf in (render_prompt(chat, {j: DELETED}), render_prompt(chat, {j: edit})):
            assert cf.startswith("I will give you several history chats")      # still a full chat
            assert cf.endswith(f"Question: {chat.question}\nAnswer:")
            assert all(bodies[k] in cf for k in range(len(bodies)) if k != j)
    # a session's only chunk: the whole block goes, and the other sessions keep their numbers
    block = "\n### Session 3:\nSession Date: {}\nSession Content:\n{}\n".format(
        raw["haystack_dates"][2], bodies[5])
    assert render_prompt(chat, {5: DELETED}) == original.replace(block, "")
    assert "### Session 3:" in render_prompt(chat, {2: DELETED, 3: DELETED})


def test_unchanged_chat_renders_exactly_as_the_benchmark_does(tiny):
    raw, chat, _ = tiny
    history = ""                                             # run_generation.py, nl format
    for i, (date, session) in enumerate(zip(raw["haystack_dates"], raw["haystack_sessions"])):
        s = "".join("\n\n{}: {}".format(t["role"], t["content"].strip()) for t in session)
        history += "\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n".format(i + 1, date, s)
    expected = ("I will give you several history chats between you and a user. Please answer the "
                "question based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\n"
                "Current Date: {}\nQuestion: {}\nAnswer:").format(history, raw["question_date"], raw["question"])
    assert render_prompt(chat) == expected


def test_reader_needing_both_evidence_chunks_gives_minus_one_for_either(tiny, kit):
    raw, chat, gold = tiny
    assert gold.evidence_chunks == [2, 3]
    cl = label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    assert cl.usable
    assert cl.get(2, Arm.DELETE).answer_change == -1.0
    assert cl.get(3, Arm.DELETE).answer_change == -1.0
    assert cl.get(2, Arm.EDIT).answer_change == 0.0          # FACT-A opens its message: the edit keeps it
    assert cl.get(3, Arm.EDIT).answer_change == -1.0         # FACT-B closes its message: the edit loses it


def test_filler_chunks_trigger_no_reader_call_in_training(tiny, kit):
    raw, chat, gold = tiny
    label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    n_ev = len(gold.evidence_chunks)
    assert kit.reader_client.calls == 1 + 2 * n_ev           # at most 1 + 2E
    assert kit.editor_client.calls == n_ev                   # the editor sees evidence chunks only
    purposes = [r["purpose"] for r in kit.calllog.records if r["role"] == "reader"]
    assert sorted(purposes) == sorted(["train_unedited"] + ["train_delete", "train_edit_answer"] * n_ev)
    assert all(r["kind"] == "controller" for r in kit.calllog.records if r["role"] == "reader")


def test_unusable_chat_gives_no_rows_and_one_reader_call(kit):
    raw = tiny_raw()
    raw["answer"] = "green"                                   # the reader says blue: wrong
    chat = build_chat(raw)
    cl = label_chat(chat, build_gold(raw, chat), kit.reader, kit.judge, kit.editor, kit.tokens)
    assert not cl.usable and cl.labels == [] and kit.reader_client.calls == 1


def test_failed_edit_leaves_the_chunk_unchanged_and_adds_no_row():
    raw = tiny_raw()
    raw["haystack_sessions"][1][3]["content"] += " UNEDITABLE"   # the reply in evidence chunk 3
    chat = build_chat(raw)
    gold = build_gold(raw, chat)
    kit = Kit()
    cl = label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    assert not cl.edits[3].valid and cl.edits[3].edited is None
    assert cl.get(3, Arm.EDIT) is None and cl.get(3, Arm.DELETE) is not None
    assert kit.reader_client.calls == 1 + 2 + 1              # no reader call for the failed edit
    # an edit that is not strictly shorter is also a failed edit
    kit2 = Kit(editor=MockEditor(keep=1.0))
    res = kit2.editor.edit(chat.chunks[0], kind="evaluation")
    assert not res.valid and res.reason == "not_shorter"
    # online, a failed edit keeps the chunk: covered in test_online_and_sampling


def test_deleting_every_chunk_of_a_session_removes_its_header(tiny):
    raw, chat, _ = tiny
    assert [c.session_index for c in chat.chunks] == [0, 0, 1, 1, 1, 2]
    one_left = render_history(chat, {0: DELETED})
    assert "### Session 1:" in one_left
    gone = render_history(chat, {0: DELETED, 1: DELETED})
    assert "### Session 1:" not in gone and raw["haystack_dates"][0] not in gone
    assert "### Session 2:" in gone and "### Session 3:" in gone
    assert "u0" not in gone and "v0" not in gone             # a deleted chunk leaves nothing behind
    last = render_history(chat, {5: DELETED})
    assert "### Session 3:" not in last


def test_edited_chunk_replaces_the_original_in_place_under_the_same_date(tiny):
    raw, chat, _ = tiny
    out = render_history(chat, {2: Edited("FACT-A kept", ""), 5: Edited("", "only reply")})
    block = out.split("### Session 2:")[1].split("### Session 3:")[0]
    assert raw["haystack_dates"][1] in block
    assert "\n\nuser: FACT-A kept\n\nuser: " in block        # the empty side is not printed
    assert "a11" not in block and "FACT-B" in block
    assert out.rstrip().endswith("assistant: only reply")


def test_the_original_chat_is_never_modified(demo, tiny, kit):
    raw, chat, gold = tiny
    snapshot = copy.deepcopy(raw)
    before = render_prompt(chat)
    label_chat(chat, gold, kit.reader, kit.judge, kit.editor, kit.tokens)
    render_prompt(chat, {0: DELETED, 2: Edited("x", "y")})
    assert raw == snapshot and render_prompt(chat) == before
    # after a full pipeline with online runs, every chat still renders as built from the raw file
    ws = demo["ws"]
    for r in ws.raws:
        assert render_prompt(ws.chats[r["question_id"]]) == render_prompt(build_chat(r))
    import dataclasses
    try:
        ws.chats[ws.raws[0]["question_id"]].chunks[0].user = "changed"
        raise AssertionError("chunks must be immutable")
    except dataclasses.FrozenInstanceError:
        pass


# ---- prompts and scoring rules ----------------------------------------------

def test_judge_scoring_rule_and_prompts():
    assert says_yes("Yes.") and says_yes("  yes, it does") and not says_yes("No.")
    assert not says_yes("no " * 10 + "yes")                   # only the first 10 words count
    for qtype in ("single-session-user", "single-session-assistant", "multi-session",
                  "temporal-reasoning", "knowledge-update", "single-session-preference"):
        p = gold_prompt("Q?", "GOLD", "RESP", qtype, False)
        assert "Question: Q?" in p and "GOLD" in p and "Model Response: RESP" in p
        assert p.endswith("Is the model response correct? Answer yes or no only.")
    assert "off-by-one" in gold_prompt("q", "a", "r", "temporal-reasoning", False)
    assert "Rubric: a" in gold_prompt("q", "a", "r", "single-session-preference", False)
    assert "unanswerable" in gold_prompt("q", "a", "r", "multi-session", True)


def test_edit_prompt_and_parsing(tiny):
    _, chat, _ = tiny
    p = edit_prompt(chat.chunks[0])
    assert p.startswith("Rewrite the exchange below as briefly as possible.")
    assert p.endswith(chat.chunks[0].text) and 'one line starting "Assistant:"' in p
    assert parse_edit("User: a b\nAssistant: c d", True, True) == Edited("a b", "c d")
    assert parse_edit("User: a\n\nAssistant: c\nmore", True, True) == Edited("a", "c\nmore")
    assert parse_edit("User: a", True, True) is None          # a side is missing
    assert parse_edit("User:\nAssistant: c", True, True) is None   # a side is empty
    assert parse_edit("Here you go: User: a\nAssistant: b", True, True) is None
    assert parse_edit("User: only", True, False) == Edited("only", "")
    assert parse_edit("User: a\nAssistant: b", True, False) is None   # not the same sides
    assert parse_edit("Assistant: only", False, True) == Edited("", "only")


def test_compression_ratio_uses_valid_edits_only(tiny, kit):
    _, chat, _ = tiny
    results = [kit.editor.edit(c, kind="evaluation") for c in chat.chunks]
    valid = [r for r in results if r.valid]
    assert valid and all(r.tokens_after < r.tokens_before for r in valid)
    rbar = compression_ratio(results)
    assert rbar == sum(r.tokens_after for r in valid) / sum(r.tokens_before for r in valid)
    assert 0 < rbar < 1


def test_data_report_contents(demo):
    rep = demo["data_report"]
    for key in ("chunks_per_chat", "evidence_chunks_per_chat", "chunk_tokens_by_evidence_flag",
                "chunk_tokens_by_source", "one_sided_chunks", "longest_reader_prompt", "mean_chat_ktok",
                "lambda_bound", "share_drawn_at_least_once", "shared_session_rule",
                "share_exact_text_copies", "sessions_by_source"):
        assert key in rep
    assert abs(rep["lambda_bound"] * rep["mean_chat_ktok"] - 1) < 1e-9
    assert rep["sessions_evidence_in_one_chat_and_filler_in_another"] > 0
    assert set(rep["sessions_by_source"]) == {"evidence_session", "simulated_filler", "sharegpt", "ultrachat"}
    json.dumps(rep)


def test_sessions_are_sorted_by_timestamp_like_the_benchmark():
    """The file lists sessions by day but not by time; chunks, flags and prompts follow the sorted order."""
    from ctxbandit.data.render import READER_TEMPLATE, SESSION_TEMPLATE, TURN_TEMPLATE
    turn = lambda role, text, **kw: {"role": role, "content": text, **kw}
    raw = {
        "question_id": "q", "question_type": "temporal-reasoning", "question": "Q?", "answer": "A",
        "question_date": "2023/05/09 (Tue) 09:00",
        "haystack_session_ids": ["late", "answer_mid", "early", "tie_a", "tie_b"],
        "haystack_dates": ["2023/05/02 (Tue) 18:30", "2023/05/02 (Tue) 07:05", "2023/05/01 (Mon) 23:59",
                           "2023/05/03 (Wed) 10:00", "2023/05/03 (Wed) 10:00"],
        "haystack_sessions": [
            [turn("user", "late u"), turn("assistant", "late a")],
            [turn("user", "mid u", has_answer=True), turn("assistant", "mid a")],
            [turn("user", "early u"), turn("assistant", "early a")],
            [turn("user", "tie a u"), turn("assistant", "tie a a")],
            [turn("user", "tie b u"), turn("assistant", "tie b a")]],
        "answer_session_ids": ["answer_mid"]}
    before = json.dumps(raw)
    chat = build_chat(raw)
    gold = build_gold(raw, chat)
    assert json.dumps(raw) == before                                   # the record is not reordered in place
    assert chat.session_ids == ("early", "mid", "late", "tie_a", "tie_b")   # equal dates keep the file's order
    assert list(chat.session_dates) == sorted(raw["haystack_dates"])
    assert [c.user for c in chat.chunks] == ["early u", "mid u", "late u", "tie a u", "tie b u"]
    assert [c.session_index for c in chat.chunks] == [0, 1, 2, 3, 4]
    # flags, raw ids and sources follow the same order as the chunks
    assert gold.evidence == (False, True, False, False, False)
    assert gold.raw_session_ids == ("early", "answer_mid", "late", "tie_a", "tie_b")
    assert gold.chunk_source[1] == "evidence_session"

    # the prompt is what the benchmark builds: sort (date, session) by date, then number from 1
    pairs = sorted(zip(raw["haystack_dates"], raw["haystack_sessions"]), key=lambda x: x[0])
    history = "".join(
        SESSION_TEMPLATE.format(i + 1, date, "".join(TURN_TEMPLATE.format(t["role"], t["content"].strip())
                                                      for t in session))
        for i, (date, session) in enumerate(pairs))
    assert render_prompt(chat) == READER_TEMPLATE.format(history, raw["question_date"], raw["question"])
    assert render_prompt(chat).index("early u") < render_prompt(chat).index("mid u") < render_prompt(chat).index("late u")


def test_pilot_edits_a_fixed_sample_of_filler_chunks(tmp_path):
    """The pilot's "Filler, edit" row edits a sample per chat; r-bar is taken over the same chunks."""
    from ctxbandit import pipeline as pl
    from ctxbandit.config import load_config
    from ctxbandit.eval.pilot import pilot_filler_sample
    cfg = load_config()
    assert cfg["impl"]["pilot"]["filler_edit_sample"] == 25
    cfg["impl"]["pilot"]["filler_edit_sample"] = 3
    ws = pl.demo_workspace(tmp_path, cfg, n_answerable=30, n_abstention=2, seed=2)
    ids = ws.splits["pilot"]
    want = {}
    for cid in ids:
        chat, g = ws.chats[cid], ws.gold[cid]
        sample = pilot_filler_sample(chat, g, ws.cfg)
        n_filler = sum(not e for e in g.evidence)
        assert len(sample) == min(3, n_filler) and n_filler > 3
        assert all(not g.evidence[c.index] for c in sample)
        assert [c.index for c in sample] == [c.index for c in pilot_filler_sample(chat, g, ws.cfg)]   # fixed
        want[cid] = sample
    assert len({tuple(c.pos for c in v) for v in want.values()}) > 1         # not the same slots in every chat

    rep = pl.stage_pilot(ws, judge_matches=50)
    n = sum(len(v) for v in want.values())
    assert rep["rows"]["filler_edit"]["chunks_edited"] == n == len(rep["filler_edits"])
    assert ws.calllog.count(role="editor", purpose="pilot_filler_edit") <= n   # one call per distinct text
    # the edited answer is asked with exactly the sampled chunks replaced
    asked = [r for r in ws.calllog.records if r["purpose"] == "pilot_filler_edit_answer"]
    assert len(asked) == rep["rows"]["filler_edit"]["asked"] > 0
    # r-bar re-reads the same edits and makes no new editor call
    before = len(ws.calllog.records)
    again = pl.pilot_filler_edits(ws)
    assert [(e.valid, e.tokens_before, e.tokens_after) for e in again] == \
           [(e.valid, e.tokens_before, e.tokens_after) for e in rep["filler_edits"]]
    assert len(ws.calllog.records) == before

    cfg["impl"]["pilot"]["filler_edit_sample"] = None                          # null: every filler chunk
    assert len(pilot_filler_sample(ws.chats[ids[0]], ws.gold[ids[0]], cfg)) == sum(not e for e in ws.gold[ids[0]].evidence)


def test_pilot_reports_how_often_the_agreement_judge_says_no_on_unchanged_chats(tmp_path):
    """The agreement row reuses the repeats, calls the judge only for differing strings and has no threshold."""
    from ctxbandit import pipeline as pl
    from ctxbandit.config import load_config
    ws = pl.demo_workspace(tmp_path, load_config(), n_answerable=30, n_abstention=2, seed=4)
    ids = ws.splits["pilot"]
    rep = pl.stage_pilot(ws, judge_matches=50)
    row = rep["extra"]["agreement_noise"]
    assert row["pairs"] == 3 * len(ids) and row["pass"] is None
    # the mock reader is deterministic: every repeat is the same string, so no judge call and no "no"
    assert row["identical_strings"] == row["pairs"] and row["judge_calls"] == 0 and row["judge_said_no"] == 0
    assert ws.calllog.count(purpose="pilot_agreement_noise") == 0
    assert "agreement_noise" not in rep["rows"] and rep["passed"]            # report only

    # a reader whose repeats differ: the judge is asked, and each "no" is counted
    from ctxbandit.eval.pilot import pilot_check
    labels = pl.labels_for(ws, ids)
    reader = ws.reader
    real = reader.answer

    def reworded(chat, state=None, *, purpose, kind, repeat=0):
        ans = real(chat, state, purpose=purpose, kind=kind, repeat=repeat)
        if purpose == "pilot_repeat" and repeat == 2:
            ans.text = ans.text + " (reworded)"
        return ans
    reader.answer = reworded
    try:
        rep2 = pilot_check(ids, ws.chats, ws.gold, labels, reader, ws.judge, ws.editor, ws.cfg, ws.calllog, 50)
    finally:
        reader.answer = real
    row = rep2["extra"]["agreement_noise"]
    assert row["judge_calls"] == len(ids) and row["identical_strings"] == 2 * len(ids)
    assert row["judge_said_no"] == len(ids) == row["chats_with_a_no"]         # the mock judge wants equal strings
    assert abs(row["share"] - 1 / 3) < 1e-9
    assert ws.calllog.count(purpose="pilot_agreement_noise") == len(ids)
