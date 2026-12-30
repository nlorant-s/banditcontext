"""The build steps, in the design doc's order. `cli.py` calls one per command.

Every reader, judge and editor call goes through the disk cache, so a later
step recomputes the earlier steps' labels for free and a stopped run resumes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .analysis import forgetting as fg
from .clients.base import CallLog, DiskCache, LLM, pmap
from .clients.roles import (ABSTENTION_TEMPLATE, AGREEMENT_TEMPLATE, EDIT_TEMPLATE, GOLD_TEMPLATES,
                            Editor, EditResult, Judge, Reader)
from .config import config_hash, frozen
from .data.gold import Gold, build_gold
from .data.lme import Chat, build_chat, load_raw, make_splits
from .data.render import READER_TEMPLATE, SESSION_TEMPLATE, TURN_TEMPLATE
from .eval import online as on
from .eval.cv import TrainData, cv_folds, fit_final, model_check
from .eval.pilot import cost_projection, filler_delete_flips, pilot_check, pilot_filler_sample
from .eval.replay import replay_check
from .eval.reports import data_report, embedding_report, label_report
from .eval.score import score_runs
from .features.encoder import EmbeddingStore, Featurizer, HashEncoder
from .log.writers import RunLog, _plain, read_jsonl
from .policy.schedule import Schedule
from .reward.train import ChatLabels, compression_ratio, label_chat


@dataclass
class Workspace:
    cfg: dict
    root: Path
    raws: list[dict]
    chats: dict[str, Chat]
    gold: dict[str, Gold]
    splits: dict[str, list[str]]
    store: EmbeddingStore
    reader: Reader
    judge: Judge
    editor: Editor
    calllog: CallLog
    schedule: Schedule
    workers: int = 1
    _labels: dict[str, ChatLabels] = field(default_factory=dict)

    @property
    def versions(self) -> dict[str, str]:
        return {"reader": self.reader.llm.model, "judge": self.judge.llm.model,
                "editor": self.editor.llm.model, "encoder": self.store.encoder.name,
                "config": config_hash(self.cfg)}

    def save(self, name: str, obj) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_plain(obj), indent=1))
        return path


def build_workspace(cfg: dict, *, raws: list[dict] | None = None, clients: dict | None = None,
                    encoder=None, root: str | Path | None = None, workers: int | None = None,
                    strict_splits: bool = True) -> Workspace:
    """Wire the pieces. With `clients` and `encoder` unset, the real Mistral clients
    and the Qwen encoder are used; tests and dry runs pass mocks."""
    root = Path(root or cfg["paths"]["runs"])
    raws = raws if raws is not None else load_raw(cfg["data"]["file"])
    chats = {r["question_id"]: build_chat(r) for r in raws}
    gold = {r["question_id"]: build_gold(r, chats[r["question_id"]]) for r in raws}
    sp = cfg["data"]["split"]
    splits = make_splits(raws, train=sp["train"], online_answerable=sp["online_answerable"],
                         online_abstention=sp["online_abstention"], pilot=cfg["data"]["pilot_chats"],
                         seed=cfg["data"]["seed"], strict=strict_splits)
    m, impl = cfg["models"], cfg["impl"]
    if encoder is None:
        from .features.encoder import QwenEncoder
        encoder = QwenEncoder(m["encoder"], cfg["features"]["max_tokens"])
        store = EmbeddingStore(encoder, Path(cfg["paths"]["embeddings"]))
    else:
        store = EmbeddingStore(encoder, None)
    root.mkdir(parents=True, exist_ok=True)
    calllog = CallLog(root / "calls.jsonl")
    if clients is None:
        from .clients.mistral import MistralClient
        api = impl["api"]
        mk = lambda model: MistralClient(model, base_url=api["base_url"], key_env=api["key_env"],
                                         retries=api["retries"], backoff_s=api["backoff_s"],
                                         timeout_s=api["timeout_s"])
        clients = {"reader": mk(m["reader"]), "judge": mk(m["judge"]), "editor": mk(m["editor"])}
        cache = DiskCache(cfg["paths"]["cache"])
        workers = workers or api["concurrency"]
    else:
        cache = DiskCache(root / "cache")
    price = impl["price_per_mtok"]
    common = dict(temperature=m["temperature"], reasoning_effort=m["reasoning_effort"], cache=cache,
                  calllog=calllog, price_in=price["input"], price_out=price["output"])
    reader = Reader(LLM(clients["reader"], role="reader", max_tokens=m["reader_max_output_tokens"], **common))
    judge = Judge(LLM(clients["judge"], role="judge", max_tokens=impl["judge_max_output_tokens"], **common),
                  m["judge_visible_words"])
    editor = Editor(LLM(clients["editor"], role="editor", max_tokens=impl["editor_reasoning_allowance"], **common),
                    store.tokens, impl["editor_reasoning_allowance"])
    return Workspace(cfg, root, raws, chats, gold, splits, store, reader, judge, editor, calllog,
                     Schedule(cfg["policy"]["schedule_seed"], cfg["policy"]["sample_rate"]), workers or 1)


# ------------------------------------------------------------ API check ----

EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def stage_api_check(ws: Workspace, full: bool = False, efforts: tuple[str, ...] = ("none", "minimal", "low")) -> dict:
    """Before the pilot: does the API accept the configured reader settings?

    One short call per reasoning-effort value, never cached, so the report shows
    which values the model accepts, which is the lowest, and how many output
    tokens a one-word answer costs under each (reasoning shows up there). With
    `full`, also the unedited answer for the first pilot chat, through the
    cache, so the pilot reuses it: it shows that a full chat fits, how long it
    takes and how the billed prompt tokens compare with the encoder's count.
    """
    import os
    from .clients.base import CONTROLLER, EVALUATION, APIError
    from .data.render import render_prompt
    m, price = ws.cfg["models"], ws.cfg["impl"]["price_per_mtok"]
    client = ws.reader.llm.client
    key_env = getattr(client, "key_env", None)
    rep: dict = {"model": client.model, "configured_effort": m["reasoning_effort"], "efforts": {}}
    if key_env and not os.environ.get(key_env):
        rep.update(ok=False, error=f"{key_env} is not set in this shell")
        return rep
    configured = m["reasoning_effort"]
    for effort in dict.fromkeys([*efforts, configured]):
        llm = LLM(client, role="reader", max_tokens=m["reader_max_output_tokens"],
                  temperature=m["temperature"], reasoning_effort=effort, cache=None,
                  calllog=ws.calllog, price_in=price["input"], price_out=price["output"])
        try:
            c = llm.call("Reply with the single word: ready", purpose="api_check", kind=EVALUATION)
        except APIError as e:
            rep["efforts"][effort] = {"accepted": False, "error": str(e)[:300]}
            continue
        rep["efforts"][effort] = {
            "accepted": True, "visible_text": c.text[:80], "finish_reason": c.finish_reason,
            "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
            "latency_s": round(c.latency_s, 2), "model_returned": c.model}
    accepted = [e for e in EFFORT_ORDER if rep["efforts"].get(e, {}).get("accepted")]
    rep["lowest_accepted_effort"] = accepted[0] if accepted else None
    mine = rep["efforts"].get(configured, {})
    rep["configured_effort_accepted"] = bool(mine.get("accepted"))
    rep["configured_effort_is_lowest"] = bool(accepted) and accepted[0] == configured
    rep["ok"] = bool(mine.get("accepted") and mine.get("visible_text") and mine.get("finish_reason") == "stop"
                     and rep["configured_effort_is_lowest"])
    if full and mine.get("accepted"):
        chat = ws.chats[ws.splits["pilot"][0]]
        ans = ws.reader.answer(chat, purpose="train_unedited", kind=CONTROLLER)
        c = ans.completion
        rep["full_chat"] = {
            "chat_id": chat.chat_id, "cached": c.cached, "finish_reason": c.finish_reason,
            "cut_off_by_output_cap": c.cut_off, "prompt_tokens_billed": c.prompt_tokens,
            "prompt_tokens_by_encoder": ws.store.encoder.count_tokens(render_prompt(chat)),
            "completion_tokens": c.completion_tokens, "latency_s": round(c.latency_s, 1),
            "cost_usd": (c.prompt_tokens * price["input"] + c.completion_tokens * price["output"]) / 1e6,
            "answer": ans.text[:300]}
        rep["ok"] = bool(rep["ok"] and ans.text and not c.cut_off)
    ws.save("api_check.json", rep)
    return rep


# ------------------------------------------------- 1. data, 3. embeddings ----

def stage_data_report(ws: Workspace) -> dict:
    rep = data_report(ws.raws, ws.chats, ws.gold, ws.splits, ws.store, ws.schedule, ws.cfg)
    ws.store.save()
    ws.save("data_report.json", rep)
    ws.save("splits.json", ws.splits)
    return rep


def stage_embed(ws: Workspace) -> dict:
    """Embed every distinct chunk text once, then report."""
    texts = sorted({c.text for chat in ws.chats.values() for c in chat.chunks})
    t0 = time.time()

    def progress(done: int, total: int) -> None:
        print(f"embedded {done}/{total} new chunks, {time.time() - t0:.0f}s", flush=True)
    new = ws.store.add(texts, checkpoint_s=600, progress=progress)
    for t in texts:
        ws.store.tokens(t)
    ws.store.save()
    from .eval.cv import fit_projector
    proj = fit_projector(TrainData(ws.chats, ws.gold, {}, ws.store, ws.splits["train"],
                                   ws.splits["online"], 1.0, ws.cfg), ws.splits["train"])
    rep = embedding_report(ws.chats, ws.splits["train"], ws.store, Featurizer(ws.store, proj), ws.cfg)
    rep["newly_embedded"] = new
    ws.save("embedding_report.json", rep)
    return rep


# ------------------------------------------------------- 4-6. labels ----

def labels_for(ws: Workspace, ids: list[str]) -> dict[str, ChatLabels]:
    """Training labels for these chats. Only training chats may be labelled."""
    train = set(ws.splits["train"])
    bad = [c for c in ids if c not in train]
    if bad:
        raise ValueError(f"refusing to label non-training chats: {bad[:3]}")
    todo = [c for c in ids if c not in ws._labels]
    done = pmap(lambda c: label_chat(ws.chats[c], ws.gold[c], ws.reader, ws.judge, ws.editor,
                                     ws.store.tokens), todo, ws.workers)
    ws._labels.update(dict(zip(todo, done)))
    return {c: ws._labels[c] for c in ids}


def stage_pilot(ws: Workspace, judge_matches: int | None = None) -> dict:
    """Pilot check, reader check and cost projection. Ends with a request for approval."""
    ids = ws.splits["pilot"]
    labels = labels_for(ws, ids)
    rep = pilot_check(ids, ws.chats, ws.gold, labels, ws.reader, ws.judge, ws.editor, ws.cfg,
                      ws.calllog, judge_matches, ws.workers)
    ev = float(np.mean([sum(ws.gold[c].evidence) for c in ws.splits["train"]]))
    rep["cost_projection"] = cost_projection(ws.calllog, ws.cfg, len(ws.splits["train"]), len(ids), ev)
    rep["calls"] = ws.calllog.summary()
    edits = rep.pop("filler_edits")
    ws.save("pilot/judge_handcheck.json", rep["judge_handcheck"])
    ws.save("pilot/report.json", {k: v for k, v in rep.items() if k != "judge_handcheck"})
    rep["filler_edits"] = edits
    return rep


def pilot_filler_edits(ws: Workspace) -> list[EditResult]:
    """The pilot's filler edits, re-read from the cache. They enter r-bar."""
    out = []
    for cid in ws.splits["pilot"]:
        out += [ws.editor.edit(c, kind="evaluation", purpose="pilot_filler_edit")
                for c in pilot_filler_sample(ws.chats[cid], ws.gold[cid], ws.cfg)]
    return out


def build_train_data(ws: Workspace) -> TrainData:
    labels = labels_for(ws, ws.splits["train"])
    edits = pilot_filler_edits(ws) + [e for cl in labels.values() for e in cl.edits.values()]
    return TrainData(ws.chats, ws.gold, labels, ws.store, ws.splits["train"], ws.splits["online"],
                     compression_ratio(edits), ws.cfg)


def stage_labels(ws: Workspace) -> dict:
    """Training labels, the filler check, the label report and the environment plots."""
    data = build_train_data(ws)
    pilot = set(ws.splits["pilot"])
    rest = [c for c in data.usable_ids if c not in pilot]
    fc = filler_delete_flips(rest, ws.chats, ws.gold, data.labels, ws.reader, ws.judge, ws.workers)
    rep = label_report(ws.chats, ws.gold, data.labels, fc, ws.cfg)
    rep["compression_ratio"] = data.rbar
    log = RunLog(ws.root / "labels")
    for cl in data.labels.values():
        log.write_gold("chats", {"chat_id": cl.chat_id, "usable": cl.usable,
                                 "unedited_answer": cl.unedited_answer,
                                 "gold_verdict": cl.unedited_correct})
        for l in cl.labels:
            log.write_gold("rewards", {**l.__dict__, "arm": int(l.arm)})
    log.close()
    tau = fg.similarity_threshold((ws.chats[c] for c in ws.splits["train"]), ws.store,
                                  ws.cfg["forgetting"]["threshold_percentile"])
    env = fg.environment(fg.chunk_table(ws.chats, ws.gold, ws.store, tau, data.labels, data.usable_ids))
    env["tau"] = tau
    env["plot"] = fg.plot_environment(env, str(ws.root / "environment_training.png"))
    rep["environment_training"] = env
    rep["calls"] = ws.calllog.summary()
    rep["reader_or_editor_outputs_cut_off"] = ws.calllog.cut_off()
    ws.save("label_report.json", rep)
    return rep


# --------------------------------------------- 7-8. model check, replay ----

def stage_model_check(ws: Workspace, data: TrainData | None = None, folds=None) -> dict:
    data = data or build_train_data(ws)
    rep = model_check(data, folds)
    ws.save("model_check.json", rep)
    return rep


def stage_replay(ws: Workspace, data: TrainData | None = None, folds=None, freeze: bool = True) -> dict:
    """Replay check; if it passes, freeze lambda, beta and the whole config and record its hash."""
    data = data or build_train_data(ws)
    mean_ktok = float(np.mean([sum(ws.store.tokens(c.text) for c in chat.chunks)
                               for chat in ws.chats.values()])) / 1000.0
    rep = replay_check(data, folds, ws.schedule, lambda_bound=1.0 / mean_ktok)
    if freeze and rep.get("passed"):
        cfg = json.loads(json.dumps(ws.cfg))
        cfg["policy"]["lambda_per_ktok"] = rep["chosen_lambda"]
        cfg["policy"]["beta"] = rep["chosen_beta"]
        rep["config_hash"] = config_hash(cfg)
        (ws.root / "frozen.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (ws.root / "frozen.hash").write_text(rep["config_hash"] + "\n")
    ws.save("replay_check.json", rep)
    return rep


# ------------------------------------------------------- 9. online ----

def stage_online(ws: Workspace, data: TrainData | None = None, ignore_pause: bool = False) -> dict:
    """Online runs and baselines, always noop first. Needs the frozen config:
    no reader call touches an online chat before lambda and beta are frozen."""
    cfg = ws.cfg
    if not frozen(cfg):
        raise RuntimeError("lambda and beta are not frozen: pass the frozen config from the replay check")
    lam, beta = float(cfg["policy"]["lambda_per_ktok"]), float(cfg["policy"]["beta"])
    data = data or build_train_data(ws)
    versions = ws.versions
    final = fit_final(data, versions)
    if final.gp.fit_info.get("sigma_at_lower_bound"):
        raise RuntimeError("the fitted noise is on its lower bound: stop and report")
    versions = {**versions, "pca": final.projector.version()}
    bench = on.Bench(ws.reader, ws.judge, ws.editor, final.featurizer, ws.schedule, ws.store.tokens,
                     cfg, versions)
    ids = ws.splits["online"]
    by_id = [ws.chats[c] for c in sorted(ids)]
    ordered = [ws.chats[c] for c in on.online_order(ids, cfg["impl"]["online_order_seed"])]
    out_dir = ws.root / "online"
    meta = {"config": cfg, "config_hash": config_hash(cfg), "versions": versions, "lambda": lam,
            "beta": beta, "rbar": data.rbar, "sample_rate": cfg["policy"]["sample_rate"],
            "seeds": {"data": cfg["data"]["seed"], "schedule": cfg["policy"]["schedule_seed"],
                      "order": cfg["impl"]["online_order_seed"]},
            "fitted": {"params": final.gp.params.as_dict(), "means": final.gp.means,
                       "fit_info": final.gp.fit_info, "train_rows": final.n_rows,
                       "rows_removed_shared": len(final.removed)},
            "pca": {"mean": final.projector.mean, "components": final.projector.components,
                    "variance_kept": final.projector.explained},
            "prompts": {"reader": READER_TEMPLATE, "session": SESSION_TEMPLATE, "turn": TURN_TEMPLATE,
                        "agreement_judge": AGREEMENT_TEMPLATE, "editor": EDIT_TEMPLATE,
                        "gold_judge": {**GOLD_TEMPLATES, "abstention": ABSTENTION_TEMPLATE}},
            "order": [c.chat_id for c in ordered]}
    runs: dict[str, list[dict]] = {}

    def logged(name: str, fn):
        log = RunLog(out_dir / name.replace(":", "_"))
        log.run({"run": name, **meta})
        try:
            runs[name] = fn(log)
        finally:
            log.close()

    unedited: dict[str, str] = {}

    def noop(log):
        answers, records = on.run_noop(by_id, bench, log, ws.workers)
        unedited.update(answers)
        return records
    logged("noop", noop)

    logged("main", lambda log: on.run_policy("main", ordered, final.gp.copy(), lam, beta, data.rbar,
                                             update=True, bench=bench, unedited=unedited, log=log,
                                             ignore_pause=ignore_pause))
    target = {r["chat_id"]: r["tokens_removed"] for r in runs["main"]}
    for s in range(cfg["eval"]["random_seeds"]):
        logged(f"random:{s}", lambda log, s=s: on.run_baseline(
            f"random:{s}", by_id, target, bench=bench, unedited=unedited, lam=lam, log=log,
            seed=cfg["data"]["seed"] + s, workers=ws.workers))
    for name in ("sliding_window", "longest_first"):
        logged(name, lambda log, name=name: on.run_baseline(
            name, by_id, target, bench=bench, unedited=unedited, lam=lam, log=log, workers=ws.workers))
    if beta != 0:                 # if the replay check chose beta = 0, main is the greedy run
        logged("greedy", lambda log: on.run_policy("greedy", ordered, final.gp.copy(), lam, 0.0,
                                                   data.rbar, update=True, bench=bench,
                                                   unedited=unedited, log=log, ignore_pause=ignore_pause))
    logged("frozen", lambda log: on.run_policy("frozen", ordered, final.gp.copy(), lam, 0.0, data.rbar,
                                               update=False, bench=bench, unedited=unedited, log=log))

    # chunk level, once per distinct text; gold fields go to the gold table
    clog = RunLog(out_dir / "chunks")
    tau = fg.similarity_threshold((ws.chats[c] for c in ws.splits["train"]), ws.store,
                                  cfg["forgetting"]["threshold_percentile"])
    for chat in by_id:
        g = ws.gold[chat.chat_id]
        freq = fg.frequency(chat, ws.store, tau)
        rec_chunks, rec_sessions = fg.recency(chat)
        for c in chat.chunks:
            clog.write("chunk_positions", {
                "chat_id": chat.chat_id, "chunk": c.index, "key": c.key, "session_id": c.session_id,
                "session_index": c.session_index, "pos": c.pos, "date": c.date,
                "recency_chunks": rec_chunks[c.index], "recency_sessions": rec_sessions[c.index],
                "frequency": freq[c.index]})
            x, norm = final.featurizer(c.text)
            clog.chunk(c.key, {"pre_norm": norm, "x": x, "tokens": ws.store.tokens(c.text)})
            clog.write_gold("chunks", {"chat_id": chat.chat_id, "chunk": c.index, "key": c.key,
                                       "evidence": g.evidence[c.index], "source": g.chunk_source[c.index],
                                       "raw_session_id": g.raw_session_ids[c.session_index],
                                       "session_index": c.session_index, "pos": c.pos, "date": c.date})
    clog.close()

    scored = score_runs(runs, ws.chats, ws.gold, ws.judge, cfg, "main", ws.workers)
    glog = RunLog(out_dir / "gold_verdicts")
    for name, v in scored.pop("verdicts").items():
        for cid, ok in v.items():
            glog.write_gold("chats", {"run": name, "chat_id": cid, "gold_verdict": ok,
                                      "question_type": ws.gold[cid].question_type})
    glog.close()
    calls = ws.calllog.summary()
    scored["calls"] = calls
    scored["controller_calls"] = sum(v["calls"] for k, v in calls.items() if "|controller|" in k and k.startswith("reader"))
    scored["evaluation_calls"] = sum(v["calls"] for k, v in calls.items() if "|evaluation|" in k and k.startswith("reader"))
    scored["reader_or_editor_outputs_cut_off"] = ws.calllog.cut_off()
    scored["lambda"], scored["beta"] = lam, beta
    ws.save("online/results.json", scored)
    return {"results": scored, "runs": runs, "final": final, "data": data}


# --------------------------------------------------- 10. forgetting ----

def stage_forgetting(ws: Workspace, data: TrainData | None = None) -> dict:
    """Forgetting analysis from the logs of the online run. No reader calls."""
    cfg = ws.cfg
    data = data or build_train_data(ws)
    out_dir = ws.root / "online"
    tau = fg.similarity_threshold((ws.chats[c] for c in ws.splits["train"]), ws.store,
                                  cfg["forgetting"]["threshold_percentile"])
    answerable = [c for c in ws.chats if not ws.gold[c].is_abstention]
    env_all = fg.environment(fg.chunk_table(ws.chats, ws.gold, ws.store, tau, data.labels, answerable))
    env_all["plot"] = fg.plot_environment(env_all, str(ws.root / "environment_all.png"))
    online_ids = [c for c in ws.splits["online"] if not ws.gold[c].is_abstention]
    base = fg.chunk_table(ws.chats, ws.gold, ws.store, tau, None, online_ids)
    main = fg.controller_table(base, read_jsonl(out_dir / "main" / "chats.jsonl"),
                               read_jsonl(out_dir / "main" / "decisions.jsonl"), ws.schedule, ws.chats)
    randoms = [fg.controller_table(base, read_jsonl(out_dir / f"random_{s}" / "chats.jsonl"), None,
                                   ws.schedule, ws.chats) for s in range(cfg["eval"]["random_seeds"])]
    rep = {"tau": tau, "environment_all_answerable": env_all,
           "controller": fg.controller_report(main, randoms, cfg["eval"]["bootstrap"], cfg["data"]["seed"])}
    ws.save("forgetting.json", rep)
    return rep


# ----------------------------------------------------------- dry run ----

def demo_workspace(root: str | Path, cfg: dict, n_answerable: int = 60, n_abstention: int = 6,
                   seed: int = 0) -> Workspace:
    """A workspace on synthetic data with mock clients and the hash encoder."""
    from .clients.mock import MockEditor, MockJudge, MockReader
    from .synth import make_dataset
    raws, facts = make_dataset(n_answerable, n_abstention, seed=seed)
    cfg = json.loads(json.dumps(cfg))
    n_train = int(round(n_answerable * 0.7))
    cfg["data"]["split"] = {"train": n_train, "online_answerable": n_answerable - n_train,
                            "online_abstention": n_abstention}
    cfg["data"]["pilot_chats"] = max(4, n_train // 6)
    cfg["features"]["pca_dim"] = 16
    cfg["eval"]["bootstrap"] = 300
    cfg["policy"]["sample_rate"] = 0.3            # short chats: draw more often
    cfg["policy"]["lambda_grid"] = [0.05, 0.1, 0.2, 0.4, 0.6]   # short chats: a higher bound
    cfg["impl"]["pilot"]["reader_check_min_usable"] = int(np.ceil(0.6 * cfg["data"]["pilot_chats"]))
    clients = {"reader": MockReader(facts), "judge": MockJudge(), "editor": MockEditor()}
    return build_workspace(cfg, raws=raws, clients=clients, encoder=HashEncoder(256), root=root)
