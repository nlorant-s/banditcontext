"""One command per build step. Stop at each check and read its report.

    ctxbandit data-report     load, chunk, split and flag the chats
    ctxbandit embed           embeddings for every chunk, with the embedding report
    ctxbandit api-check       one short call per reasoning setting; --full adds one full chat
    ctxbandit pilot           pilot check, reader check and cost projection
    ctxbandit labels          training labels, filler check, label report, environment plots
    ctxbandit model-check     5-fold cross-validation against the two trivial models
    ctxbandit replay          replay check; freezes lambda, beta and the config if it passes
    ctxbandit online          online runs and baselines, always noop first (needs the frozen config)
    ctxbandit forgetting      forgetting analysis from the online logs
    ctxbandit demo            the whole pipeline on synthetic data with mock clients (no network)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import pipeline as pl
from .config import load_config
from .log.writers import _plain


def _show(obj, drop=()) -> None:
    print(json.dumps(_plain({k: v for k, v in obj.items() if k not in drop}), indent=1))


def _workspace(args) -> pl.Workspace:
    cfg_path = args.config
    if cfg_path is None and args.cmd in ("online", "forgetting"):
        frozen = Path(args.runs or "runs") / "frozen.yaml"
        if frozen.exists():
            cfg_path = frozen
    over = {}
    if args.data:
        over.setdefault("data", {})["file"] = args.data
    if args.runs:
        over["paths"] = {"runs": args.runs, "cache": f"{args.runs}/cache",
                         "embeddings": f"{args.runs}/embeddings"}
    cfg = load_config(cfg_path, over)
    return pl.build_workspace(cfg, workers=args.workers)


def _report(ws: pl.Workspace, name: str) -> dict | None:
    path = ws.root / name
    return json.loads(path.read_text()) if path.exists() else None


def gate(ws: pl.Workspace, cmd: str, approved: bool = False) -> str | None:
    """Why this step may not start yet, or None. Each check must pass before the
    next step starts, and the full label run needs approval."""
    if cmd == "labels":
        rep = _report(ws, "pilot/report.json")
        if not rep or not rep.get("passed"):
            return "the pilot check has not passed (run `ctxbandit pilot`, then record the judge hand check)"
        if not approved:
            return ("the full label run needs approval: read the cost projection in "
                    f"{ws.root / 'pilot' / 'report.json'}, then pass --approved")
    elif cmd == "model-check":
        rep = _report(ws, "label_report.json")
        if not rep:
            return "there is no label report (run `ctxbandit labels`)"
        if rep.get("filler_check", {}).get("stop_and_ask"):
            return "the filler check ended in a stop-and-ask"
    elif cmd == "replay":
        rep = _report(ws, "model_check.json")
        if not rep or not rep.get("passed"):
            return "the model check has not passed (run `ctxbandit model-check`)"
        if rep.get("stop"):
            return rep["stop"]
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ctxbandit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML overlaid on the default config")
    ap.add_argument("--data", help="path to longmemeval_s_cleaned.json")
    ap.add_argument("--runs", help="output directory (default: runs)")
    ap.add_argument("--workers", type=int, help="parallel API calls for batch steps")
    ap.add_argument("--override", action="store_true",
                    help="start a step although the check before it did not pass "
                         "(only after that was reported and a decision was made)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data-report")
    p = sub.add_parser("api-check")
    p.add_argument("--full", action="store_true",
                   help="also ask one full pilot chat (about 1 cent; the pilot reuses the answer)")
    sub.add_parser("embed")
    p = sub.add_parser("pilot")
    p.add_argument("--judge-matches", type=int,
                   help="of the 50 hand-checked answers, how many matched the judge")
    p = sub.add_parser("labels")
    p.add_argument("--approved", action="store_true",
                   help="the pilot's cost projection was read and the full label run is approved")
    sub.add_parser("model-check")
    sub.add_parser("replay")
    p = sub.add_parser("online")
    p.add_argument("--ignore-pause", action="store_true",
                   help="continue past the 30%% counterfactual-trigger pause (after it was reported)")
    sub.add_parser("forgetting")
    p = sub.add_parser("demo")
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--chats", type=int, default=60)
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        return demo(args.out, args.chats)
    ws = _workspace(args)
    why = gate(ws, args.cmd, getattr(args, "approved", False))
    if why:
        if not args.override:
            print(f"NOT STARTED: {why}.", file=sys.stderr)
            return 2
        print(f"Gate overridden: {why}.", file=sys.stderr)
    if args.cmd == "data-report":
        rep = pl.stage_data_report(ws)
        _show(rep)
        if rep["shared_session_rule"]["stop_and_ask"]:
            print("\nSTOP AND ASK: the shared-session rule changes the evidence share by more than "
                  "1.5 times.", file=sys.stderr)
            return 2
    elif args.cmd == "api-check":
        rep = pl.stage_api_check(ws, full=args.full)
        _show(rep)
        if not rep["ok"]:
            print("\nAPI check not passed: see `error`, `efforts` and `configured_effort_is_lowest`.",
                  file=sys.stderr)
        return 0 if rep["ok"] else 2
    elif args.cmd == "embed":
        _show(pl.stage_embed(ws))
    elif args.cmd == "pilot":
        rep = pl.stage_pilot(ws, args.judge_matches)
        _show(rep, drop=("judge_handcheck", "filler_edits", "calls"))
        print(f"\nHand-check file: {ws.root / 'pilot' / 'judge_handcheck.json'}")
        print("Pilot " + ("PASSED" if rep["passed"] else f"not passed (pending: {rep['pending']})")
              + ". The full label run needs approval.")
        return 0 if rep["passed"] else 2
    elif args.cmd == "labels":
        rep = pl.stage_labels(ws)
        _show(rep, drop=("calls", "environment_training"))
        if rep["filler_check"]["stop_and_ask"]:
            print("\nSTOP AND ASK: more than 5% of usable chats flip in the filler check.", file=sys.stderr)
            return 2
    elif args.cmd == "model-check":
        rep = pl.stage_model_check(ws)
        _show(rep, drop=("folds",))
        if rep["stop"]:
            print(f"\nSTOP AND REPORT: {rep['stop']}.", file=sys.stderr)
        return 0 if rep["passed"] and not rep["stop"] else 2
    elif args.cmd == "replay":
        rep = pl.stage_replay(ws)
        _show(rep, drop=("by_lambda",))
        return 0 if rep.get("passed") else 2
    elif args.cmd == "online":
        _show(pl.stage_online(ws, ignore_pause=args.ignore_pause)["results"], drop=("calls",))
    elif args.cmd == "forgetting":
        _show(pl.stage_forgetting(ws)["controller"])
    return 0


def demo(out: str, n_chats: int = 60) -> int:
    """Every build step on synthetic data with mock clients. Tests the plumbing, not the science."""
    ws = pl.demo_workspace(out, load_config(), n_answerable=n_chats, n_abstention=max(2, n_chats // 10))
    step = lambda name: print(f"\n=== {name} ===")
    step("data report")
    rep = pl.stage_data_report(ws)
    _show({k: rep[k] for k in ("chats", "chunks", "one_sided_chunks", "lambda_bound",
                               "share_drawn_at_least_once", "shared_session_rule",
                               "sessions_evidence_in_one_chat_and_filler_in_another")})
    step("embedding report")
    _show(pl.stage_embed(ws), drop=("frequency_distribution", "pre_normalization_norm_percentiles"))
    step("pilot check")
    pilot = pl.stage_pilot(ws, judge_matches=50)
    _show({k: {kk: vv for kk, vv in v.items() if kk != "flipped"} for k, v in pilot["rows"].items()})
    print("reader check:", pilot["reader_check"], "| passed:", pilot["passed"])
    step("label report")
    lab = pl.stage_labels(ws)
    _show(lab, drop=("calls", "environment_training"))
    data = pl.build_train_data(ws)
    from .eval.cv import cv_folds
    folds = cv_folds(data)
    step("model check")
    mc = pl.stage_model_check(ws, data, folds)
    _show(mc, drop=("folds", "calibration"))
    step("replay check")
    rp = pl.stage_replay(ws, data, folds)
    _show(rp, drop=("by_lambda",))
    if not rp.get("passed"):
        print("\nReplay check did not pass on this synthetic draw; the online run needs a frozen config.")
        return 2
    ws.cfg["policy"]["lambda_per_ktok"] = rp["chosen_lambda"]
    ws.cfg["policy"]["beta"] = rp["chosen_beta"]
    step("online runs")
    res = pl.stage_online(ws, data)
    _show(res["results"]["table"])
    print("controller calls:", res["results"]["controller_calls"],
          "| evaluation calls:", res["results"]["evaluation_calls"])
    step("forgetting analysis")
    fgr = pl.stage_forgetting(ws, data)
    _show(fgr["controller"]["1_retention_by_need"])
    print(f"\nLogs and reports are under {ws.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
