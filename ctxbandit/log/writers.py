"""Writers for every level of the logging table.

One JSONL table per level, keyed by chat, chunk and step. Gold answers, gold
verdicts, evidence flags, raw session ids and chunk sources go under `gold/`,
which the policy and the online reward code never open.

    run.json          config and hash, model ids, seeds, prompts, PCA, lambda, beta, fitted parameters
    chunks.jsonl      once per distinct text: norm, 32 features, tokens, refs (raw embeddings: the store)
    decisions.jsonl   each time a chunk is drawn
    context.jsonl     each step
    rewards.jsonl     each label or reward
    chats.jsonl       each chat
    model.npz         posterior mean and covariance after each chat
    calls.jsonl       every reader, judge and editor call (written by CallLog)
    gold/*.jsonl      everything that needs gold
"""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import numpy as np

TABLES = ("chunks", "decisions", "context", "rewards", "chats")


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_plain(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def code_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent, timeout=5).stdout.strip()
    except Exception:
        return "unknown"


class RunLog:
    def __init__(self, run_dir: str | Path, fresh: bool = True):
        self.dir = Path(run_dir)
        (self.dir / "gold").mkdir(parents=True, exist_ok=True)
        self._files: dict[str, object] = {}
        self._lock = threading.Lock()
        self._mode = "w" if fresh else "a"
        self._posteriors: list[dict] = []
        self._chunk_keys: set[str] = set()

    @property
    def calls_path(self) -> Path:
        return self.dir / "calls.jsonl"

    def _open(self, name: str):
        if name not in self._files:
            path = self.dir / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._files[name] = open(path, self._mode, encoding="utf-8")
        return self._files[name]

    def write(self, table: str, rec: dict, drop: tuple[str, ...] = ()) -> None:
        rec = {k: v for k, v in rec.items() if k not in drop}
        with self._lock:
            self._open(table).write(json.dumps(_plain(rec)) + "\n")

    def write_gold(self, table: str, rec: dict) -> None:
        self.write(f"gold/{table}", rec)

    def chunk(self, key: str, rec: dict) -> None:
        """Chunk level, once per distinct text."""
        if key in self._chunk_keys:
            return
        self._chunk_keys.add(key)
        self.write("chunks", {"key": key, **rec})

    def decision(self, rec: dict) -> None:
        self.write("decisions", rec, drop=("x",))

    def run(self, meta: dict) -> None:
        meta = {"code_version": code_version(), **meta}
        (self.dir / "run.json").write_text(json.dumps(_plain(meta), indent=1))

    def posterior(self, n_chats_seen: int, snapshot: dict) -> None:
        """Model level: the posterior after `n_chats_seen` chats (0 is the trained posterior)."""
        self._posteriors.append({"n": n_chats_seen, **snapshot})

    def save_arrays(self, name: str, **arrays) -> None:
        np.savez_compressed(self.dir / f"{name}.npz", **arrays)

    def close(self) -> None:
        if self._posteriors:
            self.save_arrays(
                "model", n=np.array([p["n"] for p in self._posteriors]),
                w_mean=np.stack([p["w_mean"] for p in self._posteriors]),
                w_cov=np.stack([p["w_cov"] for p in self._posteriors]),
                means=np.stack([p["means"] for p in self._posteriors]))
        for f in self._files.values():
            f.close()
        self._files.clear()


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_posteriors(run_dir: str | Path) -> dict[int, dict]:
    z = np.load(Path(run_dir) / "model.npz")
    return {int(n): {"w_mean": z["w_mean"][i], "w_cov": z["w_cov"][i], "means": z["means"][i]}
            for i, n in enumerate(z["n"])}
