"""Client protocol, disk cache, call log and the wrapper that ties them together."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol, TypeVar

CONTROLLER = "controller"     # training labels, online counterfactuals, one unedited answer per online chat
EVALUATION = "evaluation"     # everything else


class APIError(RuntimeError):
    """A call failed after its retries. The run stops; an error is never scored 0."""


@dataclass
class Completion:
    text: str                 # visible output only
    finish_reason: str        # "length" means the output cap cut it off
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    cached: bool = False

    @property
    def cut_off(self) -> bool:
        return self.finish_reason in ("length", "model_length")


class ChatClient(Protocol):
    model: str

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Completion: ...


class DiskCache:
    """One JSON file per call, keyed by everything that determines the answer."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: str, prompt: str, max_tokens: int, temperature: float,
            reasoning_effort: str | None, repeat: int) -> str:
        h = hashlib.sha256()
        h.update(json.dumps([model, max_tokens, temperature, reasoning_effort, repeat]).encode())
        h.update(prompt.encode("utf-8"))
        return h.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        p = self._path(key)
        if not p.exists():
            return None
        c = Completion(**json.loads(p.read_text()))
        c.cached = True
        return c

    def put(self, key: str, c: Completion) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        d = asdict(c)
        d["cached"] = False
        tmp.write_text(json.dumps(d))
        tmp.replace(p)


class CallLog:
    """Every reader, judge and editor call with its purpose, tokens, latency and cost."""

    def __init__(self, path: str | Path | None = None):
        self.records: list[dict] = []
        self._lock = threading.Lock()
        self._f = open(path, "a", encoding="utf-8") if path else None

    def add(self, rec: dict) -> None:
        with self._lock:
            self.records.append(rec)
            if self._f:
                self._f.write(json.dumps(rec) + "\n")
                self._f.flush()

    def count(self, **where) -> int:
        return sum(all(r.get(k) == v for k, v in where.items()) for r in self.records)

    def cut_off(self, roles: tuple[str, ...] = ("reader", "editor")) -> int:
        """Distinct calls whose visible output was cut off by the output cap."""
        return len({r["key"] for r in self.records
                    if r["role"] in roles and r["finish_reason"] in ("length", "model_length")})

    def summary(self) -> dict:
        out: dict = {}
        for r in self.records:
            key = (r["role"], r["kind"], r["purpose"])
            s = out.setdefault(key, {"calls": 0, "fresh_calls": 0, "prompt_tokens": 0,
                                     "completion_tokens": 0, "cost": 0.0})
            s["calls"] += 1
            s["fresh_calls"] += 0 if r["cached"] else 1
            s["prompt_tokens"] += r["prompt_tokens"]
            s["completion_tokens"] += r["completion_tokens"]
            s["cost"] += r["cost"]
        return {"|".join(k): v for k, v in sorted(out.items())}


class LLM:
    """A client with a role's fixed settings, the disk cache and the call log.

    `repeat` makes a distinct cache entry, so "caching off" repeats are fresh
    calls that still resume from disk. A logged call counts as a call whether
    or not the cache served it; `cached` and `cost` record what was paid.
    """

    def __init__(self, client: ChatClient, *, role: str, max_tokens: int,
                 temperature: float = 0.0, reasoning_effort: str | None = None,
                 cache: DiskCache | None = None, calllog: CallLog | None = None,
                 price_in: float = 0.0, price_out: float = 0.0):
        self.client, self.role = client, role
        self.max_tokens, self.temperature = max_tokens, temperature
        self.reasoning_effort = reasoning_effort
        self.cache, self.calllog = cache, calllog
        self.price_in, self.price_out = price_in, price_out

    @property
    def model(self) -> str:
        return self.client.model

    def call(self, prompt: str, *, purpose: str, kind: str, max_tokens: int | None = None,
             repeat: int = 0, meta: dict | None = None) -> Completion:
        cap = max_tokens or self.max_tokens
        key = DiskCache.key(self.client.model, prompt, cap, self.temperature,
                            self.reasoning_effort, repeat)
        c = self.cache.get(key) if self.cache else None
        if c is None:
            t0 = time.time()
            c = self.client.complete(prompt, max_tokens=cap, temperature=self.temperature,
                                     reasoning_effort=self.reasoning_effort)
            c.latency_s = time.time() - t0
            if self.cache:
                self.cache.put(key, c)
        if self.calllog is not None:
            cost = 0.0 if c.cached else (c.prompt_tokens * self.price_in
                                         + c.completion_tokens * self.price_out) / 1e6
            self.calllog.add({
                "role": self.role, "model": self.client.model, "purpose": purpose, "kind": kind,
                "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                "latency_s": round(c.latency_s, 3), "cost": cost, "cached": c.cached,
                "finish_reason": c.finish_reason, "key": key[:16], **(meta or {})})
        return c


T = TypeVar("T")
R = TypeVar("R")


def pmap(fn: Callable[[T], R], items: Iterable[T], workers: int = 1) -> list[R]:
    """Map in order, with a thread pool when workers > 1. The first error stops the run."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))
