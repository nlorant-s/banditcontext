"""Chunk embeddings, the mean and PCA projection, token counts and similarity.

Features depend on the chunk's text only: no date, history, question or flag.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from ..data.lme import text_key

NORM_FLOOR = 1e-6


class Encoder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...     # (n, dim), L2-normalized
    def count_tokens(self, text: str) -> int: ...


class QwenEncoder:
    """Qwen3-Embedding-0.6B: final-layer state of the last token, L2-normalized.

    Chunks are embedded as documents, so no instruction prefix is added. A chunk
    longer than `max_tokens` is cut to that length and counted in `n_cut`. The
    weights are loaded in float32: transformers would otherwise keep the
    checkpoint's bfloat16, which moves the model card's example scores by 2e-3
    and makes an embedding depend on what else is in its batch.
    """

    def __init__(self, name: str = "Qwen/Qwen3-Embedding-0.6B", max_tokens: int = 8192,
                 device: str | None = None, token_budget: int = 8192, max_batch: int = 64,
                 dim: int = 1024):
        from transformers import AutoTokenizer
        self.name, self.max_tokens, self.dim = name, max_tokens, dim
        self.token_budget, self.max_batch = token_budget, max_batch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.n_special = int(self.tok.num_special_tokens_to_add(pair=False))   # the end-of-text token
        self.device, self.model, self.torch = device, None, None
        self.n_cut = 0

    def _load(self) -> None:
        """The model loads on the first embedding; token counts need only the tokenizer."""
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel
        self.torch = torch
        if self.device is None:
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(self.name, dtype=torch.float32).to(self.device).eval()
        if int(self.model.config.hidden_size) != self.dim:
            raise ValueError(f"{self.name} has {self.model.config.hidden_size} dims, expected {self.dim}")

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _batches(self, lengths: list[int]) -> list[list[int]]:
        """Indices sorted by length, grouped so that batch size x longest stays in budget."""
        order = sorted(range(len(lengths)), key=lengths.__getitem__)
        out, cur = [], []
        for i in order:
            if cur and (len(cur) + 1 > self.max_batch or (len(cur) + 1) * lengths[i] > self.token_budget):
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    def embed(self, texts: list[str]) -> np.ndarray:
        self._load()
        torch = self.torch
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        full = [len(ids) for ids in self.tok(texts)["input_ids"]] if texts else []
        self.n_cut += sum(n > self.max_tokens for n in full)
        for idx in self._batches([min(n, self.max_tokens) for n in full]):
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                           max_length=self.max_tokens, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            v = h[:, -1]          # left padding: the last position is the last real token
            v = torch.nn.functional.normalize(v.float(), p=2, dim=1)
            out[idx] = v.cpu().numpy()
        return out


class HashEncoder:
    """Deterministic stand-in for tests and dry runs: a signed bag of hashed words.

    Texts that share words get similar vectors. Tokens are whitespace words.
    """

    def __init__(self, dim: int = 1024, name: str = "hash-encoder"):
        self.dim, self.name, self.n_cut, self.n_special = dim, name, 0, 0
        self._word: dict[str, np.ndarray] = {}

    def _vec(self, word: str) -> np.ndarray:
        v = self._word.get(word)
        if v is None:
            seed = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            self._word[word] = v
        return v

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i] += self._vec(w)
            out[i] /= max(float(np.linalg.norm(out[i])), NORM_FLOOR)
        return out


class EmbeddingStore:
    """Raw embeddings and token counts, computed once per distinct chunk text."""

    def __init__(self, encoder: Encoder, root: str | Path | None = None):
        self.encoder = encoder
        self.root = Path(root) if root else None
        self._emb: dict[str, np.ndarray] = {}
        self._tok: dict[str, int] = {}
        if self.root and (self.root / "keys.json").exists():
            keys = json.loads((self.root / "keys.json").read_text())
            arr = np.load(self.root / "embeddings.npy")
            if len(keys) != len(arr):
                raise ValueError(f"{self.root}: {len(keys)} keys but {len(arr)} embeddings; "
                                 "the store was cut off while saving and must be rebuilt")
            toks = json.loads((self.root / "tokens.json").read_text())
            self._emb = {k: arr[i] for i, k in enumerate(keys)}
            self._tok = {k: int(v) for k, v in toks.items()}

    def save(self) -> None:
        if not self.root:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._emb)
        # write everything to temporary files first, so a stopped run cannot
        # leave embeddings and keys that disagree
        tmp = {n: self.root / f"{n}.tmp" for n in ("embeddings.npy", "keys.json", "tokens.json")}
        with open(tmp["embeddings.npy"], "wb") as f:
            np.save(f, np.stack([self._emb[k] for k in keys]) if keys
                    else np.zeros((0, self.encoder.dim), dtype=np.float32))
        tmp["keys.json"].write_text(json.dumps(keys))
        tmp["tokens.json"].write_text(json.dumps(self._tok))
        for n in ("tokens.json", "embeddings.npy", "keys.json"):
            os.replace(tmp[n], self.root / n)

    def add(self, texts: Iterable[str], block: int = 512, checkpoint_s: float | None = None,
            progress=None) -> int:
        """Embed any text not yet stored, shortest first. Returns how many were new.

        With `checkpoint_s`, the store is saved at most that often while it
        works, so a stopped run resumes where it was.
        """
        new = {}
        for t in texts:
            k = text_key(t)
            if k not in self._emb and k not in new:
                new[k] = t
        keys = sorted(new, key=lambda k: len(new[k]))
        last = time.time()
        for b in range(0, len(keys), block):
            part = keys[b:b + block]
            emb = self.encoder.embed([new[k] for k in part])
            for k, e in zip(part, emb):
                self._emb[k] = np.asarray(e, dtype=np.float32)
            if progress:
                progress(min(b + block, len(keys)), len(keys))
            if checkpoint_s is not None and time.time() - last > checkpoint_s:
                self.save()
                last = time.time()
        return len(keys)

    def raw(self, text: str) -> np.ndarray:
        k = text_key(text)
        if k not in self._emb:
            self.add([text])
        return self._emb[k]

    def raw_many(self, texts: list[str]) -> np.ndarray:
        self.add(texts)
        return np.stack([self._emb[text_key(t)] for t in texts]) if texts else np.zeros((0, self.encoder.dim))

    def tokens(self, text: str) -> int:
        """Token count under the encoder's tokenizer; every reported count uses it."""
        k = text_key(text)
        if k not in self._tok:
            self._tok[k] = int(self.encoder.count_tokens(text))
        return self._tok[k]


class Projector:
    """Subtract the training mean, project with PCA (no whitening), L2-normalize.

    Fit on training chunks only, then frozen.
    """

    def __init__(self, dim: int = 32):
        self.dim = dim
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None     # (dim, D)
        self.explained: float = float("nan")          # variance kept by the `dim` dimensions

    def fit(self, raw: np.ndarray) -> "Projector":
        raw = np.asarray(raw, dtype=np.float64)
        self.mean = raw.mean(axis=0)
        centered = raw - self.mean
        cov = centered.T @ centered / max(len(raw) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1][:self.dim]
        comp = vecs[:, order].T
        # fix the sign of each component so a refit gives the same features
        flip = np.sign(comp[np.arange(len(comp)), np.abs(comp).argmax(axis=1)])
        self.components = comp * np.where(flip == 0, 1.0, flip)[:, None]
        total = float(np.clip(vals, 0, None).sum())
        self.explained = float(np.clip(vals[order], 0, None).sum() / total) if total > 0 else 0.0
        return self

    def transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (features, norm before normalization)."""
        raw = np.atleast_2d(np.asarray(raw, dtype=np.float64))
        z = (raw - self.mean) @ self.components.T
        norm = np.linalg.norm(z, axis=1)
        return z / np.maximum(norm, NORM_FLOOR)[:, None], norm

    def version(self) -> str:
        h = hashlib.sha256(self.mean.tobytes() + self.components.tobytes()).hexdigest()
        return h[:12]

    def state(self) -> dict:
        return {"mean": self.mean, "components": self.components, "explained": self.explained}

    @classmethod
    def from_state(cls, d: dict) -> "Projector":
        p = cls(dim=len(d["components"]))
        p.mean, p.components = np.asarray(d["mean"]), np.asarray(d["components"])
        p.explained = float(d.get("explained", float("nan")))
        return p


class Featurizer:
    """chunk text -> (32 features, pre-normalization norm), cached per distinct text."""

    def __init__(self, store: EmbeddingStore, projector: Projector):
        self.store, self.projector = store, projector
        self._memo: dict[str, tuple[np.ndarray, float]] = {}

    def __call__(self, text: str) -> tuple[np.ndarray, float]:
        k = text_key(text)
        if k not in self._memo:
            x, n = self.projector.transform(self.store.raw(text))
            self._memo[k] = (x[0], float(n[0]))
        return self._memo[k]

    def many(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if not texts:
            return np.zeros((0, self.projector.dim)), np.zeros(0)
        return self.projector.transform(self.store.raw_many(texts))


def cosine_matrix(raw: np.ndarray) -> np.ndarray:
    """Cosine similarity of the stored raw embeddings."""
    raw = np.asarray(raw, dtype=np.float64)
    n = raw / np.maximum(np.linalg.norm(raw, axis=1), NORM_FLOOR)[:, None]
    return n @ n.T
