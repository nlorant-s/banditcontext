"""Config loading and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).parent / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """The default config, overlaid with an optional YAML file and a dict."""
    cfg = yaml.safe_load(DEFAULT_PATH.read_text())
    if path is not None:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable hash of a config; recorded when lambda and beta are frozen."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def frozen(cfg: dict) -> bool:
    p = cfg["policy"]
    return p.get("lambda_per_ktok") is not None and p.get("beta") is not None
