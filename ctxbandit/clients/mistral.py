"""Mistral chat-completions client over plain HTTP.

Retries three times with backoff, then raises APIError, which stops the run.
The visible answer is separated from reasoning: `content` may be a string or
a list of typed chunks, and only `text` chunks are kept.
"""
from __future__ import annotations

import os
import time

import requests

from .base import APIError, Completion

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def visible_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for chunk in content:
        if isinstance(chunk, str):
            parts.append(chunk)
        elif isinstance(chunk, dict) and chunk.get("type", "text") == "text":
            parts.append(chunk.get("text", ""))
    return "".join(parts)


class MistralClient:
    def __init__(self, model: str, *, base_url: str = "https://api.mistral.ai/v1",
                 key_env: str = "MISTRAL_API_KEY", retries: int = 3, backoff_s: float = 5.0,
                 timeout_s: float = 600.0, session: requests.Session | None = None):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key_env = key_env
        self.retries, self.backoff_s, self.timeout_s = retries, backoff_s, timeout_s
        self.session = session or requests.Session()

    def _headers(self) -> dict:
        key = os.environ.get(self.key_env)
        if not key:
            raise APIError(f"{self.key_env} is not set")
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def complete(self, prompt: str, *, max_tokens: int, temperature: float = 0.0,
                 reasoning_effort: str | None = None) -> Completion:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": max_tokens}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        last = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
            try:
                r = self.session.post(self.url, headers=self._headers(), json=body,
                                      timeout=self.timeout_s)
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
                continue
            if r.status_code in RETRY_STATUS:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                continue
            if r.status_code != 200:
                raise APIError(f"HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return Completion(
                text=visible_text(choice["message"].get("content")).strip(),
                finish_reason=str(choice.get("finish_reason")),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                model=str(data.get("model") or self.model))
        raise APIError(f"{self.model}: gave up after {self.retries} retries ({last})")
