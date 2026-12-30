"""Clients: disk cache, call log, retries. No network."""
from __future__ import annotations

import pytest

from ctxbandit.clients.base import APIError, CallLog, DiskCache, LLM, pmap
from ctxbandit.clients.mistral import MistralClient
from ctxbandit.clients.mock import MockJudge


def test_cache_serves_repeats_and_repeat_index_makes_a_fresh_call(tmp_path):
    client, log = MockJudge(), CallLog(tmp_path / "calls.jsonl")
    llm = LLM(client, role="judge", max_tokens=50, cache=DiskCache(tmp_path / "cache"), calllog=log,
              price_in=1.0, price_out=2.0)
    prompt = "x\n\nReference Answer: a\n\nModel Response: a\n\nDo the two answers agree?"
    first = llm.call(prompt, purpose="p", kind="evaluation")
    again = llm.call(prompt, purpose="p", kind="evaluation")
    assert first.text == again.text == "yes" and client.calls == 1 and again.cached and not first.cached
    llm.call(prompt, purpose="p", kind="evaluation", repeat=1)       # "caching off": a fresh call
    assert client.calls == 2
    llm.call(prompt, purpose="p", kind="evaluation", max_tokens=51)  # settings are part of the key
    assert client.calls == 3
    # a second process resumes from disk
    llm2 = LLM(MockJudge(), role="judge", max_tokens=50, cache=DiskCache(tmp_path / "cache"))
    assert llm2.call(prompt, purpose="p", kind="evaluation").cached and llm2.client.calls == 0
    assert [r["cached"] for r in log.records] == [False, True, False, False]
    assert log.records[1]["cost"] == 0.0 and log.records[0]["cost"] > 0
    assert log.count(role="judge", kind="evaluation") == 4
    assert log.summary()["judge|evaluation|p"]["fresh_calls"] == 3
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 4


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.bodies = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.bodies.append(json)
        assert url == "https://api.mistral.ai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-key"
        return self.responses.pop(0)


OK = {"model": "mistral-5-0-nano", "usage": {"prompt_tokens": 11, "completion_tokens": 3},
      "choices": [{"finish_reason": "stop", "message": {"content": [
          {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
          {"type": "text", "text": " blue "}]}}]}


def test_mistral_client_retries_then_parses_visible_text(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    session = FakeSession([FakeResponse(429, text="slow down"), FakeResponse(503), FakeResponse(200, OK)])
    client = MistralClient("mistral-5-0-nano", backoff_s=0.0, session=session)
    c = client.complete("hello", max_tokens=2000, temperature=0, reasoning_effort="low")
    assert (c.text, c.finish_reason, c.prompt_tokens, c.completion_tokens) == ("blue", "stop", 11, 3)
    assert len(session.bodies) == 3
    assert session.bodies[0] == {"model": "mistral-5-0-nano", "temperature": 0, "max_tokens": 2000,
                                 "messages": [{"role": "user", "content": "hello"}],
                                 "reasoning_effort": "low"}


def test_mistral_client_stops_the_run_after_three_retries(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    session = FakeSession([FakeResponse(500, text="boom")] * 4)
    client = MistralClient("mistral-5-0-nano", backoff_s=0.0, session=session)
    with pytest.raises(APIError, match="gave up after 3 retries"):
        client.complete("hello", max_tokens=10)
    assert len(session.bodies) == 4                               # one try and three retries
    with pytest.raises(APIError, match="HTTP 400"):               # a bad request is not retried
        MistralClient("m", backoff_s=0.0, session=FakeSession([FakeResponse(400, text="bad")])).complete(
            "hello", max_tokens=10)
    monkeypatch.delenv("MISTRAL_API_KEY")
    with pytest.raises(APIError, match="MISTRAL_API_KEY is not set"):
        MistralClient("m", backoff_s=0.0, retries=0, session=FakeSession([])).complete("hello", max_tokens=10)


def test_an_error_in_a_batch_stops_it():
    def fn(i):
        if i == 3:
            raise APIError("down")
        return i
    assert pmap(lambda i: i * 2, range(5), workers=3) == [0, 2, 4, 6, 8]
    with pytest.raises(APIError):
        pmap(fn, range(6), workers=2)


def _reply(text, completion_tokens):
    return FakeResponse(200, {"model": "mistral-5-0-nano",
                              "usage": {"prompt_tokens": 9, "completion_tokens": completion_tokens},
                              "choices": [{"finish_reason": "stop", "message": {"content": text}}]})


def test_api_check_finds_the_lowest_reasoning_setting_the_api_accepts(tmp_path, monkeypatch):
    """One short call per setting; the check passes only if the configured one is accepted and lowest."""
    from ctxbandit import pipeline as pl
    from ctxbandit.config import load_config

    def workspace(effort, responses, name):
        cfg = load_config()
        cfg["models"]["reasoning_effort"] = effort
        ws = pl.demo_workspace(tmp_path / name, cfg, n_answerable=30, n_abstention=2, seed=3)
        session = FakeSession(responses)
        ws.reader.llm.client = MistralClient("mistral-5-0-nano", backoff_s=0.0, session=session)
        return ws, session

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    refused = FakeResponse(400, text="reasoning_effort 'none' is not supported by this model")
    ws, session = workspace("low", [refused, _reply("ready", 40), _reply("ready", 90)], "a")
    rep = pl.stage_api_check(ws)
    assert [b["reasoning_effort"] for b in session.bodies] == ["none", "minimal", "low"]
    assert all(b["messages"][0]["content"] == "Reply with the single word: ready" for b in session.bodies)
    assert rep["efforts"]["none"]["accepted"] is False and "not supported" in rep["efforts"]["none"]["error"]
    assert rep["efforts"]["low"]["completion_tokens"] == 90
    assert rep["lowest_accepted_effort"] == "minimal" and rep["configured_effort_accepted"]
    assert rep["configured_effort_is_lowest"] is False and rep["ok"] is False
    assert ws.calllog.count(purpose="api_check") == 2          # logged, never cached

    ws, session = workspace("minimal", [refused, _reply("ready", 40), _reply("ready", 90),
                                        _reply("The answer.", 300)], "b")
    rep = pl.stage_api_check(ws, full=True)
    assert rep["ok"] is True and rep["lowest_accepted_effort"] == "minimal"
    full = rep["full_chat"]
    assert full["chat_id"] == ws.splits["pilot"][0] and full["answer"] == "The answer."
    assert full["cached"] is False and full["completion_tokens"] == 300
    assert session.bodies[-1]["reasoning_effort"] == "minimal"
    assert session.bodies[-1]["messages"][0]["content"].endswith("\nAnswer:")   # a full reader prompt
    # the pilot's label call for that chat is the same call, served from the cache
    again = ws.reader.answer(ws.chats[full["chat_id"]], purpose="train_unedited", kind="controller")
    assert again.completion.cached and len(session.bodies) == 4

    monkeypatch.delenv("MISTRAL_API_KEY")
    ws, session = workspace("low", [], "c")
    rep = pl.stage_api_check(ws, full=True)
    assert rep["ok"] is False and "MISTRAL_API_KEY is not set" in rep["error"] and session.bodies == []
