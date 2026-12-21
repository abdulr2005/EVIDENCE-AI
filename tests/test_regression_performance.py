"""Regression / performance tests for the Research Assistant latency hotfix.

These tests lock in the bounded-execution guarantees introduced to fix the
two-minute "Thinking — making your answer better" regression:

* generation retries honor an overall deadline and never spin indefinitely;
* external provider searches run concurrently instead of sequentially;
* a generation that cannot produce a visible answer surfaces an actionable,
  bounded error rather than staying in Thinking.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from app.services import generation_errors as ge
from agent import nodes
from app.services import local_evidence as lev
from research.providers.base import (
    ProviderConfig,
    ProviderResponse,
    ScholarlyProvider,
    build_external_source,
)
from app.services.scholarly_search import search_external_sources, ExternalSearchSettings


def _make_rate_limited(message="rate limited"):
    class _RateLimited(ge.ProviderError):
        pass

    exc = _RateLimited(message)
    exc.status_code = 429
    return exc


# ---------------------------------------------------------------------------
# Generation retry deadline (bounds the empty/reasoning-only retry spin)
# ---------------------------------------------------------------------------

def test_complete_with_bounded_retries_expired_deadline_starts_no_attempt():
    calls = {"n": 0}

    def operation():
        calls["n"] += 1
        return "ok"

    deadline = time.monotonic() - 1.0  # already expired
    with pytest.raises(TimeoutError):
        ge.complete_with_bounded_retries(operation, deadline=deadline)
    assert calls["n"] == 0


def test_stream_text_with_bounded_retries_expired_deadline_returns_quietly():
    def create_stream():
        return iter([])

    deadline = time.monotonic() - 1.0  # already expired
    texts = list(
        ge.stream_text_with_bounded_retries(
            create_stream, lambda chunk: chunk.text, deadline=deadline
        )
    )
    assert texts == []


def test_complete_with_bounded_retries_is_bounded_under_deadline(monkeypatch):
    calls = {"n": 0}

    def always_limited():
        calls["n"] += 1
        raise _make_rate_limited()

    deadline = time.monotonic() + 0.05
    with pytest.raises(Exception):
        ge.complete_with_bounded_retries(
            always_limited, sleep=lambda _s: None, deadline=deadline
        )
    assert 1 <= calls["n"] <= ge.MAX_RETRY_ATTEMPTS


def test_stream_text_with_bounded_retries_is_bounded_under_deadline(monkeypatch):
    calls = {"n": 0}

    def create_stream():
        calls["n"] += 1
        raise _make_rate_limited()

    deadline = time.monotonic() + 0.05
    with pytest.raises(Exception):
        list(
            ge.stream_text_with_bounded_retries(
                create_stream,
                lambda chunk: chunk.text,
                sleep=lambda _s: None,
                deadline=deadline,
            )
        )
    assert 1 <= calls["n"] <= ge.MAX_RETRY_ATTEMPTS


# ---------------------------------------------------------------------------
# generate_node surfaces a bounded, actionable error on provider timeout
# ---------------------------------------------------------------------------

def _generate_state(**overrides):
    state = {
        "research_question": "What does the evidence show?",
        "retrieved_evidence": [
            {"doc_id": "DOC-1", "text": "Evidence text.", "title": "Paper"}
        ],
    }
    state.update(overrides)
    return state


def test_generate_node_bounds_retries_and_reports_timeout(monkeypatch):
    monkeypatch.setattr(ge, "BASE_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(ge.time, "sleep", lambda _s: None)
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("GENERATION_TIMEOUT_SECONDS", "0.05")

    import httpx
    from openai import APITimeoutError

    class AlwaysTimeoutLLM:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            raise APITimeoutError(
                "the request timed out", request=httpx.Request("POST", "https://x")
            )

    llm = AlwaysTimeoutLLM()
    result = nodes.generate_node(
        _generate_state(), llm_client=llm, model="openrouter/free"
    )
    assert llm.calls <= ge.MAX_RETRY_ATTEMPTS  # never an infinite retry loop
    lowered = result["final_report"].lower()
    assert "timed out" in lowered or "timeout" in lowered
    assert "openrouter/free" in result["final_report"]


# ---------------------------------------------------------------------------
# Local evidence gate: insufficient evidence is decided without generation
# ---------------------------------------------------------------------------

def test_insufficient_local_evidence_is_flagged_without_llm():
    weak = [
        {"doc_id": "D1", "text": "unrelated topic passage.", "similarity_score": 0.1},
        {"doc_id": "D2", "text": "also unrelated.", "similarity_score": 0.05},
    ]
    result = lev.assess_local_evidence_sufficiency(weak)
    assert result["sufficient"] is False
    assert result["reason"] == "strongest_passage_below_floor"
    assert result["message"]  # ready to display


def test_sufficient_local_evidence_passes_gate():
    strong = [
        {"doc_id": "D1", "text": "directly addresses the question.", "similarity_score": 0.8},
    ]
    result = lev.assess_local_evidence_sufficiency(strong)
    assert result["sufficient"] is True
    assert result["reason"] == "strongest_passage_above_floor"


# ---------------------------------------------------------------------------
# External providers are searched concurrently
# ---------------------------------------------------------------------------

class _TimedProvider(ScholarlyProvider):
    base_url = "https://timed.example"

    def __init__(self, name: str, delay: float, events: list, lock: threading.Lock):
        super().__init__(config=ProviderConfig(timeout=5, max_retries=0))
        self.name = name
        self._title = f"study by {name}"
        self._delay = delay
        self._events = events
        self._lock = lock

    def build_params(self, query, *, limit, year_from=None, year_to=None):
        return {"q": query}

    def parse_response(self, payload, *, query, limit):
        return [
            build_external_source(
                provider=self.name, title=self._title, primary_id=self.name
            )
        ]

    def search(self, query, *, limit=5, year_from=None, year_to=None, use_cache=True):
        with self._lock:
            self._events.append(("start", self.name, time.monotonic()))
        time.sleep(self._delay)
        with self._lock:
            self._events.append(("end", self.name, time.monotonic()))
        sources = self.parse_response(None, query=query, limit=limit)
        return ProviderResponse(
            provider=self.name, query=query, sources=sources, cached=False,
        )


def test_external_providers_are_searched_concurrently(monkeypatch):
    events: list = []
    lock = threading.Lock()
    provider_a = _TimedProvider("provA", 0.25, events, lock)
    provider_b = _TimedProvider("provB", 0.25, events, lock)

    settings = ExternalSearchSettings(
        enabled=True, providers=("provA", "provB"), max_results=3, timeout=5
    )

    result = search_external_sources(
        "climate health",
        providers=["provA", "provB"],
        settings=settings,
        provider_instances={"provA": provider_a, "provB": provider_b},
    )

    assert result["enabled"] is True
    # Two providers, one query each.
    assert len(result["sources"]) == 2

    starts = [t for kind, name, t in events if kind == "start"]
    ends = [t for kind, name, t in events if kind == "end"]
    assert len(starts) == 2 and len(ends) == 2

    # Windows must overlap: both providers were in flight at the same time.
    # Under sequential execution the later provider would start only after the
    # earlier one ended (max(start) >= min(end)).
    assert max(starts) < min(ends), "providers were searched sequentially, not concurrently"
