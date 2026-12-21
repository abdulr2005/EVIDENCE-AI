"""Tests for OpenRouter generation error handling and bounded retries."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, BadRequestError, RateLimitError

from agent import nodes
from app.services import generation_errors as ge
from app.services.response_schema import build_structured_response

# Captured live from OpenRouter for a degraded free model (user id removed).
LIVE_400_BODY = (
    '{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":'
    '"{\\"status\\":400,\\"title\\":\\"Bad Request\\",\\"detail\\":\\"Function id '
    "'abc': DEGRADED function cannot be invoked\\\"}\",\"provider_name\":\"Nvidia\","
    '"is_byok":false}},"user_id":"user_test"}'
)

LIVE_429_BODY = (
    '{"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits '
    'to unlock 1000 free model requests per day","code":429}}'
)


def _response(status: int, body: str, headers: dict | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return httpx.Response(status, request=request, content=body.encode(), headers=headers or {})


def _bad_request(body: str = LIVE_400_BODY) -> BadRequestError:
    return BadRequestError("Error code: 400 - Provider returned error", response=_response(400, body), body=None)


def _rate_limited(body: str = LIVE_429_BODY, retry_after: str | None = None) -> RateLimitError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return RateLimitError("Error code: 429", response=_response(429, body, headers), body=None)


def test_extract_error_payload_parses_openrouter_shape():
    payload = ge.extract_error_payload(_bad_request())
    assert payload["message"] == "Provider returned error"
    assert payload["code"] == 400
    assert payload["provider"] == "Nvidia"
    assert "DEGRADED function cannot be invoked" in payload["detail"]


def test_format_generation_error_is_actionable_and_redacted():
    message = ge.format_generation_error(_bad_request(), model="nvidia/example:free")
    assert "HTTP 400" in message
    assert "Nvidia" in message
    assert "DEGRADED" in message
    assert "openrouter/free" in message  # suggests the free router, never a paid fallback

    rate_limited = ge.format_generation_error(_rate_limited())
    assert "HTTP 429" in rate_limited
    assert "rate limit" in rate_limited.lower()

    secret_body = '{"error":{"message":"bad key sk-abc123DEF456ghi789"}}'
    secret_message = ge.format_generation_error(_bad_request(secret_body))
    assert "sk-abc123DEF456ghi789" not in secret_message
    assert "REDACTED" in secret_message

    auth = BadRequestError(
        "Error code: 401",
        response=_response(401, '{"error":{"message":"No auth credentials found"}}'),
        body=None,
    )
    assert "OPENROUTER_API_KEY" in ge.format_generation_error(auth)


def test_invalid_model_id_gets_specific_hint():
    body = '{"error":{"message":"bad/model-id is not a valid model ID","code":400}}'
    message = ge.format_generation_error(_bad_request(body), model="bad/model-id")
    assert "rejected the configured model ID" in message
    assert "OPENROUTER_MODEL" in message


def test_retry_after_and_retryability_classification():
    assert ge.extract_retry_after(_rate_limited(retry_after="7")) == 7.0
    assert ge.extract_retry_after(_rate_limited(retry_after="999")) == ge.MAX_RETRY_DELAY_SECONDS
    assert ge.extract_retry_after(_rate_limited()) is None

    assert ge.is_retryable_generation_error(_rate_limited()) is True
    assert ge.is_retryable_generation_error(_bad_request()) is False
    timeout = APITimeoutError(request=httpx.Request("POST", "https://example.org"))
    assert ge.is_retryable_generation_error(timeout) is True
    connection = APIConnectionError(request=httpx.Request("POST", "https://example.org"))
    assert ge.is_retryable_generation_error(connection) is True

    assert ge.retry_delay_seconds(_rate_limited(retry_after="3"), attempt=0) == 3.0
    assert ge.retry_delay_seconds(_rate_limited(), attempt=0) == ge.BASE_BACKOFF_SECONDS
    assert ge.retry_delay_seconds(_rate_limited(), attempt=5) == ge.MAX_RETRY_DELAY_SECONDS


def test_complete_with_bounded_retries_is_bounded_and_respects_classification():
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise _rate_limited(retry_after="2")
        return "ok"

    result = ge.complete_with_bounded_retries(flaky, sleep=sleeps.append)
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [2.0, 2.0]

    attempts["count"] = 0

    def always_limited():
        attempts["count"] += 1
        raise _rate_limited()

    with pytest.raises(RateLimitError):
        ge.complete_with_bounded_retries(always_limited, sleep=lambda _s: None)
    assert attempts["count"] == ge.MAX_RETRY_ATTEMPTS  # never an infinite loop

    attempts["count"] = 0

    def hard_failure():
        attempts["count"] += 1
        raise _bad_request()

    with pytest.raises(BadRequestError):
        ge.complete_with_bounded_retries(hard_failure, sleep=lambda _s: None)
    assert attempts["count"] == 1  # 400 is not retried


def test_stream_retries_only_before_first_token():
    sleeps: list[float] = []
    state = {"fails": 1}

    def create_stream():
        if state["fails"] > 0:
            state["fails"] -= 1
            raise _rate_limited(retry_after="1")

        def gen():
            yield SimpleNamespace(text="Hello ")
            yield SimpleNamespace(text="world")

        return gen()

    texts = list(
        ge.stream_text_with_bounded_retries(
            create_stream, lambda chunk: chunk.text, sleep=sleeps.append
        )
    )
    assert "".join(texts) == "Hello world"
    assert sleeps == [1.0]

    def mid_stream_failure():
        def gen():
            yield SimpleNamespace(text="partial")
            raise _rate_limited()

        return gen()

    received = []
    with pytest.raises(RateLimitError):
        for text in ge.stream_text_with_bounded_retries(
            mid_stream_failure, lambda chunk: chunk.text, sleep=lambda _s: None
        ):
            received.append(text)
    assert received == ["partial"]  # no duplicated output, no infinite retry


class FakeLLM:
    def __init__(self, *, failures=0, content="Grounded summary.", stream_failures=0):
        self.calls: list[dict] = []
        self.failures = failures
        self.stream_failures = stream_failures
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            if self.stream_failures > 0:
                self.stream_failures -= 1
                raise _rate_limited()
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=self.content))])])
        if self.failures > 0:
            self.failures -= 1
            raise _rate_limited()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def _generate_state(**overrides):
    state = {
        "research_question": "What does the evidence show?",
        "retrieved_evidence": [
            {"doc_id": "DOC-1", "text": "Evidence text.", "title": "Paper"}
        ],
    }
    state.update(overrides)
    return state


def test_generate_node_retries_rate_limits_and_succeeds(monkeypatch):
    monkeypatch.setattr(ge, "BASE_BACKOFF_SECONDS", 0.0)
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    llm = FakeLLM(failures=2)
    result = nodes.generate_node(_generate_state(), llm_client=llm, model="test-model")
    assert result["final_report"] == "Grounded summary."
    assert len(llm.calls) == 3


def test_generate_node_surfaces_provider_error_without_crashing():
    llm = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: (_ for _ in ()).throw(_bad_request()))
        )
    )
    result = nodes.generate_node(_generate_state(), llm_client=llm, model="nvidia/example:free")
    assert "HTTP 400" in result["final_report"]
    assert "nvidia/example:free" in result["final_report"]
    assert result["sources"] == []


def test_generate_node_preserves_partial_stream_before_failure(monkeypatch):
    class PartialThenFail:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            def gen():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial answer"))])
                raise _rate_limited()

            return gen()

    result = nodes.generate_node(
        _generate_state(stream_generation=True),
        llm_client=PartialThenFail(),
        model="test-model",
    )
    assert result["final_report"].startswith("Partial answer")
    assert "interrupted" in result["final_report"].lower()
    assert len(result["sources"]) == 1


def test_generate_node_stream_retries_before_first_token(monkeypatch):
    import app.services.generation_errors as module

    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    llm = FakeLLM(stream_failures=1)
    result = nodes.generate_node(
        _generate_state(stream_generation=True), llm_client=llm, model="test-model"
    )
    assert result["final_report"] == "Grounded summary."
    assert len(llm.calls) == 2


def test_generate_node_disables_hidden_reasoning_without_raising_token_budget(monkeypatch):
    monkeypatch.setenv("GENERATION_DISABLE_REASONING", "true")
    monkeypatch.setenv("GENERATION_MAX_TOKENS", "1500")

    llm = FakeLLM()
    nodes.generate_node(_generate_state(), llm_client=llm, model="openrouter/free")
    kwargs = llm.calls[0]
    assert kwargs["extra_body"] == {"reasoning": {"enabled": False}}
    assert kwargs["max_tokens"] == 1500
    assert kwargs["model"] == "openrouter/free"

    stream_llm = FakeLLM()
    nodes.generate_node(
        _generate_state(stream_generation=True),
        llm_client=stream_llm,
        model="openrouter/free",
    )
    assert stream_llm.calls[0]["extra_body"] == {"reasoning": {"enabled": False}}
    assert stream_llm.calls[0]["max_tokens"] == 1500


def test_reasoning_control_body_can_be_opted_out(monkeypatch):
    monkeypatch.setenv("GENERATION_DISABLE_REASONING", "false")
    assert ge.reasoning_control_body() == {}


def test_structured_output_instruction_is_prompt_based_only(monkeypatch):
    llm = FakeLLM()
    nodes.generate_node(
        _generate_state(structured_output=True), llm_client=llm, model="test-model"
    )
    kwargs = llm.calls[0]
    prompt = kwargs["messages"][-1]["content"]
    assert '"schema_version": "1.0"' in prompt
    assert "plain Markdown instead" in prompt
    # No native structured-output parameter is ever sent to the provider.
    assert "response_format" not in kwargs
    assert "json_schema" not in kwargs
    assert kwargs["max_tokens"] >= 64


def test_malformed_structured_output_falls_back_to_markdown():
    malformed = '{"schema_version": "1.0", "blocks": [{"type": "table", '
    response = build_structured_response(malformed)
    assert response.blocks, "fallback must always produce safe blocks"
    assert response.blocks[0].type == "paragraph"

    partial = '{"schema_version": "1.0", "blocks": [{"type": "heading", "text": "Hi"}'
    fallback = build_structured_response(partial)
    assert fallback.blocks[0].type == "paragraph"

    valid = (
        '{"schema_version": "1.0", "language": "en", "blocks": ['
        '{"type": "summary", "text": "Short answer."},'
        '{"type": "heading", "level": 2, "text": "Detail"}]}'
    )
    parsed = build_structured_response(valid)
    assert [block.type for block in parsed.blocks] == ["summary", "heading"]


def test_leading_paragraph_promoted_to_summary_with_headings():
    markdown = "Short answer citing [S1].\n\n## Detail\n\nMore text."
    response = build_structured_response(markdown, [{"title": "Paper", "text": "Excerpt"}])
    assert response.blocks[0].type == "summary"

    plain = build_structured_response("A short plain answer without headings.")
    assert plain.blocks[0].type == "paragraph"


def test_retry_on_empty_for_complete_and_stream():
    sleeps: list[float] = []
    state = {"calls": 0}

    def empty_then_content():
        state["calls"] += 1
        if state["calls"] == 1:
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer"))])

    result = ge.complete_with_bounded_retries(
        empty_then_content,
        sleep=sleeps.append,
        retry_on_empty=True,
        is_empty=lambda response: not str(
            response.choices[0].message.content or ""
        ).strip(),
    )
    assert result.choices[0].message.content == "Answer"
    assert state["calls"] == 2
    assert sleeps == [ge.BASE_BACKOFF_SECONDS]

    stream_state = {"calls": 0}

    def empty_then_stream():
        stream_state["calls"] += 1
        if stream_state["calls"] == 1:
            return iter([])
        return iter([SimpleNamespace(text="Recovered")])

    texts = list(
        ge.stream_text_with_bounded_retries(
            empty_then_stream,
            lambda chunk: chunk.text,
            sleep=lambda _s: None,
            retry_on_empty=True,
        )
    )
    assert texts == ["Recovered"]
    assert stream_state["calls"] == 2


def test_generate_node_recovers_from_reasoning_only_empty_completion(monkeypatch):
    import app.services.generation_errors as module

    monkeypatch.setattr(module.time, "sleep", lambda _s: None)

    class EmptyThenGood:
        def __init__(self):
            self.calls = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=None, reasoning="long reasoning"),
                            finish_reason="length",
                        )
                    ]
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered answer"))]
            )

    llm = EmptyThenGood()
    result = nodes.generate_node(_generate_state(), llm_client=llm, model="openrouter/free")
    assert result["final_report"] == "Recovered answer"
    assert llm.calls == 2


def test_prompt_labels_sources_with_stable_ids_and_citation_instruction():
    llm = FakeLLM()
    state = _generate_state(
        retrieved_evidence=[
            {"doc_id": "DOC-1", "chunk_id": "C1", "text": "First.", "title": "One"},
            {"doc_id": "DOC-2", "chunk_id": "C2", "text": "Second.", "title": "Two"},
        ]
    )
    result = nodes.generate_node(state, llm_client=llm, model="test-model")
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "Source S1" in prompt and "Source S2" in prompt
    assert "[S1]" in prompt and "[S2]" in prompt
    source_ids = [source.source_id for source in build_structured_response(
        result["final_report"], result["sources"]
    ).sources]
    assert source_ids == ["S1", "S2"]
    assert [source["doc_id"] for source in result["sources"]] == ["DOC-1", "DOC-2"]
