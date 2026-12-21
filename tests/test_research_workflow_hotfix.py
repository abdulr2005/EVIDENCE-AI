"""End-to-end regression tests for the Research Assistant local-first workflow.

These tests drive the Research Assistant page through Streamlit's AppTest
harness and mock the retrieval, provider-search, and generation boundaries so no
real provider or OpenRouter call is made. They cover the required end-to-end
scenarios and the exact invocation ordering:

Test A -- insufficient local evidence, Yes: providers searched and records
          displayed BEFORE LLM synthesis; trace order proves zero generation
          before consent and records rendered before synthesis.
Test B -- insufficient local evidence, No: zero provider calls, zero external
          evidence, local-only answer with one concise limitation note.
Test C -- providers return records but synthesis fails: records remain visible,
          error is preserved, retry reuses cached records without re-searching.
Test D -- multiple Streamlit reruns: no duplicate messages, searches, or traces.
Test E -- new question after a previous Yes requires fresh consent.
"""

from __future__ import annotations

import hashlib

from streamlit.testing.v1 import AppTest

import app.services.scholarly_search as scholarly_search
from app.services.research_trace import read_trace_events
from app.services.scholarly_search import ExternalSearchSettings

EXTERNAL_SOURCES = [
    {
        "title": "Climate and public health: a review",
        "authors": ["Ada Lovelace", "Grace Hopper"],
        "year": 2024,
        "venue": "Journal X",
        "doi": "10.1000/climate.health",
        "url": "https://doi.org/10.1000/climate.health",
        "excerpt": "External abstract about climate health impacts.",
        "origin": "external_provider",
        "availability": "abstract",
        "provider": "openalex",
        "providers": ["openalex"],
        "provider_ids": {"openalex": "W9"},
        "retrieved_at": "2026-01-01T00:00:00+00:00",
    },
    {
        "title": "Crossref climate metadata record",
        "authors": ["Researcher One"],
        "year": 2023,
        "venue": "Journal Y",
        "doi": None,
        "url": "https://example.org/crossref-record",
        "excerpt": "",
        "origin": "external_provider",
        "availability": "metadata_only",
        "provider": "crossref",
        "providers": ["crossref"],
        "provider_ids": {},
        "retrieved_at": "2026-01-01T00:00:00+00:00",
    },
]

LOCAL_SOURCE = {
    "doc_id": "L1",
    "chunk_id": "l1",
    "title": "Weak local match",
    "section": "Results",
    "text": "A loosely related local passage.",
    "similarity_score": 0.21,
    "origin": "local_library",
    "availability": "full_text",
}

WEAK_HIT = {
    "doc_id": "L1",
    "chunk_id": "l1",
    "title": "Weak local match",
    "section": "Results",
    "text": "A loosely related local passage.",
    "similarity_score": 0.21,
}

QUESTION = "What does climate evidence show?"


def _request_id(question: str) -> str:
    return hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]


def _make_app_script(mock_calls_name: str, *, fail_generations: int = 0) -> str:
    """Build an AppTest script with retrieval, providers, and stream mocked.

    The mock records both provider searches and generation calls in
    ``session_state[mock_calls_name]`` so tests can assert their exact count
    and ordering. ``fail_generations`` simulates an OpenRouter failure for the
    first N generation calls while leaving retrieved provider records intact.
    """
    parts = [
        "import streamlit as st\n",
        "import app.ui.components.components as components\n",
        "import app.ui.pages.research_assistant as assistant\n",
        "import app.services.agent as agent_service\n",
        "import app.services.scholarly_search as scholarly_search\n",
        "\n",
        "components.render_sidebar_status = lambda: None\n",
        "assistant.is_api_configured = lambda: True\n",
        "agent_service.get_agent = lambda: 'mock-graph'\n",
        "st.session_state.setdefault(%r, [])\n" % (mock_calls_name,),
        "st.session_state.setdefault('mock_generation_count', 0)\n",
        "WEAK_HIT = %r\n" % (WEAK_HIT,),
        "LOCAL_SOURCE = %r\n" % (LOCAL_SOURCE,),
        "EXTERNAL_SOURCES = %r\n" % (EXTERNAL_SOURCES,),
        "FAIL_GENERATIONS = %r\n" % (fail_generations,),
        "\n",
        "def mock_probe(question):\n",
        "    return [WEAK_HIT]\n",
        "\n",
        "assistant.retrieve_library_context = mock_probe\n",
        "\n",
        "def mock_external_search(question, **kwargs):\n",
        "    st.session_state[%r].append(\n" % (mock_calls_name,),
        "        {'kind': 'provider_search', 'question': question}\n",
        "    )\n",
        "    return {\n",
        "        'enabled': True,\n",
        "        'providers': ['OpenAlex', 'Crossref'],\n",
        "        'queries': [question],\n",
        "        'cached': False,\n",
        "        'errors': [],\n",
        "        'sources': [dict(item) for item in EXTERNAL_SOURCES],\n",
        "    }\n",
        "\n",
        "scholarly_search.search_external_sources = mock_external_search\n",
        "\n",
        "def mock_stream(agent, question, history=None, intent='research',\n",
        "                use_external_search=False, **kwargs):\n",
        "    active_id = st.session_state.get('active_workspace_conversation')\n",
        "    conversation = next(\n",
        "        (item for item in st.session_state.get('workspace_conversations', [])\n",
        "         if item.get('id') == active_id),\n",
        "        {},\n",
        "    )\n",
        "    records_before = any(\n",
        "        message.get('external_records') and message.get('sources')\n",
        "        for message in conversation.get('messages', [])\n",
        "    )\n",
        "    external_evidence = [dict(item) for item in (kwargs.get('external_evidence') or [])]\n",
        "    st.session_state[%r].append(\n" % (mock_calls_name,),
        "        {\n",
        "            'kind': 'generation',\n",
        "            'question': question,\n",
        "            'use_external_search': bool(use_external_search),\n",
        "            'external_evidence_count': len(external_evidence),\n",
        "            'external_evidence': external_evidence,\n",
        "            'external_records_message_present': records_before,\n",
        "        }\n",
        "    )\n",
        "    st.session_state['mock_generation_count'] += 1\n",
        "    generation_number = st.session_state['mock_generation_count']\n",
        "    def event_gen():\n",
        "        yield {'type': 'status', 'stage': 'retrieve', 'message': 'Retrieving passages...'}\n",
        "        if generation_number <= FAIL_GENERATIONS:\n",
        "            yield {'type': 'error', 'stage': 'generate',\n",
        "                   'message': 'The model returned an empty answer.'}\n",
        "            return\n",
        "        yield {'type': 'token', 'text': 'Answer for ' + question}\n",
        "        sources = [dict(LOCAL_SOURCE)] + external_evidence\n",
        "        yield {'type': 'final', 'result': {\n",
        "            'final_report': 'Answer for ' + question,\n",
        "            'sources': sources,\n",
        "        }}\n",
        "    return event_gen()\n",
        "\n",
        "agent_service.run_research_query_stream = mock_stream\n",
        "st.session_state.setdefault('current_page', 'research_assistant')\n",
        "assistant.render_research_assistant()\n",
    ]
    return "".join(parts)


def _conversation(app):
    cid = app.session_state["active_workspace_conversation"]
    return next(
        item
        for item in app.session_state["workspace_conversations"]
        if item["id"] == cid
    )


def _rendered(app):
    return "\n".join(item.value for item in app.markdown)


def _submit(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


def _events(tmp_path, question):
    events = read_trace_events(tmp_path / "trace.jsonl", request_id=_request_id(question))
    return events, [item["event"] for item in events]


def _click(app, key):
    next(button for button in app.button if button.key == key).click().run()
    assert not app.exception


# ---------------------------------------------------------------------------
# Test A -- insufficient local evidence, user chooses Yes
# ---------------------------------------------------------------------------
def test_a_insufficient_evidence_yes_displays_records_before_synthesis(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RESEARCH_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    settings = ExternalSearchSettings(
        enabled=True, providers=("openalex", "crossref", "europepmc")
    )
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    app = AppTest.from_string(
        _make_app_script("calls_a", fail_generations=0), default_timeout=30
    ).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"
    no_key = f"assistant_external_no_{conversation_id}"

    # Step 1: submit a question with insufficient local evidence.
    _submit(app, QUESTION)
    rendered = _rendered(app)

    # Exactly one insufficient-evidence message, then the consent prompt.
    assert "Insufficient local evidence" in rendered
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    assert any(button.key == yes_key for button in app.button)
    assert any(button.key == no_key for button in app.button)

    conversation = _conversation(app)
    notices = [m for m in conversation["messages"] if m.get("info_notice")]
    assert len(notices) == 1, "exactly one insufficient-evidence assistant message"
    assert notices[0].get("notice_kind") == "insufficient_local"
    assert notices[0].get("request_id") == _request_id(QUESTION)

    # ZERO provider or generation calls before the user chooses Yes.
    assert app.session_state["calls_a"] == [], "no provider/generation before consent"

    events, names = _events(tmp_path, QUESTION)
    all_events = read_trace_events(tmp_path / "trace.jsonl")
    assert any(
        item["event"] == "page_rendered"
        and item.get("build")
        and item["build"] != ""
        for item in all_events
    )
    expected_pre_consent = [
        "question_submitted",
        "local_retrieval_started",
        "local_retrieval_completed",
        "sufficiency_evaluated",
        "insufficient_message_persisted",
        "insufficient_message_displayed",
        "consent_prompt_displayed",
    ]
    for earlier, later in zip(expected_pre_consent, expected_pre_consent[1:]):
        assert names.index(earlier) < names.index(later), (earlier, later, names)
    assert "generation_requested" not in names
    assert "generation_invoked" not in names
    assert "external_providers_invoked" not in names
    sufficiency = next(e for e in events if e["event"] == "sufficiency_evaluated")
    assert sufficiency["sufficient"] is False

    # Step 2: choose Yes.
    _click(app, yes_key)

    calls = app.session_state["calls_a"]
    assert [call["kind"] for call in calls] == ["provider_search", "generation"]
    provider_search, generation = calls
    assert provider_search["question"] == QUESTION
    assert generation["question"] == QUESTION
    # One-pass provider loading inside generation is never used; synthesis gets
    # the cached external evidence produced and rendered in the earlier phase.
    assert generation["use_external_search"] is False
    assert generation["external_evidence_count"] == 2
    assert generation["external_records_message_present"] is True

    conversation = _conversation(app)
    records_messages = [
        m for m in conversation["messages"] if m.get("external_records")
    ]
    assert len(records_messages) == 1
    records_message = records_messages[0]
    assert records_message["sources_expanded"] is True
    assert records_message["request_id"] == _request_id(QUESTION)
    assert len(records_message["sources"]) == 2
    external_sources = [
        s
        for m in conversation["messages"]
        for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert len(external_sources) == 4, "records message + answer carry the 2 records"
    by_provider = {s.get("provider"): s for s in records_message["sources"]}
    assert set(by_provider) == {"openalex", "crossref"}
    assert by_provider["openalex"]["availability"] == "abstract"
    assert by_provider["crossref"]["availability"] == "metadata_only"
    assert by_provider["openalex"].get("url")
    assert by_provider["crossref"].get("url")

    rendered = _rendered(app)
    assert "Retrieved 2 external scholarly records" in rendered
    assert "External source · OpenAlex" in rendered
    assert "External source · Crossref" in rendered
    assert "Abstract only" in rendered
    assert "Metadata only" in rendered
    assert "Climate and public health: a review" in rendered
    assert "Answer for " + QUESTION in rendered

    # Trace ordering: providers -> records persisted -> records rendered ->
    # generation requested -> answer persisted.
    events, names = _events(tmp_path, QUESTION)
    order = [
        "consent_decision",
        "external_phase_started",
        "external_providers_invoked",
        "external_provider_search_completed",
        "external_results_persisted",
        "external_results_rendered",
        "generation_requested",
        "answer_persisted",
    ]
    positions = [names.index(item) for item in order]
    assert positions == sorted(positions), names
    decision = next(e for e in events if e["event"] == "consent_decision")
    assert decision["granted"] is True
    assert names.count("external_providers_invoked") == 1
    assert names.count("external_results_rendered") == 1
    assert names.count("generation_requested") == 1


# ---------------------------------------------------------------------------
# Test B -- insufficient local evidence, user chooses No
# ---------------------------------------------------------------------------
def test_b_insufficient_evidence_no_has_zero_provider_calls_and_one_limitation(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RESEARCH_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    settings = ExternalSearchSettings(
        enabled=True, providers=("openalex", "crossref", "europepmc")
    )
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    app = AppTest.from_string(
        _make_app_script("calls_b", fail_generations=0), default_timeout=30
    ).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    no_key = f"assistant_external_no_{conversation_id}"

    _submit(app, QUESTION)
    assert app.session_state["calls_b"] == []

    _click(app, no_key)

    calls = app.session_state["calls_b"]
    assert [call["kind"] for call in calls] == ["generation"]
    assert calls[0]["use_external_search"] is False
    assert calls[0]["external_evidence_count"] == 0
    assert all(call["kind"] != "provider_search" for call in calls)

    conversation = _conversation(app)
    assistant_messages = [
        m for m in conversation["messages"] if m.get("role") == "assistant"
    ]
    external_sources = [
        s for m in assistant_messages for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert external_sources == [], "no external result cards"
    limitation_messages = [m for m in assistant_messages if m.get("limitations")]
    assert len(limitation_messages) == 1
    assert "limited to the local research library" in limitation_messages[0]["limitations"]

    rendered = _rendered(app)
    assert "External source ·" not in rendered
    assert "limited to the local research library" in rendered

    events, names = _events(tmp_path, QUESTION)
    decision = next(e for e in events if e["event"] == "consent_decision")
    assert decision["granted"] is False
    assert "external_providers_invoked" not in names
    assert "external_phase_started" not in names
    assert "external_results_rendered" not in names
    assert names.index("consent_decision") < names.index("generation_requested")
    generation = next(e for e in events if e["event"] == "generation_requested")
    assert generation["phase"] == "local_only"
    assert generation["external_evidence_count"] == 0
    assert names.count("answer_persisted") == 1


# ---------------------------------------------------------------------------
# Test C -- providers return records but synthesis fails, then retry succeeds
# ---------------------------------------------------------------------------
def test_c_external_records_survive_synthesis_failure_and_retry_reuses_cache(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RESEARCH_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    app = AppTest.from_string(
        _make_app_script("calls_c", fail_generations=1), default_timeout=30
    ).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, QUESTION)
    _click(app, yes_key)

    calls = app.session_state["calls_c"]
    assert [call["kind"] for call in calls] == ["provider_search", "generation"]
    assert calls[1]["external_records_message_present"] is True
    assert calls[1]["external_evidence_count"] == 2

    conversation = _conversation(app)
    records_messages = [
        m for m in conversation["messages"] if m.get("external_records")
    ]
    assert len(records_messages) == 1
    assert len(records_messages[0]["sources"]) == 2
    assert records_messages[0]["sources_expanded"] is True
    failed_messages = [
        m for m in conversation["messages"] if m.get("synthesis_failed")
    ]
    assert len(failed_messages) == 1
    assert failed_messages[0]["request_id"] == _request_id(QUESTION)

    rendered = _rendered(app)
    # Records remain displayed; the failure is communicated, not hidden.
    assert "External source · OpenAlex" in rendered
    assert "External source · Crossref" in rendered
    assert "Synthesis issue:" in rendered
    assert "The model returned an empty answer" in rendered
    retry_button = next(
        button for button in app.button if button.key.startswith("retry_synthesis_")
    )
    assert retry_button

    events, names = _events(tmp_path, QUESTION)
    assert names.index("external_results_rendered") < names.index("generation_requested")
    assert names.index("generation_requested") < names.index("synthesis_failed")
    assert names.count("external_providers_invoked") == 1

    # Retry synthesis: no repeat provider search, cache reused, succeeds this time.
    retry_button.click().run()
    assert not app.exception

    calls = app.session_state["calls_c"]
    assert [call["kind"] for call in calls] == [
        "provider_search",
        "generation",
        "generation",
    ]
    retry_call = calls[2]
    assert retry_call["use_external_search"] is False
    assert retry_call["external_evidence_count"] == 2
    assert retry_call["external_records_message_present"] is True

    conversation = _conversation(app)
    assert len([m for m in conversation["messages"] if m.get("external_records")]) == 1
    assert any(
        "Answer for " + QUESTION in str(m.get("content") or "")
        for m in conversation["messages"]
    )
    rendered = _rendered(app)
    assert "Answer for " + QUESTION in rendered
    assert "External source · OpenAlex" in rendered
    assert not any(
        button.key.startswith("retry_synthesis_") for button in app.button
    )

    events, names = _events(tmp_path, QUESTION)
    assert names.count("external_providers_invoked") == 1
    assert names.index("retry_synthesis_requested") < names.index("answer_persisted")
    assert names.count("answer_persisted") == 1
    retry_generation = [
        e
        for e in events
        if e["event"] == "generation_requested" and e.get("phase") == "retry_synthesis"
    ]
    assert len(retry_generation) == 1
    assert retry_generation[0]["provider_search_repeated"] is False


# ---------------------------------------------------------------------------
# Test D -- multiple Streamlit reruns (no duplicates / repeated searches)
# ---------------------------------------------------------------------------
def test_d_no_duplicates_across_reruns(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    app = AppTest.from_string(
        _make_app_script("calls_d", fail_generations=0), default_timeout=30
    ).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, QUESTION)
    app.run()
    app.run()

    rendered = _rendered(app)
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    conversation = _conversation(app)
    assert len([m for m in conversation["messages"] if m.get("info_notice")]) == 1
    assert app.session_state["calls_d"] == []

    _click(app, yes_key)
    app.run()
    app.run()

    calls = app.session_state["calls_d"]
    assert sum(1 for c in calls if c["kind"] == "provider_search") == 1
    assert sum(1 for c in calls if c["kind"] == "generation") == 1
    conversation = _conversation(app)
    assert len([m for m in conversation["messages"] if m.get("external_records")]) == 1
    assert len(
        [
            m
            for m in conversation["messages"]
            if not m.get("info_notice")
            and not m.get("external_records")
            and "Answer for " in str(m.get("content") or "")
        ]
    ) == 1

    events, names = _events(tmp_path, QUESTION)
    for event_name in (
        "question_submitted",
        "insufficient_message_displayed",
        "consent_prompt_displayed",
        "consent_decision",
        "external_providers_invoked",
        "external_results_persisted",
        "external_results_rendered",
        "generation_requested",
        "answer_persisted",
    ):
        assert names.count(event_name) == 1, (event_name, names)


# ---------------------------------------------------------------------------
# Test E -- new question after a previous Yes (consent not reused)
# ---------------------------------------------------------------------------
def test_e_new_question_after_yes_requires_fresh_consent(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    app = AppTest.from_string(
        _make_app_script("calls_e", fail_generations=0), default_timeout=30
    ).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, "First climate question?")
    _click(app, yes_key)
    calls_after_first = list(app.session_state["calls_e"])
    assert [c["kind"] for c in calls_after_first] == ["provider_search", "generation"]

    # New insufficient question: previous Yes must NOT be reused.
    _submit(app, "Second climate question?")
    rendered = _rendered(app)
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    assert len(app.session_state["calls_e"]) == len(calls_after_first)
    _, names_second = _events(tmp_path, "Second climate question?")
    assert "consent_decision" not in names_second
    assert "generation_requested" not in names_second
    assert "external_providers_invoked" not in names_second

    _click(app, yes_key)
    calls = app.session_state["calls_e"]
    assert [c["kind"] for c in calls] == [
        "provider_search",
        "generation",
        "provider_search",
        "generation",
    ]
    assert calls[2]["question"] == "Second climate question?"
    assert calls[3]["question"] == "Second climate question?"
    assert calls[3]["external_evidence_count"] == 2
    _, names_second = _events(tmp_path, "Second climate question?")
    assert names_second.index("external_results_rendered") < names_second.index(
        "generation_requested"
    )
