"""End-to-end regression tests for the Research Assistant local-first hotfix.

These tests drive the Research Assistant page through Streamlit's AppTest
harness and mock the retrieval / generation boundaries so no real provider or
OpenRouter call is made. They cover the required end-to-end scenarios:

Test A -- insufficient local evidence, user chooses Yes
Test B -- insufficient local evidence, user chooses No
Test C -- providers return records but OpenRouter fails (empty generation)
Test D -- multiple Streamlit reruns (no duplicates / repeated searches)
Test E -- new question after a previous Yes (consent not reused)
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app.services.scholarly_search as scholarly_search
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


def _make_app_script(mock_calls_name="mock_calls", fail_synthesis=False):
    """Build an AppTest script with all mock data inlined into its namespace.

    When ``fail_synthesis`` is true, the mocked stream returns the retrieved
    external sources but then reports a generation error (OpenRouter failure),
    so synthesis fails while external records remain available.
    """
    parts = [
        'import streamlit as st\n',
        'import app.ui.components.components as components\n',
        'import app.ui.pages.research_assistant as assistant\n',
        'import app.services.agent as agent_service\n',
        '\n',
        'components.render_sidebar_status = lambda: None\n',
        'assistant.is_api_configured = lambda: True\n',
        'agent_service.get_agent = lambda: "mock-graph"\n',
        'st.session_state.setdefault(%r, [])\n' % (mock_calls_name,),
        'WEAK_HIT = %r\n' % (WEAK_HIT,),
        'LOCAL_SOURCE = %r\n' % (LOCAL_SOURCE,),
        'EXTERNAL_SOURCES = %r\n' % (EXTERNAL_SOURCES,),
        '\n',
        'def mock_probe(question):\n',
        '    return [WEAK_HIT]\n',
        '\n',
        'assistant.retrieve_library_context = mock_probe\n',
        '\n',
        'def mock_stream(agent, question, history=None, intent="research", use_external_search=False, **kwargs):\n',
        '    st.session_state[%r].append(\n' % (mock_calls_name,),
        '        {"question": question, "use_external_search": bool(use_external_search),\n',
        '         "external_evidence": bool(kwargs.get("external_evidence"))}\n',
        '    )\n',
        '    def event_gen():\n',
        '        yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}\n',
        '        if use_external_search:\n',
        '            yield {"type": "external_sources", "stage": "external_search",\n',
        '                   "sources": EXTERNAL_SOURCES,\n',
        '                   "message": str(len(EXTERNAL_SOURCES)) + " external record(s) retrieved."}\n',
    ]
    if fail_synthesis:
        parts += [
            '        # OpenRouter fails / returns nothing; external records already retrieved.\n',
            '        yield {"type": "error", "stage": "generate", "message": "The model returned an empty response."}\n',
        ]
    else:
        parts += [
            '        yield {"type": "token", "text": "Answer for " + question}\n',
            '        sources = [dict(LOCAL_SOURCE, origin="local_library")]\n',
            '        if use_external_search:\n',
            '            sources = sources + EXTERNAL_SOURCES\n',
            '        yield {"type": "final", "result": {\n',
            '            "final_report": "Answer for " + question, "sources": sources\n',
            '        }}\n',
        ]
    parts += [
        '    return event_gen()\n',
        '\n',
        'agent_service.run_research_query_stream = mock_stream\n',
        'st.session_state.setdefault("current_page", "research_assistant")\n',
        'assistant.render_research_assistant()\n',
    ]
    return "".join(parts)


def _conversation(app):
    cid = app.session_state["active_workspace_conversation"]
    return next(item for item in app.session_state["workspace_conversations"] if item["id"] == cid)


def _rendered(app):
    return "\n".join(item.value for item in app.markdown)


def _submit(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


# ---------------------------------------------------------------------------
# Test A -- insufficient local evidence, user chooses Yes
# ---------------------------------------------------------------------------
def test_a_insufficient_evidence_yes_external_search_and_synthesis(monkeypatch):
    settings = ExternalSearchSettings(
        enabled=True, providers=("openalex", "crossref", "europepmc")
    )
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    script = _make_app_script()
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception

    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"
    no_key = f"assistant_external_no_{conversation_id}"

    # Step 1: submit a question with insufficient local evidence.
    _submit(app, "What does climate evidence show?")
    rendered = _rendered(app)

    # Exactly one insufficient-evidence message + exactly one consent prompt,
    # and NO generation before consent.
    assert "Insufficient local evidence" in rendered
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    assert any(button.key == yes_key for button in app.button)
    assert any(button.key == no_key for button in app.button)
    assert app.session_state["mock_calls"] == [], "no generation before consent"

    conversation = _conversation(app)
    offers = [m for m in conversation["messages"] if m.get("info_notice")]
    assert len(offers) == 1, "exactly one insufficient-evidence assistant message"

    # Step 2: choose Yes.
    next(button for button in app.button if button.key == yes_key).click().run()
    assert not app.exception

    # Provider search was invoked (use_external_search=True).
    external_calls = [c for c in app.session_state["mock_calls"] if c["use_external_search"]]
    assert len(external_calls) == 1, "external provider search executed once"
    assert external_calls[0]["external_evidence"] is False

    conversation = _conversation(app)
    assistant_messages = [m for m in conversation["messages"] if m.get("role") == "assistant"]
    external_sources = [
        s for m in assistant_messages for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert len(external_sources) == 2, "both external records retained"
    providers = {s.get("provider") for s in external_sources}
    assert providers == {"openalex", "crossref"}, "provider attribution preserved"
    # Abstract vs metadata-only distinction.
    by_provider = {s.get("provider"): s for s in external_sources}
    assert by_provider["openalex"]["availability"] == "abstract"
    assert by_provider["crossref"]["availability"] == "metadata_only"
    # Links present where available.
    assert by_provider["openalex"].get("url")
    assert by_provider["crossref"].get("url")

    rendered = _rendered(app)
    assert "External source · OpenAlex" in rendered
    assert "External source · Crossref" in rendered
    assert "Abstract only" in rendered
    assert "Metadata only" in rendered
    assert "Climate and public health: a review" in rendered

    # Synthesis used the external material (mock final answer present).
    assert "Answer for What does climate evidence show?" in rendered


# ---------------------------------------------------------------------------
# Test B -- insufficient local evidence, user chooses No
# ---------------------------------------------------------------------------
def test_b_insufficient_evidence_no_stays_local(monkeypatch):
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref", "europepmc"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    calls = []
    script = _make_app_script("calls_b")
    # Replace the global mock_calls reference used by the generated script.
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    no_key = f"assistant_external_no_{conversation_id}"

    _submit(app, "What does climate evidence show?")
    rendered = _rendered(app)
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    assert app.session_state["calls_b"] == [], "no generation before consent"

    # Choose No.
    next(button for button in app.button if button.key == no_key).click().run()
    assert not app.exception

    # No external provider call.
    assert all(not c["use_external_search"] for c in app.session_state["calls_b"])

    conversation = _conversation(app)
    assistant_messages = [m for m in conversation["messages"] if m.get("role") == "assistant"]
    external_sources = [
        s for m in assistant_messages for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert external_sources == [], "no external result cards"

    rendered = _rendered(app)
    assert "External source ·" not in rendered
    assert "limited to the local research library" in rendered or "limitation" in rendered.lower()


# ---------------------------------------------------------------------------
# Test C -- providers return records but OpenRouter fails
# ---------------------------------------------------------------------------
def test_c_external_records_survive_synthesis_failure(monkeypatch):
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    calls = []

    def failing_stream(agent, question, history=None, intent="research", use_external_search=False, **kwargs):
        calls.append({"use_external_search": bool(use_external_search), "external_evidence": bool(kwargs.get("external_evidence"))})
        def event_gen():
            yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}
            if use_external_search:
                yield {"type": "external_sources", "stage": "external_search",
                       "sources": EXTERNAL_SOURCES, "message": "records retrieved"}
            # OpenRouter fails / returns nothing.
            yield {"type": "error", "stage": "generate", "message": "The model returned an empty response."}
        return event_gen()

    import app.services.agent as agent_service
    monkeypatch.setattr(agent_service, "run_research_query_stream", failing_stream)

    script = _make_app_script("calls_c", fail_synthesis=True)
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, "What does climate evidence show?")
    next(button for button in app.button if button.key == yes_key).click().run()
    assert not app.exception

    # External providers were invoked once.
    assert sum(1 for c in app.session_state["calls_c"] if c["use_external_search"]) == 1

    conversation = _conversation(app)
    assistant_messages = [m for m in conversation["messages"] if m.get("role") == "assistant"]
    external_sources = [
        s for m in assistant_messages for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert len(external_sources) == 2, "external records remain visible despite synthesis failure"
    # Failure communicated clearly.
    rendered = _rendered(app)
    assert "Synthesis issue:" in rendered or "couldn't complete" in rendered.lower()
    assert "External source · OpenAlex" in rendered
    # Retry synthesis button present.
    assert any(button.key.startswith("retry_synthesis_") for button in app.button)

    # Retry synthesis without repeating provider searches.
    next(button for button in app.button if button.key.startswith("retry_synthesis_")).click().run()
    assert not app.exception
    # Retry used cached external evidence (use_external_search=False), not a new provider search.
    retry_calls = [c for c in app.session_state["calls_c"] if not c["use_external_search"] and c["external_evidence"]]
    assert len(retry_calls) == 1, "retry reused cached external results without re-searching"
    # No additional provider search after retry.
    assert sum(1 for c in app.session_state["calls_c"] if c["use_external_search"]) == 1


# ---------------------------------------------------------------------------
# Test D -- multiple Streamlit reruns (no duplicates / repeated searches)
# ---------------------------------------------------------------------------
def test_d_no_duplicates_across_reruns(monkeypatch):
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    calls = []
    script = _make_app_script("calls_d")
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, "What does climate evidence show?")
    # Force additional pure reruns while the consent offer is pending.
    app.run()
    app.run()

    rendered = _rendered(app)
    # Exactly one consent prompt despite reruns.
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    # Exactly one insufficient-evidence message.
    conversation = _conversation(app)
    offers = [m for m in conversation["messages"] if m.get("info_notice")]
    assert len(offers) == 1
    # No generation while offer is pending.
    assert app.session_state["calls_d"] == []

    # Choose Yes.
    next(button for button in app.button if button.key == yes_key).click().run()
    assert not app.exception
    app.run()  # another rerun after processing

    rendered = _rendered(app)
    # No duplicated external-provider call.
    assert sum(1 for c in app.session_state["calls_d"] if c["use_external_search"]) == 1


# ---------------------------------------------------------------------------
# Test E -- new question after a previous Yes (consent not reused)
# ---------------------------------------------------------------------------
def test_e_new_question_after_yes_requires_fresh_consent(monkeypatch):
    settings = ExternalSearchSettings(enabled=True, providers=("openalex", "crossref"))
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    calls = []
    script = _make_app_script("calls_e")
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{conversation_id}"

    _submit(app, "First climate question?")
    next(button for button in app.button if button.key == yes_key).click().run()
    assert not app.exception

    # Previous consent must NOT be reused: a new insufficient question asks again.
    before_second = len(app.session_state["calls_e"])
    _submit(app, "Second climate question?")
    rendered = _rendered(app)
    assert rendered.count("Would you like me to search external scholarly sources?") == 1
    # Fresh local search: submitting the second question adds no provider search;
    # a provider-capable call happens only after a new Yes.
    assert len(app.session_state["calls_e"]) == before_second

    # The new Yes applies only to the new question: one external search per
    # approved question, and the second one targets the new question.
    yes_key2 = f"assistant_external_yes_{conversation_id}"
    next(button for button in app.button if button.key == yes_key2).click().run()
    assert not app.exception
    external_calls = [c for c in app.session_state["calls_e"] if c["use_external_search"]]
    assert len(external_calls) == 2
    assert any("Second climate question" in c["question"] for c in external_calls)
