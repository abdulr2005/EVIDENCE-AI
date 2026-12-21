"""Streamlit AppTest coverage for external research consent UI and assistant scope."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

import app.services.scholarly_search as scholarly_search
from app.services.scholarly_search import ExternalSearchSettings


EXTERNAL_RESULTS = {
    "enabled": True,
    "providers": ["OpenAlex", "Crossref"],
    "queries": ["climate health"],
    "cached": False,
    "errors": ["Europe PMC: timeout"],
    "sources": [
        {
            "title": "External <script>alert(1)</script> study",
            "authors": ["Ada Lovelace"],
            "year": 2024,
            "venue": "Journal X",
            "doi": "10.1000/ext",
            "url": "https://example.org/ext",
            "excerpt": "Abstract text.",
            "origin": "external_provider",
            "availability": "abstract",
            "provider": "openalex",
            "providers": ["openalex"],
            "provider_ids": {"openalex": "W1"},
            "retrieved_at": "2026-01-01T00:00:00+00:00",
        }
    ],
}


def test_external_research_page_disabled_state_does_not_query(monkeypatch):
    monkeypatch.setattr(scholarly_search, "load_runtime_config", lambda: None)
    for name in (
        "EXTERNAL_SEARCH_ENABLED",
        "EXTERNAL_SEARCH_PROVIDERS",
    ):
        monkeypatch.delenv(name, raising=False)
    script = r'''
from app.ui.pages.external_research import render_external_research

render_external_research()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    rendered = "\n".join(item.value for item in list(app.markdown) + list(app.caption))
    assert "External search is disabled" in rendered
    assert "EXTERNAL_SEARCH_ENABLED=true" in rendered
    assert not any(button.key == "external_search_button" for button in app.button)


def test_external_research_page_requires_consent_and_renders_safe_cards(monkeypatch):
    import app.ui.pages.external_research as page

    settings = ExternalSearchSettings(
        enabled=True,
        providers=("openalex", "crossref", "europepmc"),
        max_results=3,
    )
    calls = []

    def fake_search(query, **kwargs):
        calls.append((query, kwargs))
        return EXTERNAL_RESULTS

    monkeypatch.setattr(page, "load_external_search_settings", lambda: settings)
    monkeypatch.setattr(page, "search_external_sources", fake_search)

    script = r'''
from app.ui.pages.external_research import render_external_research

render_external_research()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert calls == []
    button = next(item for item in app.button if item.key == "external_search_button")
    assert button.disabled is True

    text_input = next(item for item in app.text_input if item.key == "external_query_input")
    text_input.set_value("climate health").run()
    button = next(item for item in app.button if item.key == "external_search_button")
    assert button.disabled is True  # consent still unchecked

    consent = next(item for item in app.checkbox if item.key == "external_consent")
    consent.set_value(True).run()
    button = next(item for item in app.button if item.key == "external_search_button")
    assert button.disabled is False

    button.click().run()
    assert not app.exception
    assert len(calls) == 1
    assert calls[0][0] == "climate health"
    assert calls[0][1]["providers"] == ["openalex", "crossref", "europepmc"]

    rendered = "\n".join(item.value for item in app.markdown)
    assert "External &lt;script&gt;alert(1)&lt;/script&gt; study" in rendered
    assert "<script>alert" not in rendered
    assert "External source · OpenAlex" in rendered
    assert "Abstract only" in rendered
    assert "Some providers did not respond" in rendered


def test_research_assistant_external_consent_is_contextual_and_never_remembered(monkeypatch):
    settings = ExternalSearchSettings(
        enabled=True,
        providers=("openalex", "crossref"),
    )
    monkeypatch.setattr(scholarly_search, "load_external_search_settings", lambda: settings)

    script = r'''
import streamlit as st
import app.ui.components.components as components
import app.ui.pages.research_assistant as assistant
import app.services.agent as agent_service

components.render_sidebar_status = lambda: None
assistant.is_api_configured = lambda: True
agent_service.get_agent = lambda: "mock-graph"
st.session_state.setdefault("mock_calls", [])

EXTERNAL_RESULTS = {
    "enabled": True,
    "providers": ["OpenAlex"],
    "queries": ["external"],
    "cached": False,
    "errors": [],
    "sources": [{
        "title": "External <script>alert(1)</script> paper",
        "authors": ["Researcher"],
        "year": 2025,
        "venue": "Journal X",
        "doi": "10.1000/ext",
        "url": "https://example.org/ext",
        "excerpt": "External abstract.",
        "origin": "external_provider",
        "availability": "abstract",
        "provider": "openalex",
        "providers": ["openalex"],
        "provider_ids": {"openalex": "W9"},
        "retrieved_at": "2026-01-01T00:00:00+00:00"
    }],
}

import app.services.scholarly_search as scholarly_search
def mock_external_search(question, **kwargs):
    st.session_state["mock_calls"].append(
        {"kind": "provider_search", "question": question}
    )
    return dict(EXTERNAL_RESULTS)

scholarly_search.search_external_sources = mock_external_search

def mock_probe(question):
    # The local library only has a weak, loosely related passage.
    return [
        {
            "doc_id": "L1", "chunk_id": "l1", "title": "Weak local match",
            "section": "Results", "text": "A loosely related local passage.",
            "similarity_score": 0.21,
        }
    ]

assistant.retrieve_library_context = mock_probe

def mock_stream(agent, question, history=None, intent="research", use_external_search=False, **kwargs):
    external_evidence = list(kwargs.get("external_evidence") or [])
    st.session_state["mock_calls"].append(
        {"kind": "generation", "question": question,
         "use_external_search": use_external_search,
         "external_evidence_count": len(external_evidence)}
    )
    def event_gen():
        yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}
        yield {"type": "token", "text": "Answer for " + question}
        sources = [
            {
                "doc_id": "P1", "title": "Study one", "publication_year": 2024,
                "section": "Results", "chunk_id": "P1_results_1",
                "excerpt": "A result passage.", "origin": "local_library",
                "availability": "full_text"
            }
        ]
        sources.extend(dict(item) for item in external_evidence)
        yield {"type": "final", "result": {
            "final_report": "Answer for " + question, "sources": sources
        }}
    return event_gen()

agent_service.run_research_query_stream = mock_stream
st.session_state.setdefault("current_page", "research_assistant")
assistant.render_research_assistant()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]

    # Question 1: local evidence is insufficient, so the assistant explains and
    # offers a per-question choice without invoking any provider or generation.
    app.chat_input[0].set_value("What does climate evidence show?").run()
    assert not app.exception
    assert app.session_state["mock_calls"] == []
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Would you like me to search external scholarly sources?" in rendered
    yes_key = f"assistant_external_yes_{conversation_id}"
    no_key = f"assistant_external_no_{conversation_id}"
    assert any(button.key == yes_key for button in app.button)
    assert any(button.key == no_key for button in app.button)

    # Choosing "No" continues local-only, communicates the limitation, and does
    # not contact external providers.
    next(button for button in app.button if button.key == no_key).click().run()
    assert not app.exception
    assert [
        call["use_external_search"] for call in app.session_state["mock_calls"]
    ] == [False]
    conversation = next(
        item
        for item in app.session_state["workspace_conversations"]
        if item["id"] == conversation_id
    )
    assert conversation["messages"][-1]["limitations"]
    assert conversation["messages"][-1]["sources"][0]["origin"] == "local_library"

    # A new question must ask again: a previous "No" never persists.
    app.chat_input[0].set_value("A second climate question?").run()
    assert not app.exception
    assert len(app.session_state["mock_calls"]) == 1
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Would you like me to search external scholarly sources?" in rendered

    # Approving external search applies only to this question.
    next(button for button in app.button if button.key == yes_key).click().run()
    assert not app.exception
    calls = app.session_state["mock_calls"]
    assert [call["kind"] for call in calls] == [
        "generation",
        "provider_search",
        "generation",
    ]
    assert calls[1]["question"] == "A second climate question?"
    assert calls[2]["use_external_search"] is False
    assert calls[2]["external_evidence_count"] == 1
    conversation = next(
        item
        for item in app.session_state["workspace_conversations"]
        if item["id"] == conversation_id
    )
    external_sources = [
        source
        for source in conversation["messages"][-1]["sources"]
        if source.get("origin") == "external_provider"
    ]
    assert external_sources and external_sources[0]["availability"] == "abstract"
    rendered = "\n".join(item.value for item in app.markdown)
    assert "External source · OpenAlex" in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert" not in rendered
    assert "Abstract only" in rendered

    # A later question still requires its own consent: no silent external run.
    app.chat_input[0].set_value("A third climate question?").run()
    assert not app.exception
    assert len(app.session_state["mock_calls"]) == 3
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Would you like me to search external scholarly sources?" in rendered

