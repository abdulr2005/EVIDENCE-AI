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


def test_research_assistant_external_scope_is_opt_in_and_renders_sources(monkeypatch):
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
captured = {}

def mock_stream(agent, question, history=None, intent="research", use_external_search=False):
    captured["use_external_search"] = use_external_search
    def event_gen():
        yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}
        yield {"type": "token", "text": "Local answer [S1]."}
        yield {"type": "final", "result": {
            "final_report": "Local answer [S1].",
            "sources": [
                {
                    "doc_id": "P1", "title": "Study one", "publication_year": 2024,
                    "section": "Results", "chunk_id": "P1_results_1",
                    "excerpt": "A result passage.", "origin": "local_library",
                    "availability": "full_text"
                },
                {
                    "doc_id": "openalex:W9", "title": "External <script>alert(1)</script> paper",
                    "publication_year": 2025, "chunk_id": "openalex:W9:abstract",
                    "section": "External abstract", "excerpt": "External abstract.",
                    "doi": "10.1000/ext", "url": "https://example.org/ext",
                    "origin": "external_provider", "availability": "abstract",
                    "provider": "OpenAlex", "providers": ["OpenAlex"],
                    "retrieved_at": "2026-01-01T00:00:00+00:00"
                }
            ]
        }}
    return event_gen()

agent_service.run_research_query_stream = mock_stream
st.session_state.setdefault("current_page", "research_assistant")
assistant.render_research_assistant()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    conversation_id = app.session_state["active_workspace_conversation"]
    checkbox = next(
        item
        for item in app.checkbox
        if item.key == f"assistant_include_external_{conversation_id}"
    )
    assert checkbox.value is False
    rendered = "\n".join(item.value for item in app.markdown)
    assert "External metadata" not in rendered

    checkbox.set_value(True).run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert "External metadata · OpenAlex, Crossref" in rendered

    app.chat_input[0].set_value("What does climate evidence show?").run()
    assert not app.exception
    conversation = next(
        item
        for item in app.session_state["workspace_conversations"]
        if item["id"] == conversation_id
    )
    assert conversation["include_external"] is True
    messages = conversation["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    external_sources = [
        source
        for source in messages[1]["sources"]
        if source.get("origin") == "external_provider"
    ]
    assert external_sources and external_sources[0]["availability"] == "abstract"
    assert messages[1]["structured"]["sources"][1]["origin"] == "external_provider"

    rendered = "\n".join(item.value for item in app.markdown)
    assert "External source · OpenAlex" in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert" not in rendered
    assert "Abstract only" in rendered
