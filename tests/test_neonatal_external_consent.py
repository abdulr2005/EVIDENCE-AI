"""Regression tests for the neonatal federated continual learning consent bug.

The exact question that failed manual acceptance returned a local-only answer
with no external-search consent prompt because the sufficiency gate looked only
at the top semantic similarity (0.54) and ignored that the retrieved passages
covered none of the requested dimensions (federated / continual learning,
privacy, personalization, ...).

These tests drive the Research Assistant page through Streamlit's AppTest
harness with the provider/generation boundaries mocked. The real sufficiency
gate (``assess_local_evidence_sufficiency``) runs, so the coverage logic itself
is exercised end to end.
"""

from __future__ import annotations

import hashlib

from streamlit.testing.v1 import AppTest

import app.services.scholarly_search as scholarly_search
from app.services.scholarly_search import ExternalSearchSettings

NEONATAL_QUESTION = (
    "What are the latest research advances in federated continual learning for "
    "neonatal seizure detection using amplitude-integrated EEG across multiple "
    "neonatal intensive care units? Analyze approaches to handling "
    "hospital-specific data distribution shifts, limited labeled samples, "
    "privacy constraints, and model personalization. Identify experimental "
    "evidence and unresolved research gaps."
)

# Tangential local passages: semantically close (high similarity) but they cover
# none of the requested federated/continual/privacy/personalization dimensions.
TANGENTIAL_HITS = [
    {
        "doc_id": "L1",
        "chunk_id": "l1",
        "title": "Clinical implementation of a neonatal seizure detection algorithm",
        "section": "Results",
        "text": (
            "There are two key directions in automated neonatal seizure detection. "
            "Neonatal seizures are the most common neurological emergency in the "
            "neonate and are detected with amplitude-integrated EEG monitoring in "
            "the neonatal intensive care unit. Conventional EEG is also used for "
            "detection of neonatal seizures."
        ),
        "similarity_score": 0.5448,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "L2",
        "chunk_id": "l2",
        "title": "Neonatal encephalopathy: case definition and guidelines",
        "section": "Methods",
        "text": (
            "It has lesser spatial resolution and is less sensitive for the "
            "detection of neonatal seizures compared to long term monitoring by "
            "conventional EEG. Data collection guidelines for neonatal "
            "encephalopathy are described."
        ),
        "similarity_score": 0.5093,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "L3",
        "chunk_id": "l3",
        "title": "Novel surface features for automated detection of focal cortical dysplasias",
        "section": "Results",
        "text": (
            "This represents a potentially significant advance in the treatment of "
            "paediatric epilepsy and the detection of cortical structure changes."
        ),
        "similarity_score": 0.4746,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "L4",
        "chunk_id": "l4",
        "title": "Efficient multi-scale 3D CNN for accurate brain lesion segmentation",
        "section": "Results",
        "text": (
            "Significant improvement is achieved by the structural regularisation "
            "offered by the CRF, although it could be partially accounted for by "
            "overfitting the training data."
        ),
        "similarity_score": 0.4557,
        "origin": "local_library",
        "availability": "full_text",
    },
]

# A multi-part question that IS fully covered by the local passage below.
SUPPORTED_QUESTION = (
    "How are neonatal seizures detected using amplitude integrated EEG in "
    "neonatal intensive care units?"
)
SUPPORTED_HITS = [
    {
        "doc_id": "S1",
        "chunk_id": "s1",
        "title": "Detecting neonatal seizures with amplitude integrated EEG",
        "section": "Results",
        "text": (
            "Neonatal seizures are detected using amplitude integrated EEG in "
            "neonatal intensive care units, and detection accuracy is reported "
            "across multiple centres."
        ),
        "similarity_score": 0.86,
        "origin": "local_library",
        "availability": "full_text",
    }
]

EXTERNAL_RECORDS = [
    {
        "title": "Federated continual learning for neonatal seizure detection",
        "authors": ["Ada Lovelace", "Alan Turing"],
        "year": 2025,
        "venue": "Journal of Clinical Neurophysiology",
        "doi": "10.1000/fcl.neonatal",
        "url": "https://doi.org/10.1000/fcl.neonatal",
        "excerpt": "Federated continual learning across NICUs with privacy constraints.",
        "origin": "external_provider",
        "availability": "abstract",
        "provider": "openalex",
        "providers": ["openalex"],
        "provider_ids": {"openalex": "W1"},
        "retrieved_at": "2026-01-01T00:00:00+00:00",
    },
    {
        "title": "Privacy-preserving personalization across hospital sites",
        "authors": ["Grace Hopper"],
        "year": 2024,
        "venue": "Medical AI",
        "doi": "10.1000/privacy.personalization",
        "url": "https://doi.org/10.1000/privacy.personalization",
        "excerpt": "Personalization under hospital-specific distribution shift.",
        "origin": "external_provider",
        "availability": "metadata_only",
        "provider": "crossref",
        "providers": ["crossref"],
        "provider_ids": {},
        "retrieved_at": "2026-01-01T00:00:00+00:00",
    },
]

QUESTION = NEONATAL_QUESTION


def _request_id(question: str) -> str:
    return hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]


def _make_app_script(mock_calls_name: str, *, hits: list[dict], supported: bool) -> str:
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
        "LOCAL_HITS = %r\n" % (hits,),
        "EXTERNAL_SOURCES = %r\n" % (EXTERNAL_RECORDS,),
        "SUPPORTED = %r\n" % (supported,),
        "\n",
        "assistant.retrieve_library_context = lambda question: [dict(h) for h in LOCAL_HITS]\n",
        "\n",
        "def mock_external_search(question, **kwargs):\n",
        "    st.session_state[%r].append({'kind': 'provider_search', 'question': question})\n" % (mock_calls_name,),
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
        "         if item.get('id') == active_id), {},\n",
        "    )\n",
        "    records_before = any(\n",
        "        message.get('external_records') and message.get('sources')\n",
        "        for message in conversation.get('messages', [])\n",
        "    )\n",
        "    external_evidence = [dict(i) for i in (kwargs.get('external_evidence') or [])]\n",
        "    st.session_state[%r].append({\n" % (mock_calls_name,),
        "        'kind': 'generation',\n",
        "        'question': question,\n",
        "        'use_external_search': bool(use_external_search),\n",
        "        'external_evidence_count': len(external_evidence),\n",
        "        'external_records_message_present': records_before,\n",
        "    })\n",
        "    def event_gen():\n",
        "        yield {'type': 'status', 'stage': 'retrieve', 'message': 'Retrieving passages...'}\n",
        "        yield {'type': 'token', 'text': 'Answer for ' + question}\n",
        "        sources = [dict(h) for h in LOCAL_HITS] + external_evidence\n",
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
        item for item in app.session_state["workspace_conversations"] if item["id"] == cid
    )


def _rendered(app):
    return "\n".join(item.value for item in app.markdown)


def _expander_labels(app):
    try:
        return [str(getattr(item, "label", "")) for item in app.expander]
    except Exception:
        return []


def _submit(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


def _click(app, key):
    next(button for button in app.button if button.key == key).click().run()
    assert not app.exception


def _settings(monkeypatch):
    settings = ExternalSearchSettings(
        enabled=True, providers=("openalex", "crossref", "europepmc")
    )
    monkeypatch.setattr(
        scholarly_search, "load_external_search_settings", lambda: settings
    )


PROMPT = "Would you like me to search external scholarly sources?"


def test_neonatal_question_shows_one_prompt_and_no_generation_before_yes(monkeypatch):
    _settings(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_n1", hits=TANGENTIAL_HITS, supported=False),
        default_timeout=30,
    ).run()
    assert not app.exception
    cid = app.session_state["active_workspace_conversation"]
    yes_key = f"assistant_external_yes_{cid}"
    no_key = f"assistant_external_no_{cid}"

    _submit(app, QUESTION)

    rendered = _rendered(app)
    # 1) exactly one insufficiency explanation, 2) exactly one consent prompt.
    assert rendered.count("Insufficient local evidence") == 1
    assert rendered.count(PROMPT) == 1
    assert any(button.key == yes_key for button in app.button)
    assert any(button.key == no_key for button in app.button)

    # Tangential local passages are preserved and labeled as limited coverage.
    assert "Local passages retrieved (limited coverage)" in " ".join(_expander_labels(app))
    assert "Clinical implementation of a neonatal seizure detection algorithm" in rendered

    conversation = _conversation(app)
    notices = [m for m in conversation["messages"] if m.get("info_notice")]
    assert len(notices) == 1
    assert notices[0].get("notice_kind") == "insufficient_local"
    assert notices[0].get("request_id") == _request_id(QUESTION)
    assert notices[0]["sources"], "local sources preserved on the notice"
    assert "federated" in notices[0].get("uncovered_terms", [])

    # No provider or generation calls before consent.
    assert app.session_state["calls_n1"] == []

    # Prompt survives Streamlit reruns without duplication.
    app.run()
    app.run()
    rendered = _rendered(app)
    assert rendered.count(PROMPT) == 1
    assert app.session_state["calls_n1"] == []

    # Yes -> provider search first, then synthesis using the retrieved records.
    _click(app, yes_key)
    calls = app.session_state["calls_n1"]
    assert [c["kind"] for c in calls] == ["provider_search", "generation"]
    assert calls[1]["use_external_search"] is False
    assert calls[1]["external_evidence_count"] == 2
    assert calls[1]["external_records_message_present"] is True

    conversation = _conversation(app)
    records = [m for m in conversation["messages"] if m.get("external_records")]
    assert len(records) == 1
    assert records[0]["sources_expanded"] is True
    assert len(records[0]["sources"]) == 2
    rendered = _rendered(app)
    assert "Retrieved 2 external scholarly records" in rendered
    assert "External source · OpenAlex" in rendered
    assert "External source · Crossref" in rendered
    assert "Abstract only" in rendered
    assert "Metadata only" in rendered


def test_neonatal_question_no_makes_zero_provider_calls(monkeypatch):
    _settings(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_n2", hits=TANGENTIAL_HITS, supported=False),
        default_timeout=30,
    ).run()
    assert not app.exception
    cid = app.session_state["active_workspace_conversation"]
    no_key = f"assistant_external_no_{cid}"

    _submit(app, QUESTION)
    assert app.session_state["calls_n2"] == []
    _click(app, no_key)

    calls = app.session_state["calls_n2"]
    assert [c["kind"] for c in calls] == ["generation"]
    assert all(c["kind"] != "provider_search" for c in calls)

    conversation = _conversation(app)
    assistant = [m for m in conversation["messages"] if m.get("role") == "assistant"]
    external = [
        s for m in assistant for s in (m.get("sources") or [])
        if s.get("origin") == "external_provider"
    ]
    assert external == []
    assert any("limited to the local research library" in str(m.get("limitations") or "")
               for m in assistant)


def test_supported_multi_part_question_gets_no_consent_prompt(monkeypatch):
    _settings(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_pos", hits=SUPPORTED_HITS, supported=True),
        default_timeout=30,
    ).run()
    assert not app.exception

    _submit(app, SUPPORTED_QUESTION)

    rendered = _rendered(app)
    assert PROMPT not in rendered
    assert "Insufficient local evidence" not in rendered
    assert "Answer for " + SUPPORTED_QUESTION in rendered
    calls = app.session_state["calls_pos"]
    assert [c["kind"] for c in calls] == ["generation"]
    assert all(c["kind"] != "provider_search" for c in calls)
