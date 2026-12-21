"""Phase 1 acceptance & regression tests for the Research Assistant.

Covers every scenario required by the Phase 1 acceptance table:
- E2E NLG paper summary (uses local evidence without false-insufficient gate)
- TGen architecture direct evidence and dimension-to-passage mapping
- Transformer question (weak local evidence -> INSUFFICIENT)
- Transformer with external search declined (strict local-only prompt, zero provider calls)
- Partially covered multi-part question (PARTIALLY_SUFFICIENT -> immediate qualified answer + optional offer)
- Fully covered local question (SUFFICIENT -> no consent prompt)
- Citation integrity & unique-paper accounting (multiple chunks from one paper != independent papers)
- Retrieval-count integrity (probe uses configured RETRIEVAL_TOP_K, matching LangGraph retrieval)
- No duplicate notices/prompts across Streamlit reruns for PARTIALLY_SUFFICIENT and INSUFFICIENT
"""

from __future__ import annotations

from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from agent.nodes import generate_node
from app.services.local_evidence import (
    PARTIAL_LOCAL_MESSAGE,
    SUFFICIENCY_INSUFFICIENT,
    SUFFICIENCY_PARTIAL,
    SUFFICIENCY_SUFFICIENT,
    assess_local_evidence_sufficiency,
    audit_citations,
)
import app.services.scholarly_search as scholarly_search
from app.services.scholarly_search import ExternalSearchSettings
from app.ui.components.response_renderer import _source_accounting_caption


E2E_QUESTION = (
    "Summarize the paper 'Evaluating the state-of-the-art of End-to-End Natural "
    "Language Generation: The E2E NLG Challenge'. Explain the main approach, the "
    "TGen system architecture, its use of attention and pointer networks, and "
    "the key findings."
)

E2E_HITS = [
    {
        "doc_id": "S0885230819300919",
        "chunk_id": "S0885230819300919_systems_in_the_competition_001",
        "title": "Evaluating the state-of-the-art of End-to-End Natural Language Generation: The E2E NLG challenge",
        "section": "Systems in the competition",
        "text": (
            "TGen is based on the sequence-to-sequence model with attention (seq2seq), "
            "an encoder-decoder recurrent neural network (RNN) architecture using pointer "
            "networks as a copy mechanism."
        ),
        "similarity_score": 0.808,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "S0885230819300919",
        "chunk_id": "S0885230819300919_systems_in_the_competition_002",
        "title": "Evaluating the state-of-the-art of End-to-End Natural Language Generation: The E2E NLG challenge",
        "section": "Systems in the competition",
        "text": (
            "The system applies a two-step generation process across participating teams "
            "and primary system submissions in the shared task."
        ),
        "similarity_score": 0.693,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "S0885230819300919",
        "chunk_id": "S0885230819300919_abstract_001",
        "title": "Evaluating the state-of-the-art of End-to-End Natural Language Generation: The E2E NLG challenge",
        "section": "Abstract",
        "text": (
            "This paper provides a comprehensive analysis of the first shared task on "
            "End-to-End Natural Language Generation (NLG). Seq2seq systems generally score "
            "high on word-overlap metrics and human evaluations of naturalness."
        ),
        "similarity_score": 0.680,
        "origin": "local_library",
        "availability": "abstract",
        "source_type": "abstract",
    },
]

TRANSFORMER_QUESTION = (
    "Explain how the Transformer architecture uses scaled dot-product attention "
    "and multi-head attention to capture relationships between tokens in a sequence. "
    "Discuss queries, keys, values, scaling, positional encoding, and advantages "
    "over recurrent architectures."
)

TRANSFORMER_WEAK_HITS = [
    {
        "doc_id": "D1",
        "chunk_id": "d1_c1",
        "title": "Recurrent sequence modeling for text generation",
        "section": "Methods",
        "text": "Recurrent architectures process sequence tokens sequentially using hidden states.",
        "similarity_score": 0.471,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "D2",
        "chunk_id": "d2_c1",
        "title": "Attention mechanisms in neural translation",
        "section": "Background",
        "text": "Attention lets encoder-decoder models weight relevant input tokens.",
        "similarity_score": 0.455,
        "origin": "local_library",
        "availability": "full_text",
    },
]

PARTIAL_QUESTION = (
    "Explain how TGen uses seq2seq attention, pointer networks, reinforcement "
    "learning reward shaping, adversarial discriminators, and multilingual "
    "deployment latency for restaurant dialogue generation."
)

PARTIAL_HITS = [
    {
        "doc_id": "S0885230819300919",
        "chunk_id": "p1",
        "title": "End-to-End NLG systems",
        "section": "Methods",
        "text": (
            "TGen uses seq2seq attention and pointer networks for restaurant "
            "dialogue generation in the E2E benchmark."
        ),
        "similarity_score": 0.78,
        "origin": "local_library",
        "availability": "full_text",
    },
    {
        "doc_id": "D9",
        "chunk_id": "p2",
        "title": "Dialogue system architectures",
        "section": "Results",
        "text": (
            "Dialogue generation models benefit from attention over slot-value "
            "representations and copy mechanisms."
        ),
        "similarity_score": 0.66,
        "origin": "local_library",
        "availability": "full_text",
    },
]


def _make_fake_llm(captured_messages: list[list[dict]], reply: str = "Grounded summary [S1]."):
    def _create(**kwargs):
        captured_messages.append(kwargs.get("messages") or [])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


# ---------------------------------------------------------------------------
# Unit tests: three-state sufficiency, paper summary, dimension mapping
# ---------------------------------------------------------------------------


def test_e2e_paper_summary_is_sufficient_with_unique_doc_accounting():
    result = assess_local_evidence_sufficiency(E2E_HITS, question=E2E_QUESTION)
    assert result["status"] == SUFFICIENCY_SUFFICIENT
    assert result["sufficient"] is True
    assert result["partially_sufficient"] is False
    assert result["paper_title_matched"] is True
    assert result["matched_paper_doc_ids"] == ["S0885230819300919"]
    assert result["unique_doc_count"] == 1
    assert result["passage_count"] == 3
    assert "tgen" in result["dimension_map"]
    assert "S1" in result["dimension_map"]["tgen"]
    assert "S1" in result["dimension_map"]["pointer"]
    assert result["uncovered_terms"] == []


def test_tgen_architecture_maps_direct_evidence_to_supporting_passage_ids():
    question = (
        "How does the TGen system architecture use attention and pointer networks "
        "in its encoder-decoder recurrent neural network?"
    )
    result = assess_local_evidence_sufficiency(E2E_HITS, question=question)
    assert result["status"] == SUFFICIENCY_SUFFICIENT
    assert result["dimension_map"]["tgen"] == ["S1"]
    assert "S1" in result["dimension_map"]["attention"]
    assert "S1" in result["dimension_map"]["pointer"]
    assert result["unique_doc_count"] == 1


def test_transformer_question_with_weak_local_evidence_is_insufficient():
    result = assess_local_evidence_sufficiency(
        TRANSFORMER_WEAK_HITS, question=TRANSFORMER_QUESTION
    )
    assert result["status"] == SUFFICIENCY_INSUFFICIENT
    assert result["sufficient"] is False
    assert result["partially_sufficient"] is False
    assert result["reason"] == "requested_dimensions_uncovered"
    assert "transformer" in result["uncovered_terms"]
    assert "positional" in result["uncovered_terms"]
    assert "encoding" in result["uncovered_terms"]


def test_partially_covered_multipart_question_returns_partial_state():
    result = assess_local_evidence_sufficiency(PARTIAL_HITS, question=PARTIAL_QUESTION)
    assert result["status"] == SUFFICIENCY_PARTIAL
    assert result["sufficient"] is False
    assert result["partially_sufficient"] is True
    assert result["reason"] == "partial_dimension_coverage"
    assert result["message"] == PARTIAL_LOCAL_MESSAGE
    assert "tgen" in result["covered_terms"]
    assert "pointer" in result["covered_terms"]
    assert "adversarial" in result["uncovered_terms"]
    assert "multilingual" in result["uncovered_terms"]


def test_meta_instruction_words_do_not_cause_false_insufficient():
    question = (
        "Summarize and evaluate the main findings of this study based clearly on "
        "the retrieved local passages, explicitly distinguishing supported "
        "information from missing details for TGen attention and pointer networks."
    )
    result = assess_local_evidence_sufficiency(E2E_HITS, question=question)
    assert result["status"] == SUFFICIENCY_SUFFICIENT
    assert result["coverage"] == 1.0


def test_paper_summary_with_missing_focus_dimensions_is_partial_not_insufficient():
    question = (
        "Summarize the paper 'Evaluating the state-of-the-art of End-to-End Natural "
        "Language Generation: The E2E NLG Challenge'. Discuss TGen, deployment "
        "latency, carbon footprint, and quantization benchmarks."
    )
    result = assess_local_evidence_sufficiency(E2E_HITS, question=question)
    assert result["status"] == SUFFICIENCY_PARTIAL
    assert result["paper_title_matched"] is True
    assert "tgen" in result["covered_terms"]
    assert "carbon" in result["uncovered_terms"]
    assert "quantization" in result["uncovered_terms"]


# ---------------------------------------------------------------------------
# Unit tests: citation integrity & source accounting
# ---------------------------------------------------------------------------


def test_citation_audit_flags_invalid_citations_and_counts_unique_papers():
    sources = [
        {"doc_id": "P1", "title": "Paper One", "availability": "full_text"},
        {"doc_id": "P1", "title": "Paper One", "availability": "full_text"},
        {"doc_id": "P2", "title": "Paper Two", "availability": "abstract"},
    ]
    report = "Supported claim [S1] and within-paper detail [S2]. Invented [S9]."
    audit = audit_citations(report, sources)
    assert audit["passage_count"] == 3
    assert audit["unique_doc_count"] == 2
    assert audit["full_text_count"] == 2
    assert audit["abstract_count"] == 1
    assert audit["valid_cited_ids"] == ["S1", "S2"]
    assert audit["invalid_cited_ids"] == ["S9"]


def test_source_accounting_caption_distinguishes_passages_papers_and_availability():
    caption = _source_accounting_caption(E2E_HITS)
    assert "3 passages from 1 unique paper" in caption
    assert "2 full text" in caption
    assert "1 abstract only" in caption


def test_generate_node_injects_strict_insufficient_and_partial_directives():
    captured_insuff: list[list[dict]] = []
    generate_node(
        {
            "research_question": TRANSFORMER_QUESTION,
            "retrieved_evidence": TRANSFORMER_WEAK_HITS,
            "sufficiency_status": SUFFICIENCY_INSUFFICIENT,
            "uncovered_terms": ["transformer", "positional", "encoding"],
        },
        llm_client=_make_fake_llm(captured_insuff),
        model="test-model",
    )
    insuff_prompt = captured_insuff[0][1]["content"]
    assert "LOCAL EVIDENCE STATUS: INSUFFICIENT" in insuff_prompt
    assert "Do NOT supplement with general background" in insuff_prompt
    assert "transformer, positional, encoding" in insuff_prompt
    assert "Availability: full_text" in insuff_prompt

    captured_partial: list[list[dict]] = []
    generate_node(
        {
            "research_question": PARTIAL_QUESTION,
            "retrieved_evidence": PARTIAL_HITS,
            "sufficiency_status": SUFFICIENCY_PARTIAL,
            "uncovered_terms": ["adversarial", "multilingual"],
        },
        llm_client=_make_fake_llm(captured_partial),
        model="test-model",
    )
    partial_prompt = captured_partial[0][1]["content"]
    assert "LOCAL EVIDENCE STATUS: PARTIALLY_SUFFICIENT" in partial_prompt
    assert "## Not covered in retrieved local passages" in partial_prompt
    assert "adversarial, multilingual" in partial_prompt


# ---------------------------------------------------------------------------
# AppTest integration tests
# ---------------------------------------------------------------------------


def _make_app_script(calls_key: str, hits: list[dict], *, top_k_env: int = 5) -> str:
    return (
        "import streamlit as st\n"
        "import app.ui.components.components as components\n"
        "import app.ui.pages.research_assistant as assistant\n"
        "import app.services.agent as agent_service\n"
        "import app.services.scholarly_search as scholarly_search\n"
        "components.render_sidebar_status = lambda: None\n"
        "assistant.is_api_configured = lambda: True\n"
        f"assistant.get_retrieval_top_k = lambda: '{top_k_env}'\n"
        "agent_service.get_agent = lambda: 'mock-graph'\n"
        f"st.session_state.setdefault({calls_key!r}, [])\n"
        f"LOCAL_HITS = {hits!r}\n"
        "def mock_retrieve(question, top_k=5):\n"
        f"    st.session_state[{calls_key!r}].append({{'kind': 'retrieve', 'top_k': top_k}})\n"
        "    return [dict(h) for h in LOCAL_HITS[:top_k]]\n"
        "assistant.retrieve_library_context = mock_retrieve\n"
        "def mock_external(question, **kwargs):\n"
        f"    st.session_state[{calls_key!r}].append({{'kind': 'provider_search', 'question': question}})\n"
        "    return {'enabled': True, 'providers': ['OpenAlex'], 'sources': [], 'errors': []}\n"
        "scholarly_search.search_external_sources = mock_external\n"
        "def mock_stream(agent, question, history=None, **kwargs):\n"
        f"    st.session_state[{calls_key!r}].append({{\n"
        "        'kind': 'generation',\n"
        "        'request_id': kwargs.get('request_id'),\n"
        "        'sufficiency_status': kwargs.get('sufficiency_status'),\n"
        "        'uncovered_terms': list(kwargs.get('uncovered_terms') or []),\n"
        "        'use_external_search': bool(kwargs.get('use_external_search')),\n"
        "    })\n"
        "    def _events():\n"
        "        yield {'type': 'token', 'text': 'Summary citing [S1].'}\n"
        "        yield {'type': 'final', 'result': {\n"
        "            'final_report': 'Summary citing [S1].',\n"
        "            'sources': [dict(h) for h in LOCAL_HITS],\n"
        "        }}\n"
        "    return _events()\n"
        "agent_service.run_research_query_stream = mock_stream\n"
        "st.session_state.setdefault('current_page', 'research_assistant')\n"
        "assistant.render_research_assistant()\n"
    )


def _enable_external(monkeypatch):
    settings = ExternalSearchSettings(
        enabled=True, providers=("openalex", "crossref", "europepmc")
    )
    monkeypatch.setattr(
        scholarly_search, "load_external_search_settings", lambda: settings
    )


def _rendered(app):
    return "\n".join(item.value for item in app.markdown)


def test_e2e_summary_in_ui_uses_local_evidence_without_false_insufficient(monkeypatch):
    _enable_external(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_e2e", E2E_HITS, top_k_env=5), default_timeout=30
    ).run()
    assert not app.exception
    app.chat_input[0].set_value(E2E_QUESTION).run()
    assert not app.exception

    rendered = _rendered(app)
    assert "Insufficient local evidence" not in rendered
    assert "Would you like me to search external scholarly sources?" not in rendered
    assert "Summary citing" in rendered

    calls = app.session_state["calls_e2e"]
    assert [c["kind"] for c in calls] == ["retrieve", "generation"]
    assert calls[0]["top_k"] == 5
    assert calls[1]["sufficiency_status"] == SUFFICIENCY_SUFFICIENT
    assert calls[1]["request_id"]
    assert calls[1]["use_external_search"] is False


def test_partial_coverage_answers_immediately_and_no_dismisses_without_regen(monkeypatch):
    _enable_external(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_partial", PARTIAL_HITS, top_k_env=5), default_timeout=30
    ).run()
    assert not app.exception
    cid = app.session_state["active_workspace_conversation"]
    no_key = f"assistant_external_no_{cid}"

    app.chat_input[0].set_value(PARTIAL_QUESTION).run()
    assert not app.exception

    rendered = _rendered(app)
    assert "Insufficient local evidence" not in rendered
    assert "Summary citing" in rendered
    assert "Would you like to search external scholarly sources for the remaining gaps?" in rendered

    # Reruns do not duplicate the optional offer.
    app.run()
    assert not app.exception
    assert _rendered(app).count(
        "Would you like to search external scholarly sources for the remaining gaps?"
    ) == 1

    calls_before_no = app.session_state["calls_partial"]
    assert [c["kind"] for c in calls_before_no] == ["retrieve", "generation"]
    assert calls_before_no[1]["sufficiency_status"] == SUFFICIENCY_PARTIAL

    # Declining optional external search makes zero provider calls and does not re-generate.
    next(b for b in app.button if b.key == no_key).click().run()
    assert not app.exception
    calls_after_no = app.session_state["calls_partial"]
    assert [c["kind"] for c in calls_after_no] == ["retrieve", "generation"]
    assert all(c["kind"] != "provider_search" for c in calls_after_no)


def test_transformer_declined_passes_insufficient_status_and_zero_provider_calls(monkeypatch):
    _enable_external(monkeypatch)
    app = AppTest.from_string(
        _make_app_script("calls_tr", TRANSFORMER_WEAK_HITS, top_k_env=5), default_timeout=30
    ).run()
    assert not app.exception
    cid = app.session_state["active_workspace_conversation"]
    no_key = f"assistant_external_no_{cid}"

    app.chat_input[0].set_value(TRANSFORMER_QUESTION).run()
    assert not app.exception
    assert "Insufficient local evidence" in _rendered(app)
    assert [c["kind"] for c in app.session_state["calls_tr"]] == ["retrieve"]
    assert app.session_state["calls_tr"][0]["top_k"] == 5

    next(b for b in app.button if b.key == no_key).click().run()
    assert not app.exception
    calls = app.session_state["calls_tr"]
    assert [c["kind"] for c in calls] == ["retrieve", "generation"]
    assert calls[1]["sufficiency_status"] == SUFFICIENCY_INSUFFICIENT
    assert "transformer" in calls[1]["uncovered_terms"]
    assert calls[1]["use_external_search"] is False
    assert all(c["kind"] != "provider_search" for c in calls)
