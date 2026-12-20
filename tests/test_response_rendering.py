"""Tests for structured responses, safe rendering, bidi handling, and source cards."""

import json

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.services.chat_history import (
    append_message,
    create_conversation,
    get_active_conversation,
)
from app.services.response_schema import (
    ListBlock,
    SourceRecord,
    TableBlock,
    assign_source_ids,
    build_structured_response,
    detect_language,
    doi_url,
    format_inline_text,
    safe_markdown_fallback,
    safe_url,
    structured_from_dict,
    text_direction,
)
from app.ui.components.response_renderer import (
    blocks_to_html,
    message_structured_response,
    source_card_html,
)


def test_markdown_response_parses_blocks_and_sources():
    raw = (
        "# Findings\n\n"
        "**Strong** summary citing [S1] and `code`.\n\n"
        "- first point\n"
        "- second point\n\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        "| Accuracy | 0.91 |\n\n"
        "$$\nE = mc^2\n$$\n\n"
        "```python\nprint('ok')\n```\n"
    )
    response = build_structured_response(
        raw,
        [
            {
                "title": "Trial A",
                "authors": ["A. One"],
                "year": 2024,
                "doi": "10.1000/xyz",
                "text": "Excerpt",
                "origin": "local_library",
                "availability": "abstract",
                "source_type": "abstract",
            }
        ],
        language="en",
    )

    assert [block.type for block in response.blocks] == [
        "heading",
        "paragraph",
        "list",
        "table",
        "math",
        "code",
        "sources",
    ]
    assert response.language == "en"
    assert len(response.sources) == 1
    assert response.sources[0].source_id == "S1"
    assert response.sources[0].availability == "abstract"
    assert response.sources[0].doi == "10.1000/xyz"

    html_out = blocks_to_html(response, raw_content=raw)
    assert 'dir="ltr"' in html_out
    assert 'lang="en"' in html_out
    assert "<strong>Strong</strong>" in html_out
    assert '<span class="cite-chip" dir="ltr">S1</span>' in html_out
    assert '<code class="ra-inline-code" dir="ltr">code</code>' in html_out
    assert '<table class="ra-table">' in html_out
    assert "Accuracy" in html_out and "0.91" in html_out
    assert "Equation source (LaTeX)" in html_out
    assert "E = mc^2" in html_out
    assert "print(" in html_out and "ra-code" in html_out


def test_structured_json_validates_blocks_sources_and_clamps_values():
    payload = {
        "schema_version": "1.0",
        "language": "ar",
        "blocks": [
            {"type": "summary", "text": "نتيجة [S1]"},
            {"type": "heading", "text": "عنوان", "level": 9},
            {"type": "list", "ordered": True, "items": ["أولاً", "ثانياً"]},
            {
                "type": "table",
                "columns": ["a", "b"],
                "rows": [["1"], ["2", "3", "4"]],
                "caption": "جدول",
            },
            {"type": "unknown", "text": "kept as paragraph"},
            {"type": "paragraph", "text": "   "},
            {"type": "callout", "tone": "warning", "text": "watch out"},
            {"type": "callout", "tone": "bogus", "text": "note"},
        ],
        "sources": [
            {
                "source_id": "S1",
                "title": "Paper",
                "url": "javascript:alert(1)",
                "excerpt": "x",
            },
            {"source_id": "S1", "title": "duplicate"},
        ],
    }
    response = build_structured_response(
        "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
    )

    assert [block.type for block in response.blocks] == [
        "summary",
        "heading",
        "list",
        "table",
        "paragraph",
        "callout",
        "paragraph",
        "sources",
    ]
    heading = response.blocks[1]
    assert heading.level == 4
    ordered_list = response.blocks[2]
    assert ordered_list.ordered is True
    table = response.blocks[3]
    assert table.rows == [["1", ""], ["2", "3"]]
    assert response.blocks[4].text == "kept as paragraph"
    assert response.blocks[5].text == "watch out"
    assert response.blocks[6].text == "note"
    assert len(response.sources) == 1
    assert response.sources[0].url is None
    assert response.blocks[-1].source_ids == ["S1"]

    html_out = blocks_to_html(response, raw_content="نتيجة [S1]")
    assert 'class="ra-response ra-rtl" dir="rtl" lang="ar"' in html_out
    assert "الملخص" in html_out
    assert 'class="cite-chip" dir="ltr">S1</span>' in html_out
    assert "ra-summary" in html_out
    assert "ra-callout-warning" in html_out


def test_malformed_or_empty_model_output_degrades_safely():
    malformed = '{"blocks": ['
    response = build_structured_response(malformed, language="en")
    assert response.blocks[0].type == "paragraph"
    assert "blocks" in response.blocks[0].text
    rendered = blocks_to_html(response, raw_content=malformed)
    assert 'dir="ltr"' in rendered

    empty = build_structured_response("   ")
    assert len(empty.blocks) == 1
    assert empty.blocks[0].text == "No content was returned."

    hostile = build_structured_response(
        "<script>alert(1)</script>\n\n# Safe <img src=x onerror=alert(1)>"
    )
    hostile_html = blocks_to_html(hostile, raw_content="Safe <img src=x onerror=alert(1)>")
    assert "<script" not in hostile_html
    assert "<img" not in hostile_html
    assert "&lt;img src=x onerror=alert(1)&gt;" in hostile_html

    fallback = safe_markdown_fallback(
        "Hello <script>alert(1)</script> <img src=x onerror=alert(1)> **bold**"
    )
    assert "Hello" in fallback
    assert "alert(1)" not in fallback
    assert "<script" not in fallback
    assert "<img" not in fallback
    assert "**bold**" in fallback


def test_language_detection_and_direction_are_per_message():
    assert detect_language("What is the effect?") == "en"
    assert detect_language("ما هو تأثير العلاج؟") == "ar"
    assert detect_language("النتيجة تدعم [S1]") == "ar"
    assert detect_language("The effect of treatment على النتائج") == "mixed"
    assert text_direction("What is the effect?", "en") == "ltr"
    assert text_direction("ما هو تأثير العلاج؟", "ar") == "rtl"
    assert text_direction("النتيجة تدعم GPT-4", "ar") == "rtl"
    assert text_direction("The effect of treatment على النتائج", "mixed") == "ltr"
    assert text_direction("نتائج Study", "mixed") == "rtl"

    arabic = build_structured_response("النتيجة تدعم الفرضية.")
    english = build_structured_response("The evidence supports the hypothesis.")
    arabic_html = blocks_to_html(arabic, raw_content="النتيجة تدعم الفرضية.")
    english_html = blocks_to_html(english, raw_content="The evidence supports the hypothesis.")
    assert 'dir="rtl"' in arabic_html and 'lang="ar"' in arabic_html
    assert 'dir="ltr"' in english_html and 'lang="en"' in english_html


def test_inline_formatter_escapes_untrusted_content_and_handles_bidi():
    out = format_inline_text(
        "**Bold** [S1] `a<b` "
        "[link](https://example.org/x?q=1&b=2) "
        "[bad](javascript:alert(1)) "
        "<img src=x onerror=alert(1)>"
    )
    assert "<strong>Bold</strong>" in out
    assert '<span class="cite-chip" dir="ltr">S1</span>' in out
    assert '<code class="ra-inline-code" dir="ltr">a&lt;b</code>' in out
    assert 'href="https://example.org/x?q=1&amp;b=2"' in out
    assert 'rel="noopener noreferrer"' in out
    assert 'href="javascript' not in out
    assert "<img" not in out
    assert "&lt;img src=x onerror=alert(1)&gt;" in out

    arabic = format_inline_text("النتيجة من GPT-4 عام 2024 [S1]", rtl=True)
    assert '<bdi dir="ltr">GPT-4</bdi>' in arabic
    assert '<span class="cite-chip" dir="ltr">S1</span>' in arabic
    assert "2024" in arabic

    assert safe_url("https://example.org/a") == "https://example.org/a"
    assert safe_url("javascript:alert(1)") is None
    assert safe_url("data:text/html,<script>") is None
    assert safe_url("file:///etc/passwd") is None
    assert doi_url("https://doi.org/10.1000/ABC") == "https://doi.org/10.1000/ABC"
    assert doi_url("not a doi") is None


def test_block_validation_rejects_bad_shapes():
    with pytest.raises(ValidationError):
        SourceRecord(source_id="bad", title="x")
    with pytest.raises(ValidationError):
        TableBlock(columns=[], rows=[])
    with pytest.raises(ValidationError):
        ListBlock(items=["  ", ""])
    record = SourceRecord(source_id="s2", title="   ", year="1200", page="-1")
    assert record.source_id == "S2"
    assert record.title == "Untitled"
    assert record.year is None
    assert record.page is None


def test_source_records_normalize_and_render_safe_cards():
    records = assign_source_ids(
        [
            {
                "title": "Study <b>A</b>",
                "authors": [
                    "Ada Lovelace",
                    "Alan Turing",
                    "Grace Hopper",
                    "Katherine Johnson",
                    "Extra Author",
                ],
                "year": "2024",
                "doi": "https://doi.org/10.1/ABC",
                "text": "x" * 1500,
                "origin": "local_library",
                "availability": "full_text",
            },
            {
                "title": "External <script>alert(1)</script>",
                "origin": "external_provider",
                "provider": "OpenAlex",
                "availability": "metadata_only",
                "url": "javascript:alert(1)",
                "doi": None,
            },
        ]
    )

    assert [record.source_id for record in records] == ["S1", "S2"]
    assert records[0].year == 2024
    assert records[0].doi == "10.1/ABC"
    assert len(records[0].authors) == 5
    assert records[1].url is None

    card_one = source_card_html(records[0])
    assert "Study &lt;b&gt;A&lt;/b&gt;" in card_one
    assert "Ada Lovelace, Alan Turing, Grace Hopper, Katherine Johnson, et al." in card_one
    assert "Local Research Library" in card_one
    assert "Full text passage" in card_one
    assert "Open DOI" in card_one
    assert 'href="https://doi.org/10.1/ABC"' in card_one
    assert "…" in card_one
    assert "x" * 1201 not in card_one

    card_two = source_card_html(records[1])
    assert "External source · OpenAlex" in card_two
    assert "Metadata only" in card_two
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in card_two
    assert "<script>" not in card_two
    assert "Open source" not in card_two
    assert 'href="javascript' not in card_two

    external_with_url = assign_source_ids(
        [
            {
                "title": "Open paper",
                "origin": "external_provider",
                "provider": "Crossref",
                "availability": "metadata_only",
                "url": "https://example.org/paper",
                "retrieved_at": "2026-01-01T00:00:00+00:00",
            }
        ]
    )[0]
    external_card = source_card_html(external_with_url)
    assert "Open source" in external_card
    assert 'href="https://example.org/paper"' in external_card
    assert "Retrieved: 2026-01-01T00:00:00+00:00" in external_card


def test_chat_history_stores_structured_payload_additively():
    session = {}
    conversation = create_conversation(session)
    structured = {
        "schema_version": "1.0",
        "language": "en",
        "blocks": [{"type": "paragraph", "text": "Answer"}],
        "sources": [],
    }
    message = append_message(
        session,
        conversation["id"],
        "assistant",
        "Answer",
        sources=[{"chunk_id": "c1", "title": "T"}],
        structured=structured,
        language="en",
    )
    assert message["structured"] == structured
    assert message["language"] == "en"
    stored = get_active_conversation(session)["messages"][0]
    assert stored["structured"] == structured

    legacy = append_message(session, conversation["id"], "user", "Question")
    assert "structured" not in legacy
    assert "language" not in legacy

    rebuilt = message_structured_response(
        {"role": "assistant", "content": "Legacy **answer** [S1]", "sources": [{"title": "Paper", "text": "x"}]}
    )
    assert rebuilt.sources[0].source_id == "S1"
    assert any(block.type == "paragraph" for block in rebuilt.blocks)

    invalid = message_structured_response(
        {"role": "assistant", "content": "Plain answer", "structured": {"blocks": []}}
    )
    assert invalid.blocks[0].text == "Plain answer"
    assert structured_from_dict({"blocks": []}) is None


def test_streamlit_renderer_escapes_messages_and_renders_rtl_source_cards():
    script = r'''
from app.ui.components.response_renderer import render_user_message, render_assistant_message

render_user_message({
    "role": "user",
    "content": "ما نتيجة الدراسة؟ <script>alert(1)</script>",
})
render_assistant_message({
    "role": "assistant",
    "content": "## النتيجة\n\nالدراسة تدعم [S1] مع GPT-4.",
    "language": "ar",
    "structured": {
        "schema_version": "1.0",
        "language": "ar",
        "blocks": [
            {"type": "heading", "level": 2, "text": "النتيجة"},
            {"type": "paragraph", "text": "الدراسة تدعم [S1] مع GPT-4."},
            {"type": "math", "latex": "E = mc^2 <script>"}
        ],
        "sources": [{
            "source_id": "S1",
            "title": "دراسة <script>alert(1)</script>",
            "year": 2025,
            "origin": "local_library",
            "availability": "abstract",
            "excerpt": "مقتطف",
            "doi": "10.1000/abc"
        }]
    },
    "sources": [{"title": "fallback"}]
}, 0)
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert 'dir="rtl"' in rendered and 'lang="ar"' in rendered
    assert "النتيجة" in rendered
    assert "الدراسة تدعم" in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert" not in rendered
    assert "Open DOI" in rendered
    assert 'href="https://doi.org/10.1000/abc"' in rendered
    assert "Abstract only" in rendered
    assert "Equation source (LaTeX)" in rendered
    assert "E = mc^2 &lt;script&gt;" in rendered
    assert "fallback" not in rendered


def test_research_assistant_persists_structured_response_for_arabic_turn():
    script = r'''
import streamlit as st
import app.ui.components.components as components
import app.ui.pages.research_assistant as assistant
import app.services.agent as agent_service

components.render_sidebar_status = lambda: None
assistant.is_api_configured = lambda: True
agent_service.get_agent = lambda: "mock-graph"
from app.services.scholarly_search import ExternalSearchSettings
import app.services.scholarly_search as scholarly_search
scholarly_search.load_external_search_settings = lambda: ExternalSearchSettings(
    enabled=False, providers=()
)

def mock_stream(agent, question, history=None, intent="research"):
    def event_gen():
        yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}
        yield {"type": "token", "text": "النتيجة تدعم [S1]"}
        yield {"type": "final", "result": {
            "final_report": "النتيجة تدعم [S1]",
            "sources": [{
                "doc_id": "P1",
                "title": "دراسة",
                "publication_year": 2024,
                "section": "Results",
                "chunk_id": "P1_results_1",
                "excerpt": "مقتطف",
                "doi": "10.1000/xyz",
                "source_type": "abstract"
            }]
        }}
    return event_gen()

agent_service.run_research_query_stream = mock_stream
st.session_state.setdefault("current_page", "research_assistant")
assistant.render_research_assistant()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    app.chat_input[0].set_value("ما نتيجة الدراسة؟").run()
    assert not app.exception

    conversation_id = app.session_state["active_workspace_conversation"]
    conversation = next(
        item
        for item in app.session_state["workspace_conversations"]
        if item["id"] == conversation_id
    )
    messages = conversation["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["language"] == "ar"
    assistant_message = messages[1]
    assert assistant_message["language"] == "ar"
    structured = assistant_message["structured"]
    assert structured["schema_version"] == "1.0"
    assert structured["language"] == "ar"
    assert structured["blocks"][0]["type"] == "paragraph"
    assert "النتيجة تدعم" in structured["blocks"][0]["text"]
    source = structured["sources"][0]
    assert source["source_id"] == "S1"
    assert source["origin"] == "local_library"
    assert source["availability"] == "abstract"
    assert source["doi"] == "10.1000/xyz"
    assert assistant_message["sources"][0]["chunk_id"] == "P1_results_1"

    rendered = "\n".join(item.value for item in app.markdown)
    assert 'dir="rtl"' in rendered
    assert "النتيجة تدعم" in rendered
    assert "Abstract only" in rendered
    assert "Open DOI" in rendered


def test_research_assistant_renders_legacy_messages_without_stored_structure():
    script = r'''
import streamlit as st
import app.ui.components.components as components
import app.ui.pages.research_assistant as assistant

components.render_sidebar_status = lambda: None
assistant.is_api_configured = lambda: True
conversation = {
    "id": "legacy",
    "title": "Earlier chat",
    "created_at": "2026-01-01T00:00:00+00:00",
    "updated_at": "2026-01-01T00:00:00+00:00",
    "messages": [
        {"role": "user", "content": "Old question"},
        {
            "role": "assistant",
            "content": "Legacy answer [S1] with <img src=x onerror=alert(1)>",
            "sources": [{"title": "Legacy Paper", "chunk_id": "c9", "text": "Legacy excerpt"}],
            "error": False,
            "created_at": "2026-01-01T00:00:00+00:00"
        }
    ],
    "document": None,
    "attachment_token": None,
    "attachment_nonce": 0,
    "include_library": False,
}
st.session_state["workspace_conversations"] = [conversation]
st.session_state["active_workspace_conversation"] = "legacy"
st.session_state.current_page = "research_assistant"
assistant.render_research_assistant()
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Legacy answer" in rendered
    assert "Legacy Paper" in rendered
    assert "Legacy excerpt" in rendered
    assert "<img" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
