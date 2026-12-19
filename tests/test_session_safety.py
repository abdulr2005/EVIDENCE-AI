"""Tests for Phase 6 low-risk session safeguards."""

from __future__ import annotations

from app.services.chat_history import (
    ACTIVE_CONVERSATION_KEY,
    CONVERSATIONS_KEY,
    append_message,
    create_conversation,
    get_active_conversation,
    get_conversations,
)
from app.services.session_safety import (
    MAX_CONVERSATIONS,
    MAX_MESSAGES_PER_CONVERSATION,
    clear_session_data,
    sanitize_conversations,
)


def test_sanitize_conversations_recovers_malformed_entries():
    valid = {
        "id": "conv-1",
        "title": "   ",
        "messages": [
            "not a message",
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "sources": []},
        ],
        "document": "not-a-document",
    }
    raw = [None, "not a dict", {"title": "missing id"}, {"id": "  "}, valid]
    cleaned = sanitize_conversations(raw)
    assert [item["id"] for item in cleaned] == ["conv-1"]
    assert cleaned[0] is valid
    assert valid["messages"] == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi", "sources": []},
    ]
    assert valid["title"] == "New chat"
    assert valid["document"] is None

    assert sanitize_conversations("not a list") == []
    assert sanitize_conversations(None) == []


def test_sanitize_conversations_deduplicates_and_bounds_history():
    duplicate = sanitize_conversations([{"id": "a"}, {"id": "a"}, {"id": "b"}])
    assert [item["id"] for item in duplicate] == ["a", "b"]

    many_messages = [
        {"role": "user", "content": f"message {index}"}
        for index in range(MAX_MESSAGES_PER_CONVERSATION + 25)
    ]
    conversation = {"id": "long", "messages": many_messages}
    cleaned = sanitize_conversations([conversation])
    bounded_messages = cleaned[0]["messages"]
    assert len(bounded_messages) == MAX_MESSAGES_PER_CONVERSATION
    assert bounded_messages[0]["content"] == "message 25"
    assert bounded_messages[-1]["content"] == f"message {MAX_MESSAGES_PER_CONVERSATION + 24}"

    many_conversations = [
        {"id": f"c{index}", "messages": []}
        for index in range(MAX_CONVERSATIONS + 10)
    ]
    bounded = sanitize_conversations(many_conversations)
    assert len(bounded) == MAX_CONVERSATIONS
    assert bounded[0]["id"] == "c10"
    assert bounded[-1]["id"] == f"c{MAX_CONVERSATIONS + 9}"


def test_chat_history_recovers_from_malformed_session_state():
    session = {
        CONVERSATIONS_KEY: "corrupt",
        ACTIVE_CONVERSATION_KEY: 123,
    }
    conversations = get_conversations(session)
    assert len(conversations) == 1
    assert isinstance(conversations[0]["messages"], list)
    assert session[ACTIVE_CONVERSATION_KEY] == conversations[0]["id"]

    session = {
        CONVERSATIONS_KEY: [
            {"id": "a", "messages": "bad"},
            {"id": "a", "messages": []},
            {"id": "b", "messages": [None, {"role": "user", "content": "kept"}]},
            {"title": "no id"},
        ],
        ACTIVE_CONVERSATION_KEY: "missing",
    }
    conversations = get_conversations(session)
    assert [item["id"] for item in conversations] == ["a", "b"]
    assert conversations[0]["messages"] == []
    assert conversations[1]["messages"] == [{"role": "user", "content": "kept"}]
    assert session[ACTIVE_CONVERSATION_KEY] == "b"

    append_message(session, "b", "user", "New turn")
    assert get_active_conversation(session)["messages"][-1]["content"] == "New turn"


def test_separate_sessions_do_not_share_conversation_or_document_state():
    session_a = {}
    session_b = {}
    create_conversation(session_a)
    create_conversation(session_b)
    conversation_a = get_active_conversation(session_a)
    conversation_b = get_active_conversation(session_b)
    assert conversation_a["id"] != conversation_b["id"]

    append_message(session_a, conversation_a["id"], "user", "Private research question")
    conversation_a["document"] = {
        "fingerprint": "private",
        "file_name": "private.pdf",
        "chunks": [],
    }
    session_a[CONVERSATIONS_KEY] = [
        conversation_a if item["id"] == conversation_a["id"] else item
        for item in session_a[CONVERSATIONS_KEY]
    ]

    assert get_active_conversation(session_a)["messages"][0]["content"] == "Private research question"
    assert get_active_conversation(session_a)["document"]["file_name"] == "private.pdf"
    assert get_active_conversation(session_b)["messages"] == []
    assert get_active_conversation(session_b)["document"] is None


def test_clear_session_data_removes_all_session_keys():
    session = {
        CONVERSATIONS_KEY: [{"id": "a", "messages": []}],
        "review_pdf_data": {"full_text": "private"},
        "claim_results": {"items": []},
        "current_page": "researcher",
        "theme": "dark",
    }
    clear_session_data(session)
    assert session == {}


def test_settings_clear_session_button_and_calibration_status():
    from streamlit.testing.v1 import AppTest

    script = r'''
import streamlit as st
import app.ui.pages.settings as settings

settings.get_agent_config = lambda: {
    "embedding_model": "qwen/qwen3-embedding-8b",
    "llm_model": "Not configured",
    "index_path": "Not configured",
    "index_source": "configured",
    "index_version": None,
    "retrieval_top_k": "5",
    "api_key_configured": False,
    "query_planning_enabled": True,
    "external_search": {
        "enabled": False,
        "providers": [],
        "provider_labels": [],
        "max_results": 5,
    },
}
settings.get_index_and_chunks = lambda: (_ for _ in ()).throw(
    RuntimeError("index not available in test")
)
settings.get_calibration_status = lambda: {
    "enabled": False,
    "available": False,
    "reason": "disabled_by_config_no_artifact",
    "temperature": None,
}
settings.render_settings()
'''
    app = AppTest.from_string(script, default_timeout=20)
    app.session_state["session_marker"] = "to-remove"
    app.session_state["review_pdf_data"] = {"full_text": "private"}
    app.run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    captions = "\n".join(item.value for item in app.caption)
    assert "Confidence calibration" in rendered
    assert "Disabled (default)" in rendered
    assert (
        "Conversation history, uploaded PDF context, and search results" in captions
    )
    assert any(button.key == "clear_session" for button in app.button)

    next(button for button in app.button if button.key == "clear_session").click().run()
    assert not app.exception
    assert "session_marker" not in app.session_state
    assert "review_pdf_data" not in app.session_state
