import pytest

from app.services.chat_history import (
    ACTIVE_CONVERSATION_KEY,
    CONVERSATIONS_KEY,
    append_message,
    create_conversation,
    delete_conversation,
    get_active_conversation,
    get_conversations,
    select_conversation,
)


def test_conversation_titles_messages_sources_and_switching_survive_state_updates():
    session = {}
    first = create_conversation(session)
    append_message(session, first["id"], "user", "  Compare findings across studies  ")
    source = {"doc_id": "P1", "chunk_id": "P1_results_1", "text": "Evidence"}
    append_message(session, first["id"], "assistant", "A grounded comparison.", sources=[source])

    second = create_conversation(session)
    assert get_active_conversation(session)["id"] == second["id"]
    select_conversation(session, first["id"])
    reopened = get_active_conversation(session)

    assert reopened["title"] == "Compare findings across studies"
    assert [message["role"] for message in reopened["messages"]] == ["user", "assistant"]
    assert reopened["messages"][1]["sources"] == [source]
    assert len(get_conversations(session)) == 2


def test_delete_active_conversation_selects_another_and_last_delete_creates_empty_chat():
    session = {}
    first = create_conversation(session)
    second = create_conversation(session)

    delete_conversation(session, second["id"])
    assert session[ACTIVE_CONVERSATION_KEY] == first["id"]
    delete_conversation(session, first["id"])
    active = get_active_conversation(session)

    assert active["messages"] == []
    assert active["title"] == "New chat"
    assert len(session[CONVERSATIONS_KEY]) == 1


def test_cannot_append_empty_or_invalid_role():
    session = {}
    chat = create_conversation(session)
    with pytest.raises(ValueError, match="cannot be empty"):
        append_message(session, chat["id"], "user", "   ")
    with pytest.raises(ValueError, match="role"):
        append_message(session, chat["id"], "system", "bad role")

