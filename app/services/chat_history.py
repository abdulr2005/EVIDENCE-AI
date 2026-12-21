"""Small session-state conversation store for the Research Workspace."""

from datetime import datetime, timezone
from uuid import uuid4

from app.services.session_safety import (
    MAX_CONVERSATIONS,
    MAX_MESSAGES_PER_CONVERSATION,
    sanitize_conversations,
)


CONVERSATIONS_KEY = "workspace_conversations"
ACTIVE_CONVERSATION_KEY = "active_workspace_conversation"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_conversation(session_state) -> dict:
    conversation = {
        "id": uuid4().hex,
        "title": "New chat",
        "created_at": _now(),
        "updated_at": _now(),
        "messages": [],
        "document": None,
        "attachment_token": None,
        "attachment_nonce": 0,
        "include_library": False,
    }
    conversations = sanitize_conversations(session_state.get(CONVERSATIONS_KEY))
    conversations.append(conversation)
    if len(conversations) > MAX_CONVERSATIONS:
        conversations = conversations[-MAX_CONVERSATIONS:]
    session_state[CONVERSATIONS_KEY] = conversations
    session_state[ACTIVE_CONVERSATION_KEY] = conversation["id"]
    return conversation


def get_conversations(session_state) -> list[dict]:
    raw_conversations = session_state.get(CONVERSATIONS_KEY)
    conversations = sanitize_conversations(raw_conversations)
    if conversations != raw_conversations:
        session_state[CONVERSATIONS_KEY] = conversations
    if not conversations:
        create_conversation(session_state)
        conversations = session_state[CONVERSATIONS_KEY]
    active_id = session_state.get(ACTIVE_CONVERSATION_KEY)
    if not any(item.get("id") == active_id for item in conversations):
        session_state[ACTIVE_CONVERSATION_KEY] = conversations[-1]["id"]
    return conversations


def get_active_conversation(session_state) -> dict:
    conversations = get_conversations(session_state)
    active_id = session_state[ACTIVE_CONVERSATION_KEY]
    return next(item for item in conversations if item["id"] == active_id)


def select_conversation(session_state, conversation_id: str) -> dict:
    conversation = next(
        (item for item in get_conversations(session_state) if item.get("id") == conversation_id),
        None,
    )
    if conversation is None:
        raise KeyError(f"Conversation not found: {conversation_id}")
    session_state[ACTIVE_CONVERSATION_KEY] = conversation_id
    return conversation


def delete_conversation(session_state, conversation_id: str) -> None:
    conversations = [
        item for item in get_conversations(session_state)
        if item.get("id") != conversation_id
    ]
    session_state[CONVERSATIONS_KEY] = conversations
    if session_state.get(ACTIVE_CONVERSATION_KEY) == conversation_id:
        if conversations:
            session_state[ACTIVE_CONVERSATION_KEY] = conversations[-1]["id"]
        else:
            session_state.pop(ACTIVE_CONVERSATION_KEY, None)
            create_conversation(session_state)


def append_message(
    session_state,
    conversation_id: str,
    role: str,
    content: str,
    *,
    sources: list[dict] | None = None,
    error: bool = False,
    structured: dict | None = None,
    language: str | None = None,
    info_notice: bool = False,
    title: str | None = None,
    limitations: str | None = None,
) -> dict:
    if role not in {"user", "assistant"}:
        raise ValueError("Message role must be user or assistant.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")
    conversation = next(
        (item for item in get_conversations(session_state) if item.get("id") == conversation_id),
        None,
    )
    if conversation is None:
        raise KeyError(f"Conversation not found: {conversation_id}")
    message = {
        "role": role,
        "content": content.strip(),
        "sources": sources or [],
        "error": bool(error),
        "created_at": _now(),
    }
    if structured is not None:
        message["structured"] = structured
    if language in {"en", "ar", "mixed"}:
        message["language"] = language
    if info_notice:
        message["info_notice"] = True
        if isinstance(title, str) and title.strip():
            message["title"] = title.strip()
    if isinstance(limitations, str) and limitations.strip():
        message["limitations"] = limitations.strip()
    conversation["messages"].append(message)
    if len(conversation["messages"]) > MAX_MESSAGES_PER_CONVERSATION:
        del conversation["messages"][:-MAX_MESSAGES_PER_CONVERSATION]
    conversation["updated_at"] = message["created_at"]
    if role == "user" and conversation["title"] == "New chat":
        title = " ".join(content.split())
        conversation["title"] = title[:52].rstrip() + ("…" if len(title) > 52 else "")
    session_state[CONVERSATIONS_KEY] = [
        item if item.get("id") != conversation_id else conversation
        for item in session_state[CONVERSATIONS_KEY]
    ]
    return message
