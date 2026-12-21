"""Low-risk safeguards for session-scoped Streamlit state.

EVIDENCE-AI 2.0 intentionally remains a single-process Streamlit application
without accounts, authentication, or a database-backed user store. These
helpers keep per-browser session data bounded, recover safely from malformed or
stale session state, and provide one explicit reset path for locally held
conversation/document data.
"""

from __future__ import annotations

from typing import Any

MAX_CONVERSATIONS = 50
MAX_MESSAGES_PER_CONVERSATION = 200


def _clean_conversation(item: Any) -> dict | None:
    if not isinstance(item, dict):
        return None
    conversation_id = item.get("id")
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return None

    # Keep the original dict object when possible so callers that mutate the
    # active conversation and write it back preserve object identity.
    messages = item.get("messages")
    cleaned_messages: list[dict] = []
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in {"user", "assistant"}:
                continue
            if not isinstance(content, str) or not content.strip():
                continue
            cleaned_messages.append(message)
    if len(cleaned_messages) > MAX_MESSAGES_PER_CONVERSATION:
        cleaned_messages = cleaned_messages[-MAX_MESSAGES_PER_CONVERSATION:]
    if messages != cleaned_messages:
        item["messages"] = cleaned_messages

    title = item.get("title")
    if not isinstance(title, str) or not title.strip():
        item["title"] = "New chat"

    document = item.get("document")
    if document is not None and not isinstance(document, dict):
        item["document"] = None
    return item


def sanitize_conversations(raw: Any) -> list[dict]:
    """Return a bounded list of conversation dicts with valid identifiers.

    Malformed entries and messages are dropped rather than raising UI errors.
    Duplicate conversation IDs keep the first occurrence; only the most recent
    ``MAX_CONVERSATIONS`` entries and messages are retained.
    """
    if not isinstance(raw, list):
        return []
    conversations: list[dict] = []
    seen_ids: set[str] = set()
    for item in raw:
        cleaned = _clean_conversation(item)
        if cleaned is None:
            continue
        conversation_id = cleaned["id"]
        if conversation_id in seen_ids:
            continue
        seen_ids.add(conversation_id)
        conversations.append(cleaned)
    if len(conversations) > MAX_CONVERSATIONS:
        conversations = conversations[-MAX_CONVERSATIONS:]
    return conversations


def clear_session_data(session_state: Any) -> None:
    """Remove every key from the current Streamlit session state."""
    for key in list(session_state.keys()):
        del session_state[key]


__all__ = [
    "MAX_CONVERSATIONS",
    "MAX_MESSAGES_PER_CONVERSATION",
    "sanitize_conversations",
    "clear_session_data",
]
