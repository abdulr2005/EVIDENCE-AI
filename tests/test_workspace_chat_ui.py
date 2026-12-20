from streamlit.testing.v1 import AppTest
from types import SimpleNamespace

import app.ui.pages.research_assistant as assistant_page


APP_SCRIPT = r'''
import streamlit as st
import app.ui.components.components as components
import app.ui.pages.workspace as workspace
import app.ui.pages.research_assistant as assistant
import app.services.agent as agent_service

components.render_sidebar_status = lambda: None
components.is_api_configured = lambda: True
workspace.is_api_configured = lambda: True
assistant.is_api_configured = lambda: True
workspace._library_status = lambda: (True, "artifacts/faiss_qwen_5000")
agent_service.get_agent = lambda: "mock-graph"
from app.services.scholarly_search import ExternalSearchSettings
import app.services.scholarly_search as scholarly_search
scholarly_search.load_external_search_settings = lambda: ExternalSearchSettings(
    enabled=False, providers=()
)

def mock_stream(agent, question, history=None, intent="research"):
    def event_gen():
        yield {"type": "status", "stage": "retrieve", "message": "Retrieving passages..."}
        yield {"type": "token", "text": "Grounded answer for: " + question}
        yield {"type": "final", "result": {
            "final_report": "Grounded answer for: " + question,
            "sources": [{
                "doc_id": "P1", "title": "Study one", "publication_year": 2024,
                "section": "Results", "chunk_id": "P1_results_1", "excerpt": "A result passage."
            }]
        }}
    return event_gen()

agent_service.run_research_query_stream = mock_stream
components.render_sidebar_navigation()
if st.session_state.current_page == "workspace":
    workspace.render_workspace()
elif st.session_state.current_page == "research_assistant":
    assistant.render_research_assistant()
'''


def _app(page="workspace", initial_state=None):
    app = AppTest.from_string(APP_SCRIPT, default_timeout=30)
    app.session_state["current_page"] = page
    for key, value in (initial_state or {}).items():
        app.session_state[key] = value
    return app.run()


def test_workspace_is_a_product_hub_without_a_second_chat_composer():
    app = _app()
    assert not app.exception
    text = "\n".join(item.value for item in app.markdown)
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Research Workspace" in text
    assert "Recent conversations" in text
    assert "Verity Research" in text
    assert "OpenRouter:" not in text
    assert "Local research library:" not in text
    assert len(app.chat_input) == 0
    assert len(app.file_uploader) == 0
    assert any(button.key == "workspace_open_research_assistant" for button in app.button)
    assert any(button.key == "nav_claim_verification" for button in app.button)


def test_research_assistant_uses_shared_history_and_backend_with_one_composer():
    app = _app("research_assistant")
    assert not app.exception
    assert len(app.chat_input) == 1
    assert len(app.file_uploader) == 0
    assert any("What are you researching?" in item.value for item in app.markdown)
    assert any(button.key == "assistant_suggestion_" + app.session_state["active_workspace_conversation"] + "_0" for button in app.button)

    original_id = app.session_state["active_workspace_conversation"]
    app.chat_input[0].set_value("Compare findings across studies.").run()

    assert not app.exception
    conversations = app.session_state["workspace_conversations"]
    first = next(item for item in conversations if item["id"] == original_id)
    assert [message["role"] for message in first["messages"]] == ["user", "assistant"]
    assert first["title"] == "Compare findings across studies."
    assert first["messages"][1]["sources"][0]["chunk_id"] == "P1_results_1"
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Grounded answer for: Compare findings across studies." in rendered
    assert "Study one" in rendered

    app.run()
    assert len(next(item for item in app.session_state["workspace_conversations"] if item["id"] == original_id)["messages"]) == 2
    assert not any("What are you researching?" in item.value for item in app.markdown)
    assert not any("Compare two scientific studies" in item.label for item in app.button)


def test_sidebar_new_chat_and_history_switch_stay_in_the_single_assistant():
    app = _app("research_assistant")
    first_id = app.session_state["active_workspace_conversation"]
    next(button for button in app.button if button.key == "workspace_new_chat").click().run()
    second_id = app.session_state["active_workspace_conversation"]
    assert second_id != first_id
    assert app.session_state.current_page == "research_assistant"
    assert len(app.chat_input) == 1

    next(button for button in app.button if button.key == f"workspace_select_chat_{first_id}").click().run()
    assert app.session_state["active_workspace_conversation"] == first_id
    assert app.session_state.current_page == "research_assistant"
    assert len(app.chat_input) == 1


def test_active_document_replaces_initial_upload_area_and_remove_restores_it():
    document = {
        "fingerprint": "abcd1234",
        "file_name": "study.pdf",
        "page_count": 2,
        "character_count": 83,
        "chunks": [{"text": "passage one"}, {"text": "passage two"}],
        "index": None,
        "embeddings": None,
        "consent": True,
    }
    conversation = {
        "id": "conversation-with-paper",
        "title": "PDF question",
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "messages": [],
        "document": document,
        "attachment_token": "study.pdf:123",
        "attachment_nonce": 0,
        "include_library": False,
    }
    app = _app(
        "research_assistant",
        {
            "workspace_conversations": [conversation],
            "active_workspace_conversation": conversation["id"],
        },
    )
    assert not app.exception
    assert len(app.chat_input) == 1
    assert len(app.file_uploader) == 0  # Upload and replace are in the native composer.
    text = "\n".join(item.value for item in list(app.markdown) + list(app.caption))
    assert "Current paper" in text and "study.pdf" in text
    assert "2 pages" in text and "2 passages" in text
    assert len(app.chat_input) == 1

    next(button for button in app.button if button.key == f"assistant_remove_{conversation['id']}").click().run()
    assert app.session_state["workspace_conversations"][0]["document"] is None
    assert len(app.file_uploader) == 0
    assert len(app.chat_input) == 1


def test_replacing_paper_replaces_only_active_context_and_preserves_turns(monkeypatch):
    conversation = {
        "id": "replace-test",
        "messages": [{"role": "assistant", "content": "Earlier answer", "sources": []}],
        "document": {"fingerprint": "old", "chunks": [{"doc_id": "old"}]},
        "attachment_token": "old.pdf:100",
        "attachment_nonce": 1,
        "pending_question": "stale pending question",
    }
    session = {"workspace_conversations": [conversation]}
    monkeypatch.setattr(assistant_page, "st", SimpleNamespace(session_state=session))
    monkeypatch.setattr(assistant_page, "_record_activity", lambda description: None)
    monkeypatch.setattr(
        assistant_page,
        "_document_from_upload",
        lambda uploaded: {
            "fingerprint": "new",
            "file_name": uploaded.name,
            "chunks": [{"doc_id": "new", "text": "new paper only"}],
            "index": None,
            "consent": False,
            "page_count": 1,
        },
    )

    assert assistant_page._adopt_upload(conversation, SimpleNamespace(file_id="new-file", name="new.pdf"))
    assert conversation["document"]["fingerprint"] == "new"
    assert [chunk["doc_id"] for chunk in conversation["document"]["chunks"]] == ["new"]
    assert conversation["messages"][0]["content"] == "Earlier answer"
    assert conversation["attachment_nonce"] == 2
    assert "pending_question" not in conversation
    assert conversation["paper_replaced"] is True


def test_deleting_chat_preserves_other_conversations():
    app = _app("research_assistant")
    first_id = app.session_state["active_workspace_conversation"]
    next(button for button in app.button if button.key == "workspace_new_chat").click().run()
    second_id = app.session_state["active_workspace_conversation"]
    next(button for button in app.button if button.key == f"workspace_delete_chat_{second_id}").click().run()
    ids = [item["id"] for item in app.session_state["workspace_conversations"]]
    assert second_id not in ids
    assert first_id in ids
