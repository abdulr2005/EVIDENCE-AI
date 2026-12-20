"""UI tests for whole-card selection and Paper Details navigation with state
preservation."""

from streamlit.testing.v1 import AppTest

APP_SCRIPT = r'''
import streamlit as st
import app.ui.pages.explore_library as explore
import app.ui.pages.paper_details as details

RESULTS = [
    {
        "doc_id": "D1", "chunk_id": "c1", "title": "First indexed paper",
        "publication_year": 2024, "doi": "10.1000/one", "section": "Results",
        "source_type": "body_text", "text": "First passage text about widgets.",
        "similarity_score": 0.81,
    },
    {
        "doc_id": "D2", "chunk_id": "c2", "title": "Second indexed paper",
        "publication_year": 2023, "doi": None, "section": "Abstract",
        "source_type": "abstract", "text": "Second passage text about gadgets.",
        "similarity_score": 0.72,
    },
]

explore.search_research_library = lambda query, top_k: RESULTS
explore._record_activity = lambda *args, **kwargs: None
explore.render_topbar = lambda *args: None
explore.render_breadcrumb = lambda *args: None
explore.render_page_header = lambda *args: None
explore.render_section_header = lambda *args: None

def fake_paper(doc_id, evidence=None):
    return {
        "title": next(r["title"] for r in RESULTS if r["doc_id"] == doc_id),
        "authors": [], "publication_year": 2024, "doi": "10.1000/one",
        "doc_id": doc_id, "subject_areas": [], "sections": ["Abstract", "Results"],
        "source_types": ["body_text"], "archive_members": [],
        "chunks": [{"section": "Results", "text": "First passage text about widgets.",
                    "doc_id": doc_id, "source_type": "body_text"}],
        "chunk_count": 1, "evidence": evidence,
    }

explore.build_paper_record = fake_paper
details.render_topbar = lambda *args: None
details.render_breadcrumb = lambda *args: None

page = st.session_state.get("current_page", "explore_library")
if page == "paper_details":
    details.render_paper_details()
else:
    explore.render_explore_library()
'''


def _app():
    app = AppTest.from_string(APP_SCRIPT, default_timeout=30)
    app.session_state["current_page"] = "explore_library"
    return app.run()


def test_whole_card_button_selects_result_and_updates_evidence_panel():
    app = _app()
    assert not app.exception
    app.text_input[0].set_value("widgets").run()
    next(button for button in app.button if button.key == "explore_search_btn").click().run()
    assert not app.exception

    select_buttons = [button for button in app.button if button.key and button.key.startswith("resultselect_")]
    assert {button.key for button in select_buttons} == {"resultselect_1", "resultselect_2"}

    next(button for button in app.button if button.key == "resultselect_1").click().run()
    assert not app.exception
    assert app.session_state["explore_selected_chunk"] == "c1"
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Selected Evidence" in rendered
    assert "First indexed paper" in rendered

    # The whole-card button is an accessible control labelled with the title.
    select_one = next(button for button in app.button if button.key == "resultselect_1")
    assert "First indexed paper" in select_one.label


def test_view_paper_details_is_separate_and_back_navigation_preserves_context():
    app = _app()
    app.text_input[0].set_value("widgets").run()
    next(button for button in app.button if button.key == "explore_search_btn").click().run()
    next(button for button in app.button if button.key == "resultselect_2").click().run()

    # Separate, clearly identifiable details action.
    details_buttons = [button for button in app.button if button.key and button.key.startswith("resultdetails_")]
    assert details_buttons and details_buttons[0].label == "View Paper Details"
    next(button for button in app.button if button.key == "resultdetails_2").click().run()
    assert not app.exception
    assert app.session_state["current_page"] == "paper_details"
    assert app.session_state["selected_paper"]["doc_id"] == "D2"
    assert app.session_state["paper_return_target"]["chunk_id"] == "c2"

    detail_tabs = [tab.label for tab in app.tabs]
    assert "Overview & Abstract" in detail_tabs
    assert "Methods & Cohort" in detail_tabs
    assert "Extracted Claims" in detail_tabs

    # The explicit back action restores the explorer context.
    back = next(button for button in app.button if button.key == "paper_back_to_results")
    assert "Back to Search Results" in back.label
    back.click().run()
    assert not app.exception
    assert app.session_state["current_page"] == "explore_library"
    assert app.session_state["explore_query_text"] == "widgets"
    assert len(app.session_state["explore_results"]) == 2
    assert app.session_state["explore_selected_chunk"] == "c2"

    rendered = "\n".join(item.value for item in app.markdown)
    assert "First indexed paper" in rendered
    assert "Second indexed paper" in rendered
    # The selected evidence panel is preserved through the round trip.
    assert "Second passage text about gadgets." in rendered or "Selected Evidence" in rendered


def test_back_button_available_from_every_detail_tab():
    app = _app()
    app.text_input[0].set_value("widgets").run()
    next(button for button in app.button if button.key == "explore_search_btn").click().run()
    next(button for button in app.button if button.key == "resultselect_1").click().run()
    next(button for button in app.button if button.key == "open_paper_details").click().run()
    assert app.session_state["current_page"] == "paper_details"

    # The action lives above the tabs, so it is available from all of them.
    assert {tab.label for tab in app.tabs} == {
        "Overview & Abstract",
        "Methods & Cohort",
        "Extracted Claims",
    }
    assert any(button.key == "paper_back_to_results" for button in app.button)
