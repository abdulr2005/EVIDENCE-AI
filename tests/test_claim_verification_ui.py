from streamlit.testing.v1 import AppTest


APP_SCRIPT = r'''
import streamlit as st
import app.ui.pages.claim_verification as page

page.render_topbar = lambda *args: None
page.render_breadcrumb = lambda *args: None
page.render_page_header = lambda *args: None
page.render_divider = lambda *args: None
page.render_section_header = lambda *args: None
page.search_research_library = lambda claim, top_k: [
    {"doc_id": "D1", "chunk_id": "c1", "title": "Paper support", "section": "Results", "text": "Support excerpt."},
    {"doc_id": "D2", "chunk_id": "c2", "title": "Paper contradict", "section": "Discussion", "text": "Contradict excerpt."},
    {"doc_id": "D3", "chunk_id": "c3", "title": "Paper unclear", "section": "Abstract", "text": "Unclear excerpt."},
]
page.classify_evidence = lambda claim, items: {
    "items": [
        {**items[0], "label": "SUPPORT", "confidence": 0.91},
        {**items[1], "label": "CONTRADICT", "confidence": 0.82},
        {**items[2], "label": "NEI", "confidence": 0.75},
    ],
    "supporting": [{**items[0], "label": "SUPPORT", "confidence": 0.91}],
    "contradicting": [{**items[1], "label": "CONTRADICT", "confidence": 0.82}],
    "insufficient": [{**items[2], "label": "NEI", "confidence": 0.75}],
}
page.render_claim_verification()
'''


def test_claim_verification_page_retrieves_classifies_and_shows_conflicts():
    app = AppTest.from_string(APP_SCRIPT, default_timeout=20).run()
    app.text_area[0].set_value("The treatment improves outcomes.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()

    subheaders = [item.value for item in app.subheader]
    assert "Supporting Evidence (1)" in subheaders
    assert "Contradicting Evidence (1)" in subheaders
    assert "Insufficient Evidence (1)" in subheaders
    assert any("Mixed evidence" in item.value for item in app.markdown)
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Support excerpt." in rendered
    assert "Contradict excerpt." in rendered
    assert any("Chunk ID: c1" in item.value for item in app.caption)


def test_claim_verification_page_empty_retrieval_abstains():
    app_script = APP_SCRIPT.replace(
        '    {"doc_id": "D1", "chunk_id": "c1", "title": "Paper support", "section": "Results", "text": "Support excerpt."},\n'
        '    {"doc_id": "D2", "chunk_id": "c2", "title": "Paper contradict", "section": "Discussion", "text": "Contradict excerpt."},\n'
        '    {"doc_id": "D3", "chunk_id": "c3", "title": "Paper unclear", "section": "Abstract", "text": "Unclear excerpt."},\n',
        "",
    )
    app = AppTest.from_string(app_script, default_timeout=20).run()
    app.text_area[0].set_value("A claim.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()

    assert any("No relevant passages found" in item.value for item in app.markdown)
    assert "model prediction was made" in "\n".join(item.value for item in app.markdown)


def test_claim_verification_clears_loading_lock_on_success_and_error():
    app = AppTest.from_string(APP_SCRIPT, default_timeout=20).run()
    app.text_area[0].set_value("The treatment improves outcomes.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()

    btn = next(button for button in app.button if button.key == "claim_search_btn")
    assert btn.disabled is False
    assert app.session_state["claim_verification_in_flight"] is False
    assert not any("cv-loading-spinner" in item.value for item in app.markdown)

    error_script = APP_SCRIPT.replace(
        "page.search_research_library = lambda claim, top_k: [",
        "def _boom(claim, top_k):\n    raise RuntimeError('Simulated retrieval failure')\n"
        "page.search_research_library = _boom\n_unused = [",
    )
    app_err = AppTest.from_string(error_script, default_timeout=20).run()
    app_err.text_area[0].set_value("A failing claim.").run()
    next(button for button in app_err.button if button.key == "claim_search_btn").click().run()
    btn_err = next(button for button in app_err.button if button.key == "claim_search_btn")
    assert btn_err.disabled is False
    assert app_err.session_state["claim_verification_in_flight"] is False
    assert any("Simulated retrieval failure" in err.value for err in app_err.error)
    assert not any("cv-loading-spinner" in item.value for item in app_err.markdown)


def test_claim_verification_displays_comparative_gate_reason():
    gate_script = APP_SCRIPT.replace(
        '{"doc_id": "D3", "chunk_id": "c3", "title": "Paper unclear", "section": "Abstract", "text": "Unclear excerpt."}',
        '{"doc_id": "D3", "chunk_id": "c3", "title": "Paper unclear", "section": "Abstract", "text": "Unclear excerpt.", "doi": "10.1000/test.doi"}',
    ).replace(
        '"insufficient": [{**items[2], "label": "NEI", "confidence": 0.75}],',
        '"insufficient": [{**items[2], "label": "NEI", "confidence": 0.96, '
        '"verification_status": "needs_review", "label_source": "comparative_gate", '
        '"gate_reason": "Comparative claim missing transformer."}],',
    )
    app = AppTest.from_string(gate_script, default_timeout=20).run()
    app.text_area[0].set_value("CNNs outperform Transformers.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()
    rendered = "\n".join(item.value for item in app.markdown)
    assert "comparator missing" in rendered
    assert "Comparative claim missing transformer." in rendered
    assert "not sent to DeBERTa" not in rendered
