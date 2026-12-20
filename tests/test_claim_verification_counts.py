"""UI and grouping tests for passage counts versus unique-paper counts in
Claim Verification."""

from streamlit.testing.v1 import AppTest

from retrieval.retriever import summarize_passage_group


def _item(doc_id, chunk_id, label, confidence, title):
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "title": title,
        "section": "Results",
        "text": f"Passage {chunk_id} for {title}.",
        "label": label,
        "confidence": confidence,
    }


APP_SCRIPT = r'''
import app.ui.pages.claim_verification as page

page.render_topbar = lambda *args: None
page.render_breadcrumb = lambda *args: None
page.render_page_header = lambda *args: None
page.render_divider = lambda *args: None
page.render_section_header = lambda *args: None
page.get_calibration_status = lambda: {"enabled": False}

items = [
    {"doc_id": "D1", "chunk_id": "c1", "title": "Support paper A", "section": "Results", "text": "Support excerpt one."},
    {"doc_id": "D1", "chunk_id": "c2", "title": "Support paper A", "section": "Results", "text": "Support excerpt two."},
    {"doc_id": "D2", "chunk_id": "c3", "title": "Support paper B", "section": "Results", "text": "Support excerpt three."},
    {"doc_id": "D3", "chunk_id": "c4", "title": "Contradict paper", "section": "Discussion", "text": "Contradict excerpt."},
    {"doc_id": "D4", "chunk_id": "c5", "title": "Unclear paper A", "section": "Abstract", "text": "Unclear excerpt one."},
    {"doc_id": "D4", "chunk_id": "c6", "title": "Unclear paper A", "section": "Abstract", "text": "Unclear excerpt two."},
]

page.search_research_library = lambda claim, top_k: items

page.classify_evidence = lambda claim, retrieved: {
    "items": [
        {**items[0], "label": "SUPPORT", "confidence": 0.91},
        {**items[1], "label": "SUPPORT", "confidence": 0.83},
        {**items[2], "label": "SUPPORT", "confidence": 0.80},
        {**items[3], "label": "CONTRADICT", "confidence": 0.71},
        {**items[4], "label": "NEI", "confidence": 0.66},
        {**items[5], "label": "NEI", "confidence": 0.65},
    ],
    "supporting": [
        {**items[0], "label": "SUPPORT", "confidence": 0.91},
        {**items[1], "label": "SUPPORT", "confidence": 0.83},
        {**items[2], "label": "SUPPORT", "confidence": 0.80},
    ],
    "contradicting": [{**items[3], "label": "CONTRADICT", "confidence": 0.71}],
    "insufficient": [
        {**items[4], "label": "NEI", "confidence": 0.66},
        {**items[5], "label": "NEI", "confidence": 0.65},
    ],
    "relevant_count": 6,
    "ambiguous_count": 0,
    "excluded_irrelevant_count": 0,
    "excluded": [],
    "no_relevant_evidence": False,
}

page.render_claim_verification()
'''


def test_claim_verification_shows_passages_and_unique_paper_counts():
    app = AppTest.from_string(APP_SCRIPT, default_timeout=30).run()
    app.text_area[0].set_value("The treatment improves outcomes.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()
    assert not app.exception

    subheaders = [item.value for item in app.subheader]
    assert "Supporting Evidence (3)" in subheaders
    assert "Contradicting Evidence (1)" in subheaders
    assert "Insufficient Evidence (2)" in subheaders

    captions = "\n".join(item.value for item in app.caption)
    assert "3 supporting passages from 2 papers" in captions
    assert "1 contradicting passage from 1 paper" in captions
    assert "2 insufficient-evidence passages from 1 paper" in captions
    assert "not independent scientific studies" in captions

    rendered = "\n".join(item.value for item in app.markdown)
    assert "Support excerpt one." in rendered
    assert "Support excerpt two." in rendered
    # Per-passage confidence remains visible.
    assert any("uncalibrated softmax" in item.value for item in app.markdown)
    # The grouping helper must agree with what the UI shows.
    summary = summarize_passage_group(
        [
            _item("D1", "c1", "SUPPORT", 0.91, "A"),
            _item("D1", "c2", "SUPPORT", 0.83, "A"),
            _item("D2", "c3", "SUPPORT", 0.80, "B"),
        ],
        label="supporting",
    )
    assert summary["paper_count"] == 2
