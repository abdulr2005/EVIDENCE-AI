"""Streamlit workflow tests for Review My Research using mocked extraction."""

import csv
import io
import json

from streamlit.testing.v1 import AppTest
from ingestion.claim_extractor import claims_to_csv, claims_to_json
from tools.extract_claims_pdf import write_result_json


APP_SCRIPT = r'''
import streamlit as st
from types import SimpleNamespace
import app.ui.pages.review_research as page
original_claims_to_json = page.claims_to_json
original_claims_to_csv = page.claims_to_csv

def capture_json(result):
    value = original_claims_to_json(result)
    st.session_state["mock_json_download"] = value
    return value

def capture_csv(result):
    value = original_claims_to_csv(result)
    st.session_state["mock_csv_download"] = value
    return value

page.claims_to_json = capture_json
page.claims_to_csv = capture_csv

page.render_topbar = lambda *args: None
page.render_breadcrumb = lambda *args: None
page.render_page_header = lambda *args: None
page.render_divider = lambda *args: None
page.render_pdf_preview = lambda data: st.caption(f"PDF preview {data['file_name']} / {data['page_count']} pages")
page.render_pdf_uploader = lambda key: SimpleNamespace(name="study.pdf", size=42, file_id="study-v1")
page.extract_uploaded_pdf = lambda uploaded: {
    "file_name": uploaded.name,
    "page_count": 2,
    "pages": [
        {"page_number": 1, "text": "Outcomes improved by 12 percent."},
        {"page_number": 2, "text": "A second page with useful content."},
    ],
    "full_text": "Outcomes improved by 12 percent.\nA second page with useful content.",
}

def mocked_extract(document, *, progress_callback=None, page_numbers=None, existing_result=None):
    st.session_state["mock_call_count"] = st.session_state.get("mock_call_count", 0) + 1
    if progress_callback:
        progress_callback(1, 2, 1)
        progress_callback(2, 2, 2)
    result = {
        "document_name": "study.pdf",
        "total_pages": 2,
        "processed_pages": [1],
        "failed_pages": [{"page_number": 2, "reason": "mock timeout"}],
        # Legacy/typical extraction outcome: an excerpt that could not be matched
        # to the page text (now Needs Review), plus a structural rejection.
        "rejected_candidates": [
            {
                "page_number": 2,
                "claim_index": 1,
                "claim_text": "A malformed model candidate.",
                "source_excerpt": "Excerpt not present in page text.",
                "source_match_status": "failed",
                "reason": "Source excerpt could not be matched to the original extracted page.",
            },
            {
                "page_number": 2,
                "claim_index": 2,
                "claim_text": "An incomplete candidate fragment ending with",
                "source_excerpt": "A second page with useful content.",
                "source_match_status": "matched",
                "reason": "Claim ends with an incomplete phrase.",
            },
        ],
        "validation_errors": [],
        "total_claims": 1,
        "source_matched_claims": 1,
        "source_match_errors": 1,
        "claims": [{
            "claim_id": "P001_C001",
            "claim_text": "Outcomes improved by 12 percent.",
            "source_excerpt": "Outcomes improved by 12 percent.",
            "source_page": 1,
            "claim_role": "main_finding",
            "attribution": "authors",
            "source_match_status": "verified",
        }],
    }
    return st.session_state.get("mock_extraction_result", result)

page.extract_document_claims = mocked_extract
page.render_review_research()
'''


def make_app(extraction_result=None):
    app = AppTest.from_string(APP_SCRIPT, default_timeout=20)
    if extraction_result is not None:
        app.session_state["mock_extraction_result"] = extraction_result
    return app.run()


def test_upload_requires_consent_and_displays_filename_and_page_count():
    app = make_app()
    assert any("study.pdf" in item.value for item in list(app.markdown) + list(app.caption))
    assert any("2 pages" in item.value for item in app.caption)
    assert "mock_call_count" not in app.session_state
    extract_button = next(button for button in app.button if button.key == "extract_document_claims")
    assert extract_button.disabled


def test_consent_extracts_displays_claims_downloads_and_prevents_duplicate_reruns():
    app = make_app()
    app.checkbox[0].check().run()
    extract_button = next(button for button in app.button if button.key == "extract_document_claims")
    assert not extract_button.disabled
    extract_button.click().run()

    assert app.session_state["mock_call_count"] == 1
    assert any("P001_C001" in item.value for item in app.markdown)
    assert any("Source Match:" in item.value for item in app.markdown)
    assert any("Total Candidates: 3" in item.value for item in app.caption)
    assert any("Accepted Claims: 1" in item.value for item in app.caption)
    assert any("Needs Review: 1" in item.value for item in app.caption)
    assert any("Source-matched Claims: 1" in item.value for item in app.caption)
    assert any("Rejected Candidates: 1" in item.value for item in app.caption)
    assert any("Source-match errors: 1" in item.value for item in app.caption)
    assert any("Rejected candidates" in item.value for item in app.markdown)
    assert any("Needs Review" in item.label for item in app.tabs)
    assert any("Methods & Study Design" in item.label for item in app.tabs)
    assert any("Hypotheses" in item.label for item in app.tabs)
    assert any("Failed pages: 1" in item.value for item in app.caption)
    assert any("Some pages could not be processed" in item.value for item in app.error)
    assert any(button.key == "claims_json" for button in app.get("download_button"))
    assert any(button.key == "claims_csv" for button in app.get("download_button"))

    json_button = next(button for button in app.get("download_button") if button.key == "claims_json")
    csv_button = next(button for button in app.get("download_button") if button.key == "claims_csv")
    exported = json.loads(app.session_state["mock_json_download"])
    assert exported["claims"][0]["claim_id"] == "P001_C001"
    assert exported["total_candidates"] == 3
    assert exported["accepted_claims"] == 1
    assert exported["source_matched_claims"] == 1
    assert "does not mean the claim is scientifically verified" in exported["source_matched_claims_definition"]
    assert exported["rejected_candidates_count"] == 1
    assert exported["rejected_candidate_count"] == 1
    assert exported["needs_review_candidates_count"] == 1
    assert exported["needs_review_candidates"][0]["source_match_status"] == "failed"
    assert exported["rejected_candidates"][0]["reason"] == "Claim ends with an incomplete phrase."
    assert "claim_id,claim_text" in app.session_state["mock_csv_download"]
    assert json_button.proto.label == "Download JSON"
    assert csv_button.proto.label == "Download CSV"
    assert app.session_state["review_claim_progress"]["status"] == "complete"

    # An ordinary rerun preserves the document and result without another API call.
    app.run()
    assert app.session_state["mock_call_count"] == 1
    assert app.session_state["review_pdf_data"]["file_name"] == "study.pdf"


def test_review_page_does_not_show_classifier_predictions():
    app = make_app()
    assert not any(label in item.value for item in app.markdown for label in ("SUPPORT", "CONTRADICT", "NEI"))


def test_ui_json_and_csv_exports_reconcile_21_accepted_and_5_rejected(tmp_path):
    claims = [
        {
            "claim_id": f"P{(index // 10) + 1:03d}_C{(index % 10) + 1:03d}",
            "claim_text": f"Accepted claim {index + 1} is supported by the study.",
            "source_excerpt": f"Accepted claim {index + 1} is supported by the study.",
            "source_page": (index // 10) + 1,
            "claim_role": "main_finding",
            "attribution": "authors",
            "source_match_status": "verified" if index < 20 else "not checked",
        }
        for index in range(21)
    ]
    rejected = [
        {
            "page_number": 2,
            "claim_index": index + 1,
            "claim_text": f"Rejected claim {index + 1} is incomplete.",
            "source_excerpt": f"Rejected claim {index + 1} is incomplete.",
            "source_match_status": "matched",
            "reason": "Incomplete candidate.",
        }
        for index in range(5)
    ]
    result = {
        "document_name": "study.pdf",
        "total_pages": 2,
        "processed_pages": [1, 2],
        "failed_pages": [],
        "claims": claims,
        "rejected_candidates": rejected,
    }

    app = make_app(result)
    app.checkbox[0].check().run()
    next(button for button in app.button if button.key == "extract_document_claims").click().run()

    ui_json = app.session_state["mock_json_download"]
    ui_csv = app.session_state["mock_csv_download"]
    exported = json.loads(ui_json)
    csv_rows = list(csv.DictReader(io.StringIO(ui_csv)))
    assert exported["total_candidates"] == 26
    assert exported["accepted_claims"] == 21 == len(exported["claims"]) == len(csv_rows)
    assert exported["rejected_candidates_count"] == 5 == len(exported["rejected_candidates"])
    assert exported["source_matched_claims"] == 20
    assert "does not mean the claim is scientifically verified" in exported["source_matched_claims_definition"]
    assert [row["claim_id"] for row in csv_rows] == [claim["claim_id"] for claim in exported["claims"]]
    assert [int(row["source_page"]) for row in csv_rows] == [claim["source_page"] for claim in exported["claims"]]

    # Both UI buttons call the shared serializers; the CLI writer uses the same JSON serializer.
    assert ui_json == claims_to_json(result)
    assert ui_csv == claims_to_csv(result)
    cli_json_path = tmp_path / "study_claims.json"
    write_result_json(result, cli_json_path)
    assert cli_json_path.read_text(encoding="utf-8") == ui_json
