"""Review My Research: local PDF extraction and explicit claim extraction."""

from datetime import datetime

import streamlit as st

from app.styles.theme import render_breadcrumb, render_divider, render_page_header, render_topbar
from app.ui.components import render_pdf_preview, render_pdf_uploader
from app.services.pdf import extract_uploaded_pdf, summarize_pdf_extraction
from app.services.claim_extraction import extract_document_claims
from ingestion.claim_extractor import (
    VALIDATION_ACCEPTED,
    VALIDATION_NEEDS_REVIEW,
    VALIDATION_REJECTED,
    claims_to_csv,
    claims_to_json,
    reconcile_claim_result,
)


def _record_activity(file_name: str, pages: int):
    if "recent_activity" not in st.session_state:
        st.session_state.recent_activity = []
    st.session_state.recent_activity.append({
        "title": "Paper extracted",
        "description": f"{file_name} · {pages} pages",
        "timestamp": datetime.now().strftime("%b %d, %H:%M"),
    })
    st.session_state.recent_activity = st.session_state.recent_activity[-8:]


def _result_counts(result: dict) -> dict:
    """Count finalized outcomes; source matching is traceability, not truth."""
    claims = result.get("claims", [])
    candidates = result.get("rejected_candidates", result.get("validation_errors", []))
    needs_review = result.get("needs_review_candidates", [])
    accepted = len(claims)
    rejected = len(candidates)
    review = len(needs_review)
    source_matched = sum(
        claim.get("source_match_status", "verified" if claim.get("validation_status") == "verified" else None)
        == "verified"
        for claim in claims
    )
    source_match_errors = sum(
        item.get("source_match_status") == "failed"
        for item in [*candidates, *needs_review]
    )
    return {
        "total_candidates": accepted + rejected + review,
        "accepted_claims": accepted,
        "needs_review_candidates": review,
        "source_matched_claims": source_matched,
        "rejected_candidates_count": rejected,
        "source_match_errors": source_match_errors,
    }


def _render_candidate_expander(candidate: dict, prefix: str, status: str):
    with st.expander(
        f"Page {candidate.get('page_number', candidate.get('source_page', 'unknown'))} · "
        f"Candidate {candidate.get('claim_index', 'unknown')} · {status}"
    ):
        st.write("**Validation status:**", status)
        if candidate.get("claim_id"):
            st.write("**Candidate ID:**", candidate["claim_id"])
        if candidate.get("claim_text"):
            st.write("**Candidate claim:**", candidate["claim_text"])
        if candidate.get("claim_role"):
            st.write("**Claim role:**", str(candidate["claim_role"]).replace("_", " "))
        if candidate.get("attribution"):
            st.write("**Attribution:**", str(candidate["attribution"]).replace("_", " "))
        st.write(
            "**Source Match:**",
            str(candidate.get("source_match_status") or "not_checked").title(),
        )
        st.write("**Reason:**", candidate.get("reason", ""))
        if candidate.get("duplicate_of"):
            st.write("**Duplicate of:**", candidate["duplicate_of"])
        if candidate.get("source_excerpt"):
            st.markdown("**Candidate source excerpt**")
            st.caption(candidate["source_excerpt"])


def _render_claim_results(result: dict):
    result = reconcile_claim_result(result)
    counts = _result_counts(result)
    st.markdown(
        f'<h3 class="review-result-heading review-accepted">Accepted Claims ({counts["accepted_claims"]})</h3>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Total Candidates: {counts['total_candidates']} · "
        f"Accepted Claims: {counts['accepted_claims']} · "
        f"Needs Review: {counts['needs_review_candidates']} · "
        f"Rejected Candidates: {counts['rejected_candidates_count']} · "
        f"Source-matched Claims: {counts['source_matched_claims']} · "
        f"Failed pages: {len(result['failed_pages'])} · "
        f"Source-match errors: {counts['source_match_errors']}"
    )
    st.caption(
        "Accepted means the claim passed structural/OCR validation and its source "
        "excerpt matched the extracted page. It does not mean the claim was "
        "scientifically verified."
    )
    json_name = result["document_name"].rsplit(".", 1)[0] + "_claims.json"
    csv_name = result["document_name"].rsplit(".", 1)[0] + "_claims.csv"
    col_json, col_csv = st.columns(2)
    with col_json:
        st.download_button("Download JSON", claims_to_json(result), json_name, "application/json", key="claims_json")
    with col_csv:
        st.download_button("Download CSV", claims_to_csv(result), csv_name, "text/csv", key="claims_csv")

    role_labels = (
        ("main_finding", "Main Findings"),
        ("supporting_finding", "Supporting Findings"),
        ("background", "Background"),
        ("interpretation", "Interpretations"),
        ("limitation", "Limitations"),
    )
    for role, label in role_labels:
        claims = [claim for claim in result["claims"] if claim["claim_role"] == role]
        if not claims:
            continue
        st.markdown(f"#### {label} · {len(claims)}")
        for claim in claims:
            with st.expander(f"{claim['claim_text']} · Page {claim['source_page']}"):
                st.write("**Claim ID:**", claim["claim_id"])
                st.write("**Claim text:**", claim["claim_text"])
                st.write("**Claim role:**", claim["claim_role"].replace("_", " "))
                st.write("**Attribution:**", claim["attribution"].replace("_", " "))
                st.write("**Source page:**", claim["source_page"])
                st.write(
                    "**Validation status:**",
                    claim.get("validation_status", VALIDATION_ACCEPTED),
                )
                source_status = claim.get("source_match_status")
                if source_status is None:
                    source_status = "verified" if claim.get("validation_status") == "verified" else "not checked"
                st.write("**Source Match:**", "Verified" if source_status == "verified" else source_status.title())
                st.markdown("**Original excerpt**")
                st.caption(claim["source_excerpt"])

    needs_review = result.get("needs_review_candidates", [])
    if needs_review:
        st.markdown(
            f'<h3 class="review-result-heading review-needs-review">Needs Review ({len(needs_review)})</h3>',
            unsafe_allow_html=True,
        )
        st.caption(
            "These source-matched candidates contain possible OCR/mathematical "
            "anomalies. They are not accepted claims and require manual review."
        )
        for candidate in needs_review:
            _render_candidate_expander(candidate, "needs_review", VALIDATION_NEEDS_REVIEW)

    rejected = result.get("rejected_candidates", result.get("validation_errors", []))
    if rejected:
        st.markdown(
            f'<h3 class="review-result-heading review-rejected">Rejected candidates ({len(rejected)})</h3>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Source-match errors: {counts['source_match_errors']}. Rejected candidates are not included in accepted claims."
        )
        for candidate in rejected:
            _render_candidate_expander(candidate, "rejected", VALIDATION_REJECTED)
    if result["failed_pages"]:
        st.error("Some pages could not be processed. Successful page results are retained.")
        for failure in result["failed_pages"]:
            st.caption(f"Page {failure['page_number']}: {failure['reason']}")
        if st.button("Retry failed pages", key="retry_failed_claim_pages"):
            _run_extraction({failure["page_number"] for failure in result["failed_pages"]})


def _run_extraction(retry_pages=None):
    document = st.session_state.review_pdf_data
    existing = st.session_state.get("review_claim_result") if retry_pages else None
    document_token = st.session_state.get("review_active_document")
    st.session_state.review_extraction_in_progress = True
    st.session_state.review_extraction_error = None
    progress = st.progress(0, text="Preparing claim extraction…")
    status = st.empty()

    def update(done, total, page_number):
        st.session_state.review_claim_progress = {
            "done": done,
            "selected_pages": total,
            "current_page": page_number,
            "total_pages": document.get("page_count", total),
        }
        progress.progress(
            done / max(total, 1),
            text=f"Processing page {page_number} of {document.get('page_count', total)}",
        )

    try:
        result = extract_document_claims(
            document,
            progress_callback=update,
            page_numbers=retry_pages,
            existing_result=existing,
        )
        st.session_state.review_claim_result = result
        st.session_state.review_claim_result_token = document_token
        st.session_state.review_failed_pages = [item["page_number"] for item in result["failed_pages"]]
        st.session_state.review_extraction_in_progress = False
        last_progress = st.session_state.get("review_claim_progress") or {}
        st.session_state.review_claim_progress = {
            **last_progress,
            "status": "complete",
            "total_pages": document.get("page_count", last_progress.get("total_pages", 0)),
        }
        counts = _result_counts(result)
        status.success(
            f"Finished: {counts['total_candidates']} total candidates; "
            f"{counts['accepted_claims']} accepted; "
            f"{counts['needs_review_candidates']} needs review; "
            f"{counts['source_matched_claims']} source-matched; "
            f"{counts['rejected_candidates_count']} rejected; "
            f"{len(result['failed_pages'])} failed pages; "
            f"{counts['source_match_errors']} source-match errors."
        )
    except Exception as exc:
        st.session_state.review_extraction_in_progress = False
        st.session_state.review_extraction_error = str(exc)
        status.error(f"Claim extraction could not start: {exc}")
    finally:
        progress.empty()


def render_review_research():
    render_topbar("Review My Research", "PDF claim extraction")
    render_breadcrumb([("Research Workspace", False), ("Review My Research", True)])
    render_page_header(
        "Review My Research",
        "Extract research claims across the document and inspect each claim’s source page and excerpt.",
    )
    st.info(
        "Claim extraction sends extracted PDF page text to the configured OpenRouter model. "
        "Each candidate ends with one validation status: Accepted (source excerpt matched the "
        "page and structural/math checks passed), Rejected (failed validation), or Needs Review "
        "(ambiguous OCR/math anomaly requiring manual review and not accepted). These checks "
        "verify traceability, not scientific correctness."
    )

    uploader_generation = st.session_state.setdefault("review_uploader_generation", 0)
    upload_col, status_col = st.columns([2.6, 1])
    with upload_col:
        st.markdown('<div class="input-label">Upload a research paper</div>', unsafe_allow_html=True)
        uploaded_file = render_pdf_uploader(f"review_pdf_{uploader_generation}")
    with status_col:
        data = st.session_state.get("review_pdf_data")
        if data:
            st.markdown("**Document loaded**")
            st.write(data.get("file_name", "document"))
            st.write(f"{data.get('page_count', 0)} pages")
            extraction_summary = summarize_pdf_extraction(data)
            if extraction_summary["ocr_pages"]:
                ocred = ", ".join(
                    str(page) for page in extraction_summary["ocr_pages"]
                )
                st.caption(f"OCR used on page(s): {ocred}")
            if extraction_summary["table_count"] or extraction_summary["equation_count"]:
                st.caption(
                    f"Detected {extraction_summary['table_count']} table(s) and "
                    f"{extraction_summary['equation_count']} equation(s)"
                )
            if extraction_summary["warnings"]:
                st.caption(
                    f"PDF processing notes: {len(extraction_summary['warnings'])}"
                )
        else:
            st.caption("No file processed yet.")

    if uploaded_file:
        file_token = getattr(uploaded_file, "file_id", None) or f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("review_pdf_token") != file_token:
            with st.spinner("Extracting PDF text locally…"):
                try:
                    pdf_data = extract_uploaded_pdf(uploaded_file)
                    st.session_state.review_pdf_data = pdf_data
                    st.session_state.review_pdf_token = file_token
                    st.session_state.review_active_document = file_token
                    st.session_state.review_claim_result = None
                    st.session_state.review_claim_result_token = None
                    st.session_state.review_claim_consent = False
                    st.session_state.review_claim_progress = None
                    st.session_state.review_failed_pages = []
                    _record_activity(pdf_data["file_name"], pdf_data["page_count"])
                except Exception as exc:
                    st.session_state.review_pdf_data = None
                    st.session_state.review_claim_result = None
                    st.error(f"PDF extraction failed: {exc}")

    pdf_data = st.session_state.get("review_pdf_data")
    if pdf_data:
        if "review_active_document" not in st.session_state:
            st.session_state.review_active_document = st.session_state.get("review_pdf_token")
        render_divider()
        render_pdf_preview(pdf_data)
        render_divider()

        active_token = st.session_state.get("review_active_document")
        st.checkbox(
            "I agree to send extracted page text from this PDF to OpenRouter for claim extraction.",
            key="review_claim_consent",
        )
        has_current_result = st.session_state.get("review_claim_result_token") == active_token
        if st.button(
            "Extract Claims",
            key="extract_document_claims",
            type="primary",
            disabled=not st.session_state.get("review_claim_consent", False)
            or has_current_result
            or st.session_state.get("review_extraction_in_progress", False),
        ):
            _run_extraction()
        if st.session_state.get("review_claim_progress"):
            current = st.session_state.review_claim_progress
            if current.get("status") == "complete":
                st.caption(f"Progress complete · {current.get('done', 0)}/{current.get('selected_pages', 0)} selected pages")
            else:
                st.caption(
                    f"Processing page {current['current_page']} of {current['total_pages']} · "
                    f"{current['done']}/{current['selected_pages']} selected pages"
                )
        if st.session_state.get("review_extraction_error"):
            st.error(st.session_state.review_extraction_error)
        result = st.session_state.get("review_claim_result")
        if result and st.session_state.get("review_claim_result_token") == active_token:
            _render_claim_results(result)
        if st.button("Clear document", key="review_clear", type="secondary"):
            for key in (
                "review_pdf_data", "review_pdf_token", "review_active_document",
                "review_claim_result", "review_claim_result_token", "review_claim_progress",
                "review_failed_pages", "review_extraction_error",
            ):
                st.session_state[key] = None
            st.session_state.pop("review_claim_consent", None)
            st.session_state.review_uploader_generation += 1
            st.rerun()


if __name__ == "__main__":
    render_review_research()
