"""Passage-level claim verification against the local indexed corpus."""

import html

import streamlit as st

from app.services.retrieval import search_research_library
from app.services.verification import classify_evidence
from app.styles.theme import (
    render_breadcrumb,
    render_divider,
    render_empty_state,
    render_notice,
    render_page_header,
    render_result_item,
    render_section_header,
    render_topbar,
)
from ml.calibration import get_calibration_status
from retrieval.retriever import summarize_passage_group, summarize_retrieval_sources


GROUPS = (
    ("SUPPORT", "Supporting Evidence", "supporting"),
    ("CONTRADICT", "Contradicting Evidence", "contradicting"),
    ("NEI", "Insufficient Evidence", "insufficient"),
)


def _group_summary(results: list[dict], label: str) -> dict:
    return summarize_passage_group(list(results or []), label=label)


def _render_prediction_group(title: str, label: str, results: list[dict]):
    st.subheader(f"{title} ({len(results)})")
    if not results:
        st.caption("No passages received this label.")
        return
    summary = _group_summary(
        results,
        {
            "SUPPORT": "supporting",
            "CONTRADICT": "contradicting",
            "NEI": "insufficient-evidence",
        }.get(label, "evidence"),
    )
    if summary["message"]:
        st.caption(
            summary["message"]
            + " — passages are retrieval units, not independent scientific studies."
        )
    status_class = {
        "SUPPORT": "verification-support",
        "CONTRADICT": "verification-contradict",
        "NEI": "verification-nei",
    }.get(label, "verification-nei")
    for index, result in enumerate(results, 1):
        needs_review = result.get("verification_status") == "needs_review"
        if needs_review:
            label_source = result.get("label_source")
            if label_source == "comparative_gate":
                status_text = (
                    f"{label} · needs review · comparator missing "
                    f"({result.get('gate_reason') or 'cannot support comparison'})"
                )
            elif label_source == "deberta_threshold_gate":
                status_text = (
                    f"{label} · needs review · uncertain model output "
                    f"({result.get('gate_reason') or 'routed to NEI'})"
                )
            else:
                status_text = (
                    f"{label} · needs review · not sent to DeBERTa "
                    "(relevance could not be confirmed)"
                )
        else:
            raw_confidence = float(result.get("confidence", 0.0))
            calibrated_confidence = result.get("calibrated_confidence")
            if isinstance(calibrated_confidence, (int, float)) and not isinstance(
                calibrated_confidence, bool
            ):
                calibration_meta = result.get("calibration")
                temperature = (
                    calibration_meta.get("temperature")
                    if isinstance(calibration_meta, dict)
                    else None
                )
                status_text = (
                    f"{label} · Raw softmax {raw_confidence:.1%} · "
                    f"Calibrated confidence {float(calibrated_confidence):.1%}"
                )
                if isinstance(temperature, (int, float)) and not isinstance(
                    temperature, bool
                ):
                    status_text += (
                        f" (temperature scaling T={float(temperature):.2f}; "
                        "not relevance or certainty)"
                    )
                else:
                    status_text += " (calibrated; not relevance or certainty)"
            else:
                status_text = (
                    f"{label} · Passage confidence {raw_confidence:.1%}"
                    " (uncalibrated softmax; not relevance or certainty)"
                )
        st.markdown(
            f'<span class="verification-status {status_class}">{label}</span>'
            f'<span class="verification-confidence">{html.escape(status_text)}</span>',
            unsafe_allow_html=True,
        )
        render_result_item(result, index)
        meta_parts = [f"Chunk ID: {result.get('chunk_id') or 'not available'}"]
        if result.get("doc_id"):
            meta_parts.append(f"Doc ID: {result['doc_id']}")
        if result.get("page_number") is not None:
            meta_parts.append(f"Page: {result['page_number']}")
        if result.get("relevance_status"):
            meta_parts.append(f"Relevance: {result['relevance_status']}")
        st.caption(" · ".join(meta_parts))
        if result.get("relevance_reason"):
            st.caption(f"Relevance gate: {result['relevance_reason']}")
        if result.get("shared_entities"):
            st.caption("Shared entities: " + ", ".join(result["shared_entities"]))
        if result.get("doi"):
            st.link_button(
                "Open paper DOI",
                f"https://doi.org/{result['doi']}",
                key=f"verification_doi_{label}_{index}_{result.get('chunk_id', '')}",
            )


def _render_excluded_passages(excluded: list[dict]):
    if not excluded:
        return
    with st.expander(
        f"Excluded unrelated passages ({len(excluded)}) — not classified as evidence",
        expanded=False,
    ):
        st.caption(
            "These passages failed the relevance gate and were not sent to the local "
            "verifier. They are excluded rather than labeled SUPPORT or CONTRADICT."
        )
        for item in excluded:
            title = item.get("title") or "Untitled"
            score = item.get("similarity_score")
            score_text = f" · similarity {float(score):.3f}" if score is not None else ""
            st.markdown(
                f"**{html.escape(str(title))}** · Doc ID {html.escape(str(item.get('doc_id') or 'not available'))}"
                f"{score_text}"
            )
            if item.get("relevance_reason"):
                st.caption(item["relevance_reason"])


def _render_loading_indicator(placeholder, message: str):
    """Render a clearly visible, continuously rotating circular spinner."""
    placeholder.markdown(
        '<div class="cv-loading-box" role="status" aria-live="polite" aria-busy="true">'
        '<span class="cv-loading-spinner" aria-hidden="true"></span>'
        f'<span>{html.escape(message)}</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def _start_claim_verification():
    """Lock the submit button synchronously on click to prevent duplicate runs."""
    st.session_state["claim_verification_in_flight"] = True


def render_claim_verification():
    """Render retrieval, relevance gating, local model inference, and evidence groups."""
    render_topbar("Claim Verification", "Local DeBERTa · passage-level predictions")
    render_breadcrumb([("Research Workspace", False), ("Claim Verification", True)])
    render_page_header(
        "Claim Verification",
        "Compare a scientific claim with passages retrieved from the local research corpus.",
    )
    render_notice(
        "<strong>Interpretation:</strong> Retrieved passages are first checked for "
        "relevance to the claim. Clearly unrelated passages are excluded; ambiguous "
        "passages are marked insufficient evidence / needs review and are not sent to "
        "the classifier. Labels apply to each relevant passage, not to the scientific "
        "literature as a whole. Displayed passage confidence is a passage-level model "
        "score: uncalibrated softmax by default, with optional calibrated confidence "
        "shown only when explicitly enabled with a validated artifact. No score "
        "establishes scientific truth or relevance certainty.",
        "info",
    )
    calibration_status = get_calibration_status()
    if calibration_status.get("enabled"):
        if calibration_status.get("available"):
            temperature = calibration_status.get("temperature")
            temperature_text = (
                f", T={float(temperature):.2f}"
                if isinstance(temperature, (int, float))
                and not isinstance(temperature, bool)
                else ""
            )
            st.caption(
                "Calibration active: temperature scaling"
                f"{temperature_text}. Raw softmax scores are retained alongside "
                "calibrated confidence; calibration does not establish scientific "
                "truth or relevance certainty."
            )
        else:
            st.caption(
                "Calibration was requested but is unavailable ("
                f"{calibration_status.get('reason', 'unknown')}). "
                "Showing uncalibrated softmax scores only."
            )

    render_section_header("Claim")
    with st.container(key="claim_input_panel"):
        claim = st.text_area(
            "Scientific claim",
            placeholder="Enter a specific, verifiable scientific claim",
            height=92,
            key="claim_input",
            label_visibility="collapsed",
        )
        count_col, button_col = st.columns([1, 1.4])
        is_running = bool(st.session_state.get("claim_verification_in_flight", False))
        with count_col:
            top_k = st.selectbox(
                "Passages",
                [5, 10, 15, 20],
                index=1,
                key="claim_top_k",
                disabled=is_running,
            )
        with button_col:
            st.markdown('<div style="height:1.55rem;"></div>', unsafe_allow_html=True)
            verify_clicked = st.button(
                "Verifying evidence..." if is_running else "Retrieve and classify evidence",
                key="claim_search_btn",
                type="primary",
                use_container_width=True,
                disabled=is_running,
                on_click=_start_claim_verification,
            )
        loading_placeholder = st.empty()

    if verify_clicked or is_running:
        st.session_state.pop("claim_results", None)
        st.session_state.pop("claim_error", None)
        if not claim.strip():
            st.session_state["claim_verification_in_flight"] = False
            loading_placeholder.empty()
            st.warning("Enter a claim first.")
        else:
            try:
                _render_loading_indicator(
                    loading_placeholder,
                    "Retrieving passages from the local corpus...",
                )
                retrieved = search_research_library(claim.strip(), top_k=top_k)
                st.session_state.claim_text = claim.strip()
                if not retrieved:
                    st.session_state.claim_results = {
                        "items": [],
                        "supporting": [],
                        "contradicting": [],
                        "insufficient": [],
                        "excluded": [],
                        "relevant_count": 0,
                        "ambiguous_count": 0,
                        "excluded_irrelevant_count": 0,
                        "no_relevant_evidence": True,
                        "insufficient_message": (
                            "Insufficient evidence: no passages were retrieved from the "
                            "local corpus, so no model prediction was made. This does "
                            "not mean the claim is false."
                        ),
                    }
                else:
                    _render_loading_indicator(
                        loading_placeholder,
                        "Checking passage relevance and classifying relevant passages "
                        "with the local DeBERTa verifier...",
                    )
                    st.session_state.claim_results = classify_evidence(
                        claim.strip(), retrieved
                    )
            except Exception as exc:
                st.session_state.claim_error = str(exc)
            finally:
                loading_placeholder.empty()
                st.session_state["claim_verification_in_flight"] = False
                if is_running:
                    st.rerun()

    if st.session_state.get("claim_error"):
        st.error(f"Claim verification could not complete: {st.session_state.claim_error}")

    if "claim_results" not in st.session_state:
        st.caption(
            "The local SciFact DeBERTa checkpoint loads on the first verification request "
            "and is reused for subsequent requests."
        )
        return

    results = st.session_state.claim_results
    claim_text = st.session_state.get("claim_text", "")
    excluded = list(results.get("excluded") or [])
    render_divider()
    render_section_header("Passage-level results")
    st.write("Claim:", claim_text)
    if not results["items"]:
        message = results.get("insufficient_message") or (
            "The retrieved passages were not judged relevant to this claim, so no "
            "model prediction was made. This does not mean the claim is false."
        )
        render_empty_state("Insufficient evidence · No relevant passages found", message)
        if excluded:
            st.caption(
                f"Excluded {len(excluded)} unrelated passage(s) from classification."
            )
            _render_excluded_passages(excluded)
        return

    support_count = len(results["supporting"])
    contradict_count = len(results["contradicting"])
    nei_count = len(results["insufficient"])
    ambiguous_count = results.get(
        "ambiguous_count",
        sum(
            1
            for item in results["items"]
            if item.get("verification_status") == "needs_review"
        ),
    )
    relevant_count = results.get(
        "relevant_count",
        max(len(results["items"]) - ambiguous_count, 0),
    )
    if support_count and contradict_count:
        render_notice(
            "<strong>Mixed evidence:</strong> Retrieved passages include both supporting "
            "and contradicting predictions. This is a conflict in the retrieved corpus; "
            "no overall SUPPORT or CONTRADICT conclusion is produced.",
            "warning",
        )
    elif results.get("no_relevant_evidence"):
        render_notice(
            "<strong>Insufficient evidence:</strong> "
            + html.escape(str(results.get("insufficient_message") or "No relevant passages were confirmed.")),
            "info",
        )
    elif nei_count and not (support_count or contradict_count):
        render_notice(
            "<strong>Insufficient evidence:</strong> The available relevant passages did not "
            "provide enough evidence for the model to classify the claim as support or contradiction.",
            "info",
        )
    st.caption(
        f"Evaluated {relevant_count} relevant passage(s) with the local verifier: "
        f"{support_count} supporting, {contradict_count} contradicting, {nei_count} insufficient"
        f" (includes {ambiguous_count} needs-review gated). "
        f"Excluded {len(excluded)} unrelated passage(s). "
        "These are passage-level predictions, not a global claim verdict."
    )
    support_papers = summarize_passage_group(results["supporting"], label="supporting")
    contradict_papers = summarize_passage_group(
        results["contradicting"], label="contradicting"
    )
    nei_papers = summarize_passage_group(
        results["insufficient"], label="insufficient-evidence"
    )
    group_sentences = [
        summary["message"]
        for summary in (support_papers, contradict_papers, nei_papers)
        if summary["message"]
    ]
    if group_sentences:
        st.caption(
            "Grouped by source document: " + "; ".join(group_sentences) + ". "
            "Multiple passages from one paper are not independent studies; only "
            "unique-paper counts describe distinct source documents."
        )
    source_summary = summarize_retrieval_sources(results["items"])
    if source_summary["passage_count"]:
        st.caption(source_summary["message"])
    if excluded:
        _render_excluded_passages(excluded)

    for label, title, key in GROUPS:
        _render_prediction_group(title, label, results[key])


if __name__ == "__main__":
    render_claim_verification()
