"""Paper Details page - detailed academic paper view."""

import html

import streamlit as st

from app.styles.theme import (
    render_breadcrumb,
    render_empty_state,
    render_meta_panel,
    render_notice,
    render_page_header,
    render_paper_header,
    render_passage,
    render_topbar,
)

METHOD_SECTION_HINTS = (
    "method",
    "methodology",
    "materials and methods",
    "experimental",
    "study design",
    "cohort",
    "participants",
    "subjects",
    "sample",
    "procedure",
    "protocol",
)

CLAIM_PHRASES = (
    "we found",
    "we observed",
    "we demonstrate",
    "we show",
    "our results",
    "the results indicate",
    "significantly",
    "p < 0.05",
    "we conclude",
    "conclusion",
    "evidence suggests",
)


def _section_matches(chunk: dict, hints) -> bool:
    section = str(chunk.get("section") or "").lower()
    return any(hint in section for hint in hints)


def _paper_sections(paper: dict) -> list:
    return paper.get("sections") or []


def _render_passages(chunks: list, limit: int = 6):
    for chunk in chunks[:limit]:
        render_passage(chunk.get("section") or "Unspecified", chunk.get("text") or "")


def _overview_tab(paper: dict):
    chunks = paper.get("chunks") or []
    abstract = [
        chunk
        for chunk in chunks
        if str(chunk.get("section") or "").lower() in ("abstract", "summary")
    ]
    if abstract:
        st.markdown('<div class="subsection-title">Abstract</div>', unsafe_allow_html=True)
        _render_passages(abstract, limit=3)
    else:
        st.markdown(
            '<p class="caption-text">Abstract text is not available in the indexed corpus for this paper.</p>',
            unsafe_allow_html=True,
        )

    intro = [
        chunk
        for chunk in chunks
        if str(chunk.get("section") or "").lower() in ("introduction", "background")
    ]
    if not intro:
        body = [chunk for chunk in chunks if chunk.get("source_type") == "body_text"]
        intro = body[:2]
    if intro:
        st.markdown('<div class="subsection-title">Background</div>', unsafe_allow_html=True)
        _render_passages(intro, limit=2)


def _methods_tab(paper: dict):
    chunks = paper.get("chunks") or []
    methods = [chunk for chunk in chunks if _section_matches(chunk, METHOD_SECTION_HINTS)]
    if methods:
        _render_passages(methods, limit=6)
    else:
        st.markdown(
            '<p class="caption-text">No methods or cohort content is available in the '
            "indexed text for this paper.</p>",
            unsafe_allow_html=True,
        )


def _claims_tab(paper: dict):
    render_notice(
        "<strong>Passage candidates:</strong> The passages below are simple text matches, "
        "not extracted or validated claims. Use Claim Verification to test a specific "
        "claim against retrieved passages with the local DeBERTa model.",
        "info",
    )
    chunks = paper.get("chunks") or []
    candidates = [
        chunk
        for chunk in chunks
        if any(phrase in str(chunk.get("text") or "").lower() for phrase in CLAIM_PHRASES)
    ]
    if candidates:
        st.markdown(
            '<p class="caption-text">Heuristic candidates · not verified claims</p>',
            unsafe_allow_html=True,
        )
        _render_passages(candidates, limit=5)
    else:
        st.markdown(
            '<p class="caption-text">No extracted claims are available for this paper.</p>',
            unsafe_allow_html=True,
        )


def _evidence_alignment(paper: dict):
    st.markdown('<div class="subsection-title">Evidence alignment</div>', unsafe_allow_html=True)
    evidence = paper.get("evidence")
    if not evidence:
        st.markdown(
            '<p class="caption-text">No evidence passage is linked to this paper. Open the '
            "paper from a Literature Explorer result to keep its selected passage.</p>",
            unsafe_allow_html=True,
        )
        return

    score = float(evidence.get("similarity_score", 0))
    section = evidence.get("section") or "Not available"
    st.markdown(
        f'<p class="caption-text">Selected passage · similarity {score:.3f} · '
        f"section {html.escape(str(section))}</p>",
        unsafe_allow_html=True,
    )
    render_passage(section, evidence.get("text") or "")


def render_paper_details():
    """Render the Paper Details page."""
    paper = st.session_state.get("selected_paper")

    if not paper:
        render_topbar("Paper Details", "No paper selected")
        render_breadcrumb([("Research Workspace", False), ("Paper Details", True)])
        render_page_header("Paper Details")
        render_empty_state(
            "No paper selected",
            "Open a paper from a Literature Explorer result to view its indexed content.",
        )
        if st.button("Go to Literature Explorer", key="paper_empty_go", type="primary"):
            st.session_state.current_page = "explore_library"
            st.rerun()
        return

    render_topbar("Paper Details", "Indexed local corpus")

    # Obvious return path that preserves the previous search context. The
    # explorer keeps its query, results, and selected evidence in session
    # state, so returning never requires repeating the search.
    with st.container(key="paper_back_row"):
        if st.button(
            "← Back to Search Results",
            key="paper_back_to_results",
            help="Return to the Literature Explorer with your query, results, and selected evidence preserved.",
        ):
            st.session_state.current_page = "explore_library"
            return_target = st.session_state.get("paper_return_target") or {}
            st.session_state.explore_restore_scroll = bool(return_target.get("chunk_id"))
            st.rerun()

    render_breadcrumb(
        [
            ("Research Workspace", False),
            ("Literature Explorer", False),
            ("Paper Details", True),
        ]
    )

    render_paper_header(paper)

    main_col, side_col = st.columns([2.35, 1])

    with main_col:
        tab_overview, tab_methods, tab_claims = st.tabs(
            ["Overview & Abstract", "Methods & Cohort", "Extracted Claims"]
        )
        with tab_overview:
            _overview_tab(paper)
        with tab_methods:
            _methods_tab(paper)
        with tab_claims:
            _claims_tab(paper)

        if paper.get("evidence"):
            _evidence_alignment(paper)

    with side_col:
        sections = _paper_sections(paper)
        source_types = paper.get("source_types") or []
        subject_areas = paper.get("subject_areas") or []
        render_meta_panel(
            "Study metadata",
            [
                ("Publication year", paper.get("publication_year") or "Not available"),
                ("DOI", paper.get("doi") or "Not available"),
                ("Document ID", paper.get("doc_id") or "Not available"),
                ("Subject areas", ", ".join(subject_areas) if subject_areas else "Not available"),
                ("Evidence sources", ", ".join(source_types) if source_types else "Not available"),
                ("Indexed chunks", paper.get("chunk_count", "Not available")),
                ("Sections indexed", str(len(sections)) if sections else "Not available"),
            ],
        )
        st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
        archive_members = paper.get("archive_members") or []
        render_meta_panel(
            "Source information",
            [
                ("Corpus", "Local FAISS index"),
                (
                    "Archive member",
                    archive_members[0] if archive_members else "Not available",
                ),
                ("Authors", ", ".join(paper.get("authors") or []) or "Not available"),
            ],
        )
        doi = paper.get("doi")
        if doi:
            st.markdown(
                f'<p style="margin-top:0.5rem;"><a class="link-text" '
                f'href="https://doi.org/{html.escape(str(doi))}" target="_blank" '
                f'rel="noopener">Open DOI</a></p>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    render_paper_details()
