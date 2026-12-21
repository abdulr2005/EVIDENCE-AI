"""Literature Explorer page - search results and selected evidence."""

import html
from datetime import datetime

import streamlit as st

from app.styles.theme import (
    render_breadcrumb,
    render_empty_state,
    render_evidence_panel,
    render_evidence_placeholder,
    render_page_header,
    render_section_header,
    render_topbar,
)
from app.services.retrieval import build_paper_record, search_research_library
from retrieval.retriever import summarize_retrieval_sources

SOURCE_LABELS = {
    "abstract": "Abstract",
    "body_text": "Body text",
    "full_text": "Full text",
}

SORT_OPTIONS = ["Relevance", "Newest first", "Oldest first"]


def _source_label(value: str) -> str:
    if not value:
        return "Not available"
    return SOURCE_LABELS.get(value, value.replace("_", " ").title())


def _record_activity(title: str, description: str):
    if "recent_activity" not in st.session_state:
        st.session_state.recent_activity = []
    st.session_state.recent_activity.append(
        {
            "title": title,
            "description": description,
            "timestamp": datetime.now().strftime("%b %d, %H:%M"),
        }
    )
    st.session_state.recent_activity = st.session_state.recent_activity[-8:]


def _filtered_results(results: list, year_filter: str, source_filter: str, sort_by: str) -> list:
    filtered = list(results)

    if year_filter != "All years":
        try:
            selected_year = int(year_filter)
            filtered = [
                item for item in filtered if item.get("publication_year") == selected_year
            ]
        except ValueError:
            pass

    if source_filter != "All sources":
        wanted = source_filter.lower()
        filtered = [
            item
            for item in filtered
            if str(item.get("source_type", "")).lower() == wanted
        ]

    if sort_by == "Newest first":
        filtered.sort(key=lambda item: item.get("publication_year") or 0, reverse=True)
    elif sort_by == "Oldest first":
        filtered.sort(key=lambda item: item.get("publication_year") or 9999)

    return filtered


def _open_paper_details(result: dict, *, anchor_chunk: str | None = None) -> None:
    """Open the full Paper Details page, preserving the explorer context."""
    paper = build_paper_record(result.get("doc_id"), evidence=result)
    if not paper:
        st.error("Paper metadata is not available.")
        return
    st.session_state.selected_paper = paper
    st.session_state.paper_return_target = {
        "page": "explore_library",
        "chunk_id": anchor_chunk or result.get("chunk_id"),
        "query": str(st.session_state.get("explore_query_text") or ""),
    }
    st.session_state.explore_restore_scroll = bool(anchor_chunk or result.get("chunk_id"))
    st.session_state.current_page = "paper_details"
    st.rerun()


def _render_result(result: dict, index: int, selected: bool):
    """Render one selectable result row.

    The entire card selects the paper; the separate "View Paper Details"
    action opens the full detail page and never conflicts with selection.
    """
    title = result.get("title", "Untitled")
    year = result.get("publication_year") or "Not available"
    doi = result.get("doi") or "Not available"
    section = result.get("section") or "Not available"
    source = _source_label(result.get("source_type"))
    score = float(result.get("similarity_score", 0))
    text = result.get("text", "")
    excerpt = text[:300] + ("..." if len(text) > 300 else "")

    suffix = "sel" if selected else "unsel"
    with st.container(key=f"result_{index}_{suffix}"):
        # Invisible full-card overlay: the whole card is one click target.
        if st.button(
            f"Select {title}",
            key=f"resultselect_{index}",
            use_container_width=True,
        ):
            st.session_state.explore_selected_chunk = result.get("chunk_id")
            st.rerun()

        meta_parts = [
            f"Year {html.escape(str(year))}",
            f"Section {html.escape(str(section))}",
            f"Source {html.escape(source)}",
            f"Similarity {score:.3f}",
        ]
        if doi != "Not available":
            meta_parts.append(f"DOI {html.escape(str(doi))}")
        st.markdown(
            f'<div class="result-title">{html.escape(str(title))}</div>'
            f'<div class="result-meta">{" · ".join(meta_parts)}</div>'
            f'<div class="result-text">{html.escape(excerpt)}</div>',
            unsafe_allow_html=True,
        )
        detail_cols = st.columns([3.4, 1.3])
        with detail_cols[1]:
            if st.button(
                "View Paper Details",
                key=f"resultdetails_{index}",
                use_container_width=True,
            ):
                _open_paper_details(result)

        if selected:
            st.caption(f"Selected for the evidence panel · {str(title)[:60]}")


def _restore_explorer_scroll(selected_chunk: str | None) -> None:
    """Best-effort scroll restore to the previously selected result card.

    The explorer keeps query, results, and selection in session state, so this
    only scrolls the viewport; it never re-runs the search or loses context.
    """
    if not selected_chunk:
        return
    if not st.session_state.pop("explore_restore_scroll", False):
        return
    filtered = st.session_state.get("explore_filtered_chunks")
    if not isinstance(filtered, list):
        return
    try:
        position = filtered.index(str(selected_chunk)) + 1
    except ValueError:
        return
    try:
        import streamlit.components.v1 as components

        components.html(
            "<script>try{const d=window.parent.document;"
            f"const el=d.querySelector('.st-key-result_{position}_sel')||"
            f"d.querySelector('.st-key-result_{position}_unsel');"
            "if(el){el.scrollIntoView({block:'center'});}}catch(e){}</script>",
            height=0,
        )
    except Exception:
        return


def render_explore_library():
    """Render the Literature Explorer."""
    render_topbar("Literature Explorer", "Local semantic retrieval")

    render_breadcrumb([("Research Workspace", False), ("Literature Explorer", True)])
    render_page_header(
        "Literature Explorer",
        "Search indexed passages, inspect the evidence source, and open the parent paper.",
    )

    search_col, button_col = st.columns([7, 1])
    with search_col:
        query = st.text_input(
            "Search the corpus",
            placeholder="Search the indexed literature, e.g. reversible 4D printing actuation",
            key="explore_query",
            label_visibility="collapsed",
        )
    with button_col:
        search_clicked = st.button(
            "Search",
            key="explore_search_btn",
            type="primary",
            use_container_width=True,
        )

    results = st.session_state.get("explore_results")
    result_years = sorted(
        {
            str(item.get("publication_year"))
            for item in (results or [])
            if item.get("publication_year")
        },
        reverse=True,
    )
    result_sources = sorted(
        {
            str(item.get("source_type"))
            for item in (results or [])
            if item.get("source_type")
        }
    )

    filter_cols = st.columns([1, 1.2, 1.2])
    with filter_cols[0]:
        year_filter = st.selectbox(
            "Year",
            ["All years"] + result_years,
            key="explore_year_filter",
        )
    with filter_cols[1]:
        source_options = ["All sources"] + result_sources
        source_filter = st.selectbox(
            "Evidence source",
            source_options,
            key="explore_source_filter",
            format_func=lambda value: "All sources" if value == "All sources" else _source_label(value),
        )
    with filter_cols[2]:
        sort_by = st.selectbox("Sort by", SORT_OPTIONS, key="explore_sort")

    autorun = st.session_state.pop("explore_autorun", False)
    if (search_clicked or autorun) and query.strip():
        with st.spinner("Searching the local corpus..."):
            try:
                fetched = search_research_library(query.strip(), top_k=10)
                st.session_state.explore_results = fetched
                st.session_state.explore_query_text = query.strip()
                st.session_state.explore_selected_chunk = None
                _record_activity("Literature search", query.strip()[:90])
            except Exception as exc:
                st.error(f"Search failed: {exc}")
                st.session_state.explore_results = []
                st.session_state.explore_selected_chunk = None
    elif search_clicked and not query.strip():
        st.warning("Enter a search query first.")

    results = st.session_state.get("explore_results")
    if results is None:
        st.markdown(
            '<p class="caption-text" style="margin-top:0.6rem;">Search the configured '
            "local corpus to retrieve passages. Results include the source section, "
            "similarity score, and document identifiers available in the index.</p>",
            unsafe_allow_html=True,
        )
        return

    query_text = st.session_state.get("explore_query_text", "")
    filtered = _filtered_results(results, year_filter, source_filter, sort_by)

    render_section_header("Results")
    if query_text:
        st.markdown(
            f'<p class="caption-text" style="margin-bottom:0.45rem;">{len(filtered)} of '
            f"{len(results)} retrieved passages for "
            f'<strong style="color:var(--text-secondary);">{html.escape(query_text)}</strong></p>',
            unsafe_allow_html=True,
        )

    if not filtered:
        render_empty_state(
            "No passages match these filters",
            "Adjust the year or evidence-source filter, or run a broader search.",
        )
        return

    source_summary = summarize_retrieval_sources(filtered)
    st.caption(source_summary["message"])

    selected_chunk = st.session_state.get("explore_selected_chunk")
    selected_result = next(
        (item for item in filtered if item.get("chunk_id") == selected_chunk), None
    )

    list_col, inspector_col = st.columns([2.55, 1])
    st.session_state.explore_filtered_chunks = [
        item.get("chunk_id") for item in filtered if item.get("chunk_id")
    ]
    with list_col:
        for index, result in enumerate(filtered, 1):
            _render_result(result, index, selected=result.get("chunk_id") == selected_chunk)

    with inspector_col:
        if selected_result:
            render_evidence_panel(selected_result)
            if st.button("View Paper Details", key="open_paper_details", use_container_width=True):
                _open_paper_details(selected_result)
        else:
            render_evidence_placeholder()

    _restore_explorer_scroll(selected_chunk)

    with st.expander("Search notes", expanded=False):
        st.markdown(
            """
            - Retrieval covers the configured local corpus only. No external search is performed.
            - A missing local match does not mean the research does not exist.
            - Similarity is cosine similarity between the query embedding and the indexed passage.
            - Section and evidence-source labels come directly from the indexed chunk metadata.
            """
        )


if __name__ == "__main__":
    render_explore_library()
