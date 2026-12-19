"""Reusable UI components for EVIDENCE-AI."""

import html
from pathlib import Path
from typing import Optional, Any

import streamlit as st

from app.services.chat_history import (
    ACTIVE_CONVERSATION_KEY,
    create_conversation,
    delete_conversation,
    get_conversations,
    select_conversation,
)
from app.services.config import get_index_path, is_api_configured
from app.styles.theme import (
    brand_lockup_html,
    init_theme,
    render_activity_item,
    render_breadcrumb,
    render_chat_message,
    render_divider,
    render_empty_state,
    render_evidence_panel,
    render_evidence_placeholder,
    render_link,
    render_meta_panel,
    render_notice,
    render_page_header,
    render_paper_header,
    render_passage,
    render_result_item,
    render_section_header,
    render_stat_item,
    render_subsection_header,
    render_topbar,
    toggle_theme,
)


def render_sidebar_navigation() -> str:
    """Render the compact sidebar navigation and return the selected page."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = "workspace"

    init_theme()

    st.sidebar.markdown(
        brand_lockup_html("sidebar-brand-lockup"),
        unsafe_allow_html=True,
    )

    conversations = get_conversations(st.session_state)
    if st.sidebar.button(
        "+ New Chat",
        key="workspace_new_chat",
        icon=":material/edit_square:",
        use_container_width=True,
        type="primary",
    ):
        create_conversation(st.session_state)
        st.session_state.current_page = "research_assistant"
        st.rerun()

    st.sidebar.markdown('<div class="sidebar-label">Chat history</div>', unsafe_allow_html=True)
    active_chat_id = st.session_state.get(ACTIVE_CONVERSATION_KEY)
    ordered_chats = sorted(
        conversations,
        key=lambda item: item.get("updated_at", item.get("created_at", "")),
        reverse=True,
    )
    for conversation in ordered_chats:
        title = str(conversation.get("title") or "New chat")
        button_title = title.replace("[", "(").replace("]", ")").replace("`", "'")
        title_col, delete_col = st.sidebar.columns([5, 1])
        with title_col:
            if st.button(
                button_title,
                key=f"workspace_select_chat_{conversation['id']}",
                use_container_width=True,
                type="primary" if conversation["id"] == active_chat_id else "secondary",
            ):
                select_conversation(st.session_state, conversation["id"])
                st.session_state.current_page = "research_assistant"
                st.rerun()
        with delete_col:
            if st.button(
                "",
                key=f"workspace_delete_chat_{conversation['id']}",
                icon=":material/delete_outline:",
                help=f"Delete {title}",
                type="tertiary",
            ):
                delete_conversation(st.session_state, conversation["id"])
                st.rerun()

    st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="sidebar-label">Research tools</div>', unsafe_allow_html=True)

    primary_pages = [
        ("Research Workspace", "workspace", ":material/grid_view:"),
        ("Research Assistant", "research_assistant", ":material/forum:"),
        ("Research Library", "explore_library", ":material/local_library:"),
        ("Claim Verification", "claim_verification", ":material/fact_check:"),
        ("Review My Research", "review_research", ":material/upload_file:"),
        ("External Research", "external_research", ":material/language:"),
    ]

    for label, key, icon in primary_pages:
        is_active = st.session_state.current_page == key
        if st.sidebar.button(
            label,
            key=f"nav_{key}",
            icon=icon,
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.current_page = key
            st.rerun()

    with st.sidebar.container(key="sidebar_bottom"):
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        settings_active = st.session_state.current_page == "settings"
        if st.button(
            "Settings",
            key="nav_settings",
            icon=":material/settings:",
            use_container_width=True,
            type="primary" if settings_active else "secondary",
        ):
            st.session_state.current_page = "settings"
            st.rerun()

        render_sidebar_theme_toggle()

    return st.session_state.current_page


def render_sidebar_theme_toggle():
    """Render the single Light/Dark theme control."""
    current = st.session_state.get("theme", "light")
    is_dark = current == "dark"
    label = "Light mode" if is_dark else "Dark mode"
    icon = ":material/light_mode:" if is_dark else ":material/dark_mode:"

    if st.button(
        label,
        key="sidebar_theme_toggle",
        icon=icon,
        use_container_width=True,
        type="secondary",
    ):
        toggle_theme()


def render_sidebar_status():
    """Render compact service status without loading the full corpus at startup."""
    api_ok = False
    try:
        api_ok = is_api_configured()
    except Exception:
        api_ok = False

    api_class = "sidebar-status-dot" if api_ok else "sidebar-status-dot off"
    api_text = "API configured" if api_ok else "API not configured"
    configured_path = Path(get_index_path())
    if not configured_path.is_absolute():
        configured_path = Path(__file__).resolve().parents[3] / configured_path
    library_ready = (configured_path / "index.faiss").is_file() and (
        configured_path / "chunks.json"
    ).is_file()
    library_class = "sidebar-status-dot" if library_ready else "sidebar-status-dot off"
    library_text = "Research library ready" if library_ready else "Research library unavailable"

    st.markdown(
        f'<div class="sidebar-status"><span class="{api_class}"></span>{api_text}</div>'
        f'<div class="sidebar-status"><span class="{library_class}"></span>{library_text}</div>',
        unsafe_allow_html=True,
    )


def render_search_interface(
    placeholder: str = "Enter your research question...",
    key_prefix: str = "search",
    show_top_k: bool = False,
    default_top_k: int = 5,
) -> tuple:
    """Render a compact search row.

    Returns:
        Tuple of (query, top_k, search_clicked)
    """
    if show_top_k:
        col_query, col_count, col_button = st.columns([6, 0.9, 1.1])
    else:
        col_query, col_button = st.columns([7, 1])
        col_count = None

    with col_query:
        query = st.text_input(
            "Search",
            placeholder=placeholder,
            key=f"{key_prefix}_query",
            label_visibility="collapsed",
        )

    top_k = default_top_k
    if show_top_k and col_count is not None:
        with col_count:
            top_k = st.number_input(
                "Results",
                min_value=1,
                max_value=50,
                value=default_top_k,
                step=1,
                key=f"{key_prefix}_top_k",
                label_visibility="collapsed",
            )

    with col_button:
        search_clicked = st.button(
            "Search",
            key=f"{key_prefix}_btn",
            type="primary",
            use_container_width=True,
        )

    return query, top_k, search_clicked


def render_pdf_uploader(key: str = "pdf_uploader") -> Optional[Any]:
    """Render a compact PDF upload control."""
    return st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        key=key,
        help="Upload a PDF research paper to extract its text locally.",
        label_visibility="collapsed",
    )


def render_pdf_preview(pdf_data: dict):
    """Render PDF extraction preview with safe, escaped structured elements."""
    if not pdf_data:
        return

    from app.services.pdf import (
        format_pdf_processing_summary,
        summarize_pdf_extraction,
    )

    summary = summarize_pdf_extraction(pdf_data)
    has_processing_metadata = bool(pdf_data.get("extraction")) or bool(
        summary["ocr_pages"]
        or summary["table_count"]
        or summary["equation_count"]
        or summary["warnings"]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        render_stat_item("File", pdf_data.get("file_name", "Not available"))
    with col2:
        render_stat_item("Pages", format_page_count(pdf_data.get("page_count", 0)))
    with col3:
        render_stat_item("Characters", f"{len(pdf_data.get('full_text', '')):,}")

    if has_processing_metadata:
        st.caption(format_pdf_processing_summary(pdf_data))
        if summary["warnings"]:
            with st.expander("PDF processing notes", expanded=False):
                for warning in summary["warnings"]:
                    st.text(str(warning))

    render_divider()
    render_subsection_header("Document Pages")
    pages = pdf_data.get("pages", [])

    if not pages:
        render_empty_state("No pages extracted", "This document appears to be empty or unreadable.")
        return

    for page in pages:
        if not isinstance(page, dict):
            continue
        page_num = page.get("page_number", 0)
        text = str(page.get("text", "") or "")
        page_extraction = page.get("extraction")
        ocr_marker = (
            " · OCR"
            if isinstance(page_extraction, dict) and page_extraction.get("ocr_used")
            else ""
        )
        with st.expander(
            f"Page {page_num} ({len(text):,} characters){ocr_marker}",
            expanded=False,
        ):
            if text.strip():
                st.text_area(
                    f"Page {page_num} content",
                    value=text,
                    height=180,
                    key=f"page_{page_num}",
                    disabled=True,
                    label_visibility="collapsed",
                )
            else:
                st.caption("No text content on this page.")

            page_tables = page.get("tables")
            if isinstance(page_tables, list) and page_tables:
                st.caption(f"Tables on this page: {len(page_tables)}")
                for table_index, table in enumerate(page_tables, start=1):
                    if not isinstance(table, dict):
                        continue
                    table_text = str(table.get("text") or "")
                    if not table_text and isinstance(table.get("rows"), list):
                        from ingestion.structured_chunks import render_table_markdown

                        table_text = render_table_markdown(table["rows"])
                    if not table_text:
                        continue
                    row_count = table.get("row_count")
                    column_count = table.get("column_count")
                    if isinstance(row_count, int) and isinstance(column_count, int):
                        st.caption(
                            f"Table {table_index} · {row_count} rows × "
                            f"{column_count} columns"
                        )
                    else:
                        st.caption(f"Table {table_index}")
                    st.text(table_text)

            page_equations = page.get("equations")
            if isinstance(page_equations, list) and page_equations:
                st.caption(
                    f"Equations on this page (verbatim): {len(page_equations)}"
                )
                for equation in page_equations:
                    if not isinstance(equation, dict):
                        continue
                    equation_text = str(equation.get("text") or "")
                    if equation_text:
                        st.text(equation_text)


def format_page_count(count: int) -> str:
    """Format page count for display."""
    return f"{count} page{'s' if count != 1 else ''}"


def render_config_status(config: dict):
    """Render configuration status without exposing credential values."""
    rows = [
        ("Embedding model", config.get("embedding_model", "Not available")),
        ("LLM model", config.get("llm_model", "Not available")),
        ("Index path", config.get("index_path", "Not available")),
        ("Retrieval top-k", config.get("retrieval_top_k", "Not available")),
        (
            "API key",
            "Configured" if config.get("api_key_configured") else "Not configured",
        ),
    ]
    body = "".join(
        f'<div class="meta-row"><span class="meta-key">{html.escape(str(k))}</span>'
        f'<span class="meta-value">{html.escape(str(v))}</span></div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="meta-panel"><div class="meta-panel-title">Runtime configuration</div>'
        f"{body}</div>",
        unsafe_allow_html=True,
    )


def render_knowledge_base_stats(stats: dict):
    """Render knowledge-base statistics."""
    if stats.get("error"):
        render_notice(f"Unable to load index statistics: {stats['error']}", "warning")
        return

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_stat_item("Text chunks", f"{stats.get('total_chunks', 0):,}")
    with col2:
        render_stat_item("Vectors", f"{stats.get('total_vectors', 0):,}")
    with col3:
        render_stat_item("Documents", f"{stats.get('unique_documents', 0):,}")
    with col4:
        year_range = stats.get("year_range", {})
        min_year = year_range.get("min")
        max_year = year_range.get("max")
        year_str = f"{min_year}–{max_year}" if min_year and max_year else "Not available"
        render_stat_item("Year range", year_str)

    index_path = stats.get("index_path", "")
    if index_path:
        st.caption(f"Index location: {index_path}")


__all__ = [
    "render_sidebar_navigation",
    "render_sidebar_status",
    "render_sidebar_theme_toggle",
    "render_search_interface",
    "render_pdf_uploader",
    "render_pdf_preview",
    "format_page_count",
    "render_config_status",
    "render_knowledge_base_stats",
    "render_activity_item",
    "render_breadcrumb",
    "render_chat_message",
    "render_divider",
    "render_empty_state",
    "render_evidence_panel",
    "render_evidence_placeholder",
    "render_link",
    "render_meta_panel",
    "render_notice",
    "render_page_header",
    "render_paper_header",
    "render_passage",
    "render_result_item",
    "render_section_header",
    "render_stat_item",
    "render_subsection_header",
    "render_topbar",
    "toggle_theme",
]
