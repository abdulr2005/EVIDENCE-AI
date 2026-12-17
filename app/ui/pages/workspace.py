"""Research Workspace home page and product hub."""

from __future__ import annotations

import streamlit as st

from app.services.chat_history import (
    get_conversations,
    select_conversation,
)
from app.styles.theme import (
    BRAND_LOGO_SVG,
    render_section_header,
    render_workspace_header,
)


WORKFLOWS = (
    (
        "Research Assistant",
        "Ask questions across the local research library or an attached paper.",
        "research_assistant",
        "Open Research Assistant",
    ),
    (
        "Research Library",
        "Search indexed papers and inspect passages, metadata, and sources.",
        "explore_library",
        "Browse the library",
    ),
    (
        "Claim Verification",
        "Compare a scientific claim with retrieved evidence from the corpus.",
        "claim_verification",
        "Verify a claim",
    ),
    (
        "Review My Research",
        "Extract source-matched claims from a paper you upload.",
        "review_research",
        "Review a paper",
    ),
)


def _open_page(page: str) -> None:
    st.session_state.current_page = page
    st.rerun()


def _render_research_tools() -> None:
    render_section_header("Research tools")
    with st.container(key="workspace_tools_grid"):
        for row_start in range(0, len(WORKFLOWS), 2):
            row_columns = st.columns(2)
            for offset, (title, description, page, action) in enumerate(
                WORKFLOWS[row_start:row_start + 2]
            ):
                with row_columns[offset]:
                    with st.container(border=True, key=f"workspace_tool_card_{page}"):
                        st.subheader(title)
                        st.write(description)
                        if st.button(
                            action,
                            key=f"workspace_open_{page}",
                            use_container_width=True,
                        ):
                            _open_page(page)


def _render_recent_conversations() -> None:
    conversations = sorted(
        get_conversations(st.session_state),
        key=lambda item: item.get("updated_at", item.get("created_at", "")),
        reverse=True,
    )
    recent = [item for item in conversations if item.get("messages")][:3]

    if not recent:
        with st.container(key="workspace_empty_state"):
            st.markdown(
                f'<div class="workspace-empty-state">'
                f'<div class="workspace-empty-logo">{BRAND_LOGO_SVG}</div>'
                f'<p class="workspace-empty-title">No conversations yet</p>'
                f'<p class="workspace-empty-text">Start a research question and your '
                f"recent conversations will appear here.</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if st.button("Start Conversation", key="workspace_start_chat", type="primary"):
                _open_page("research_assistant")
        return

    for conversation in recent:
        with st.container(border=True, key=f"workspace_recent_card_{conversation['id']}"):
            st.markdown(f"**{conversation.get('title') or 'New chat'}**")
            st.caption(f"{len(conversation['messages'])} messages")
            if st.button(
                "Open conversation",
                key=f"workspace_recent_{conversation['id']}",
                use_container_width=True,
            ):
                select_conversation(st.session_state, conversation["id"])
                _open_page("research_assistant")


def render_workspace():
    """Render the product hub; conversational work lives in Research Assistant."""
    render_workspace_header(
        "Research Workspace",
        "Home for research tools and recent conversations.",
    )

    with st.container(key="workspace_dashboard"):
        tools_col, recent_col = st.columns([2, 1])
        with tools_col:
            _render_research_tools()
        with recent_col:
            with st.container(border=True, key="workspace_recent_container"):
                render_section_header("Recent conversations")
                _render_recent_conversations()


if __name__ == "__main__":
    render_workspace()
