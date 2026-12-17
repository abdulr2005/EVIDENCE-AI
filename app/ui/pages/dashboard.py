"""Dashboard page for EVIDENCE-AI."""

import streamlit as st
from app.styles.theme import (
    render_page_header, render_section_header, render_subsection_header,
    render_divider, render_notice, render_stat_item
)
from app.ui.components import render_knowledge_base_stats, render_link
from app.services.retrieval import get_index_stats


def render_dashboard():
    """Render the Dashboard page."""
    render_page_header(
        "EVIDENCE-AI",
        "A multidisciplinary Research Intelligence Platform for evidence-based research."
    )

    render_divider()

    # Welcome section
    st.markdown('''
    <div class="body-text">
        This platform helps researchers explore scientific literature, verify claims,
        and generate evidence-grounded reports using a curated corpus of 5,000 Elsevier
        Open Access papers (CC-BY licensed) with 237,185 semantically indexed passages.
    </div>
    ''', unsafe_allow_html=True)

    render_divider()

    # Main workflows
    render_section_header("Main Workflows")

    workflows = [
        ("Research Assistant", "Ask research questions and get evidence-grounded answers from the local corpus.", "research_assistant"),
        ("Research Library", "Search and browse 237,000+ passages from 5,000 papers with semantic search.", "explore_library"),
        ("Review My Research", "Upload PDFs to extract text and prepare for claim verification.", "review_research"),
        ("Claim Verification", "Classify retrieved passages with the local DeBERTa checkpoint and inspect their sources.", "claim_verification"),
    ]

    for title, desc, page_key in workflows:
        col1, col2 = st.columns([1, 6])
        with col1:
            # Use a button styled as a link
            if st.button(title, key=f"dash_{page_key}", use_container_width=False):
                st.session_state.current_page = page_key
                st.rerun()
        with col2:
            st.markdown(f'<p class="caption-text">{desc}</p>', unsafe_allow_html=True)

    render_divider()

    # Knowledge Base Statistics
    render_section_header("Knowledge Base")
    stats = get_index_stats()
    render_knowledge_base_stats(stats)

    render_divider()

    # Feature Status
    render_section_header("Feature Status")

    features = [
        ("Semantic Search (Local Corpus)", "implemented"),
        ("PDF Text Extraction", "implemented"),
        ("Evidence Retrieval", "implemented"),
        ("Grounded Research Answers", "implemented"),
        ("Passage-Level Claim Classification", "implemented"),
        ("Follow-up Context", "implemented"),
        ("Token Streaming", "upcoming"),
        ("External Web Search", "upcoming"),
        ("Uploaded-PDF Consent", "implemented"),
        ("PDF Claim Extraction", "implemented"),
    ]

    for name, status in features:
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f'<p class="body-text">{name}</p>', unsafe_allow_html=True)
        with col2:
            if status == "implemented":
                st.markdown('<span class="status-text status-available">Available</span>', unsafe_allow_html=True)
            elif status == "preview":
                st.markdown('<span class="status-text status-preview">Preview</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-text status-planned">Planned</span>', unsafe_allow_html=True)

    render_divider()

    # Important Notices
    render_notice(
        """
        <strong>Important Limitations:</strong>
        <ul style="margin: 0.5rem 0 0 1.25rem; padding: 0;">
            <li>Claim labels are passage-level DeBERTa predictions. The displayed softmax confidence is not calibrated and is not a scientific verdict.</li>
            <li>Search covers the configured local research corpus. No local match does not prove no research exists.</li>
            <li>External web search is not connected. Uploaded-document embedding and answer calls require the in-page consent control.</li>
        </ul>
        """,
        "warning"
    )


if __name__ == "__main__":
    render_dashboard()
