"""External Research page - placeholder for planned web integration."""

import streamlit as st

from app.styles.theme import (
    render_breadcrumb,
    render_divider,
    render_notice,
    render_page_header,
    render_section_header,
    render_topbar,
)


def render_external_research():
    """Render the External Research placeholder."""
    render_topbar("External Research", "Planned")
    render_breadcrumb([("Research Workspace", False), ("External Research", True)])
    render_page_header(
        "External Research",
        "External search and consent-based routing are planned. No external source is queried today.",
    )

    render_notice(
        "<strong>Not implemented.</strong> This page contains no results because external "
        "search is not connected. Use the Research Library for local corpus retrieval.",
        "warning",
    )

    render_divider()
    render_section_header("Planned capabilities")
    capabilities = [
        ("External search", "PubMed, arXiv, Semantic Scholar, or similar sources via explicit APIs."),
        ("Consent routing", "No external request without explicit user approval."),
        ("Source assessment", "Peer-review status and source metadata where available."),
        ("Cross-reference", "Compare external findings with the local corpus."),
    ]
    st.markdown(
        '<div class="meta-panel"><div class="meta-panel-title">Roadmap</div>'
        + "".join(
            f'<div class="meta-row"><span class="meta-key">{name}</span>'
            f'<span class="meta-value">Planned</span></div>'
            for name, _ in capabilities
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="caption-text" style="margin-top:0.5rem;">'
        + " ".join(description for _, description in capabilities)
        + "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render_external_research()
