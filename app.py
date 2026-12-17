"""EVIDENCE-AI Streamlit Application Entry Point."""

import streamlit as st
from app.styles.theme import apply_custom_css, init_theme
from app.ui.components import render_sidebar_navigation
from app.ui.pages.workspace import render_workspace
from app.ui.pages.research_assistant import render_research_assistant
from app.ui.pages.explore_library import render_explore_library
from app.ui.pages.review_research import render_review_research
from app.ui.pages.claim_verification import render_claim_verification
from app.ui.pages.external_research import render_external_research
from app.ui.pages.settings import render_settings
from app.ui.pages.paper_details import render_paper_details


def main():
    """Main application entry point."""
    # Page config
    st.set_page_config(
        page_title="Verity Research",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': "Verity Research — Evidence-Based Research Intelligence"
        }
    )

    # Apply custom styling
    apply_custom_css()

    # Initialize theme (must be called before rendering any content)
    init_theme()

    # Render sidebar and get current page
    current_page = render_sidebar_navigation()

    # Route to appropriate page
    page_renderers = {
        "workspace": render_workspace,
        "research_assistant": render_research_assistant,
        "explore_library": render_explore_library,
        "review_research": render_review_research,
        "claim_verification": render_claim_verification,
        "external_research": render_external_research,
        "settings": render_settings,
        "paper_details": render_paper_details,
    }

    renderer = page_renderers.get(current_page)
    if renderer:
        renderer()
    else:
        st.error(f"Unknown page: {current_page}")


if __name__ == "__main__":
    main()
