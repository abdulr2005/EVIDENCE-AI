"""UI smoke tests for EVIDENCE-AI Streamlit interface."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def test_imports():
    """Test that all UI modules can be imported without errors."""
    # Test theme imports
    from app.styles.theme import apply_custom_css, render_page_header
    print("[OK] Theme module imports OK")

    # Test service imports
    from app.services.retrieval import get_index_and_chunks, get_embedding_client, search_research_library
    from app.services.pdf import extract_uploaded_pdf
    from app.services.agent import get_agent, run_research_query
    from app.services.document_chat import (
        chunk_pages, prepare_document_index, retrieve_document_context, generate_answer
    )
    print("[OK] Services module imports OK")

    # Test component imports
    from app.ui.components import (
        render_sidebar_navigation, render_chat_message, render_search_interface,
        render_pdf_uploader, render_pdf_preview, render_knowledge_base_stats
    )
    print("[OK] Components module imports OK")

    # Test page imports
    from app.ui.pages.workspace import render_workspace
    from app.ui.pages.research_assistant import render_research_assistant
    from app.ui.pages.explore_library import render_explore_library
    from app.ui.pages.review_research import render_review_research
    from app.ui.pages.claim_verification import render_claim_verification
    from app.ui.pages.external_research import render_external_research
    from app.ui.pages.settings import render_settings
    from app.ui.pages.paper_details import render_paper_details
    print("[OK] Pages module imports OK")

    # Test main app import
    import app
    print("[OK] Main app import OK")


def test_service_functions():
    """Test that service functions have correct signatures."""
    import inspect
    from app.services.retrieval import search_research_library, get_index_stats
    from app.services.pdf import extract_uploaded_pdf
    from app.services.agent import run_research_query

    # Check search_research_library signature
    sig = inspect.signature(search_research_library)
    params = list(sig.parameters.keys())
    assert 'query' in params, "search_research_library missing 'query' parameter"
    assert 'top_k' in params, "search_research_library missing 'top_k' parameter"
    print("[OK] search_research_library signature OK")

    # Check get_index_stats
    sig = inspect.signature(get_index_stats)
    assert len(sig.parameters) == 0, "get_index_stats should take no parameters"
    print("[OK] get_index_stats signature OK")

    # Check run_research_query
    sig = inspect.signature(run_research_query)
    params = list(sig.parameters.keys())
    assert 'agent' in params, "run_research_query missing 'agent' parameter"
    assert 'research_question' in params, "run_research_query missing 'research_question' parameter"
    print("[OK] run_research_query signature OK")


if __name__ == "__main__":
    print("Running UI smoke tests...\n")

    try:
        test_imports()
        print()
        test_service_functions()
        print()
        print("=" * 50)
        print("[OK] All UI smoke tests passed!")
    except Exception as e:
        print(f"\n[FAIL] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
