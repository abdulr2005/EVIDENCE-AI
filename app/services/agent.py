"""UI-facing service wrapper for the agent backend."""

from typing import Optional, Callable

import streamlit as st

from agent.runtime import create_agent
from agent.state import AgentState
from app.services.config import (
    get_index_info,
    get_llm_model,
    get_retrieval_top_k,
    is_api_configured,
    load_runtime_config,
)


@st.cache_resource(show_spinner=False)
def get_agent(_predict_fn: Optional[Callable] = None):
    """Create the research graph; the local DeBERTa adapter is the default."""
    load_runtime_config()

    try:
        agent = create_agent(predict_fn=_predict_fn)
        return agent
    except ValueError as e:
        if "OpenRouter API key" in str(e):
            raise RuntimeError(
                "OpenRouter API key not configured. Please check your .env file."
            ) from e
        if "LLM model" in str(e):
            raise RuntimeError(
                "LLM model not configured. Please set OPENROUTER_MODEL in .env."
            ) from e
        raise RuntimeError(f"Configuration error: {e}") from e
    except FileNotFoundError as e:
        raise RuntimeError(
            "FAISS index not found. Please check FAISS_INDEX_PATH in .env."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Failed to initialize agent: {e}") from e


def _analysis_type(question: str) -> str:
    lowered = question.lower()
    if any(term in lowered for term in ("gap", "limitation", "underexplored", "missing evidence", "future research")):
        return "gap_analysis"
    if any(term in lowered for term in ("compare", "comparison", "contrast", "differences between")):
        return "literature_comparison"
    if any(term in lowered for term in ("summarize", "summary", "overview", "main findings")):
        return "paper_summary"
    return "research_question"


def run_research_query(
    agent,
    research_question: str,
    *,
    intent: str = "research",
    history: Optional[list[dict]] = None,
    use_external_search: bool = False,
    structured_output: Optional[bool] = None,
    sufficiency_status: Optional[str] = None,
    uncovered_terms: Optional[list[str]] = None,
) -> dict:
    """Run a research query through the agent workflow."""
    if not research_question or not research_question.strip():
        raise ValueError("Research question cannot be empty")

    if structured_output is None:
        from app.services.config import is_structured_output_enabled

        structured_output = is_structured_output_enabled()

    initial_state: AgentState = {
        "research_question": research_question.strip(),
        "intent": intent,
        "analysis_type": _analysis_type(research_question),
        "conversation_history": (history or [])[-6:],
    }
    if use_external_search:
        initial_state["use_external_search"] = True
    if structured_output:
        initial_state["structured_output"] = True
    if sufficiency_status:
        initial_state["sufficiency_status"] = str(sufficiency_status)
    if uncovered_terms:
        initial_state["uncovered_terms"] = list(uncovered_terms)

    try:
        return agent.invoke(initial_state)
    except Exception as e:
        raise RuntimeError(f"Agent execution failed: {e}") from e


def run_research_query_stream(
    agent,
    research_question: str,
    *,
    intent: str = "research",
    history: Optional[list[dict]] = None,
    use_external_search: bool = False,
    structured_output: Optional[bool] = None,
    external_evidence: Optional[list[dict]] = None,
    request_id: Optional[str] = None,
    sufficiency_status: Optional[str] = None,
    uncovered_terms: Optional[list[str]] = None,
):
    """Stream a research query through the LangGraph workflow.

    Yields workflow events as dictionaries:
      - {"type": "status", "stage": ..., "message": ...}
      - {"type": "token", "text": ...} for real model output chunks
      - {"type": "external_sources", "sources": [...]} for retrieved external records
      - {"type": "error", "stage": ..., "message": ...}
      - {"type": "update", "node": ..., "keys": [...]}
      - {"type": "final", "result": {...}} once the graph completes
    """
    if not research_question or not research_question.strip():
        raise ValueError("Research question cannot be empty")

    if structured_output is None:
        from app.services.config import is_structured_output_enabled

        structured_output = is_structured_output_enabled()

    initial_state: AgentState = {
        "research_question": research_question.strip(),
        "intent": intent,
        "analysis_type": _analysis_type(research_question),
        "conversation_history": (history or [])[-6:],
        "stream_generation": True,
    }
    if use_external_search:
        initial_state["use_external_search"] = True
    if structured_output:
        initial_state["structured_output"] = True
    if external_evidence:
        initial_state["external_evidence"] = external_evidence
    if request_id:
        initial_state["request_id"] = request_id
    if sufficiency_status:
        initial_state["sufficiency_status"] = str(sufficiency_status)
    if uncovered_terms:
        initial_state["uncovered_terms"] = list(uncovered_terms)

    def _events():
        accumulated: dict = {}
        try:
            for mode, payload in agent.stream(
                initial_state,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom" and isinstance(payload, dict):
                    yield payload
                elif mode == "updates" and isinstance(payload, dict):
                    for node, update in payload.items():
                        if isinstance(update, dict):
                            accumulated.update(update)
                            yield {
                                "type": "update",
                                "node": node,
                                "keys": sorted(update.keys()),
                            }
        except Exception as exc:
            raise RuntimeError(f"Agent execution failed: {exc}") from exc
        if not accumulated.get("final_report"):
            accumulated.setdefault(
                "final_report",
                "No answer was returned by the research workflow.",
            )
        yield {"type": "final", "result": accumulated}

    return _events()


def get_agent_config() -> dict:
    """Get current agent configuration for display in settings."""
    load_runtime_config()
    from app.services.config import is_query_planning_enabled
    from app.services.scholarly_search import external_search_status

    try:
        external = external_search_status()
    except Exception:
        external = {
            "enabled": False,
            "providers": [],
            "provider_labels": [],
            "max_results": 5,
        }
    try:
        index_info = get_index_info()
    except Exception:
        index_info = {"path": "Not configured", "source": "configured", "version_id": None}
    return {
        "embedding_model": "qwen/qwen3-embedding-8b",
        "llm_model": get_llm_model(),
        "index_path": index_info.get("path", "Not configured"),
        "index_source": index_info.get("source", "configured"),
        "index_version": index_info.get("version_id"),
        "retrieval_top_k": get_retrieval_top_k(),
        "api_key_configured": is_api_configured(),
        "query_planning_enabled": is_query_planning_enabled(),
        "external_search": external,
    }
