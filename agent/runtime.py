import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent.graph import build_graph
from retrieval.embeddings import initialize_embedding_client
from retrieval.vector_store import load_vector_store


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _optional_feature_callables(external_search_fn=None, plan_query_fn=None):
    """Build optional planner/external callables according to feature flags."""
    if plan_query_fn is None and _env_flag("QUERY_PLANNING_ENABLED", True):
        try:
            from app.services.query_planner import plan_query

            plan_query_fn = plan_query
        except Exception:
            plan_query_fn = None

    if external_search_fn is None and _env_flag("EXTERNAL_SEARCH_ENABLED", False):
        try:
            from app.services.scholarly_search import build_external_search_callable

            external_search_fn = build_external_search_callable()
        except Exception:
            external_search_fn = None
    return plan_query_fn, external_search_fn


def create_agent(
    *,
    predict_fn=None,
    predict_batch_fn=None,
    plan_query_fn=None,
    external_search_fn=None,
):

    project_root = Path(__file__).resolve().parents[1]

    load_dotenv(
        dotenv_path=project_root / ".env",
        override=False
    )

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OpenRouter API key is missing.")

    if not model:
        raise ValueError("LLM model is not configured.")

    from ingestion.index_versioning import resolve_active_index_path

    configured_index = os.getenv("FAISS_INDEX_PATH", "artifacts/faiss_qwen_5000")
    index_path = resolve_active_index_path(
        configured_index, project_root=project_root
    )

    embedding_client = initialize_embedding_client()

    llm_client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    index, chunks = load_vector_store(index_path)

    top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    if top_k <= 0:
        raise ValueError("RETRIEVAL_TOP_K must be positive.")

    if predict_fn is None and predict_batch_fn is None:
        from ml.deberta_verifier import predict_batch, predict_fn as predict_one

        predict_fn = predict_one
        predict_batch_fn = predict_batch

    plan_query_fn, external_search_fn = _optional_feature_callables(
        external_search_fn=external_search_fn,
        plan_query_fn=plan_query_fn,
    )

    agent = build_graph(
        embedding_client=embedding_client,
        index=index,
        chunks=chunks,
        predict_fn=predict_fn,
        predict_batch_fn=predict_batch_fn,
        llm_client=llm_client,
        model=model,
        top_k=top_k,
        plan_query_fn=plan_query_fn,
        external_search_fn=external_search_fn,
    )

    return agent
