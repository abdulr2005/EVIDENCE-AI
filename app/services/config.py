"""Runtime configuration helpers for the UI layer.

The application reads configuration through the same dotenv mechanism used by
the backend runtime. No secret values are ever returned to the UI.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_runtime_config() -> None:
    """Load the project runtime configuration into the process environment.

    This mirrors ``agent.runtime.create_agent`` and never inspects or logs the
    contents of the configuration file.
    """
    load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)


def is_api_configured() -> bool:
    """Return whether an OpenRouter API key is present (never the value)."""
    load_runtime_config()
    return bool(os.getenv("OPENROUTER_API_KEY"))


def get_index_info() -> dict:
    """Resolve the active FAISS index, honoring a validated version pointer."""
    load_runtime_config()
    configured = os.getenv("FAISS_INDEX_PATH", "artifacts/faiss_qwen_5000")
    from ingestion.index_versioning import resolve_active_index_info

    try:
        return resolve_active_index_info(configured, project_root=_PROJECT_ROOT)
    except Exception:
        resolved = Path(configured)
        if not resolved.is_absolute():
            resolved = _PROJECT_ROOT / resolved
        return {
            "path": str(resolved),
            "source": "configured",
            "version_id": None,
            "configured_path": str(resolved),
            "fallback_reason": "pointer resolution failed",
        }


def get_index_path() -> str:
    """Return the active FAISS index path."""
    return str(get_index_info()["path"])


def get_llm_model() -> str:
    """Return the configured LLM model identifier."""
    load_runtime_config()
    return os.getenv("OPENROUTER_MODEL", "Not configured")


def get_retrieval_top_k() -> str:
    """Return the configured default retrieval count."""
    load_runtime_config()
    return os.getenv("RETRIEVAL_TOP_K", "5")


def _env_flag(name: str, default: bool) -> bool:
    load_runtime_config()
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def is_query_planning_enabled() -> bool:
    """Return whether local deterministic query planning is enabled."""
    return _env_flag("QUERY_PLANNING_ENABLED", True)


def is_external_search_enabled() -> bool:
    """Return whether external scholarly search is enabled (default off)."""
    return _env_flag("EXTERNAL_SEARCH_ENABLED", False)


def is_structured_output_enabled() -> bool:
    """Return whether prompt-based structured JSON output is requested (default off)."""
    return _env_flag("STRUCTURED_OUTPUT_ENABLED", False)
