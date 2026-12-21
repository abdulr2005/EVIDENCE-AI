"""Settings page for the active runtime and installed research services."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.services.agent import get_agent_config
from app.services.retrieval import get_index_and_chunks
from app.services.session_safety import clear_session_data
from app.styles.theme import render_notice, render_page_header, render_stat_item
from ml.calibration import get_calibration_status
from retrieval.embeddings import EMBEDDING_DIMENSION, MODEL_NAME


def _year_range(chunks: list[dict]) -> str:
    years = [int(chunk["publication_year"]) for chunk in chunks if chunk.get("publication_year")]
    return f"{min(years)}–{max(years)}" if years else "Not available"


def _metadata_rows(rows: list[tuple[str, str]]) -> None:
    for label, value in rows:
        st.markdown(
            f'<div class="settings-row"><span class="settings-key">{html.escape(label)}</span>'
            f'<span class="settings-value">{html.escape(str(value))}</span></div>',
            unsafe_allow_html=True,
        )


def render_settings() -> None:
    render_page_header(
        "Settings",
        "Inspect the configuration and integration status active in this application session.",
    )
    config = get_agent_config()
    api_configured = bool(config.get("api_key_configured"))

    active_version = config.get("index_version")
    if active_version:
        index_activation = f"Pointer-managed version {active_version}"
    elif config.get("index_source") == "pointer":
        index_activation = "Pointer-managed index"
    else:
        index_activation = "Configured FAISS_INDEX_PATH (no active version pointer)"
    with st.container(border=True):
        st.subheader("Runtime configuration")
        _metadata_rows(
            [
                ("Embedding model", MODEL_NAME),
                ("Generation model", config.get("llm_model", "Not configured")),
                ("FAISS index path", config.get("index_path", "Not configured")),
                ("Index activation", index_activation),
                ("Retrieval top-k", str(config.get("retrieval_top_k", "Not configured"))),
                ("OpenRouter API key", "Configured" if api_configured else "Not configured"),
            ]
        )
        st.caption("Credential values are never displayed. Key configuration does not verify connectivity.")

    with st.container(border=True):
        st.subheader("Vector index")
        try:
            index, chunks, index_path = get_index_and_chunks()
            columns = st.columns(3)
            values = (
                ("Vectors", f"{index.ntotal:,}"),
                ("Passages", f"{len(chunks):,}"),
                ("Documents", f"{len({chunk.get('doc_id', '') for chunk in chunks}):,}"),
                ("Embedding dimensions", str(index.d)),
                ("Indexed year range", _year_range(chunks)),
                ("Load status", "Loaded"),
            )
            for position, (label, value) in enumerate(values):
                with columns[position % len(columns)]:
                    render_stat_item(label, value)
            st.caption(f"Loaded index: {index_path}")
        except Exception as exc:
            st.warning(f"Index not loaded: {exc}")

    verifier_path = Path(__file__).resolve().parents[3] / "artifacts" / "models" / "scifact_deberta"
    verifier_ready = (verifier_path / "config.json").is_file() and (
        verifier_path / "model.safetensors"
    ).is_file()
    planning_enabled = bool(config.get("query_planning_enabled", True))
    try:
        calibration = get_calibration_status()
    except Exception:
        calibration = {
            "enabled": False,
            "available": False,
            "reason": "status_error",
            "temperature": None,
        }
    if calibration.get("available"):
        calibration_temperature = calibration.get("temperature")
        if isinstance(calibration_temperature, (int, float)) and not isinstance(
            calibration_temperature, bool
        ):
            calibration_text = (
                "Active · temperature scaling "
                f"(T={float(calibration_temperature):.2f})"
            )
        else:
            calibration_text = "Active · temperature scaling"
    elif calibration.get("enabled"):
        calibration_text = (
            "Requested but unavailable "
            f"({calibration.get('reason', 'unknown')})"
        )
    else:
        calibration_text = "Disabled (default) · uncalibrated softmax"
    external = config.get("external_search") or {}
    external_enabled = bool(external.get("enabled"))
    provider_labels = external.get("provider_labels") or []
    with st.container(border=True):
        st.subheader("Models and workflows")
        _metadata_rows(
            [
                ("Embedding model", f"{MODEL_NAME} · {EMBEDDING_DIMENSION} dimensions"),
                ("Generation model", config.get("llm_model", "Not configured")),
                (
                    "Claim verifier",
                    "Local SciFact DeBERTa checkpoint found"
                    if verifier_ready
                    else "Local SciFact DeBERTa checkpoint unavailable",
                ),
                ("Confidence calibration", calibration_text),
                (
                    "Query planning",
                    "Enabled · local deterministic planner"
                    if planning_enabled
                    else "Disabled",
                ),
            ]
        )

    with st.container(border=True):
        st.subheader("External services")
        _metadata_rows(
            [
                ("OpenRouter", "Key configured" if api_configured else "Not configured"),
                (
                    "External research search",
                    "Enabled · " + ", ".join(provider_labels)
                    if external_enabled
                    else "Disabled (default)",
                ),
                (
                    "External providers",
                    ", ".join(provider_labels) if provider_labels else "None",
                ),
                (
                    "Max external results per query",
                    str(external.get("max_results", "Not configured")),
                ),
                ("External service availability", "Checked when a request is made"),
            ]
        )
        if external_enabled:
            render_notice(
                "External search is opt-in per question. Providers return bibliographic "
                "metadata and abstracts only; no publisher PDFs are downloaded.",
                "info",
            )
        else:
            render_notice(
                "External scholarly search is disabled. Set EXTERNAL_SEARCH_ENABLED=true "
                "to opt in to OpenAlex, Crossref, and Europe PMC metadata search.",
                "info",
            )
        if not api_configured:
            render_notice("Add an OpenRouter key to enable embeddings and answer generation.", "warning")

    with st.container(border=True):
        st.subheader("System actions")
        action_cols = st.columns(2)
        with action_cols[0]:
            if st.button("Reload index cache", key="reload_index", use_container_width=True):
                st.cache_resource.clear()
                st.success("Cache cleared. The index will reload on next use.")
                st.rerun()
        with action_cols[1]:
            if st.button("Clear session state", key="clear_session", use_container_width=True):
                clear_session_data(st.session_state)
                st.rerun()
        st.caption(
            "Conversation history, uploaded PDF context, and search results are held "
            "only in this browser session. Clearing session state removes them from "
            "this session; the shared corpus index and local model remain read-only "
            "process-level resources."
        )


if __name__ == "__main__":
    render_settings()
