"""UI-facing service wrappers for retrieval backend functions."""

from pathlib import Path
from typing import Optional

import streamlit as st

from retrieval.embeddings import initialize_embedding_client
from retrieval.vector_store import load_vector_store
from retrieval.retriever import search_chunks
from app.services.config import get_index_path, load_runtime_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_index_and_chunks(index_path: Optional[str] = None):
    """Load the FAISS index and chunk metadata, cached per resolved path.

    The active index path is resolved before caching (pointer-aware), so a
    promoted index version becomes usable on the next query without a restart
    while previously loaded versions stay cached by their own path.
    """
    load_runtime_config()
    resolved = Path(index_path) if index_path else Path(get_index_path())
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return _load_index_cached(str(resolved))


@st.cache_resource(show_spinner=False)
def _load_index_cached(index_path: str):
    try:
        index, chunks = load_vector_store(index_path)
        return index, chunks, index_path
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Index not found at {index_path}. Please ensure the index exists."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Failed to load vector store: {e}") from e


@st.cache_resource(show_spinner=False)
def get_embedding_client():
    """Initialize and cache the embedding client."""
    load_runtime_config()
    try:
        return initialize_embedding_client()
    except ValueError as e:
        raise RuntimeError(
            "OpenRouter API key not configured. Please check your .env file."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Failed to initialize embedding client: {e}") from e


def search_research_library(query: str, top_k: int = 5) -> list[dict]:
    """Search the local research library for relevant passages."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    try:
        client = get_embedding_client()
        index, chunks, _ = get_index_and_chunks()
        return search_chunks(query, client, index, chunks, top_k=top_k)
    except Exception as e:
        raise RuntimeError(f"Search failed: {e}") from e


def get_index_stats() -> dict:
    """Get statistics about the loaded index."""
    try:
        index, chunks, index_path = get_index_and_chunks()
        return {
            "total_chunks": len(chunks),
            "total_vectors": index.ntotal,
            "dimension": index.d,
            "index_path": index_path,
            "unique_documents": len(set(c.get("doc_id", "") for c in chunks)),
            "year_range": _get_year_range(chunks),
        }
    except Exception as e:
        return {"error": str(e)}


def get_document_chunks(doc_id: str) -> list[dict]:
    """Return every indexed chunk for a document, in corpus order."""
    if not doc_id:
        return []
    _, chunks, _ = get_index_and_chunks()
    document_chunks = [chunk for chunk in chunks if chunk.get("doc_id") == doc_id]
    return sorted(document_chunks, key=lambda c: c.get("chunk_index") or 0)


def build_paper_record(doc_id: str, evidence: Optional[dict] = None) -> dict:
    """Build a paper record from corpus metadata.

    Only fields present in the corpus are included. Authors are reported as
    unavailable when the corpus does not carry them.
    """
    chunks = get_document_chunks(doc_id)
    if not chunks:
        return {}

    first = chunks[0]
    sections = []
    for chunk in chunks:
        section = chunk.get("section") or "Unspecified"
        if section not in sections:
            sections.append(section)

    source_types = sorted({c.get("source_type") for c in chunks if c.get("source_type")})
    archive_members = sorted(
        {
            (c.get("source") or {}).get("archive_member")
            for c in chunks
            if (c.get("source") or {}).get("archive_member")
        }
    )

    return {
        "title": first.get("title", "Untitled"),
        "authors": first.get("authors") or [],
        "publication_year": first.get("publication_year"),
        "doi": first.get("doi"),
        "doc_id": doc_id,
        "subject_areas": first.get("subject_areas") or [],
        "sections": sections,
        "source_types": source_types,
        "archive_members": archive_members,
        "chunks": chunks,
        "chunk_count": len(chunks),
        "evidence": evidence,
    }


def _get_year_range(chunks: list) -> dict:
    """Extract year range from chunks."""
    years = [c.get("publication_year") for c in chunks if c.get("publication_year")]
    if not years:
        return {"min": None, "max": None}
    return {"min": min(years), "max": max(years)}
