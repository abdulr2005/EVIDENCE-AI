"""Document-aware retrieval helpers for the Research Assistant.

Uploaded PDFs are extracted locally and chunked with page numbers intact. The
chunks, temporary embeddings, and temporary FAISS index live only in the active
Streamlit session; this module never writes a document to persistent storage or
touches the permanent corpus index.

External calls are limited to the passages needed for retrieval (batch
embeddings) and the retrieved excerpts supplied to the answer model. The page
must obtain explicit consent before any of these calls are made.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Iterable, Optional

from openai import OpenAI

from retrieval.embeddings import generate_embeddings
from retrieval.retriever import search_chunks
from retrieval.vector_store import build_faiss_index

from app.services.config import get_llm_model, load_runtime_config
from ingestion.structured_chunks import chunk_structured_pages

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DOC_CHUNK_CHARS = 1100
DOC_CHUNK_OVERLAP = 180
DOC_TOP_K = 5
LIBRARY_TOP_K = 4
EMBED_BATCH_SIZE = 24
MAX_HISTORY_MESSAGES = 6

GAP_HINTS = (
    "gap",
    "gaps",
    "limitation",
    "limitations",
    "future work",
    "future research",
    "open question",
    "open questions",
    "unaddressed",
    "weak evidence",
    "stronger evidence",
    "missing",
    "underexplored",
)

SYSTEM_PROMPT = """You are EVIDENCE-AI, a document-aware research assistant.

STRICT EVIDENCE RULES
1. Answer only from the evidence supplied in the current request.
2. Never invent papers, authors, statistics, quotations, DOIs, page numbers,
   findings, or citations.
3. Uploaded-document evidence may be cited as (p. N) only when N is a supplied
   page number. Library evidence is cited as (Library: short title, year).
   Do not mention internal chunk identifiers in the answer.
4. Never describe a library passage as part of the uploaded document, and never
   describe an uploaded-document passage as library evidence.
5. If the supplied evidence is insufficient, say so plainly. A missing result is
   not evidence that something does not exist.
6. Tables and equations are supplied verbatim from the uploaded PDF. Preserve
   table values and equation symbols exactly; never invent table entries or
   rewrite a formula beyond what the excerpt states.
7. Keep the answer focused and readable. Use short paragraphs or bullets.

GAP ANALYSIS
When the user asks about gaps, limitations, or missing evidence, separate the
answer into exactly these parts when the evidence permits:
- **Acknowledged by the authors** — only gaps or limitations the uploaded paper
  explicitly states. If none are explicit, say that none were explicitly stated.
- **Potential gaps inferred from this paper** — label each item as an inference
  from the supplied text, not as a proven gap in the literature.
- **Comparison with the local research library** — only when library evidence is
  supplied. If library excerpts are supplied but do not address the document's
  topic, say so explicitly. Otherwise state that no library comparison was
  performed and that the analysis is limited to the uploaded document.
Never present an inferred gap as an established gap in the scientific literature.
For non-gap questions, refer to library passages only when they directly help
answer the question; do not append a separate library-comparison section.
"""


def chunk_pages(
    pages: Iterable[dict],
    max_chars: int = DOC_CHUNK_CHARS,
    overlap: int = DOC_CHUNK_OVERLAP,
) -> list[dict]:
    """Split extracted pages into typed, page-labelled chunks.

    Text chunks keep the historical overlapping page-window behavior and
    identifiers. Extracted tables are kept as atomic Markdown chunks and
    equations as verbatim typed chunks, all with page provenance. Page numbers
    come from the extractor and are never guessed.
    """
    return chunk_structured_pages(pages, max_chars=max_chars, overlap=overlap)


def is_gap_question(question: str) -> bool:
    """Return whether the question asks for gap or limitation analysis."""
    lowered = (question or "").lower()
    return any(hint in lowered for hint in GAP_HINTS)


def prepare_document_index(
    chunks: list[dict],
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[object, list[list[float]]]:
    """Embed document chunks and build an in-memory FAISS index.

    The caller owns the result and must keep it session-scoped. The permanent
    corpus index is never read or modified here.
    """
    if not chunks:
        raise ValueError("The document has no extractable text chunks.")

    from app.services.retrieval import get_embedding_client

    client = get_embedding_client()
    vectors: list[list[float]] = []
    total = len(chunks)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        batch_vectors = generate_embeddings(
            client,
            [chunk["text"] for chunk in batch],
            task_type="RETRIEVAL_DOCUMENT",
        )
        vectors.extend(batch_vectors)
        if progress:
            progress(min(start + len(batch), total), total)

    index = build_faiss_index(vectors)
    return index, vectors


def retrieve_document_context(
    query: str,
    index,
    chunks: list[dict],
    top_k: int = DOC_TOP_K,
) -> list[dict]:
    """Retrieve the most relevant uploaded-document passages for a question."""
    from app.services.retrieval import get_embedding_client

    if index is None or not chunks:
        return []
    client = get_embedding_client()
    results = search_chunks(query, client, index, chunks, top_k=top_k)
    for result in results:
        result["source"] = "Uploaded Document"
        result["source_label"] = "Uploaded Document"
    return results


def retrieve_library_context(query: str, top_k: int = LIBRARY_TOP_K) -> list[dict]:
    """Retrieve passages from the permanent local corpus (read-only)."""
    from app.services.retrieval import search_research_library

    results = search_research_library(query, top_k=top_k)
    for result in results:
        result["source"] = "Local Research Library"
        result["source_label"] = "Local Research Library"
    return results


def build_context_block(doc_hits: list[dict], library_hits: list[dict]) -> str:
    """Format retrieved passages for the answer model."""
    sections: list[str] = []

    if doc_hits:
        parts = ["UPLOADED DOCUMENT EXCERPTS"]
        for hit in doc_hits:
            page = hit.get("page_number", "unknown")
            chunk_type = str(
                hit.get("chunk_type") or hit.get("content_type") or "text"
            ).lower()
            label = f"[Uploaded Document | page {page}]"
            if chunk_type in {"table", "equation"}:
                label = f"[Uploaded Document | page {page} | {chunk_type.capitalize()}]"
            parts.append(f"{label}\n{hit.get('text', '')}")
        sections.append("\n\n".join(parts))

    if library_hits:
        parts = ["LOCAL RESEARCH LIBRARY EXCERPTS"]
        for hit in library_hits:
            year = hit.get("publication_year") or "year not available"
            section = hit.get("section") or "section not available"
            parts.append(
                f"[Library | {hit.get('title', 'Untitled')} | {year} | {section}]\n"
                f"{hit.get('text', '')}"
            )
        sections.append("\n\n".join(parts))

    if not sections:
        return "NO EVIDENCE WAS RETRIEVED."
    return "\n\n---\n\n".join(sections)


def build_question_prompt(
    question: str,
    context_block: str,
    *,
    has_document: bool,
    document_name: str,
    has_library: bool,
    gap_mode: bool,
) -> str:
    """Compose the user-turn payload containing question and evidence."""
    scope_lines = [
        f"Active uploaded document: {document_name}" if has_document else "No uploaded document.",
        "Local research library evidence is included."
        if has_library
        else "No local research library evidence is included.",
    ]
    if gap_mode:
        scope_lines.append(
            "This is a gap-analysis question. Follow the GAP ANALYSIS rules."
        )
    if has_document and not has_library:
        scope_lines.append(
            "State clearly that the analysis is limited to the uploaded document."
        )
    return (
        "QUESTION\n"
        f"{question}\n\n"
        "SCOPE\n"
        + "\n".join(scope_lines)
        + "\n\nEVIDENCE\n"
        + context_block
    )


def _answer_messages(
    question: str,
    doc_hits: list[dict],
    library_hits: list[dict],
    history: Optional[list[dict]],
    *,
    has_document: bool,
    document_name: str,
) -> list[dict]:
    gap_mode = is_gap_question(question)
    context_block = build_context_block(doc_hits, library_hits)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for message in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:4000]})

    messages.append(
        {
            "role": "user",
            "content": build_question_prompt(
                question,
                context_block,
                has_document=has_document,
                document_name=document_name or "the uploaded document",
                has_library=bool(library_hits),
                gap_mode=gap_mode,
            ),
        }
    )
    return messages


def _require_generation_config() -> tuple[str, str]:
    load_runtime_config()
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = get_llm_model()
    if not api_key:
        raise RuntimeError("OpenRouter API key is not configured.")
    if not model or model == "Not configured":
        raise RuntimeError("OPENROUTER_MODEL is not configured.")
    return api_key, model


def _chunk_delta_text(chunk) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""
    choice = choices[0]
    delta = getattr(choice, "delta", None)
    if delta is None:
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message is not None else None
    else:
        content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


def _generation_params() -> dict:
    """Shared bounded generation parameters (configurable, never hard-coded model IDs)."""
    try:
        max_tokens = int(os.getenv("GENERATION_MAX_TOKENS", "2000"))
    except (TypeError, ValueError):
        max_tokens = 2000
    max_tokens = min(max(max_tokens, 64), 8000)
    try:
        temperature = float(os.getenv("GENERATION_TEMPERATURE", "0.2"))
    except (TypeError, ValueError):
        temperature = 0.2
    temperature = min(max(temperature, 0.0), 2.0)
    return {"temperature": temperature, "max_tokens": max_tokens}


def _generation_timeout() -> float:
    """Per OpenRouter call timeout (seconds). Bounds a stalled/empty stream."""
    try:
        value = float(os.getenv("GENERATION_TIMEOUT_SECONDS", "60"))
    except (TypeError, ValueError):
        value = 60.0
    return min(max(value, 10.0), 600.0)


def _request_timeout() -> float:
    """Overall wall-clock budget for one generation request (seconds)."""
    try:
        value = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))
    except (TypeError, ValueError):
        value = 120.0
    return min(max(value, 10.0), 600.0)


def _response_is_empty(response: object) -> bool:
    try:
        choices = getattr(response, "choices", None)
        if not choices:
            return True
        content = getattr(choices[0].message, "content", None)
        return not str(content or "").strip()
    except Exception:
        return True


def generate_answer(
    question: str,
    doc_hits: list[dict],
    library_hits: list[dict],
    history: Optional[list[dict]] = None,
    *,
    has_document: bool,
    document_name: str = "",
) -> str:
    """Generate an evidence-grounded answer with the configured OpenRouter model.

    Only retrieved excerpts are sent to the model; the full document is never
    included in an answer request.
    """
    if not doc_hits and not library_hits:
        if has_document:
            return (
                "I could not retrieve relevant passages from the uploaded document. "
                "No evidence-grounded answer can be provided for this question."
            )
        return (
            "I could not retrieve relevant passages from the local research library. "
            "No evidence-grounded answer can be provided for this question."
        )

    api_key, model = _require_generation_config()
    messages = _answer_messages(
        question,
        doc_hits,
        library_hits,
        history,
        has_document=has_document,
        document_name=document_name,
    )

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    from app.services.generation_errors import (
        complete_with_bounded_retries,
        format_generation_error,
        reasoning_control_body,
    )

    params = _generation_params()
    timeout = _generation_timeout()
    deadline = time.monotonic() + _request_timeout()
    reasoning_body = reasoning_control_body()
    try:
        response = complete_with_bounded_retries(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                timeout=timeout,
                extra_body=reasoning_body,
                **params,
            ),
            retry_on_empty=True,
            is_empty=_response_is_empty,
            deadline=deadline,
        )
    except TimeoutError:
        raise RuntimeError(
            "The answer generation took too long and was stopped. Please retry "
            "with a shorter question or switch OPENROUTER_MODEL to the free router."
        ) from None
    except Exception as exc:
        raise RuntimeError(format_generation_error(exc, model=model)) from exc
    if not response.choices:
        raise RuntimeError("The model returned no choices.")
    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise RuntimeError(
            "The model returned an empty response. It may have spent its token "
            "budget on internal reasoning; retry or switch OPENROUTER_MODEL."
        )
    return content


def generate_answer_stream(
    question: str,
    doc_hits: list[dict],
    library_hits: list[dict],
    history: Optional[list[dict]] = None,
    *,
    has_document: bool,
    document_name: str = "",
):
    """Yield real answer tokens from the configured OpenRouter streaming API."""
    if not doc_hits and not library_hits:
        if has_document:
            yield (
                "I could not retrieve relevant passages from the uploaded document. "
                "No evidence-grounded answer can be provided for this question."
            )
        else:
            yield (
                "I could not retrieve relevant passages from the local research library. "
                "No evidence-grounded answer can be provided for this question."
            )
        return

    api_key, model = _require_generation_config()
    messages = _answer_messages(
        question,
        doc_hits,
        library_hits,
        history,
        has_document=has_document,
        document_name=document_name,
    )

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    from app.services.generation_errors import (
        format_generation_error,
        reasoning_control_body,
        stream_text_with_bounded_retries,
    )

    params = _generation_params()
    timeout = _generation_timeout()
    deadline = time.monotonic() + _request_timeout()
    reasoning_body = reasoning_control_body()
    yielded = False
    try:
        for text in stream_text_with_bounded_retries(
            lambda: client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                timeout=timeout,
                extra_body=reasoning_body,
                **params,
            ),
            _chunk_delta_text,
            retry_on_empty=True,
            deadline=deadline,
        ):
            yielded = True
            yield text
    except TimeoutError:
        raise RuntimeError(
            "The answer generation took too long and was stopped. Please retry "
            "with a shorter question or switch OPENROUTER_MODEL to the free router."
        ) from None
    except Exception as exc:
        raise RuntimeError(format_generation_error(exc, model=model)) from exc
    if not yielded:
        raise RuntimeError(
            "The model returned an empty response. It may have spent its token "
            "budget on internal reasoning; retry or switch OPENROUTER_MODEL."
        )


def source_record(hit: dict, *, uploaded: bool) -> dict:
    """Build a display-safe source record from a retrieval hit."""
    text = str(hit.get("text") or hit.get("excerpt") or "")
    if not uploaded and hit.get("origin") == "external_provider":
        provider = str(hit.get("provider") or "external provider")
        title = hit.get("title") or "Untitled"
        year = hit.get("publication_year") or hit.get("year")
        availability = hit.get("availability")
        if availability not in {"metadata_only", "abstract", "full_text"}:
            availability = "abstract" if text.strip() else "metadata_only"
        elif availability == "full_text":
            availability = "abstract" if text.strip() else "metadata_only"
        label = f"External source · {provider} · {title}"
        if year:
            label += f" · {year}"
        return {
            "source": "External Source",
            "label": label,
            "page_number": None,
            "page": None,
            "title": title,
            "authors": hit.get("authors") or [],
            "venue": hit.get("venue") or hit.get("journal"),
            "publication_year": year,
            "year": year,
            "doc_id": hit.get("doc_id"),
            "chunk_id": hit.get("chunk_id"),
            "doi": hit.get("doi"),
            "url": hit.get("url"),
            "section": hit.get("section") or ("External abstract" if text.strip() else "External metadata"),
            "text": text,
            "excerpt": text,
            "similarity_score": None,
            "origin": "external_provider",
            "availability": availability,
            "provider": provider,
            "providers": hit.get("providers") or [provider],
            "provider_ids": hit.get("provider_ids") or {},
            "retrieved_at": hit.get("retrieved_at"),
            "source_type": hit.get("source_type"),
        }
    if uploaded:
        page = hit.get("page_number")
        chunk_type = str(
            hit.get("chunk_type") or hit.get("content_type") or "text"
        ).lower()
        if chunk_type not in {"text", "table", "equation"}:
            chunk_type = "text"
        record = {
            "source": "Uploaded Document",
            "label": f"Uploaded document · p. {page}",
            "page_number": page,
            "page": page,
            "title": hit.get("title") or "",
            "authors": hit.get("authors") or [],
            "doc_id": hit.get("doc_id"),
            "chunk_id": hit.get("chunk_id"),
            "doi": hit.get("doi"),
            "section": hit.get("section") or "Uploaded PDF",
            "text": text,
            "similarity_score": hit.get("similarity_score"),
            "origin": "uploaded_document",
            "availability": "full_text",
            "provider": "uploaded_pdf",
            "source_type": "uploaded_pdf",
            "chunk_type": chunk_type,
            "content_type": chunk_type,
        }
        if isinstance(hit.get("provenance"), dict):
            record["provenance"] = dict(hit["provenance"])
        return record
    title = hit.get("title") or "Untitled"
    year = hit.get("publication_year") or "Year not available"
    source_type = hit.get("source_type")
    if source_type == "abstract":
        availability = "abstract"
    elif text.strip():
        availability = "full_text"
    else:
        availability = "metadata_only"
    return {
        "source": "Local Research Library",
        "label": f"Local Research Library · {title} · {year}",
        "page_number": None,
        "page": None,
        "title": title,
        "authors": hit.get("authors") or [],
        "venue": hit.get("venue") or hit.get("journal"),
        "publication_year": hit.get("publication_year"),
        "year": hit.get("publication_year"),
        "doc_id": hit.get("doc_id"),
        "chunk_id": hit.get("chunk_id"),
        "doi": hit.get("doi"),
        "url": hit.get("url"),
        "section": hit.get("section") or "Section not available",
        "text": text,
        "similarity_score": hit.get("similarity_score"),
        "origin": "local_library",
        "availability": availability,
        "provider": "local_library",
        "source_type": source_type,
    }


__all__ = [
    "chunk_pages",
    "is_gap_question",
    "prepare_document_index",
    "retrieve_document_context",
    "retrieve_library_context",
    "build_context_block",
    "build_question_prompt",
    "generate_answer",
    "generate_answer_stream",
    "source_record",
    "DOC_CHUNK_CHARS",
    "DOC_TOP_K",
    "LIBRARY_TOP_K",
]
