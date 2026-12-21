"""Primary conversational interface for local and document-grounded research."""

from __future__ import annotations

import hashlib
import html
import os
from datetime import datetime
from typing import Optional

import streamlit as st

from app.services.chat_history import (
    CONVERSATIONS_KEY,
    append_message,
    get_active_conversation,
)
from app.services.config import get_retrieval_top_k, is_api_configured
from app.services.document_chat import (
    generate_answer_stream,
    prepare_document_index,
    retrieve_document_context,
    retrieve_library_context,
    source_record,
)
from app.services.local_evidence import (
    SUFFICIENCY_INSUFFICIENT,
    SUFFICIENCY_PARTIAL,
    SUFFICIENCY_SUFFICIENT,
    assess_local_evidence_sufficiency,
    insufficient_local_message,
    partial_local_message,
)
from app.services.pdf import extract_uploaded_pdf
from app.services.research_trace import BUILD_MARKER, trace_event
from app.services.response_schema import build_structured_response, detect_language, text_direction
from app.ui.components.response_renderer import (
    render_assistant_message,
    render_sources_panel,
    render_user_message,
)


def _request_id(question: str) -> str:
    """Stable, question-scoped request identifier.

    Used to associate a submitted question with its consent offer, decision,
    cached external results, and assistant messages so that Streamlit reruns
    cannot duplicate or cross-link request components.
    """
    return hashlib.sha256(str(question).strip().encode("utf-8")).hexdigest()[:16]


def _trace_once(key: str, event: str, request_id: str | None = None, **fields) -> None:
    """Emit one trace event per session key (drops duplicate rerun renders)."""
    token = f"{key}:{request_id or ''}"
    try:
        seen = st.session_state.get("_research_trace_once")
        if not isinstance(seen, set):
            seen = set()
        if token in seen:
            return
        seen.add(token)
        st.session_state["_research_trace_once"] = seen
    except Exception:
        pass
    trace_event(event, request_id=request_id, **fields)


SUGGESTED_PROMPTS = (
    "Explain the main findings on a research topic",
    "Compare two scientific studies",
    "Identify potential research gaps",
    "Ask about indexed scientific literature",
)
DOCUMENT_PROMPTS = (
    "Summarize the main findings.",
    "Explain the methodology.",
    "What limitations did the authors mention?",
    "Which claims need stronger evidence?",
)

# Consistent, branded chat avatars: a neutral account icon for the user and a
# single assistant mark shared by every assistant turn in the product.
CHAT_AVATARS = {
    "user": ":material/account_circle:",
    "assistant": ":material/assistant:",
}


def _chat_message(role: str):
    """Open a chat message with the shared product avatar scheme."""
    return st.chat_message(role, avatar=CHAT_AVATARS.get(role))


def _render_assistant_info(message: dict) -> None:
    """Render a stored assistant info/limitation turn."""
    with _chat_message("assistant"):
        if message.get("info_notice"):
            st.markdown(
                f'<div class="ra-external-offer"><div class="ra-external-offer-title">'
                f"{html.escape(str(message.get('title') or 'Local evidence check'))}</div>"
                f'<div class="ra-external-offer-copy">'
                f"{html.escape(str(message.get('content') or ''))}</div></div>",
                unsafe_allow_html=True,
            )
            # Preserve and display the weak local passages that were retrieved so
            # useful contextual findings are not discarded. They are labeled as
            # limited coverage and are never presented as direct support.
            local_sources = list(message.get("sources") or [])
            if local_sources:
                render_sources_panel(
                    local_sources,
                    0,
                    label="Local passages retrieved (limited coverage)",
                )
        else:
            render_assistant_message(message, 0)


def _record_activity(description: str) -> None:
    activity = list(st.session_state.get("recent_activity") or [])
    activity.append(
        {
            "title": "Research Assistant query",
            "description": description[:90],
            "timestamp": datetime.now().strftime("%b %d, %H:%M"),
        }
    )
    st.session_state.recent_activity = activity[-8:]


def _document_from_upload(uploaded_file) -> dict | None:
    """Extract an uploaded PDF locally and return session-scoped passages."""
    try:
        with st.spinner("Extracting PDF text locally..."):
            pdf_data = extract_uploaded_pdf(uploaded_file)
    except Exception as exc:
        st.error(f"PDF extraction failed: {exc}")
        return None

    full_text = pdf_data.get("full_text") or ""
    pages = pdf_data.get("pages") or []
    if not full_text.strip() or not pages:
        st.error("No extractable text was found in this PDF. Scanned image-only PDFs need OCR.")
        return None

    fingerprint = hashlib.sha256(full_text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    from app.services.document_chat import chunk_pages

    chunks = chunk_pages(pages)
    if not chunks:
        st.error("The extracted text could not be split into retrieval passages.")
        return None

    file_name = pdf_data.get("file_name", getattr(uploaded_file, "name", "document.pdf"))
    document_id = f"upload-{fingerprint}"
    for chunk in chunks:
        chunk["doc_id"] = document_id
        chunk["title"] = file_name

    return {
        "fingerprint": fingerprint,
        "file_name": file_name,
        "doc_id": document_id,
        "page_count": pdf_data.get("page_count", len(pages)),
        "character_count": len(full_text),
        "pages": pages,
        "chunks": chunks,
        "index": None,
        "embeddings": None,
        "consent": False,
        "prepared_at": None,
    }


def _attachment_token(uploaded_file) -> str:
    file_id = getattr(uploaded_file, "file_id", None)
    if file_id:
        return str(file_id)
    return f"{getattr(uploaded_file, 'name', 'paper.pdf')}:{getattr(uploaded_file, 'size', 0)}"


def _store_conversation(conversation: dict) -> None:
    conversations = st.session_state.get(CONVERSATIONS_KEY, [])
    st.session_state[CONVERSATIONS_KEY] = [
        conversation if item.get("id") == conversation.get("id") else item
        for item in conversations
    ]


def _adopt_upload(conversation: dict, uploaded_file) -> bool:
    token = _attachment_token(uploaded_file)
    if token == conversation.get("attachment_token"):
        return False
    replacing = conversation.get("document") is not None
    document = _document_from_upload(uploaded_file)
    if document is None:
        return False
    conversation["document"] = document
    conversation["attachment_token"] = token
    conversation["attachment_nonce"] = int(conversation.get("attachment_nonce", 0)) + 1
    conversation["include_library"] = False
    conversation.pop("pending_external_offer", None)
    if replacing:
        conversation["paper_replaced"] = True
    conversation.pop("pending_question", None)
    # Earlier turns remain in history; the new document replaces only active context.
    _store_conversation(conversation)
    _record_activity(f"Attached {document['file_name']} · {document['page_count']} pages")
    return True


def _remove_document(conversation: dict) -> None:
    document = conversation.get("document") or {}
    fingerprint = document.get("fingerprint")
    if fingerprint:
        st.session_state.pop(f"assistant_consent_{conversation['id']}_{fingerprint}", None)
    conversation["document"] = None
    conversation["attachment_token"] = None
    conversation["attachment_nonce"] = int(conversation.get("attachment_nonce", 0)) + 1
    conversation["include_library"] = False
    _store_conversation(conversation)
    st.rerun()


def _render_active_document(conversation: dict, api_ok: bool) -> dict | None:
    document = conversation.get("document")
    if not document:
        return None

    fingerprint = document.get("fingerprint", "active")
    consent_key = f"assistant_consent_{conversation['id']}_{fingerprint}"
    if consent_key not in st.session_state:
        st.session_state[consent_key] = bool(document.get("consent"))
    document["consent"] = bool(st.session_state[consent_key])

    with st.container(key="assistant_active_document", border=True):
        title_col, action_col = st.columns([6, 1])
        with title_col:
            st.markdown(
                f"**Current paper: {html.escape(str(document.get('file_name', 'document.pdf')))}** · "
                f"{int(document.get('page_count', 0)):,} pages · "
                f"{len(document.get('chunks') or []):,} passages"
            )
            st.caption(
                "Retrieval index ready" if document.get("index") is not None
                else "PDF extracted locally · retrieval index prepared after consent"
            )
        with action_col:
            if st.button("Remove paper", key=f"assistant_remove_{conversation['id']}"):
                _remove_document(conversation)

        consent = st.checkbox(
            "Allow selected passages from this paper to be sent to OpenRouter",
            key=consent_key,
            disabled=not api_ok,
        )
        document["consent"] = bool(consent)
        if not consent and document.get("index") is not None:
            document["index"] = None
            document["embeddings"] = None
        include_library = st.checkbox(
            "Also search the local research library",
            value=bool(conversation.get("include_library", False)),
            key=f"assistant_include_library_{conversation['id']}",
            disabled=not api_ok or not consent,
            help="Add library passages to the uploaded-paper context for the next question.",
        )
        conversation["include_library"] = bool(include_library) and bool(consent)
        if conversation.get("paper_replaced"):
            st.caption("Earlier answers and their sources remain above; new document questions use this paper only.")
        _store_conversation(conversation)
    return document


def _prepare_evidence(question: str, document: dict | None, include_library: bool):
    """Prepare document and optional library evidence for a single turn."""
    doc_hits: list[dict] = []
    library_hits: list[dict] = []
    library_error = None

    if document is not None:
        if document.get("index") is None:
            progress = st.progress(0.0, text="Preparing document retrieval index...")

            def update(done: int, total: int):
                progress.progress(done / max(total, 1), text=f"Embedding passages ({done}/{total})")

            index, vectors = prepare_document_index(document["chunks"], progress=update)
            progress.empty()
            document["index"] = index
            document["embeddings"] = vectors
            document["prepared_at"] = datetime.now().isoformat(timespec="seconds")
        doc_hits = retrieve_document_context(question, document["index"], document["chunks"])

    if include_library:
        try:
            library_hits = retrieve_library_context(question)
        except Exception as exc:
            if document is None:
                raise
            library_error = str(exc)
    return doc_hits, library_hits, library_error


def _render_message(message: dict, index: int) -> None:
    role = message.get("role", "assistant")
    if role == "assistant" and message.get("info_notice"):
        _render_assistant_info(message)
        return
    with _chat_message(role):
        if role == "user":
            render_user_message(message)
        else:
            render_assistant_message(message, index)


def _clear_stale_offer(conversation: dict, question: str) -> None:
    offer = conversation.get("pending_external_offer")
    if not offer:
        return
    if str(offer.get("question") or "").strip() != str(question).strip():
        conversation.pop("pending_external_offer", None)
        _store_conversation(conversation)


def _render_external_offer(
    conversation: dict,
    offer: dict,
    provider_labels: list[str],
) -> None:
    """Render the inline, per-question external search choice."""
    question = str(offer.get("question") or "").strip()
    request_id = str(offer.get("request_id") or _request_id(question))
    providers = ", ".join(provider_labels) or "the configured providers"
    _trace_once(
        f"consent_prompt_displayed:{conversation['id']}",
        "consent_prompt_displayed",
        request_id,
        providers=list(provider_labels),
    )
    is_partial = bool(offer.get("partial_coverage"))
    offer_title = (
        "Would you like to search external scholarly sources for the remaining gaps?"
        if is_partial
        else "Would you like me to search external scholarly sources?"
    )
    offer_copy = (
        "Local passages covered part of this question, and the answer above uses only "
        "that supported evidence. Searching sends this question to "
        f"{html.escape(providers)} and returns bibliographic metadata and abstracts "
        "only to help cover the remaining dimensions. External records are labeled as "
        "external and are never added to the local corpus or presented as local full text."
        if is_partial
        else "The local research library did not contain enough evidence for this "
        f"question. Searching sends this question to {html.escape(providers)} and "
        "returns bibliographic metadata and abstracts only. External records are labeled "
        "as external and are never added to the local corpus or presented as local full text."
    )
    no_label = (
        "No, Keep the Local Answer Only"
        if is_partial
        else "No, Continue with Local Library Only"
    )
    with _chat_message("assistant"):
        st.markdown(
            '<div class="ra-external-offer">'
            f'<div class="ra-external-offer-title">{offer_title}</div>'
            f'<div class="ra-external-offer-copy">{offer_copy}</div></div>',
            unsafe_allow_html=True,
        )
    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button(
            "Yes, Search External Sources",
            key=f"assistant_external_yes_{conversation['id']}",
            type="primary",
            use_container_width=True,
        ):
            trace_event(
                "consent_decision",
                request_id=request_id,
                granted=True,
                partial_coverage=is_partial,
                question_length=len(question),
            )
            conversation["external_decision"] = {
                "question": question,
                "request_id": request_id,
                "granted": True,
                "insufficient_local": not is_partial,
                "partial_coverage": is_partial,
                "decided_at": datetime.now().isoformat(timespec="seconds"),
            }
            conversation.pop("pending_external_offer", None)
            _store_conversation(conversation)
            st.rerun()
    with col_no:
        if st.button(
            no_label,
            key=f"assistant_external_no_{conversation['id']}",
            use_container_width=True,
        ):
            trace_event(
                "consent_decision",
                request_id=request_id,
                granted=False,
                partial_coverage=is_partial,
                question_length=len(question),
            )
            conversation["external_decision"] = {
                "question": question,
                "request_id": request_id,
                "granted": False,
                "insufficient_local": not is_partial,
                "partial_coverage": is_partial,
                "decided_at": datetime.now().isoformat(timespec="seconds"),
            }
            conversation.pop("pending_external_offer", None)
            _store_conversation(conversation)
            st.rerun()


def _scope_chips_html(
    document: dict | None,
    include_library: bool,
    include_external: bool = False,
    external_provider_labels: list[str] | None = None,
    external_available: bool = False,
) -> str:
    chips = []
    if document:
        file_name = html.escape(str(document.get("file_name") or "Uploaded paper"))
        chips.append(
            f'<span class="ra-scope-chip active">Uploaded paper · {file_name}</span>'
        )
        if include_library:
            chips.append(
                '<span class="ra-scope-chip active">Local Research Library</span>'
            )
        else:
            chips.append(
                '<span class="ra-scope-chip">Local Research Library · off</span>'
            )
    else:
        chips.append('<span class="ra-scope-chip active">Local Research Library</span>')
        provider_text = ", ".join(external_provider_labels or []) or "external providers"
        if include_external:
            chips.append(
                '<span class="ra-scope-chip active">External metadata · '
                + html.escape(provider_text)
                + "</span>"
            )
        elif external_available:
            chips.append(
                '<span class="ra-scope-chip">External metadata · available on request</span>'
            )
    return (
        '<div class="ra-scope-row">'
        '<span class="ra-scope-chip">Grounded answers · cited sources</span>'
        + "".join(chips)
        + "</div>"
    )


_STATUS_LABELS = {
    "retrieve": "Searching the local research library…",
    "plan": "Planning the evidence search…",
    "external_search": "Searching external scholarly sources…",
    "classify": "Checking evidence relevance…",
    "generate": "Thinking — making your answer better",
}


def _thinking_html(label: str) -> str:
    """Render the single, compact loading state used during generation."""
    return (
        '<div class="ra-thinking" role="status" aria-live="polite">'
        '<span class="ra-thinking-dots" aria-hidden="true">'
        "<span></span><span></span><span></span></span>"
        f'<span class="ra-thinking-message">{html.escape(label)}</span></div>'
    )


def _set_thinking(thinking, label: str) -> None:
    if thinking is None:
        return
    thinking.markdown(_thinking_html(label), unsafe_allow_html=True)


def _apply_status_event(thinking, event: dict) -> None:
    """Track workflow stages behind one coherent, non-stacking loading state."""
    stage = str(event.get("stage") or "").strip()
    label = _STATUS_LABELS.get(stage)
    if label is None:
        message = str(event.get("message") or "").strip()
        label = message[:90] if message else "Thinking…"
    _set_thinking(thinking, label)


def _streamed_text(streamed) -> str:
    if isinstance(streamed, str):
        return streamed
    if streamed is None:
        return ""
    return "".join(str(part) for part in streamed)


def _stream_library_answer(
    question: str,
    history: list[dict],
    thinking,
    *,
    use_external_search: bool = False,
    request_id: str | None = None,
    conversation: dict | None = None,
    external_evidence: Optional[list[dict]] = None,
    sufficiency_status: Optional[str] = None,
    uncovered_terms: Optional[list[str]] = None,
) -> tuple[str, list[dict], list[dict], Optional[str]]:
    """Stream a LangGraph workflow answer with real model tokens and sources.

    Returns ``(answer, sources, external_sources, error_message)``. When the
    workflow errors or returns no visible answer, ``error_message`` carries the
    failure and any already-retrieved ``external_sources`` are still returned so
    the caller can keep them visible instead of discarding them.
    """
    from app.services.agent import get_agent, run_research_query_stream

    _set_thinking(thinking, "Thinking…")
    if use_external_search:
        external_kwargs: dict = {"use_external_search": True}
        if request_id:
            external_kwargs["request_id"] = request_id
        events = iter(
            run_research_query_stream(
                get_agent(),
                question,
                history=history,
                **external_kwargs,
            )
        )
    else:
        call_kwargs: dict = {}
        if external_evidence:
            call_kwargs["external_evidence"] = external_evidence
        if request_id:
            call_kwargs["request_id"] = request_id
        if sufficiency_status:
            call_kwargs["sufficiency_status"] = sufficiency_status
        if uncovered_terms:
            call_kwargs["uncovered_terms"] = list(uncovered_terms)
        try:
            events = iter(
                run_research_query_stream(
                    get_agent(),
                    question,
                    history=history,
                    **call_kwargs,
                )
            )
        except TypeError:
            events = iter(
                run_research_query_stream(get_agent(), question, history=history)
            )
    holder = {"final": {}, "error": None, "pending_token": None, "external_sources": []}

    try:
        while True:
            event = next(events)
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "status":
                _apply_status_event(thinking, event)
            elif kind == "external_sources":
                holder["external_sources"] = list(event.get("sources") or [])
            elif kind == "token":
                text = str(event.get("text") or "")
                if text:
                    holder["pending_token"] = text
                    break
            elif kind == "error":
                holder["error"] = str(event.get("message") or "Research workflow failed.")
                break
            elif kind == "final":
                holder["final"] = event.get("result") or {}
                break
    except StopIteration:
        pass
    except Exception as exc:
        holder["error"] = str(exc)

    external_sources = list(holder["external_sources"])
    if holder["error"]:
        # Generation/workflow failed. Return collected external results so the
        # caller can surface them with a failure message instead of losing them.
        return "", [], external_sources, holder["error"]

    if holder["pending_token"] is not None:
        _set_thinking(thinking, "Thinking — making your answer better")

    streamed = ""
    answer = ""
    sources: list[dict] = []
    with _chat_message("assistant"):
        if holder["pending_token"] is not None:
            first_token = holder["pending_token"]

            def token_generator():
                yield first_token
                try:
                    for event in events:
                        if not isinstance(event, dict):
                            continue
                        kind = event.get("type")
                        if kind == "token":
                            text = str(event.get("text") or "")
                            if text:
                                yield text
                        elif kind == "status":
                            _apply_status_event(thinking, event)
                        elif kind == "external_sources":
                            holder["external_sources"] = list(event.get("sources") or [])
                        elif kind == "error":
                            holder["error"] = str(
                                event.get("message") or "Research workflow failed."
                            )
                        elif kind == "final":
                            holder["final"] = event.get("result") or {}
                except Exception as exc:
                    holder["error"] = str(exc)

            direction = text_direction(question)
            with st.container(key=f"ra_live_stream_{direction}"):
                streamed = _streamed_text(st.write_stream(token_generator()))
    if holder["error"]:
        return "", [], external_sources, holder["error"]
    final = holder.get("final") or {}
    answer = str(final.get("final_report") or streamed or "").strip()
    if not answer:
        return "", [], external_sources, "No answer was returned by the research workflow."
    if answer.startswith("Answer generation failed:"):
        return "", [], external_sources, answer
    if not streamed:
        response = build_structured_response(answer, [], language=detect_language(question))
        from app.ui.components.response_renderer import blocks_to_html

        st.markdown(blocks_to_html(response, raw_content=answer), unsafe_allow_html=True)
    sources = [
        source_record(
            {**item, "text": item.get("text") or item.get("excerpt", "")},
            uploaded=False,
        )
        for item in (final.get("sources") or [])
    ]
    # Cache external results for potential retry without re-searching providers.
    if use_external_search and conversation is not None and request_id:
        _cache_external_results(conversation, request_id, question, external_sources)
    return answer, sources, external_sources, None


def _stream_document_answer(
    question: str,
    history: list[dict],
    document: dict,
    include_library: bool,
    conversation: dict,
    thinking,
) -> tuple[str, list[dict]]:
    """Retrieve uploaded-document context and stream real OpenRouter tokens."""
    _set_thinking(thinking, "Searching the uploaded paper…")
    doc_hits, library_hits, library_error = _prepare_evidence(
        question, document, include_library
    )
    conversation["document"] = document
    _store_conversation(conversation)
    _set_thinking(thinking, "Thinking — making your answer better")

    holder = {"error": None}

    with _chat_message("assistant"):
        def token_generator():
            try:
                for token in generate_answer_stream(
                    question,
                    doc_hits,
                    library_hits,
                    history[-6:],
                    has_document=True,
                    document_name=document.get("file_name", "the uploaded paper"),
                ):
                    if token:
                        yield token
            except Exception as exc:
                holder["error"] = str(exc)

        direction = text_direction(question)
        with st.container(key=f"ra_live_stream_{direction}"):
            streamed = _streamed_text(st.write_stream(token_generator()))
        if holder["error"]:
            raise RuntimeError(holder["error"])
        answer = streamed.strip()
        if not answer:
            raise RuntimeError("The model returned an empty response.")
        sources = [source_record(hit, uploaded=True) for hit in doc_hits]
        sources.extend(source_record(hit, uploaded=False) for hit in library_hits)
        return answer, sources


def _external_availability() -> tuple[bool, list[str]]:
    """Return whether consent-gated external search is configured and usable."""
    try:
        from app.services.scholarly_search import load_external_search_settings

        settings = load_external_search_settings()
    except Exception:
        return False, []
    if not settings.enabled:
        return False, []
    return True, settings.provider_labels()


def _probe_local_evidence(question: str, request_id: str | None = None) -> dict:
    """Assess local retrieval strength before answering or offering external search.

    Uses the same configured ``RETRIEVAL_TOP_K`` as the LangGraph retrieval node
    so the displayed local passage count matches the evidence supplied to
    synthesis.
    """
    trace_event(
        "local_retrieval_started",
        request_id=request_id,
        question_length=len(question),
    )
    try:
        configured_top_k = max(1, int(get_retrieval_top_k()))
    except (TypeError, ValueError):
        configured_top_k = 5
    try:
        try:
            hits = retrieve_library_context(question, top_k=configured_top_k)
        except TypeError:
            hits = retrieve_library_context(question)
    except Exception as exc:
        trace_event(
            "local_retrieval_failed",
            request_id=request_id,
            error_type=type(exc).__name__,
        )
        return {
            "status": SUFFICIENCY_SUFFICIENT,
            "sufficient": True,
            "partially_sufficient": False,
            "reason": "retrieval_unavailable",
            "message": "",
            "top_similarity": None,
            "passage_count": 0,
            "unique_doc_count": 0,
            "paper_title_matched": False,
        }
    trace_event(
        "local_retrieval_completed",
        request_id=request_id,
        hit_count=len(hits),
        top_k=configured_top_k,
    )
    result = assess_local_evidence_sufficiency(hits, question=question)
    result["hits"] = hits
    trace_event(
        "sufficiency_evaluated",
        request_id=request_id,
        status=str(result.get("status") or ""),
        sufficient=bool(result.get("sufficient")),
        partially_sufficient=bool(result.get("partially_sufficient")),
        reason=str(result.get("reason") or ""),
        top_similarity=result.get("top_similarity"),
        passage_count=result.get("passage_count"),
        unique_doc_count=result.get("unique_doc_count"),
        paper_title_matched=bool(result.get("paper_title_matched")),
        coverage=result.get("coverage"),
        uncovered_terms=list(result.get("uncovered_terms") or [])[:15],
    )
    return result


def _store_answer(
    conversation: dict,
    question: str,
    answer: str,
    sources: list[dict],
    *,
    limitations: str | None = None,
) -> None:
    structured = build_structured_response(answer, sources)
    append_message(
        st.session_state,
        conversation["id"],
        "assistant",
        answer,
        sources=sources,
        structured=structured.to_dict(),
        language=structured.language,
        limitations=limitations,
    )
    _record_activity(question)


def _external_cards(evidence: list[dict]) -> list[dict]:
    """Build display-safe source cards for normalized external evidence."""
    cards: list[dict] = []
    for item in evidence:
        cards.append(
            source_record(
                {**item, "text": str(item.get("text") or item.get("excerpt") or "")},
                uploaded=False,
            )
        )
    return cards


def _external_provider_labels(evidence: list[dict]) -> list[str]:
    try:
        from research.providers.registry import PROVIDER_DISPLAY_NAMES
    except Exception:
        PROVIDER_DISPLAY_NAMES = {}  # type: ignore[assignment]
    labels: list[str] = []
    for item in evidence:
        names = item.get("providers") or (
            [item.get("provider")] if item.get("provider") else []
        )
        for name in names:
            key = str(name or "").strip()
            if not key:
                continue
            label = PROVIDER_DISPLAY_NAMES.get(
                key.lower(), PROVIDER_DISPLAY_NAMES.get(key, key)
            )
            if label not in labels:
                labels.append(label)
    return labels


def _retrieve_external_phase(
    conversation: dict,
    question: str,
    request_id: str,
    provider_labels: list[str],
) -> None:
    """Phase 1 of Yes: call external providers, persist and display records.

    Records are stored as a conversation message with expanded source cards
    and cached for synthesis. A rerun then renders those records before phase 2
    (LLM synthesis) is attempted.
    """
    trace_event(
        "external_phase_started",
        request_id=request_id,
        configured_providers=list(provider_labels)[:10],
    )
    thinking = st.empty()
    _set_thinking(thinking, "Searching external scholarly sources…")
    trace_event(
        "external_providers_invoked",
        request_id=request_id,
        providers=list(provider_labels)[:10],
        question_length=len(question),
    )
    try:
        from app.services import scholarly_search

        result = scholarly_search.search_external_sources(question)
    except Exception as exc:
        trace_event(
            "external_providers_failed",
            request_id=request_id,
            error_type=type(exc).__name__,
        )
        result = {
            "enabled": True,
            "sources": [],
            "errors": [str(exc)],
            "providers": list(provider_labels),
        }
    if not isinstance(result, dict):
        result = {
            "enabled": True,
            "sources": [],
            "errors": ["External search returned an unexpected result."],
            "providers": list(provider_labels),
        }

    sources = [item for item in (result.get("sources") or []) if isinstance(item, dict)]
    errors = [
        str(item)
        for item in (result.get("errors") or [])
        if str(item or "").strip()
    ]
    from agent.nodes import external_source_to_evidence

    evidence = [external_source_to_evidence(item) for item in sources]
    # Rank retrieved records by relevance to the actual question so the most
    # pertinent records appear first, without dropping any provider result.
    try:
        from app.services.evidence_fusion import rank_external_sources

        evidence = rank_external_sources(evidence, question)
    except Exception:
        pass
    providers = _external_provider_labels(evidence) or [
        str(item) for item in (result.get("providers") or provider_labels)
    ]
    trace_event(
        "external_provider_search_completed",
        request_id=request_id,
        source_count=len(evidence),
        error_count=len(errors),
        providers=providers[:10],
        cached=bool(result.get("cached")),
    )

    if evidence:
        provider_text = ", ".join(providers) or "the configured external providers"
        noun = "record" if len(evidence) == 1 else "records"
        content = (
            f"Retrieved {len(evidence)} external scholarly {noun} from {provider_text}. "
            "These external metadata/abstract records are displayed before answer "
            "synthesis; they are not part of the local corpus."
        )
        if errors:
            content += (
                f" Some providers reported issues: {'; '.join(errors[:3])}"
            )
        message = append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            content,
            sources=_external_cards(evidence),
            language=detect_language(question),
        )
        message["external_records"] = True
        message["sources_expanded"] = True
        message["request_id"] = request_id
        message["provider_count"] = len(providers)
        message["providers"] = providers[:10]
        _cache_external_results(conversation, request_id, question, evidence)
        conversation["pending_external_synthesis"] = {
            "question": question,
            "request_id": request_id,
            "providers": providers,
        }
        conversation["request_state"] = "external_results_available"
        _store_conversation(conversation)
        trace_event(
            "external_results_persisted",
            request_id=request_id,
            record_count=len(evidence),
            providers=providers[:10],
            source_titles=[str(item.get("title") or "")[:120] for item in evidence[:3]],
        )
    else:
        detail = (
            f" Provider issues: {'; '.join(errors[:3])}" if errors else ""
        )
        content = (
            "No external scholarly records were returned for this question, so "
            f"answer synthesis was not started.{detail}"
        )
        message = append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            content,
            error=False,
        )
        message["external_records"] = True
        message["external_search_empty"] = True
        message["request_id"] = request_id
        conversation["request_state"] = "provider_error"
        _store_conversation(conversation)
        trace_event(
            "external_results_persisted",
            request_id=request_id,
            record_count=0,
            providers=providers[:10],
            error_count=len(errors),
        )
    thinking.empty()
    st.rerun()


def _synthesize_with_cached_external(
    conversation: dict,
    question: str,
    request_id: str,
) -> None:
    """Phase 2 of Yes/retry: synthesize using cached external evidence only."""
    cache = conversation.get("external_results_cache") or {}
    entry = cache.get(request_id)
    if not entry or str(entry.get("question") or "").strip() != str(question).strip():
        trace_event(
            "synthesis_cached_evidence_missing",
            request_id=request_id,
        )
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            "I couldn't complete that research request: the retrieved external "
            "records were no longer available in this session.",
            error=True,
        )
        _store_conversation(conversation)
        st.rerun()
        return
    external_evidence = list(entry.get("sources") or [])
    providers = _external_provider_labels(external_evidence)
    history = [
        message
        for message in (conversation.get("messages") or [])
        if not message.get("info_notice")
        and not message.get("synthesis_failed")
        and not message.get("external_records")
    ]
    trace_event(
        "generation_requested",
        request_id=request_id,
        phase="external_synthesis",
        external_evidence_count=len(external_evidence),
        provider_search_repeated=False,
    )
    thinking = st.empty()
    try:
        conversation["request_state"] = "synthesis_running"
        _store_conversation(conversation)
        answer, sources, _external_sources, error = _stream_library_answer(
            question,
            history,
            thinking,
            use_external_search=False,
            request_id=request_id,
            conversation=conversation,
            external_evidence=external_evidence,
        )
        if error:
            trace_event(
                "synthesis_failed",
                request_id=request_id,
                phase="external_synthesis",
                error=error,
            )
            _store_external_failure(
                conversation,
                question,
                request_id,
                external_evidence,
                error,
            )
            conversation["request_state"] = "synthesis_error"
            conversation.pop("processing_request_id", None)
            thinking.empty()
            _store_conversation(conversation)
            st.rerun()
            return
        _store_answer(conversation, question, answer, sources)
        processed = set(conversation.get("processed_request_ids") or [])
        processed.add(request_id)
        conversation["processed_request_ids"] = sorted(processed)
        conversation["external_last_used"] = {
            "question": question,
            "providers": providers,
        }
        conversation["request_state"] = "completed"
        conversation.pop("processing_request_id", None)
        _store_conversation(conversation)
        trace_event(
            "answer_persisted",
            request_id=request_id,
            phase="external_synthesis",
            answer_chars=len(answer),
            source_count=len(sources),
        )
    except Exception as exc:
        trace_event(
            "synthesis_failed",
            request_id=request_id,
            phase="external_synthesis",
            error_type=type(exc).__name__,
        )
        conversation["request_state"] = "synthesis_error"
        conversation.pop("processing_request_id", None)
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            f"I couldn't complete that research request: {exc}",
            error=True,
        )
        _store_conversation(conversation)
    finally:
        thinking.empty()
    st.rerun()


def _process_library_question(
    conversation: dict,
    question: str,
    *,
    append_user: bool = True,
    external_decision: dict | None = None,
) -> None:
    """Run one local-first library turn with optional contextual external consent."""
    request_id = _request_id(question)

    # Submission lock: prevent duplicate simultaneous processing of one request.
    processing = conversation.get("processing_request_id")
    if processing and str(processing) == str(request_id):
        return
    conversation["processing_request_id"] = request_id
    conversation["request_state"] = "submitted"
    conversation["request_id"] = request_id
    _store_conversation(conversation)

    history = [
        message
        for message in (conversation.get("messages") or [])
        if not message.get("info_notice")
        and not message.get("synthesis_failed")
        and not message.get("external_records")
    ]
    if append_user:
        append_message(
            st.session_state,
            conversation["id"],
            "user",
            question,
            language=detect_language(question),
        )
        with _chat_message("user"):
            render_user_message({"role": "user", "content": question})

    external_available, provider_labels = _external_availability()
    granted = bool(external_decision and external_decision.get("granted"))
    declined_partial = bool(
        external_decision
        and not external_decision.get("granted")
        and external_decision.get("partial_coverage")
    )
    declined_insufficient = bool(
        external_decision
        and not external_decision.get("granted")
        and external_decision.get("insufficient_local")
    )

    # Declining the optional external-search offer after a PARTIALLY_SUFFICIENT
    # local answer simply dismisses the offer with zero provider calls and no
    # redundant re-generation.
    if declined_partial:
        conversation["request_state"] = "completed"
        conversation.pop("processing_request_id", None)
        _store_conversation(conversation)
        st.rerun()
        return

    # Yes decision: phase 1 fetches external records, persists and displays
    # them, then reruns for phase 2 synthesis. Never repeat provider calls if
    # phase 1 already completed for this request.
    if granted and external_decision is not None:
        pending_synthesis = conversation.get("pending_external_synthesis") or {}
        if (
            str(pending_synthesis.get("request_id") or "") == request_id
            and str(pending_synthesis.get("question") or "").strip()
            == str(question).strip()
        ):
            return
        cache_entry = (conversation.get("external_results_cache") or {}).get(request_id)
        if cache_entry and str(cache_entry.get("question") or "").strip() == str(question).strip():
            conversation["pending_external_synthesis"] = {
                "question": question,
                "request_id": request_id,
                "providers": _external_provider_labels(
                    list(cache_entry.get("sources") or [])
                ),
            }
            conversation["request_state"] = "external_results_available"
            _store_conversation(conversation)
            st.rerun()
            return
        conversation["request_state"] = "external_search_running"
        _store_conversation(conversation)
        _retrieve_external_phase(
            conversation,
            question,
            request_id,
            list(provider_labels),
        )
        return

    # Local-first: probe the library only when no decision exists for this
    # request. If a consent offer is already pending for this exact question,
    # do not re-append the insufficient-evidence notice or re-probe, which
    # prevents duplicate messages across Streamlit reruns.
    sufficiency_status = SUFFICIENCY_SUFFICIENT
    uncovered_terms: list[str] = []
    partial_offer_pending = False
    if external_decision is None and external_available:
        pending = conversation.get("pending_external_offer") or {}
        pending_question = str(pending.get("question") or "").strip()
        current_question = str(question).strip()
        if pending_question and pending_question == current_question:
            # Offer already pending for this question; skip re-probing.
            pass
        else:
            # No pending offer, or a stale one for a different question: clear
            # the stale offer and probe the current question.
            if pending_question and pending_question != current_question:
                conversation.pop("pending_external_offer", None)
                _store_conversation(conversation)
            probe = _probe_local_evidence(question, request_id=request_id)
            conversation["request_state"] = "local_search_complete"
            _store_conversation(conversation)
            status = str(probe.get("status") or "")
            if status not in {SUFFICIENCY_SUFFICIENT, SUFFICIENCY_PARTIAL, SUFFICIENCY_INSUFFICIENT}:
                status = (
                    SUFFICIENCY_SUFFICIENT
                    if probe.get("sufficient", True)
                    else SUFFICIENCY_INSUFFICIENT
                )
            sufficiency_status = status
            uncovered_terms = list(probe.get("uncovered_terms") or [])
            if status == SUFFICIENCY_INSUFFICIENT:
                conversation["request_state"] = "local_evidence_insufficient"
                _store_conversation(conversation)
                message_text = str(probe.get("message") or insufficient_local_message())
                # Preserve the weak local passages that were retrieved so
                # contextual local findings are retained and visible, clearly
                # labeled as limited coverage.
                local_cards = [
                    source_record(hit, uploaded=False)
                    for hit in (probe.get("hits") or [])
                    if isinstance(hit, dict)
                ]
                notice = append_message(
                    st.session_state,
                    conversation["id"],
                    "assistant",
                    message_text,
                    sources=local_cards,
                    info_notice=True,
                    title="Insufficient local evidence",
                )
                notice["request_id"] = request_id
                notice["notice_kind"] = "insufficient_local"
                notice["uncovered_terms"] = uncovered_terms
                notice["coverage"] = probe.get("coverage")
                conversation["pending_external_offer"] = {
                    "question": question,
                    "request_id": request_id,
                    "message": message_text,
                    "insufficient_local": True,
                    "partial_coverage": False,
                    "uncovered_terms": uncovered_terms,
                }
                conversation.setdefault("local_sufficiency_cache", {})[request_id] = {
                    "status": SUFFICIENCY_INSUFFICIENT,
                    "uncovered_terms": uncovered_terms,
                }
                conversation["request_state"] = "awaiting_external_consent"
                # Clear the submission lock: we are waiting for user input, not
                # actively processing. The Yes/No decision path re-enters this
                # function with external_decision set.
                conversation.pop("processing_request_id", None)
                _store_conversation(conversation)
                trace_event(
                    "insufficient_message_persisted",
                    request_id=request_id,
                    reason=str(probe.get("reason") or ""),
                    top_similarity=probe.get("top_similarity"),
                    message_chars=len(message_text),
                )
                st.rerun()
            elif status == SUFFICIENCY_PARTIAL:
                partial_offer_pending = True
    elif declined_insufficient:
        cached_probe = (conversation.get("local_sufficiency_cache") or {}).get(request_id) or {}
        sufficiency_status = SUFFICIENCY_INSUFFICIENT
        uncovered_terms = list(cached_probe.get("uncovered_terms") or [])

    # While a blocking insufficient-local consent offer for this question awaits
    # the user's Yes/No decision, do not generate an answer.
    pending_offer_here = conversation.get("pending_external_offer") or {}
    if (
        external_decision is None
        and external_available
        and not partial_offer_pending
        and str(pending_offer_here.get("question") or "").strip()
        == str(question).strip()
    ):
        return

    limitation = None
    if declined_insufficient:
        limitation = (
            "External scholarly search was not used for this question. The answer "
            "is limited to the local research library, which did not contain strong "
            "evidence for this question."
        )
    elif sufficiency_status == SUFFICIENCY_PARTIAL:
        limitation = partial_local_message()

    thinking = st.empty()
    try:
        conversation["request_state"] = "local_only" if declined_insufficient else "synthesis_running"
        _store_conversation(conversation)
        trace_event(
            "generation_requested",
            request_id=request_id,
            phase="local_only",
            sufficiency_status=sufficiency_status,
            external_evidence_count=0,
            provider_search_repeated=False,
        )
        answer, sources, external_sources, error = _stream_library_answer(
            question,
            history,
            thinking,
            use_external_search=False,
            request_id=request_id,
            conversation=conversation,
            external_evidence=None,
            sufficiency_status=sufficiency_status,
            uncovered_terms=uncovered_terms,
        )
        if error:
            # Local-only generation failed.
            thinking.empty()
            conversation["request_state"] = "synthesis_error"
            conversation.pop("processing_request_id", None)
            append_message(
                st.session_state,
                conversation["id"],
                "assistant",
                f"I couldn't complete that research request: {error}",
                error=True,
            )
            _store_conversation(conversation)
            thinking.empty()
            st.rerun()
            return
        _store_answer(conversation, question, answer, sources, limitations=limitation)
        if partial_offer_pending and external_available:
            conversation["pending_external_offer"] = {
                "question": question,
                "request_id": request_id,
                "message": partial_local_message(),
                "insufficient_local": False,
                "partial_coverage": True,
                "uncovered_terms": uncovered_terms,
            }
            conversation["request_state"] = "awaiting_external_consent"
        else:
            conversation["request_state"] = "completed"
        processed = set(conversation.get("processed_request_ids") or [])
        processed.add(request_id)
        conversation["processed_request_ids"] = sorted(processed)
        conversation.pop("processing_request_id", None)
        _store_conversation(conversation)
        trace_event(
            "answer_persisted",
            request_id=request_id,
            phase="local_only",
            sufficiency_status=sufficiency_status,
            answer_chars=len(answer),
            source_count=len(sources),
            limited=bool(limitation),
        )
    except Exception as exc:
        thinking.empty()
        conversation["request_state"] = "synthesis_error"
        conversation.pop("processing_request_id", None)
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            f"I couldn't complete that research request: {exc}",
            error=True,
        )
        _store_conversation(conversation)
    finally:
        thinking.empty()
    st.rerun()


def _cache_external_results(
    conversation: dict, request_id: str, question: str, external_sources: list[dict]
) -> None:
    """Persist retrieved external records keyed by request so synthesis (and a
    retry) can reuse them without repeating provider calls."""
    cache = conversation.setdefault("external_results_cache", {})
    cache[request_id] = {
        "question": question,
        "sources": external_sources,
        "cached_at": datetime.now().isoformat(timespec="seconds"),
    }
    # Keep the cache bounded: drop the oldest entry when it grows.
    if len(cache) > 8:
        oldest_key = min(
            cache.items(), key=lambda kv: str(kv[1].get("cached_at", ""))
        )[0]
        cache.pop(oldest_key, None)
    _store_conversation(conversation)


def _store_external_failure(
    conversation: dict,
    question: str,
    request_id: str,
    external_sources: list[dict],
    error_message: str,
) -> None:
    """Record a synthesis failure while preserving the retrieved external records.

    The records already rendered before synthesis remain in the conversation
    (expanded source cards) and stay cached for retry without provider searches.
    """
    has_records_message = any(
        message.get("external_records")
        and message.get("request_id") == request_id
        for message in (conversation.get("messages") or [])
    )
    sources = [] if has_records_message else _external_cards(list(external_sources))
    detail = (
        "I retrieved external scholarly records, but answer synthesis did not "
        "complete successfully. Your retrieved results remain available above; "
        "retry synthesis to generate an answer without repeating the provider searches."
    )
    message = append_message(
        st.session_state,
        conversation["id"],
        "assistant",
        f"{detail}\n\n_(Synthesis issue: {error_message})_",
        sources=sources,
        error=False,
    )
    message["synthesis_failed"] = True
    message["request_id"] = request_id
    _cache_external_results(conversation, request_id, question, list(external_sources))


def _retry_synthesis(conversation: dict, question: str, request_id: str) -> bool:
    """Re-run answer synthesis using cached external results (no provider re-search)."""
    trace_event(
        "retry_synthesis_requested",
        request_id=request_id,
        question_length=len(question),
    )
    cache = conversation.get("external_results_cache", {})
    entry = cache.get(request_id)
    if not entry or str(entry.get("question") or "").strip() != str(question).strip():
        trace_event("retry_synthesis_unavailable", request_id=request_id)
        return False
    external_evidence = list(entry.get("sources") or [])
    providers = _external_provider_labels(external_evidence)
    history = [
        message
        for message in (conversation.get("messages") or [])
        if not message.get("info_notice")
        and not message.get("synthesis_failed")
        and not message.get("external_records")
    ]
    trace_event(
        "generation_requested",
        request_id=request_id,
        phase="retry_synthesis",
        external_evidence_count=len(external_evidence),
        provider_search_repeated=False,
    )
    thinking = st.empty()
    try:
        conversation["request_state"] = "synthesis_running"
        _store_conversation(conversation)
        answer, sources, _external_sources, error = _stream_library_answer(
            question,
            history,
            thinking,
            use_external_search=False,
            request_id=request_id,
            conversation=conversation,
            external_evidence=external_evidence,
        )
        if error:
            trace_event(
                "synthesis_failed",
                request_id=request_id,
                phase="retry_synthesis",
                error=error,
            )
            conversation["request_state"] = "synthesis_error"
            conversation.pop("processing_request_id", None)
            thinking.empty()
            append_message(
                st.session_state,
                conversation["id"],
                "assistant",
                f"I couldn't complete that research request: {error}",
                error=True,
            )
            _store_conversation(conversation)
            thinking.empty()
            st.rerun()
            return True
        _store_answer(conversation, question, answer, sources)
        for message in conversation.get("messages") or []:
            if message.get("synthesis_failed") and message.get("request_id") == request_id:
                message["retry_resolved"] = True
        processed = set(conversation.get("processed_request_ids") or [])
        processed.add(request_id)
        conversation["processed_request_ids"] = sorted(processed)
        conversation["external_last_used"] = {
            "question": question,
            "providers": providers,
        }
        conversation["request_state"] = "completed"
        conversation.pop("processing_request_id", None)
        _store_conversation(conversation)
        trace_event(
            "answer_persisted",
            request_id=request_id,
            phase="retry_synthesis",
            answer_chars=len(answer),
            source_count=len(sources),
        )
        thinking.empty()
        st.rerun()
        return True
    except Exception as exc:
        trace_event(
            "synthesis_failed",
            request_id=request_id,
            phase="retry_synthesis",
            error_type=type(exc).__name__,
        )
        conversation["request_state"] = "synthesis_error"
        conversation.pop("processing_request_id", None)
        thinking.empty()
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            f"I couldn't complete that research request: {exc}",
            error=True,
        )
        _store_conversation(conversation)
        thinking.empty()
        st.rerun()
        return True


def _render_retry_synthesis_button(conversation: dict, message: dict) -> None:
    """Render a retry-synthesis action for a failed-synthesis assistant turn."""
    if message.get("retry_resolved"):
        return
    request_id = message.get("request_id")
    if not request_id:
        return
    key = f"retry_synthesis_{conversation['id']}_{request_id}"
    if st.button("Retry answer synthesis", key=key, use_container_width=True):
        question = str(message.get("content") or "")
        # Extract the original question from the cached entry instead.
        cache = conversation.get("external_results_cache", {})
        entry = cache.get(request_id) or {}
        _retry_synthesis(conversation, str(entry.get("question") or question), request_id)


def _process_question(
    conversation: dict,
    question: str,
    document: dict | None,
    include_library: bool,
) -> None:
    history = list(conversation.get("messages") or [])
    append_message(
        st.session_state,
        conversation["id"],
        "user",
        question,
        language=detect_language(question),
    )
    with _chat_message("user"):
        render_user_message({"role": "user", "content": question})

    thinking = st.empty()
    try:
        answer, sources = _stream_document_answer(
            question,
            history,
            document,
            include_library,
            conversation,
            thinking,
        )
        _store_answer(conversation, question, answer, sources)
    except Exception as exc:
        thinking.empty()
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            f"I couldn't complete that research request: {exc}",
            error=True,
        )
    finally:
        thinking.empty()
    st.rerun()


def _migrate_legacy_ra_state(conversation: dict) -> None:
    """Preserve any Research Assistant turns created before chat history was unified."""
    if st.session_state.get("assistant_legacy_migrated"):
        return
    legacy_messages = list(st.session_state.get("ra_messages") or [])
    if not conversation.get("messages") and legacy_messages:
        for message in legacy_messages:
            if message.get("role") in {"user", "assistant"} and message.get("content", "").strip():
                append_message(
                    st.session_state,
                    conversation["id"],
                    message["role"],
                    message["content"],
                    sources=message.get("sources") or [],
                    error=bool(message.get("error")),
                )
    legacy_document = st.session_state.get("ra_document")
    if not conversation.get("document") and legacy_document:
        conversation["document"] = legacy_document
        conversation["attachment_nonce"] = int(conversation.get("attachment_nonce", 0))
        _store_conversation(conversation)
    st.session_state.assistant_legacy_migrated = True


def render_research_assistant() -> None:
    """Render the single conversational experience shared by every research task."""
    _trace_once("page_rendered", "page_rendered", process_id=os.getpid())
    try:
        api_ok = is_api_configured()
    except Exception:
        api_ok = False

    conversation = get_active_conversation(st.session_state)
    _migrate_legacy_ra_state(conversation)
    conversation = get_active_conversation(st.session_state)

    include_library = bool(conversation.get("include_library"))
    external_available, external_labels = _external_availability()
    last_external = conversation.get("external_last_used") or {}
    last_external_labels = list(last_external.get("providers") or []) if last_external else []
    chip_labels = last_external_labels or (external_labels if external_available else [])
    st.markdown(
        '<div class="ra-page-header">'
        '<div class="ra-eyebrow">Research Assistant</div>'
        '<div class="ra-page-title">Evidence-grounded research workspace</div>'
        '<div class="ra-page-subtitle">Ask the local literature, attach a paper, and inspect every cited source.</div>'
        f"{_scope_chips_html(conversation.get('document'), include_library, bool(last_external_labels), chip_labels, external_available)}"
        "</div>",
        unsafe_allow_html=True,
    )
    document = _render_active_document(conversation, api_ok)
    if document is not None and conversation.get("pending_external_offer"):
        conversation.pop("pending_external_offer", None)
        _store_conversation(conversation)

    messages = list(conversation.get("messages") or [])
    pending = None
    if messages:
        for index, message in enumerate(messages):
            _render_message(message, index)
            message_request_id = message.get("request_id")
            if (
                message.get("notice_kind") == "insufficient_local"
                and message_request_id
            ):
                _trace_once(
                    f"insufficient_message_displayed:{conversation['id']}",
                    "insufficient_message_displayed",
                    str(message_request_id),
                    message_chars=len(str(message.get("content") or "")),
                )
            if message.get("external_records") and message_request_id:
                if message.get("external_search_empty"):
                    _trace_once(
                        f"external_empty_displayed:{conversation['id']}",
                        "external_results_rendered",
                        str(message_request_id),
                        record_count=0,
                        providers=list(message.get("providers") or []),
                    )
                else:
                    _trace_once(
                        f"external_results_rendered:{conversation['id']}",
                        "external_results_rendered",
                        str(message_request_id),
                        record_count=len(message.get("sources") or []),
                        providers=list(message.get("providers") or []),
                        expanded=bool(message.get("sources_expanded")),
                    )
            if message.get("synthesis_failed") and message_request_id:
                _render_retry_synthesis_button(conversation, message)
    else:
        st.markdown(
            '<div class="chat-welcome">'
            '<div class="chat-welcome-title">What are you researching?</div>'
            '<div class="chat-welcome-copy">Ask the local literature or attach a paper with the paperclip.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        prompts = DOCUMENT_PROMPTS if document else SUGGESTED_PROMPTS
        prompt_cols = st.columns(2)
        for index, prompt in enumerate(prompts):
            with prompt_cols[index % 2]:
                if st.button(
                    prompt,
                    key=f"assistant_suggestion_{conversation['id']}_{index}",
                    use_container_width=True,
                    disabled=not api_ok or bool(document and not document.get("consent")),
                ):
                    pending = prompt

    pending_offer = conversation.get("pending_external_offer")
    if pending_offer and document is None and api_ok and external_available:
        _render_external_offer(conversation, pending_offer, external_labels)

    consent_pending = bool(document and not document.get("consent"))
    if consent_pending:
        st.caption("Consent is required before this paper can be embedded or sent for answer generation.")
    if not api_ok:
        st.caption("OpenRouter is not configured. PDF extraction remains local; retrieval and answers are unavailable.")

    max_mb = st.get_option("server.maxUploadSize") or 200
    submission = st.chat_input(
        "Ask about the active paper..." if document else "Ask the local research library...",
        key=f"assistant_chat_input_{conversation['id']}",
        accept_file=True,
        file_type=["pdf"],
        max_upload_size=max_mb,
    )

    submitted_text = pending or ""
    attached_files = []
    if submission is not None:
        submitted_text = getattr(submission, "text", submission if isinstance(submission, str) else "")
        attached_files = list(getattr(submission, "files", []) or [])

    if attached_files:
        if len(attached_files) > 1:
            st.warning("Attach one PDF at a time. The current paper has not been replaced.")
        elif _adopt_upload(conversation, attached_files[0]):
            if submitted_text and submitted_text.strip():
                conversation["pending_question"] = submitted_text.strip()
                _store_conversation(conversation)
            st.rerun()

    if submitted_text and str(submitted_text).strip():
        submitted_text = str(submitted_text).strip()
        if document and not document.get("consent"):
            conversation["pending_question"] = submitted_text
            _store_conversation(conversation)
            st.rerun()
        elif api_ok:
            conversation.pop("pending_question", None)
            if document is None:
                _clear_stale_offer(conversation, submitted_text)
                _store_conversation(conversation)
                _trace_once(
                    f"question_submitted:{conversation['id']}",
                    "question_submitted",
                    _request_id(submitted_text),
                    conversation_id=conversation["id"],
                    question_length=len(submitted_text),
                    document_attached=False,
                )
                _process_library_question(conversation, submitted_text)
            else:
                _store_conversation(conversation)
                _process_question(
                    conversation,
                    submitted_text,
                    document,
                    include_library=include_library,
                )
        else:
            st.warning("Configure OpenRouter before sending a research question.")

    pending_question = conversation.get("pending_question")
    if pending_question and document and document.get("consent") and api_ok:
        conversation.pop("pending_question", None)
        _store_conversation(conversation)
        _process_question(
            conversation,
            str(pending_question).strip(),
            document,
            include_library=include_library,
        )

    # Consume a per-question external-search decision exactly once. A previous
    # "Yes" only ever applies to the question it was granted for.
    decision = conversation.get("external_decision")
    if decision and document is None and api_ok:
        conversation.pop("external_decision", None)
        _store_conversation(conversation)
        decision_question = str(decision.get("question") or "").strip()
        if decision_question:
            _process_library_question(
                conversation,
                decision_question,
                append_user=False,
                external_decision=decision,
            )

    # Phase 2 of a Yes decision: records have already been rendered above from
    # the persisted records message; synthesize with cached evidence only.
    pending_synthesis = conversation.get("pending_external_synthesis")
    if pending_synthesis and document is None and api_ok:
        conversation.pop("pending_external_synthesis", None)
        _store_conversation(conversation)
        synthesis_question = str(pending_synthesis.get("question") or "").strip()
        synthesis_request_id = str(pending_synthesis.get("request_id") or "")
        if synthesis_question and synthesis_request_id:
            _synthesize_with_cached_external(
                conversation,
                synthesis_question,
                synthesis_request_id,
            )

    st.caption(f"Research Assistant build {BUILD_MARKER}")


if __name__ == "__main__":
    render_research_assistant()
