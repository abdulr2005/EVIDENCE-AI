"""Primary conversational interface for local and document-grounded research."""

from __future__ import annotations

import hashlib
import html
from datetime import datetime
from typing import Optional

import streamlit as st

from app.services.chat_history import (
    CONVERSATIONS_KEY,
    append_message,
    get_active_conversation,
)
from app.services.config import is_api_configured
from app.services.document_chat import (
    generate_answer_stream,
    prepare_document_index,
    retrieve_document_context,
    retrieve_library_context,
    source_record,
)
from app.services.local_evidence import (
    assess_local_evidence_sufficiency,
    insufficient_local_message,
)
from app.services.pdf import extract_uploaded_pdf
from app.services.response_schema import build_structured_response, detect_language, text_direction
from app.ui.components.response_renderer import (
    render_assistant_message,
    render_user_message,
)


def _request_id(question: str) -> str:
    """Stable, question-scoped request identifier.

    Used to associate a submitted question with its consent offer, decision,
    cached external results, and assistant messages so that Streamlit reruns
    cannot duplicate or cross-link request components.
    """
    return hashlib.sha256(str(question).strip().encode("utf-8")).hexdigest()[:16]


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
    providers = ", ".join(provider_labels) or "the configured providers"
    with _chat_message("assistant"):
        st.markdown(
            '<div class="ra-external-offer">'
            '<div class="ra-external-offer-title">Would you like me to search external '
            "scholarly sources?</div>"
            '<div class="ra-external-offer-copy">The local research library did not '
            "contain enough evidence for this question. Searching sends this question to "
            f"{html.escape(providers)} and returns bibliographic metadata and abstracts "
            "only. External records are labeled as external and are never added to the "
            "local corpus or presented as local full text.</div></div>",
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
            conversation["external_decision"] = {
                "question": question,
                "granted": True,
                "insufficient_local": True,
                "decided_at": datetime.now().isoformat(timespec="seconds"),
            }
            conversation.pop("pending_external_offer", None)
            _store_conversation(conversation)
            st.rerun()
    with col_no:
        if st.button(
            "No, Continue with Local Library Only",
            key=f"assistant_external_no_{conversation['id']}",
            use_container_width=True,
        ):
            conversation["external_decision"] = {
                "question": question,
                "granted": False,
                "insufficient_local": True,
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
        events = iter(
            run_research_query_stream(
                get_agent(),
                question,
                history=history,
                use_external_search=True,
            )
        )
    else:
        call_kwargs: dict = {}
        if external_evidence:
            call_kwargs["external_evidence"] = external_evidence
        events = iter(run_research_query_stream(get_agent(), question, history=history, **call_kwargs))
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


def _probe_local_evidence(question: str) -> dict:
    """Assess local retrieval strength before offering external search."""
    try:
        hits = retrieve_library_context(question)
    except Exception:
        return {
            "sufficient": True,
            "reason": "retrieval_unavailable",
            "message": "",
            "top_similarity": None,
            "passage_count": 0,
        }
    return assess_local_evidence_sufficiency(hits)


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


def _process_library_question(
    conversation: dict,
    question: str,
    *,
    append_user: bool = True,
    external_decision: dict | None = None,
) -> None:
    """Run one local-first library turn with optional contextual external consent."""
    request_id = _request_id(question)
    history = [
        message
        for message in (conversation.get("messages") or [])
        if not message.get("info_notice") and not message.get("synthesis_failed")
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
    declined_insufficient = bool(
        external_decision
        and not external_decision.get("granted")
        and external_decision.get("insufficient_local")
    )

    # Local-first: probe the library only when no decision exists for this
    # request. If a consent offer is already pending for this exact question,
    # do not re-append the insufficient-evidence notice or re-probe, which
    # prevents duplicate messages across Streamlit reruns.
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
            probe = _probe_local_evidence(question)
            if not probe.get("sufficient", True):
                message = str(probe.get("message") or insufficient_local_message())
                append_message(
                    st.session_state,
                    conversation["id"],
                    "assistant",
                    message,
                    info_notice=True,
                    title="Insufficient local evidence",
                )
                conversation["pending_external_offer"] = {
                    "question": question,
                    "request_id": request_id,
                    "message": message,
                    "insufficient_local": True,
                }
                _store_conversation(conversation)
                st.rerun()

    # While a consent offer for this question awaits the user's Yes/No
    # decision, do not generate an answer. Wait for the decision path at the
    # bottom of render_research_assistant to invoke this function again with
    # external_decision set (which only happens after the user chooses).
    pending_offer_here = conversation.get("pending_external_offer") or {}
    if (
        external_decision is None
        and external_available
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

    thinking = st.empty()
    try:
        answer, sources, external_sources, error = _stream_library_answer(
            question,
            history,
            thinking,
            use_external_search=granted,
            request_id=request_id,
            conversation=conversation,
        )
        if error:
            # Generation/workflow failed. If external records were retrieved,
            # keep them visible and offer a retry that does not re-search.
            if external_sources:
                _store_external_failure(
                    conversation,
                    question,
                    request_id,
                    external_sources,
                    error,
                )
                thinking.empty()
                _store_conversation(conversation)
                st.rerun()
                return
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
            return
        _store_answer(conversation, question, answer, sources, limitations=limitation)
        processed = set(conversation.get("processed_request_ids") or [])
        processed.add(request_id)
        conversation["processed_request_ids"] = sorted(processed)
        if granted:
            conversation["external_last_used"] = {
                "question": question,
                "providers": provider_labels,
            }
        _store_conversation(conversation)
    except Exception as exc:
        thinking.empty()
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
    """Persist retrieved external records keyed by request so a synthesis retry
    can reuse them without repeating provider calls."""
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
    """Record retrieved external results alongside a synthesis failure.

    The results stay visible in the conversation with provider attribution, and
    the failure is communicated clearly. A retry can re-run synthesis without
    re-searching the providers.
    """
    sources = [
        source_record(
            {**item, "text": item.get("text") or item.get("excerpt", "")},
            uploaded=False,
        )
        for item in external_sources
    ]
    detail = (
        "I retrieved external scholarly records, but answer synthesis did not "
        "complete successfully. Your retrieved results remain below; retry "
        "synthesis to generate an answer without repeating the provider searches."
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
    cache = conversation.get("external_results_cache", {})
    entry = cache.get(request_id)
    if not entry or str(entry.get("question") or "").strip() != str(question).strip():
        return False
    external_evidence = list(entry.get("sources") or [])
    history = [
        message
        for message in (conversation.get("messages") or [])
        if not message.get("info_notice") and not message.get("synthesis_failed")
    ]
    thinking = st.empty()
    try:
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
        thinking.empty()
        _store_conversation(conversation)
        thinking.empty()
        st.rerun()
        return True
    except Exception as exc:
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
            if message.get("synthesis_failed") and message.get("request_id"):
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


if __name__ == "__main__":
    render_research_assistant()
