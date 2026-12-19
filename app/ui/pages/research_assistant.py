"""Primary conversational interface for local and document-grounded research."""

from __future__ import annotations

import hashlib
import html
from datetime import datetime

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
from app.services.pdf import extract_uploaded_pdf
from app.services.response_schema import build_structured_response, detect_language, text_direction
from app.ui.components.response_renderer import (
    render_assistant_message,
    render_user_message,
)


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
    conversation["include_external"] = False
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
    with st.chat_message(role):
        if role == "user":
            render_user_message(message)
        else:
            render_assistant_message(message, index)


def _scope_chips_html(
    document: dict | None,
    include_library: bool,
    include_external: bool = False,
    external_provider_labels: list[str] | None = None,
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
        if include_external:
            provider_text = ", ".join(external_provider_labels or []) or "external providers"
            chips.append(
                '<span class="ra-scope-chip active">External metadata · '
                + html.escape(provider_text)
                + "</span>"
            )
    return (
        '<div class="ra-scope-row">'
        '<span class="ra-scope-chip">Grounded answers · cited sources</span>'
        + "".join(chips)
        + "</div>"
    )


def _apply_status_event(status, event: dict) -> None:
    message = str(event.get("message") or "").strip()
    if not message:
        return
    status.write(message)
    if event.get("type") == "error" or event.get("level") == "error":
        status.update(label="Research request failed", state="error", expanded=True)
    else:
        status.update(label=message[:90], state="running", expanded=True)


def _streamed_text(streamed) -> str:
    if isinstance(streamed, str):
        return streamed
    if streamed is None:
        return ""
    return "".join(str(part) for part in streamed)


def _stream_library_answer(
    question: str,
    history: list[dict],
    status,
    *,
    use_external_search: bool = False,
) -> tuple[str, list[dict]]:
    """Stream a LangGraph workflow answer with real model tokens and sources."""
    from app.services.agent import get_agent, run_research_query_stream

    status.write("Retrieving passages from the local research library...")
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
        events = iter(run_research_query_stream(get_agent(), question, history=history))
    holder = {"final": {}, "error": None, "pending_token": None}

    try:
        while True:
            event = next(events)
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "status":
                _apply_status_event(status, event)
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

    if holder["error"]:
        raise RuntimeError(holder["error"])

    if holder["pending_token"] is not None:
        status.write("Generating answer tokens from the configured model...")
        status.update(label="Generating answer...", state="running", expanded=True)

    with st.chat_message("assistant"):
        streamed = ""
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
                            _apply_status_event(status, event)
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
        final = holder.get("final") or {}
        answer = str(final.get("final_report") or streamed or "").strip()
        if holder["error"]:
            raise RuntimeError(holder["error"])
        if not answer:
            raise RuntimeError("No answer was returned by the research workflow.")
        if answer.startswith("Answer generation failed:"):
            raise RuntimeError(answer)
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
        status.update(label="Answer ready", state="complete", expanded=False)
        return answer, sources


def _stream_document_answer(
    question: str,
    history: list[dict],
    document: dict,
    include_library: bool,
    conversation: dict,
    status,
) -> tuple[str, list[dict]]:
    """Retrieve uploaded-document context and stream real OpenRouter tokens."""
    status.write("Retrieving passages from the uploaded paper...")
    doc_hits, library_hits, library_error = _prepare_evidence(
        question, document, include_library
    )
    conversation["document"] = document
    _store_conversation(conversation)
    status.write(
        f"Retrieved {len(doc_hits)} uploaded-paper and "
        f"{len(library_hits)} library passages."
    )
    if library_error:
        status.write("The local library was unavailable; using the uploaded paper only.")
    status.write("Generating answer from the retrieved passages...")
    status.update(label="Generating answer...", state="running", expanded=True)

    holder = {"error": None}

    with st.chat_message("assistant"):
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
        status.update(label="Answer ready", state="complete", expanded=False)
        return answer, sources


def _process_question(
    conversation: dict,
    question: str,
    document: dict | None,
    include_library: bool,
    *,
    include_external: bool = False,
) -> None:
    history = list(conversation.get("messages") or [])
    append_message(
        st.session_state,
        conversation["id"],
        "user",
        question,
        language=detect_language(question),
    )
    with st.chat_message("user"):
        render_user_message({"role": "user", "content": question})

    status = st.status("Researching evidence...", expanded=True)
    try:
        if document is None:
            answer, sources = _stream_library_answer(
                question,
                history,
                status,
                use_external_search=bool(include_external),
            )
        else:
            answer, sources = _stream_document_answer(
                question,
                history,
                document,
                include_library,
                conversation,
                status,
            )
        structured = build_structured_response(answer, sources)
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            answer,
            sources=sources,
            structured=structured.to_dict(),
            language=structured.language,
        )
        _record_activity(question)
    except Exception as exc:
        status.update(label="Research request failed", state="error", expanded=True)
        status.write(f"I couldn't complete that research request: {exc}")
        append_message(
            st.session_state,
            conversation["id"],
            "assistant",
            f"I couldn't complete that research request: {exc}",
            error=True,
        )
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
    try:
        from app.services.scholarly_search import load_external_search_settings

        external_settings = load_external_search_settings()
        external_available = bool(external_settings.enabled)
        external_labels = external_settings.provider_labels() if external_available else []
    except Exception:
        external_available = False
        external_labels = []
    external_key = f"assistant_include_external_{conversation['id']}"
    if external_available and conversation.get("document") is None:
        include_external = bool(
            st.session_state.get(
                external_key,
                conversation.get("include_external", False),
            )
        ) and api_ok
    else:
        include_external = False
    st.markdown(
        '<div class="ra-page-header">'
        '<div class="ra-eyebrow">Research Assistant</div>'
        '<div class="ra-page-title">Evidence-grounded research workspace</div>'
        '<div class="ra-page-subtitle">Ask the local literature, attach a paper, and inspect every cited source.</div>'
        f"{_scope_chips_html(conversation.get('document'), include_library, include_external, external_labels)}"
        "</div>",
        unsafe_allow_html=True,
    )
    document = _render_active_document(conversation, api_ok)

    if external_available and document is None:
        external_consent = st.checkbox(
            "Include external scholarly metadata ("
            + ", ".join(external_labels)
            + ")",
            value=bool(conversation.get("include_external", False)),
            key=external_key,
            disabled=not api_ok,
            help=(
                "Opt in to sending this question to the selected external metadata "
                "providers. Results contain metadata/abstracts only and are labeled "
                "as external sources."
            ),
        )
        include_external = bool(external_consent) and api_ok
        conversation["include_external"] = bool(external_consent)
        if external_consent:
            st.caption(
                "External search sends your question to "
                + ", ".join(external_labels)
                + ". Returned records are metadata or abstracts only and are never "
                "presented as local full text."
            )
        _store_conversation(conversation)
    else:
        include_external = False
        if not external_available and conversation.get("include_external"):
            conversation["include_external"] = False
            _store_conversation(conversation)

    messages = list(conversation.get("messages") or [])
    pending = None
    if messages:
        for index, message in enumerate(messages):
            _render_message(message, index)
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
            _store_conversation(conversation)
            _process_question(
                conversation,
                submitted_text,
                document,
                include_library=include_library,
                include_external=include_external,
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
            include_external=include_external,
        )


if __name__ == "__main__":
    render_research_assistant()
