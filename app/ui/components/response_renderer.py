"""Safe structured-response and source-card renderer for the chat UI.

All untrusted text (model output, PDF text, provider metadata, user prompts)
is escaped before it reaches controlled HTML. This module never emits script
tags, event handlers, or javascript/data URLs.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import streamlit as st

from app.services.response_schema import (
    CalloutBlock,
    CodeBlock,
    HeadingBlock,
    ListBlock,
    MathBlock,
    ParagraphBlock,
    SourceRecord,
    SourcesBlock,
    StructuredResponse,
    SummaryBlock,
    TableBlock,
    assign_source_ids,
    build_structured_response,
    detect_language,
    doi_url,
    escape_text,
    format_inline_text,
    normalize_source_record,
    safe_url,
    structured_from_dict,
    text_direction,
)

ORIGIN_LABELS = {
    "local_library": "Local Research Library",
    "uploaded_document": "Uploaded document",
    "external_provider": "External source",
}
AVAILABILITY_LABELS = {
    "metadata_only": "Metadata only",
    "abstract": "Abstract only",
    "full_text": "Full text passage",
}
SUMMARY_LABELS = {"en": "Summary", "mixed": "Summary", "ar": "الملخص"}
PROVIDER_LABELS = {
    "openalex": "OpenAlex",
    "crossref": "Crossref",
    "europepmc": "Europe PMC",
    "local_library": "Local Research Library",
    "uploaded_pdf": "Uploaded PDF",
}


def provider_display_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return PROVIDER_LABELS.get(text.lower(), text)


def _record_text(block: Any) -> str:
    for attribute in ("text", "latex", "code"):
        value = getattr(block, attribute, None)
        if value:
            return str(value)
    if isinstance(block, ListBlock):
        return " ".join(block.items)
    if isinstance(block, TableBlock):
        pieces = [" ".join(block.columns)]
        pieces.extend(" ".join(row) for row in block.rows)
        return " ".join(pieces)
    return ""


def _resolve_direction(response: StructuredResponse, raw_content: str, language: Optional[str]):
    resolved_language = language if language in {"en", "ar", "mixed"} else response.language
    if resolved_language not in {"en", "ar", "mixed"}:
        text = raw_content or " ".join(_record_text(block) for block in response.blocks)
        resolved_language = detect_language(text)
    direction_source = raw_content or " ".join(
        _record_text(block) for block in response.blocks
    )
    direction = text_direction(direction_source, resolved_language)
    lang_attr = resolved_language if resolved_language in {"en", "ar"} else "en"
    return resolved_language, direction, lang_attr


def _render_list_block(block: ListBlock, *, rtl: bool) -> str:
    tag = "ol" if block.ordered else "ul"
    item_class = "ra-block-list-item"
    items = "".join(
        f'<li class="{item_class}">{format_inline_text(item, rtl=rtl)}</li>'
        for item in block.items
    )
    return f'<{tag} class="ra-block-list">{items}</{tag}>'


def _render_table_block(block: TableBlock, *, rtl: bool) -> str:
    headers = "".join(
        f'<th scope="col" dir="auto">{format_inline_text(column, rtl=rtl)}</th>'
        for column in block.columns
    )
    rows = []
    for row in block.rows:
        cells = "".join(
            f'<td dir="auto">{format_inline_text(cell, rtl=rtl)}</td>' for cell in row
        )
        rows.append(f"<tr>{cells}</tr>")
    caption = (
        f'<caption class="ra-table-caption">{escape_text(block.caption)}</caption>'
        if block.caption
        else ""
    )
    body = "".join(rows)
    return (
        f'<div class="ra-table-wrap" dir="ltr">'
        f'<table class="ra-table">{caption}<thead><tr>{headers}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _render_block(block: Any, *, language: str, rtl: bool) -> str:
    if isinstance(block, SummaryBlock):
        label = SUMMARY_LABELS.get(language, "Summary")
        return (
            f'<div class="ra-summary">'
            f'<div class="ra-summary-label">{escape_text(label)}</div>'
            f'<p class="ra-summary-text">{format_inline_text(block.text, rtl=rtl)}</p>'
            f"</div>"
        )
    if isinstance(block, ParagraphBlock):
        return (
            f'<p class="ra-block-paragraph">'
            f"{format_inline_text(block.text, rtl=rtl)}</p>"
        )
    if isinstance(block, HeadingBlock):
        level = min(max(int(block.level), 1), 4)
        tag = {1: "h2", 2: "h3", 3: "h4", 4: "h5"}.get(level, "h4")
        return (
            f'<{tag} class="ra-block-heading ra-heading-{level}">'
            f"{format_inline_text(block.text, rtl=rtl)}</{tag}>"
        )
    if isinstance(block, ListBlock):
        return _render_list_block(block, rtl=rtl)
    if isinstance(block, TableBlock):
        return _render_table_block(block, rtl=rtl)
    if isinstance(block, CodeBlock):
        label = (
            f'<div class="ra-code-label" dir="ltr">{escape_text(block.language)}</div>'
            if block.language
            else ""
        )
        return (
            f'<div class="ra-code-wrap">{label}'
            f'<pre class="ra-code" dir="ltr"><code>{escape_text(block.code)}</code></pre>'
            f"</div>"
        )
    if isinstance(block, MathBlock):
        return (
            f'<div class="ra-math" dir="ltr">'
            f'<span class="ra-math-label">Equation source (LaTeX)</span>'
            f'<code class="ra-math-code">{escape_text(block.latex)}</code>'
            f"</div>"
        )
    if isinstance(block, CalloutBlock):
        tone = block.tone if block.tone in {"note", "info", "warning", "success"} else "note"
        return (
            f'<div class="ra-callout ra-callout-{tone}">'
            f"{format_inline_text(block.text, rtl=rtl)}</div>"
        )
    if isinstance(block, SourcesBlock):
        return ""
    return ""


def blocks_to_html(
    response: StructuredResponse,
    *,
    raw_content: str = "",
    language: Optional[str] = None,
) -> str:
    """Render validated blocks into a single escaped HTML fragment."""
    resolved_language, direction, lang_attr = _resolve_direction(
        response, raw_content, language
    )
    rtl = direction == "rtl"
    label_language = (
        "ar" if resolved_language == "ar" or (resolved_language == "mixed" and rtl) else "en"
    )
    rendered_blocks = [
        _render_block(block, language=label_language, rtl=rtl)
        for block in response.blocks
    ]
    inner = "".join(part for part in rendered_blocks if part)
    if not inner:
        inner = (
            '<p class="ra-block-paragraph">'
            f"{escape_text(raw_content or 'No content available.')}</p>"
        )
    direction_class = "ra-rtl" if rtl else "ra-ltr"
    return (
        f'<div class="ra-response {direction_class}" dir="{direction}" '
        f'lang="{lang_attr}">{inner}</div>'
    )


def _clean_authors(authors: Iterable[Any]) -> str:
    cleaned = [str(author).strip() for author in (authors or []) if str(author).strip()]
    if not cleaned:
        return ""
    if len(cleaned) > 4:
        return ", ".join(cleaned[:4]) + ", et al."
    return ", ".join(cleaned)


def _record_to_source(source: Any, fallback_id: str) -> SourceRecord:
    if isinstance(source, SourceRecord):
        return source
    if isinstance(source, dict):
        return normalize_source_record(source, fallback_id)
    return normalize_source_record({}, fallback_id)


def source_card_html(source: SourceRecord) -> str:
    """Render one normalized source as a safe HTML card."""
    title = escape_text(source.title or "Untitled")
    authors = _clean_authors(source.authors)
    year = str(source.year) if source.year else ""
    venue = escape_text(source.venue or "")
    meta_parts = [part for part in (escape_text(authors) if authors else "", escape_text(year), venue) if part]
    meta_html = (
        f'<div class="source-meta" dir="auto">{" · ".join(meta_parts)}</div>'
        if meta_parts
        else ""
    )

    origin_label = ORIGIN_LABELS.get(source.origin, "Source")
    if source.origin == "external_provider" and source.provider:
        origin_label = f"{origin_label} · {provider_display_name(source.provider)}"
    availability_label = AVAILABILITY_LABELS.get(
        source.availability, "Metadata only"
    )
    badges = [
        f'<span class="source-badge source-badge-origin">{escape_text(origin_label)}</span>',
        f'<span class="source-badge source-badge-availability source-{escape_text(source.availability)}">'
        f"{escape_text(availability_label)}</span>",
    ]

    detail_parts = []
    for label, value in (
        ("Document", source.doc_id),
        ("Section", source.section),
        ("Page", source.page),
        ("Passage", source.chunk_id),
    ):
        if value not in (None, ""):
            detail_parts.append(f'<span class="source-detail">{label}: {escape_text(value)}</span>')
    if source.similarity_score is not None:
        try:
            score = float(source.similarity_score)
        except (TypeError, ValueError):
            score = None
        if score is not None:
            detail_parts.append(
                f'<span class="source-detail" dir="ltr">Similarity: {score:.3f}</span>'
            )
    if source.retrieved_at:
        detail_parts.append(
            f'<span class="source-detail" dir="ltr">Retrieved: {escape_text(source.retrieved_at)}</span>'
        )
    details_html = (
        f'<div class="source-details">{"".join(detail_parts)}</div>'
        if detail_parts
        else ""
    )

    excerpt_text = (source.excerpt or "").strip()
    excerpt_html = ""
    if excerpt_text:
        clipped = excerpt_text[:1200]
        if len(excerpt_text) > 1200:
            clipped += "…"
        excerpt_html = (
            f'<blockquote class="source-excerpt" dir="auto">{escape_text(clipped)}</blockquote>'
        )

    link_html = ""
    target = doi_url(source.doi) or safe_url(source.url)
    if target:
        link_label = "Open DOI" if source.doi else "Open source"
        link_html = (
            f'<div class="source-links">'
            f'<a class="source-link" href="{escape_text(target)}" '
            f'target="_blank" rel="noopener noreferrer">{link_label}</a></div>'
        )

    return (
        f'<div class="source-card" dir="auto">'
        f'<div class="source-card-head">'
        f'<span class="source-id" dir="ltr">{escape_text(source.source_id)}</span>'
        f'<div class="source-title">{title}</div>'
        f"</div>"
        f"{meta_html}"
        f'<div class="source-badges">{"".join(badges)}</div>'
        f"{details_html}"
        f"{excerpt_html}"
        f"{link_html}"
        f"</div>"
    )


def sources_to_html(sources: Iterable[Any]) -> str:
    """Render normalized/dict sources as a safe card list."""
    records: list[SourceRecord] = []
    for position, source in enumerate(list(sources or []), start=1):
        records.append(_record_to_source(source, f"S{position}"))
    if not records:
        return ""
    cards = "".join(source_card_html(record) for record in records)
    return f'<div class="source-card-list">{cards}</div>'


def _source_accounting_caption(sources: list[Any]) -> str:
    """Summarize passage count, unique papers, and availability honestly."""
    if not sources:
        return ""
    doc_keys: set[str] = set()
    abstract_count = 0
    full_text_count = 0
    meta_count = 0
    for idx, item in enumerate(sources):
        if isinstance(item, SourceRecord):
            doc_id = str(item.doc_id or "").strip()
            title = str(item.title or "").strip().lower()
            availability = str(item.availability or "")
        elif isinstance(item, dict):
            doc_id = str(item.get("doc_id") or "").strip()
            title = str(item.get("title") or "").strip().lower()
            availability = str(item.get("availability") or "")
        else:
            doc_id, title, availability = "", "", ""
        doc_keys.add(f"doc:{doc_id}" if doc_id else (f"title:{title}" if title else f"idx:{idx}"))
        if availability == "abstract":
            abstract_count += 1
        elif availability == "full_text":
            full_text_count += 1
        elif availability == "metadata_only":
            meta_count += 1
    n_passages = len(sources)
    n_papers = len(doc_keys)
    passage_word = "passage" if n_passages == 1 else "passages"
    paper_word = "paper" if n_papers == 1 else "papers"
    parts = [f"{n_passages} {passage_word} from {n_papers} unique {paper_word}"]
    detail_bits = []
    if full_text_count:
        detail_bits.append(f"{full_text_count} full text")
    if abstract_count:
        detail_bits.append(f"{abstract_count} abstract only")
    if meta_count:
        detail_bits.append(f"{meta_count} metadata only")
    if detail_bits:
        parts.append(", ".join(detail_bits))
    return " · ".join(parts)


def render_sources_panel(
    sources: Iterable[Any],
    turn_index: int = 0,
    *,
    expanded: bool = False,
    label: str | None = None,
) -> None:
    """Render the collapsible source cards for an assistant turn.

    External records fetched before synthesis pass ``expanded=True`` so the
    retrieved records are visibly displayed before any model call begins.
    ``label`` overrides the default "Sources (N)" heading (for example to mark
    weak local passages retrieved before an external-search offer).
    """
    source_list = list(sources or [])
    if not source_list:
        return
    title = f"{label} ({len(source_list)})" if label else f"Sources ({len(source_list)})"
    accounting = _source_accounting_caption(source_list)
    with st.expander(title, expanded=expanded):
        if accounting:
            st.caption(accounting)
        st.markdown(sources_to_html(source_list), unsafe_allow_html=True)


def message_structured_response(message: dict) -> StructuredResponse:
    """Return a validated structured response for a stored/transient message."""
    content = str(message.get("content") or "")
    sources = list(message.get("sources") or [])
    stored = structured_from_dict(message.get("structured"))
    if stored is not None:
        if not stored.sources and sources:
            stored.sources = assign_source_ids(sources)
        return stored
    language = message.get("language")
    if language not in {"en", "ar", "mixed"}:
        language = None
    return build_structured_response(content, sources, language=language)


def render_user_message(message: dict) -> None:
    """Render a user turn with per-message direction and escaped text."""
    content = str(message.get("content") or "")
    language = message.get("language")
    if language not in {"en", "ar", "mixed"}:
        language = detect_language(content)
    direction = text_direction(content, language)
    escaped = escape_text(content).replace("\r\n", "\n").replace("\n", "<br>")
    st.markdown(
        f'<div class="ra-user-bubble" dir="{direction}">{escaped}</div>',
        unsafe_allow_html=True,
    )


def render_assistant_message(message: dict, turn_index: int = 0) -> None:
    """Render an assistant turn using validated blocks and source cards."""
    response = message_structured_response(message)
    content = str(message.get("content") or "")
    language = message.get("language")
    if language not in {"en", "ar", "mixed"}:
        language = response.language
    limitations = str(message.get("limitations") or "").strip()
    if limitations:
        st.markdown(
            f'<div class="ra-limitation-note">{escape_text(limitations)}</div>',
            unsafe_allow_html=True,
        )
    if message.get("error"):
        direction = text_direction(content, language)
        st.markdown(
            f'<div class="ra-error-note" dir="{direction}">'
            f"{escape_text(content)}</div>",
            unsafe_allow_html=True,
        )
        st.caption("This request did not complete. Your conversation is still saved.")
    else:
        st.markdown(
            blocks_to_html(response, raw_content=content, language=language),
            unsafe_allow_html=True,
        )
    render_sources_panel(
        response.sources or message.get("sources") or [],
        turn_index,
        expanded=bool(message.get("sources_expanded")),
    )


__all__ = [
    "blocks_to_html",
    "source_card_html",
    "sources_to_html",
    "render_sources_panel",
    "message_structured_response",
    "render_user_message",
    "render_assistant_message",
    "ORIGIN_LABELS",
    "AVAILABILITY_LABELS",
]
