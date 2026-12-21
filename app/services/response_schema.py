"""Validated structured response and source contracts for EVIDENCE-AI.

The model still streams plain Markdown by default. Completed answers are parsed
into validated blocks (or accepted as structured JSON when a provider returns
it) so the UI can choose an appropriate layout and render Arabic/English
messages independently. Unknown or malformed content degrades to escaped text,
never executable HTML.
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Optional, Union
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SCHEMA_VERSION = "1.0"

SourceOrigin = Literal["local_library", "external_provider", "uploaded_document"]
SourceAvailability = Literal["metadata_only", "abstract", "full_text"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Language + bidi helpers
# ---------------------------------------------------------------------------

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_TECH_TOKEN_RE = re.compile(r"(\[S\d+\]|https?://[^\s<>\"]+|[A-Za-z][A-Za-z0-9._:/%+\-]{1,})")
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_TAG_SPLIT_RE = re.compile(r"(<[^>]+>)")


_LANGUAGE_STRIP_RE = re.compile(r"\[S\d+\]|https?://\S+")


def language_stats(text: str) -> tuple[int, int]:
    """Return (arabic_character_count, latin_letter_count).

    Citation markers and URLs are not natural-language script and are ignored
    so an Arabic answer citing ``[S1]`` is still detected as Arabic.
    """
    value = _LANGUAGE_STRIP_RE.sub(" ", str(text or ""))
    return len(_ARABIC_RE.findall(value)), len(_LATIN_RE.findall(value))


def detect_language(text: str) -> Literal["en", "ar", "mixed"]:
    """Detect the dominant script of a message independently of other turns."""
    arabic, latin = language_stats(text)
    if arabic and latin:
        return "mixed"
    if arabic:
        return "ar"
    return "en"


def text_direction(text: str, language: Optional[str] = None) -> Literal["rtl", "ltr"]:
    """Choose a base direction for a message."""
    resolved = language if language in {"en", "ar", "mixed"} else detect_language(text)
    if resolved == "ar":
        return "rtl"
    if resolved == "mixed":
        arabic, latin = language_stats(text)
        return "rtl" if arabic >= latin else "ltr"
    return "ltr"


def escape_text(text: Any) -> str:
    return html.escape(str(text if text is not None else ""), quote=True)


def format_inline_text(text: Any, *, rtl: bool = False) -> str:
    """Escape text, add citation chips, and bidi-isolate technical tokens.

    Everything is escaped before insertion into controlled HTML. Only a tiny
    allow-list of inline Markdown constructs (bold, inline code, http/https
    links, ``[S1]`` citation chips) is converted; all tags emitted here are
    constructed by this module. Technical tokens are wrapped in
    ``<bdi dir="ltr">`` so Arabic messages keep Latin tokens, identifiers,
    URLs, and numbers readable.
    """
    raw = str(text if text is not None else "")
    placeholders: list[str] = []

    def _placeholder_token(index: int) -> str:
        return f"\ue000{chr(0xE100 + (index % 0x1F00))}\ue001"

    def _stash(fragment: str) -> str:
        token = _placeholder_token(len(placeholders))
        placeholders.append(fragment)
        return token

    # Protect code spans before any other inline parsing. Each span is escaped
    # individually so placeholders never pass through the outer escape step.
    pieces: list[str] = []
    cursor = 0
    for match in _CODE_SPAN_RE.finditer(raw):
        if match.start() > cursor:
            pieces.append(raw[cursor:match.start()])
        pieces.append(_stash(
            f'<code class="ra-inline-code" dir="ltr">{escape_text(match.group(1))}</code>'
        ))
        cursor = match.end()
    pieces.append(raw[cursor:])
    raw_without_code = "".join(pieces)

    # Protect Markdown links whose target uses an allowed http/https scheme.
    link_pieces: list[str] = []
    cursor = 0
    for match in _MD_LINK_RE.finditer(raw_without_code):
        if match.start() > cursor:
            link_pieces.append(raw_without_code[cursor:match.start()])
        url = safe_url(match.group(2))
        label = escape_text(match.group(1))
        if url:
            link_pieces.append(_stash(
                f'<a class="ra-inline-link" href="{escape_text(url)}" '
                f'target="_blank" rel="noopener noreferrer">{label}</a>'
            ))
        else:
            link_pieces.append(f"{match.group(1)} ({match.group(2)})")
        cursor = match.end()
    link_pieces.append(raw_without_code[cursor:])
    working = "".join(link_pieces)

    # Escape the remaining raw text, then convert controlled emphasis only.
    working = html.escape(working, quote=True)
    working = _BOLD_RE.sub(r"<strong>\1</strong>", working)

    # Split into tags and text so bidi wrapping never touches emitted tags.
    segments = _TAG_SPLIT_RE.split(working)
    rendered_segments: list[str] = []
    for segment in segments:
        if not segment:
            continue
        if segment.startswith("<") and segment.endswith(">"):
            rendered_segments.append(segment)
            continue

        def _inline_tokens(chunk: str) -> str:
            parts: list[str] = []
            position = 0
            for token_match in _TECH_TOKEN_RE.finditer(chunk):
                if token_match.start() > position:
                    parts.append(_plain_with_breaks(chunk[position:token_match.start()]))
                token = token_match.group(0)
                if re.fullmatch(r"\[S\d+\]", token):
                    source_id = token[1:-1]
                    parts.append(
                        f'<span class="cite-chip" dir="ltr">{escape_text(source_id)}</span>'
                    )
                else:
                    escaped_token = _plain_with_breaks(token)
                    if rtl and _LATIN_RE.search(token):
                        parts.append(f'<bdi dir="ltr">{escaped_token}</bdi>')
                    else:
                        parts.append(escaped_token)
                position = token_match.end()
            if position < len(chunk):
                parts.append(_plain_with_breaks(chunk[position:]))
            return "".join(parts)

        rendered_segments.append(_inline_tokens(segment))

    result = "".join(rendered_segments)
    for index, fragment in enumerate(placeholders):
        result = result.replace(_placeholder_token(index), fragment)
    return result


def _plain_with_breaks(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\n", "<br>")


def safe_url(value: Optional[str]) -> Optional[str]:
    """Return a URL only when it uses http/https (never javascript/data)."""
    if not value:
        return None
    candidate = str(value).strip()
    if not re.match(r"^https?://", candidate, re.IGNORECASE):
        return None
    if any(ch.isspace() for ch in candidate) or "<" in candidate or ">" in candidate:
        return None
    return candidate


def doi_url(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    cleaned = str(doi).strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    return f"https://doi.org/{quote(cleaned, safe='/()')}"


# ---------------------------------------------------------------------------
# Source record
# ---------------------------------------------------------------------------


class SourceRecord(BaseModel):
    """Normalized local or external source displayed with an answer."""

    model_config = ConfigDict(extra="ignore")

    source_id: str
    title: str = "Untitled"
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    origin: SourceOrigin = "local_library"
    availability: SourceAvailability = "metadata_only"
    excerpt: str = ""
    doc_id: Optional[str] = None
    section: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    provider: Optional[str] = None
    provider_ids: dict[str, str] = Field(default_factory=dict)
    retrieved_at: Optional[str] = None
    similarity_score: Optional[float] = None
    label: Optional[str] = None
    source_type: Optional[str] = None

    @field_validator("source_id")
    @classmethod
    def _valid_source_id(cls, value: str) -> str:
        cleaned = str(value or "").strip().upper()
        if not re.fullmatch(r"S\d+", cleaned):
            raise ValueError("source_id must look like S1, S2, ...")
        return cleaned

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        cleaned = " ".join(str(value or "").split())
        return cleaned or "Untitled"

    @field_validator("authors", mode="before")
    @classmethod
    def _clean_authors(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            values = [part.strip() for part in value.split(",")]
        elif isinstance(value, (list, tuple)):
            values = [str(part).strip() for part in value]
        else:
            return []
        return [item for item in values if item][:40]

    @field_validator("year", mode="before")
    @classmethod
    def _clean_year(cls, value: Any) -> Optional[int]:
        if value in (None, ""):
            return None
        try:
            year = int(str(value)[:4])
        except (TypeError, ValueError):
            return None
        return year if 1500 <= year <= 2100 else None

    @field_validator("page", mode="before")
    @classmethod
    def _clean_page(cls, value: Any) -> Optional[int]:
        if value in (None, ""):
            return None
        try:
            page = int(value)
        except (TypeError, ValueError):
            return None
        return page if page > 0 else None

    @field_validator("excerpt")
    @classmethod
    def _clip_excerpt(cls, value: str) -> str:
        return str(value or "").strip()[:6000]

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        cleaned = str(value).strip()
        cleaned = re.sub(
            r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE
        )
        return cleaned or None

    @model_validator(mode="after")
    def _validate_links(self) -> "SourceRecord":
        self.url = safe_url(self.url)
        if self.origin == "external_provider" and self.availability == "full_text":
            # External full text is only claimed when an excerpt was genuinely
            # supplied by the provider; leave the label otherwise.
            if not self.excerpt and not self.url:
                self.availability = "metadata_only"
        return self

    def citation(self) -> str:
        parts = [self.title]
        if self.year:
            parts.append(str(self.year))
        return " · ".join(parts)


def normalize_source_record(
    hit: dict,
    source_id: str,
    *,
    origin: Optional[str] = None,
    provider: Optional[str] = None,
) -> SourceRecord:
    """Build a SourceRecord from a local, uploaded, or external source dict."""
    hit = hit if isinstance(hit, dict) else {}
    source_kind = str(hit.get("source") or "")
    inferred_origin = origin
    if inferred_origin is None:
        if hit.get("origin") in {"local_library", "external_provider", "uploaded_document"}:
            inferred_origin = hit["origin"]
        elif str(hit.get("source_origin") or "") in {
            "local_library",
            "external_provider",
            "uploaded_document",
        }:
            inferred_origin = hit["source_origin"]
        elif "Uploaded" in source_kind or hit.get("uploaded"):
            inferred_origin = "uploaded_document"
        else:
            inferred_origin = "local_library"

    availability = hit.get("availability")
    if availability not in {"metadata_only", "abstract", "full_text"}:
        if hit.get("text") or hit.get("excerpt"):
            availability = "full_text" if inferred_origin != "external_provider" else "abstract"
        elif hit.get("abstract"):
            availability = "abstract"
        else:
            availability = "metadata_only"

    excerpt = hit.get("excerpt")
    if not excerpt:
        excerpt = hit.get("text") or hit.get("abstract") or ""

    return SourceRecord(
        source_id=source_id,
        title=hit.get("title") or "Untitled",
        authors=hit.get("authors") or [],
        year=hit.get("year") or hit.get("publication_year"),
        venue=hit.get("venue") or hit.get("journal") or hit.get("host_venue"),
        doi=hit.get("doi"),
        url=hit.get("url") or hit.get("canonical_url"),
        origin=inferred_origin,
        availability=availability,
        excerpt=str(excerpt or ""),
        doc_id=hit.get("doc_id"),
        section=hit.get("section"),
        page=hit.get("page") if hit.get("page") is not None else hit.get("page_number"),
        chunk_id=hit.get("chunk_id"),
        provider=provider or hit.get("provider") or hit.get("source_provider"),
        provider_ids=hit.get("provider_ids") or {},
        retrieved_at=hit.get("retrieved_at"),
        similarity_score=hit.get("similarity_score"),
        label=hit.get("label"),
        source_type=hit.get("source_type"),
    )


def assign_source_ids(
    sources: list[dict],
    *,
    start: int = 1,
) -> list[SourceRecord]:
    """Normalize a list of source dicts and assign stable S1.. IDs."""
    records: list[SourceRecord] = []
    for offset, hit in enumerate(sources or [], start=start):
        try:
            records.append(normalize_source_record(hit, f"S{offset}"))
        except Exception:
            continue
    return records


# ---------------------------------------------------------------------------
# Response blocks
# ---------------------------------------------------------------------------


class SummaryBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["summary"] = "summary"
    text: str

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("summary text cannot be empty")
        return cleaned


class HeadingBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["heading"] = "heading"
    level: int = 2
    text: str

    @field_validator("level")
    @classmethod
    def _level(cls, value: int) -> int:
        return min(max(int(value), 1), 4)

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("heading text cannot be empty")
        return cleaned


class ParagraphBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["paragraph"] = "paragraph"
    text: str

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("paragraph text cannot be empty")
        return cleaned


class ListBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["list"] = "list"
    ordered: bool = False
    items: list[str]

    @field_validator("items")
    @classmethod
    def _items(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in (value or []) if str(item).strip()]
        if not cleaned:
            raise ValueError("list must contain at least one item")
        return cleaned[:200]


class TableBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["table"] = "table"
    columns: list[str]
    rows: list[list[str]] = Field(default_factory=list)
    caption: Optional[str] = None

    @field_validator("columns")
    @classmethod
    def _columns(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in (value or [])]
        if not cleaned or any(not item for item in cleaned):
            raise ValueError("table columns must be non-empty")
        return cleaned[:20]

    @model_validator(mode="after")
    def _normalize_rows(self) -> "TableBlock":
        width = len(self.columns)
        normalized = []
        for row in self.rows or []:
            if not isinstance(row, (list, tuple)):
                continue
            values = [str(cell if cell is not None else "").strip() for cell in row]
            if len(values) < width:
                values.extend([""] * (width - len(values)))
            normalized.append(values[:width])
        self.rows = normalized[:500]
        return self


class CodeBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["code"] = "code"
    language: str = ""
    code: str

    @field_validator("code")
    @classmethod
    def _code(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("code cannot be empty")
        return value

    @field_validator("language")
    @classmethod
    def _language(cls, value: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_+#.-]", "", str(value or ""))[:24]
        return cleaned


class MathBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["math"] = "math"
    latex: str

    @field_validator("latex")
    @classmethod
    def _latex(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("math latex cannot be empty")
        return cleaned


class CalloutBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["callout"] = "callout"
    tone: Literal["note", "info", "warning", "success"] = "note"
    text: str

    @field_validator("text")
    @classmethod
    def _text(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("callout text cannot be empty")
        return cleaned


class SourcesBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["sources"] = "sources"
    source_ids: list[str] = Field(default_factory=list)

    @field_validator("source_ids", mode="before")
    @classmethod
    def _ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        cleaned = []
        for item in value:
            candidate = str(item or "").strip().upper()
            if re.fullmatch(r"S\d+", candidate) and candidate not in cleaned:
                cleaned.append(candidate)
        return cleaned


ResponseBlock = Annotated[
    Union[
        SummaryBlock,
        HeadingBlock,
        ParagraphBlock,
        ListBlock,
        TableBlock,
        CodeBlock,
        MathBlock,
        CalloutBlock,
        SourcesBlock,
    ],
    Field(discriminator="type"),
]

_BLOCK_MODELS = {
    "summary": SummaryBlock,
    "heading": HeadingBlock,
    "paragraph": ParagraphBlock,
    "list": ListBlock,
    "table": TableBlock,
    "code": CodeBlock,
    "math": MathBlock,
    "callout": CalloutBlock,
    "sources": SourcesBlock,
}


class StructuredResponse(BaseModel):
    """Validated response envelope stored alongside the raw message content."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = SCHEMA_VERSION
    language: Literal["en", "ar", "mixed"] = "en"
    blocks: list[ResponseBlock] = Field(default_factory=list)
    sources: list[SourceRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_valid(self) -> "StructuredResponse":
        if not self.blocks:
            raise ValueError("structured response requires at least one block")
        seen: set[str] = set()
        unique_sources: list[SourceRecord] = []
        for source in self.sources:
            if source.source_id in seen:
                continue
            seen.add(source.source_id)
            unique_sources.append(source)
        self.sources = unique_sources
        return self

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Building responses from untrusted model output
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```([A-Za-z0-9_+#.-]*)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_MATH_FENCE_RE = re.compile(r"^\s*(?:\$\$|\\\[)\s*(.*?)\s*(?:\$\$|\\\])\s*$", re.DOTALL)
_SCRIPT_BLOCK_RE = re.compile(r"<\s*(script|style|iframe|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL)


def _split_markdown_table(lines: list[str]) -> Optional[TableBlock]:
    if len(lines) < 2 or not _TABLE_SEP_RE.match(lines[1]):
        return None

    def cells(line: str) -> list[str]:
        stripped = line.strip().strip("|")
        return [part.strip() for part in stripped.split("|")]

    columns = cells(lines[0])
    rows = [cells(line) for line in lines[2:] if line.strip()]
    try:
        return TableBlock(columns=columns, rows=rows)
    except Exception:
        return None


def _parse_markdown_blocks(text: str) -> list[Any]:
    """Convert Markdown prose into validated blocks using a small parser."""
    blocks: list[Any] = []
    lines = str(text or "").replace("\r\n", "\n").split("\n")
    index = 0
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        content = "\n".join(paragraph_lines).strip()
        paragraph_lines = []
        if not content:
            return
        # Split long prose into manageable paragraphs while preserving order.
        for chunk in re.split(r"\n\s*\n", content):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                blocks.append(ParagraphBlock(text=chunk))
            except Exception:
                continue

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        # Fenced code block
        fence_match = _FENCE_RE.match(stripped)
        if fence_match:
            flush_paragraph()
            language = fence_match.group(1)
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1  # skip closing fence
            code = "\n".join(code_lines).strip("\n")
            if code.strip():
                try:
                    blocks.append(CodeBlock(language=language, code=code))
                except Exception:
                    blocks.append(ParagraphBlock(text=code))
            continue

        # Display math: multi-line $$ ... $$ / \[ ... \] blocks, or single-line.
        opener = None
        if stripped.startswith("\\["):
            opener, closer = "\\[", "\\]"
        elif stripped.startswith("$$"):
            opener, closer = "$$", "$$"
        if opener is not None and (
            not stripped.endswith(closer) or stripped == opener
        ):
            flush_paragraph()
            collected: list[str] = []
            remainder = stripped[len(opener):].strip()
            if remainder:
                collected.append(remainder)
            index += 1
            while index < len(lines):
                candidate = lines[index].strip()
                close_at = candidate.find(closer)
                if close_at != -1:
                    before = candidate[:close_at].strip()
                    if before:
                        collected.append(before)
                    index += 1
                    break
                collected.append(lines[index])
                index += 1
            latex = "\n".join(part for part in collected if part).strip()
            if latex:
                try:
                    blocks.append(MathBlock(latex=latex))
                except Exception:
                    blocks.append(ParagraphBlock(text=latex))
            continue

        math_match = _MATH_FENCE_RE.match(stripped)
        if math_match:
            flush_paragraph()
            latex = math_match.group(1).strip()
            if latex:
                try:
                    blocks.append(MathBlock(latex=latex))
                except Exception:
                    blocks.append(ParagraphBlock(text=latex))
            index += 1
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush_paragraph()
            try:
                blocks.append(
                    HeadingBlock(level=len(heading.group(1)), text=heading.group(2).strip())
                )
            except Exception:
                paragraph_lines.append(stripped)
            index += 1
            continue

        # Markdown table block
        if "|" in stripped and index + 1 < len(lines) and _TABLE_SEP_RE.match(lines[index + 1]):
            flush_paragraph()
            table_lines = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                table_lines.append(lines[index])
                index += 1
            table = _split_markdown_table(table_lines)
            if table is not None:
                blocks.append(table)
            else:
                paragraph_lines.extend(table_lines)
            continue

        # Lists (contiguous bullet/numbered lines)
        if _LIST_RE.match(line):
            flush_paragraph()
            ordered = bool(re.match(r"^\s*\d+[.)]\s+", line))
            items: list[str] = []
            while index < len(lines):
                current = lines[index]
                if not current.strip():
                    break
                item_match = _LIST_RE.match(current)
                if item_match:
                    items.append(item_match.group(1).strip())
                elif current.startswith((" ", "\t")) and items:
                    items[-1] = f"{items[-1]} {current.strip()}".strip()
                else:
                    break
                index += 1
            if items:
                try:
                    blocks.append(ListBlock(ordered=ordered, items=items))
                except Exception:
                    paragraph_lines.extend(items)
            continue

        paragraph_lines.append(line)
        index += 1

    flush_paragraph()
    return blocks


def _promote_leading_summary(blocks: list[Any]) -> list[Any]:
    """Mark the leading paragraph of a headed answer as the summary block.

    Only applies when the answer continues with real headings, so short plain
    answers are never mislabeled. Never raises for malformed blocks.
    """
    if len(blocks) < 2 or not isinstance(blocks[0], ParagraphBlock):
        return blocks
    if not any(isinstance(block, HeadingBlock) for block in blocks[1:]):
        return blocks
    text = str(getattr(blocks[0], "text", "") or "")
    if not text.strip():
        return blocks
    try:
        return [SummaryBlock(text=text), *blocks[1:]]
    except Exception:
        return blocks


def _parse_structured_json(payload: Any, raw_text: str) -> Optional[StructuredResponse]:
    """Validate a provider-returned structured dict; None when invalid."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return None
    if not isinstance(payload, dict):
        return None
    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, list):
        return None

    valid_blocks: list[Any] = []
    for raw_block in raw_blocks:
        if not isinstance(raw_block, dict):
            if str(raw_block).strip():
                try:
                    valid_blocks.append(ParagraphBlock(text=str(raw_block)))
                except Exception:
                    continue
            continue
        block_type = raw_block.get("type")
        model = _BLOCK_MODELS.get(block_type)
        if model is None:
            fallback_text = raw_block.get("text") or raw_block.get("content")
            if fallback_text:
                try:
                    valid_blocks.append(ParagraphBlock(text=str(fallback_text)))
                except Exception:
                    continue
            continue
        try:
            # Ignore the type key mismatch if the dict carries another value.
            data = {**raw_block, "type": block_type}
            valid_blocks.append(model.model_validate(data))
        except Exception:
            fallback_text = raw_block.get("text") or raw_block.get("code") or ""
            if fallback_text:
                try:
                    valid_blocks.append(ParagraphBlock(text=str(fallback_text)))
                except Exception:
                    continue

    if not valid_blocks:
        return None

    sources_payload = payload.get("sources") or []
    sources: list[SourceRecord] = []
    if isinstance(sources_payload, list):
        for position, raw_source in enumerate(sources_payload, start=1):
            if not isinstance(raw_source, dict):
                continue
            source_data = dict(raw_source)
            source_data.setdefault("source_id", f"S{position}")
            try:
                sources.append(SourceRecord.model_validate(source_data))
            except Exception:
                continue

    language = payload.get("language")
    if language not in {"en", "ar", "mixed"}:
        language = detect_language(raw_text)
    try:
        return StructuredResponse(
            schema_version=str(payload.get("schema_version") or SCHEMA_VERSION),
            language=language,
            blocks=valid_blocks,
            sources=sources,
        )
    except Exception:
        return None


def _try_json_candidate(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL | re.IGNORECASE)
        if match:
            stripped = match.group(1).strip()
    if not stripped.startswith("{"):
        return None
    try:
        return json.loads(stripped)
    except Exception:
        return None


def build_structured_response(
    content: str,
    sources: Optional[list[Any]] = None,
    *,
    language: Optional[str] = None,
) -> StructuredResponse:
    """Build a validated response from model output and display sources.

    Accepts either a structured JSON response or Markdown/plain text. Malformed
    content is reduced to escaped paragraph text so the renderer always has a
    safe representation. Never raises for untrusted input.
    """
    raw_text = str(content if content is not None else "")

    # Normalize sources first while assigning IDs consistently.
    normalized_sources: list[SourceRecord] = []
    for position, item in enumerate(sources or [], start=1):
        try:
            if isinstance(item, SourceRecord):
                copy = item.model_copy(deep=True)
                if not re.fullmatch(r"S\d+", copy.source_id or ""):
                    copy.source_id = f"S{position}"
                normalized_sources.append(copy)
            elif isinstance(item, dict):
                normalized_sources.append(normalize_source_record(item, f"S{position}"))
        except Exception:
            continue

    # De-duplicate source IDs.
    seen_ids: set[str] = set()
    deduped_sources: list[SourceRecord] = []
    for source in normalized_sources:
        if source.source_id in seen_ids:
            continue
        seen_ids.add(source.source_id)
        deduped_sources.append(source)

    json_payload = _try_json_candidate(raw_text)
    if json_payload is not None:
        structured = _parse_structured_json(json_payload, raw_text)
        if structured is not None:
            if language in {"en", "ar", "mixed"}:
                structured.language = language  # type: ignore[assignment]
            if not structured.sources and deduped_sources:
                structured.sources = deduped_sources
            if not any(block.type == "sources" for block in structured.blocks) and structured.sources:
                structured.blocks.append(
                    SourcesBlock(source_ids=[source.source_id for source in structured.sources])
                )
            return structured

    cleaned = _SCRIPT_BLOCK_RE.sub("", raw_text).strip()
    blocks = _parse_markdown_blocks(cleaned)
    if not blocks:
        blocks = [ParagraphBlock(text=cleaned or "No content was returned.")]
    blocks = _promote_leading_summary(blocks)

    detected = language if language in {"en", "ar", "mixed"} else detect_language(
        " ".join(getattr(block, "text", "") for block in blocks)
    )
    if deduped_sources:
        blocks.append(SourcesBlock(source_ids=[source.source_id for source in deduped_sources]))

    return StructuredResponse(
        schema_version=SCHEMA_VERSION,
        language=detected,
        blocks=blocks,
        sources=deduped_sources,
    )


def structured_from_dict(data: Any) -> Optional[StructuredResponse]:
    """Rehydrate a stored structured response; None when invalid."""
    if isinstance(data, StructuredResponse):
        return data
    if not isinstance(data, dict):
        return None
    try:
        return StructuredResponse.model_validate(data)
    except Exception:
        return None


def safe_markdown_fallback(content: str) -> str:
    """Escape executable HTML for plain Markdown fallback rendering."""
    cleaned = _SCRIPT_BLOCK_RE.sub("", str(content or ""))
    # Neutralize raw HTML tags while leaving Markdown syntax intact.
    return re.sub(r"<\s*/?\s*[A-Za-z][^>]*>", "", cleaned)


__all__ = [
    "SCHEMA_VERSION",
    "SourceRecord",
    "StructuredResponse",
    "SummaryBlock",
    "HeadingBlock",
    "ParagraphBlock",
    "ListBlock",
    "TableBlock",
    "CodeBlock",
    "MathBlock",
    "CalloutBlock",
    "SourcesBlock",
    "normalize_source_record",
    "assign_source_ids",
    "build_structured_response",
    "structured_from_dict",
    "detect_language",
    "text_direction",
    "language_stats",
    "format_inline_text",
    "escape_text",
    "safe_url",
    "doi_url",
    "safe_markdown_fallback",
    "utc_now",
]
