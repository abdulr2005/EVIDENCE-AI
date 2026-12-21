"""Typed, provenance-aware chunking for uploaded PDFs.

Text chunks keep the historical overlapping page-window behavior and
``doc-p<page>-c<index>`` identifiers. Tables are emitted as atomic Markdown
chunks and equations as verbatim equation chunks, both carrying the page
number and the extraction provenance supplied by the PDF loader. No table
cells or equation symbols are synthesized here.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

DEFAULT_MAX_CHARS = 1100
DEFAULT_OVERLAP = 180


def _clean_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", "\\|")


def render_table_markdown(rows: Iterable[Iterable[Any]] | None) -> str:
    """Render extracted table cells as a pipe-delimited Markdown table.

    Only the supplied cell text is used; no headers or values are invented.
    """
    if not rows:
        return ""
    normalized: list[list[str]] = []
    for row in rows:
        if row is None:
            continue
        cells = [_clean_cell(cell) for cell in row]
        if any(cells):
            normalized.append(cells)
    if not normalized:
        return ""
    width = max(len(row) for row in normalized)
    padded = [row + [""] * (width - len(row)) for row in normalized]

    def _line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [_line(padded[0]), _line(["---"] * width)]
    lines.extend(_line(row) for row in padded[1:])
    return "\n".join(lines)


def _page_extraction_provenance(page: dict[str, Any], page_number: int) -> dict[str, Any]:
    extraction = page.get("extraction")
    provenance: dict[str, Any] = {
        "page_number": page_number,
        "source": "page_text",
        "method": "page_text",
    }
    if isinstance(extraction, dict):
        if extraction.get("source"):
            provenance["source"] = extraction.get("source")
        elif extraction.get("method"):
            provenance["source"] = extraction.get("method")
        if extraction.get("method"):
            provenance["method"] = extraction.get("method")
        if extraction.get("ocr_engine"):
            provenance["engine"] = extraction.get("ocr_engine")
        if extraction.get("ocr_from_cache"):
            provenance["from_cache"] = True
    return provenance


def _text_chunks_for_page(
    page: dict[str, Any],
    *,
    max_chars: int,
    overlap: int,
) -> list[dict[str, Any]]:
    raw = str(page.get("text") or "")
    page_number = page.get("page_number")
    if not raw.strip() or page_number in (None, ""):
        return []
    page_number_int = int(page_number)
    provenance = _page_extraction_provenance(page, page_number_int)

    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_index = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            candidates = [
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
            ]
            cut = max(candidates)
            if cut >= int(max_chars * 0.55):
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                {
                    "chunk_id": f"doc-p{page_number_int}-c{chunk_index}",
                    "page_number": page_number_int,
                    "chunk_index": chunk_index,
                    "text": piece,
                    "source": "Uploaded Document",
                    "section": "Uploaded PDF",
                    "chunk_type": "text",
                    "provenance": dict(provenance),
                }
            )
            chunk_index += 1
        if end >= len(text):
            break
        next_start = end - overlap
        start = max(next_start, start + 1)
    return chunks


def _typed_page_elements(page: dict[str, Any]) -> list[dict[str, Any]]:
    elements = page.get("elements")
    typed: list[dict[str, Any]] = []
    if isinstance(elements, list):
        for element in elements:
            if isinstance(element, dict) and element.get("type") in {"table", "equation"}:
                typed.append(element)
    if typed:
        return typed
    for key in ("tables", "equations"):
        value = page.get(key)
        if not isinstance(value, list):
            continue
        expected = "table" if key == "tables" else "equation"
        for element in value:
            if not isinstance(element, dict):
                continue
            candidate = dict(element)
            candidate.setdefault("type", expected)
            if candidate.get("type") in {"table", "equation"}:
                typed.append(candidate)
    return typed


def _typed_chunk(
    element: dict[str, Any],
    *,
    page_number: int,
    page_provenance: dict[str, Any],
    chunk_index: int,
    sequence: int,
) -> dict[str, Any] | None:
    element_type = str(element.get("type") or "").strip().lower()
    if element_type not in {"table", "equation"}:
        return None
    provenance = dict(page_provenance)
    raw_provenance = element.get("provenance")
    if isinstance(raw_provenance, dict):
        for key, value in raw_provenance.items():
            if value is not None:
                provenance[key] = value
    provenance.setdefault("page_number", page_number)

    if element_type == "table":
        rows = element.get("rows")
        if isinstance(rows, list) and rows:
            text = render_table_markdown(rows)
        else:
            text = str(element.get("text") or "").strip()
        if not text:
            return None
        element_id = str(element.get("element_id") or f"p{page_number}-table-{sequence}")
        chunk = {
            "chunk_id": f"doc-p{page_number}-t{sequence}",
            "page_number": page_number,
            "chunk_index": chunk_index,
            "text": text,
            "source": "Uploaded Document",
            "section": "Uploaded PDF",
            "chunk_type": "table",
            "element_id": element_id,
            "provenance": provenance,
        }
        if isinstance(rows, list) and rows:
            normalized_rows = [
                ["" if cell is None else str(cell).strip() for cell in row]
                for row in rows
                if isinstance(row, list)
            ]
            chunk["rows"] = normalized_rows
            chunk["row_count"] = len(normalized_rows)
            chunk["column_count"] = (
                max((len(row) for row in normalized_rows), default=0)
            )
        return chunk

    text = str(element.get("text") or "").strip()
    if not text:
        return None
    element_id = str(element.get("element_id") or f"p{page_number}-equation-{sequence}")
    return {
        "chunk_id": f"doc-p{page_number}-e{sequence}",
        "page_number": page_number,
        "chunk_index": chunk_index,
        "text": text,
        "source": "Uploaded Document",
        "section": "Uploaded PDF",
        "chunk_type": "equation",
        "element_id": element_id,
        "provenance": provenance,
    }


def chunk_structured_pages(
    pages: Iterable[dict[str, Any]],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict[str, Any]]:
    """Split extracted pages into text, table, and equation chunks.

    Text chunks preserve the original page-window behavior. Extracted tables
    are kept as single atomic chunks, and equations are kept verbatim, so
    neither is cut mid-row or mid-formula.
    """
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200.")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be non-negative and smaller than max_chars.")

    chunks: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_number = page.get("page_number")
        page_chunks = _text_chunks_for_page(
            page, max_chars=max_chars, overlap=overlap
        )
        chunks.extend(page_chunks)
        if page_number in (None, ""):
            continue
        page_number_int = int(page_number)
        page_provenance = _page_extraction_provenance(page, page_number_int)
        next_chunk_index = len(page_chunks)
        table_sequence = 0
        equation_sequence = 0
        for element in _typed_page_elements(page):
            element_type = str(element.get("type") or "").lower()
            if element_type == "table":
                table_sequence += 1
                chunk = _typed_chunk(
                    element,
                    page_number=page_number_int,
                    page_provenance=page_provenance,
                    chunk_index=next_chunk_index,
                    sequence=table_sequence,
                )
            elif element_type == "equation":
                equation_sequence += 1
                chunk = _typed_chunk(
                    element,
                    page_number=page_number_int,
                    page_provenance=page_provenance,
                    chunk_index=next_chunk_index,
                    sequence=equation_sequence,
                )
            else:
                continue
            if chunk is not None:
                chunks.append(chunk)
                next_chunk_index += 1
    return chunks


def summarize_structured_chunks(chunks: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Count chunks by type without inventing any values."""
    counts = {"text": 0, "table": 0, "equation": 0}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_type = str(chunk.get("chunk_type") or "text").lower()
        if chunk_type not in counts:
            chunk_type = "text"
        counts[chunk_type] += 1
    return counts


__all__ = [
    "DEFAULT_MAX_CHARS",
    "DEFAULT_OVERLAP",
    "render_table_markdown",
    "chunk_structured_pages",
    "summarize_structured_chunks",
]
