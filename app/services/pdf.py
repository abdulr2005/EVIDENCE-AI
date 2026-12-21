"""UI-facing service wrappers for PDF processing backend functions."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Optional

import streamlit as st  # noqa: F401  (kept for existing Streamlit service imports)

from ingestion.pdf_loader import extract_pdf


def extract_uploaded_pdf(
    uploaded_file,
    *,
    options: dict[str, Any] | None = None,
) -> dict:
    """
    Extract text and structured elements from an uploaded PDF file.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        options: Optional PDF processing option overrides
        
    Returns:
        Dictionary with file_name, page_count, pages, full_text, and additive
        structured elements / provenance metadata.
    """
    if uploaded_file is None:
        raise ValueError("No file uploaded")

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name

    try:
        if options is None:
            result = extract_pdf(tmp_path)
        else:
            result = extract_pdf(tmp_path, options=options)
        # The extractor reports the temporary filename; preserve the user's file name.
        result["file_name"] = getattr(uploaded_file, "name", result.get("file_name"))
        return result
    finally:
        # Clean up temp file
        try:
            Path(tmp_path).unlink()
        except Exception:
            pass


def summarize_pdf_extraction(pdf_data: dict | None) -> dict[str, Any]:
    """Summarize structured PDF extraction metadata without inventing values.

    Works with both the current structured result and the historical
    ``file_name``/``page_count``/``pages``/``full_text`` shape.
    """
    data = pdf_data if isinstance(pdf_data, dict) else {}
    extraction = data.get("extraction")
    extraction = extraction if isinstance(extraction, dict) else {}
    pages = [page for page in (data.get("pages") or []) if isinstance(page, dict)]

    tables = data.get("tables")
    if not isinstance(tables, list):
        tables = [
            table
            for page in pages
            for table in (page.get("tables") or [])
            if isinstance(table, dict)
        ]
    equations = data.get("equations")
    if not isinstance(equations, list):
        equations = [
            equation
            for page in pages
            for equation in (page.get("equations") or [])
            if isinstance(equation, dict)
        ]

    ocr_pages_raw = extraction.get("ocr_pages")
    if isinstance(ocr_pages_raw, list):
        ocr_pages = []
        for value in ocr_pages_raw:
            try:
                ocr_pages.append(int(value))
            except (TypeError, ValueError):
                continue
        ocr_pages = sorted(set(ocr_pages))
    else:
        ocr_pages = sorted(
            {
                int(page.get("page_number"))
                for page in pages
                if isinstance(page.get("extraction"), dict)
                and page["extraction"].get("ocr_used")
                and page.get("page_number") is not None
            }
        )

    warnings_raw = extraction.get("warnings")
    if isinstance(warnings_raw, list):
        warnings = [str(item) for item in warnings_raw if str(item).strip()]
    else:
        warnings = [
            str(warning)
            for page in pages
            if isinstance(page.get("extraction"), dict)
            for warning in (page["extraction"].get("warnings") or [])
            if str(warning).strip()
        ]

    backend = str(extraction.get("backend") or ("pymupdf" if pages else "unknown"))
    ocr_enabled = extraction.get("ocr_enabled")
    ocr_available = extraction.get("ocr_available")
    return {
        "backend": backend,
        "ocr_enabled": bool(ocr_enabled) if ocr_enabled is not None else None,
        "ocr_available": bool(ocr_available) if ocr_available is not None else None,
        "ocr_pages": ocr_pages,
        "table_count": len(tables),
        "equation_count": len(equations),
        "tables": tables,
        "equations": equations,
        "warnings": warnings,
    }


def format_pdf_processing_summary(pdf_data: dict | None) -> str:
    """Return a plain-text one-line extraction summary for safe UI display."""
    summary = summarize_pdf_extraction(pdf_data)
    backend_labels = {"pymupdf": "PyMuPDF", "docling": "Docling"}
    backend = backend_labels.get(summary["backend"], summary["backend"])
    ocr_pages = summary["ocr_pages"]
    ocr_label = (
        "OCR pages: " + ", ".join(str(page) for page in ocr_pages)
        if ocr_pages
        else "OCR pages: none"
    )
    return (
        f"Extraction: {backend} · {ocr_label} · "
        f"Tables: {summary['table_count']} · "
        f"Equations: {summary['equation_count']}"
    )


def format_page_count(count: int) -> str:
    """Format page count for display."""
    return f"{count} page{'s' if count != 1 else ''}"


def format_file_size(size_bytes: int) -> str:
    """Format file size for display."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
