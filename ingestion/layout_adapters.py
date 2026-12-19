"""Optional PDF layout/OCR adapters with lazy imports and safe fallbacks.

Tesseract OCR and Docling are optional dependencies. Nothing in this module
imports them at module import time, and every adapter reports failures as
plain data so PDF extraction never fails at application startup because an
optional backend is missing.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path
from typing import Any

OCR_ENGINE_NAME = "tesseract"


def get_tesseract_command() -> str | None:
    """Return a configured/available Tesseract executable path, if any."""
    configured = str(os.getenv("TESSERACT_CMD") or "").strip()
    if configured:
        path = Path(configured)
        if path.is_file():
            return str(path)
        found = shutil.which(configured)
        return found
    return shutil.which("tesseract")


def is_tesseract_available() -> bool:
    """Return whether pytesseract and the Tesseract binary are usable."""
    if importlib.util.find_spec("pytesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
    except Exception:
        return False
    command = get_tesseract_command()
    if command:
        return True
    try:
        import pytesseract

        current = str(getattr(pytesseract.pytesseract, "tesseract_cmd", "") or "")
        if current and Path(current).is_file():
            return True
    except Exception:
        return False
    return False


def ocr_page_image(
    image: Any,
    *,
    lang: str = "eng",
) -> dict[str, Any]:
    """Run Tesseract on a PIL image; never raises for missing OCR backends."""
    result: dict[str, Any] = {
        "available": False,
        "text": "",
        "engine": OCR_ENGINE_NAME,
        "error": None,
    }
    if importlib.util.find_spec("pytesseract") is None:
        result["error"] = "Tesseract OCR is unavailable: pytesseract is not installed."
        return result
    try:
        import pytesseract
    except Exception as exc:
        result["error"] = f"Tesseract OCR is unavailable: {exc}"
        return result
    command = get_tesseract_command()
    if command:
        try:
            pytesseract.pytesseract.tesseract_cmd = command
        except Exception:
            pass
    elif not is_tesseract_available():
        result["error"] = (
            "Tesseract OCR is unavailable: the tesseract executable was not found. "
            "Install Tesseract or set TESSERACT_CMD."
        )
        return result
    try:
        text = pytesseract.image_to_string(image, lang=lang or "eng")
    except Exception as exc:
        result["error"] = f"Tesseract OCR failed: {exc}"
        return result
    result["available"] = True
    result["text"] = str(text or "").strip()
    return result


def ocr_page(
    page: Any,
    *,
    dpi: int = 200,
    lang: str = "eng",
) -> dict[str, Any]:
    """Render one PyMuPDF page and OCR it; missing backends return a warning."""
    if importlib.util.find_spec("pytesseract") is None:
        return {
            "available": False,
            "text": "",
            "engine": OCR_ENGINE_NAME,
            "error": "Tesseract OCR is unavailable: pytesseract is not installed.",
        }
    if not is_tesseract_available():
        return {
            "available": False,
            "text": "",
            "engine": OCR_ENGINE_NAME,
            "error": (
                "Tesseract OCR is unavailable: the tesseract executable was not found. "
                "Install Tesseract or set TESSERACT_CMD."
            ),
        }
    try:
        from PIL import Image

        pixmap = page.get_pixmap(dpi=int(dpi), alpha=False)
        mode = "RGBA" if pixmap.n == 4 else ("RGB" if pixmap.n >= 3 else "L")
        image = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
        if mode != "RGB":
            image = image.convert("RGB")
    except Exception as exc:
        return {
            "available": False,
            "text": "",
            "engine": OCR_ENGINE_NAME,
            "error": f"Unable to render PDF page for OCR: {exc}",
        }
    return ocr_page_image(image, lang=lang)


# ---------------------------------------------------------------------------
# Optional Docling adapter
# ---------------------------------------------------------------------------


def is_docling_available() -> bool:
    return importlib.util.find_spec("docling") is not None


def _first_page_number(item: Any) -> int | None:
    if not isinstance(item, dict):
        return None
    prov = item.get("prov")
    candidates: list[Any] = []
    if isinstance(prov, dict):
        candidates.append(prov)
    elif isinstance(prov, list):
        candidates.extend(prov)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for key in ("page_no", "page_number", "page"):
            value = candidate.get(key)
            if isinstance(value, bool):
                continue
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number > 0:
                return number
    for key in ("page_no", "page_number", "page"):
        value = item.get(key)
        if isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _docling_table_rows(table_item: dict[str, Any]) -> list[list[str]]:
    data = table_item.get("data")
    if not isinstance(data, dict):
        return []
    grid = data.get("grid")
    if not isinstance(grid, list):
        return []
    rows: list[list[str]] = []
    for raw_row in grid:
        if not isinstance(raw_row, list):
            continue
        cells: list[str] = []
        for cell in raw_row:
            if isinstance(cell, dict):
                value = cell.get("text")
            else:
                value = cell
            cells.append("" if value is None else str(value))
        if any(cell.strip() for cell in cells):
            rows.append(cells)
    return rows


def normalize_docling_document(document: Any) -> list[dict[str, Any]]:
    """Normalize a Docling document to the project's typed page structure.

    Only provenance supplied by Docling is used; page numbers are never
    invented. If Docling's export lacks usable page provenance, an empty list
    is returned and the caller falls back to the native PyMuPDF pipeline.
    """
    from ingestion.structured_chunks import render_table_markdown

    exporter = getattr(document, "export_to_dict", None)
    if not callable(exporter):
        return []
    data = exporter()
    if not isinstance(data, dict):
        return []

    pages: dict[int, dict[str, Any]] = {}

    def page_bucket(page_number: int) -> dict[str, Any]:
        if page_number not in pages:
            pages[page_number] = {
                "page_number": page_number,
                "text_parts": [],
                "elements": [],
                "tables": [],
                "equations": [],
                "warnings": [],
            }
        return pages[page_number]

    for item in data.get("texts") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("orig") or "").strip()
        if not text:
            continue
        page_number = _first_page_number(item)
        if page_number is None:
            continue
        bucket = page_bucket(page_number)
        label = str(item.get("label") or "").strip().lower()
        if label in {"equation", "formula"}:
            index = len(bucket["equations"]) + 1
            equation = {
                "element_id": f"p{page_number}-equation-{index}",
                "type": "equation",
                "page_number": page_number,
                "text": text,
                "provenance": {
                    "page_number": page_number,
                    "source": "docling",
                    "method": "docling_label",
                },
            }
            bucket["equations"].append(equation)
            bucket["elements"].append(equation)
            bucket["text_parts"].append(text)
        else:
            bucket["text_parts"].append(text)

    for item in data.get("tables") or []:
        if not isinstance(item, dict):
            continue
        page_number = _first_page_number(item)
        if page_number is None:
            continue
        rows = _docling_table_rows(item)
        if not rows:
            continue
        bucket = page_bucket(page_number)
        index = len(bucket["tables"]) + 1
        table = {
            "element_id": f"p{page_number}-table-{index}",
            "type": "table",
            "page_number": page_number,
            "text": render_table_markdown(rows),
            "rows": rows,
            "row_count": len(rows),
            "column_count": max(len(row) for row in rows),
            "provenance": {
                "page_number": page_number,
                "source": "docling",
                "method": "docling_table",
            },
        }
        bucket["tables"].append(table)
        bucket["elements"].append(table)

    normalized: list[dict[str, Any]] = []
    for page_number in sorted(pages):
        bucket = pages[page_number]
        text = "\n\n".join(part for part in bucket["text_parts"] if part).strip()
        extraction = {
            "method": "docling",
            "source": "docling",
            "ocr_attempted": False,
            "ocr_used": False,
            "ocr_engine": None,
            "ocr_from_cache": False,
            "native_chars": len(text),
            "final_chars": len(text),
            "warnings": list(bucket["warnings"]),
        }
        elements: list[dict[str, Any]] = []
        if text:
            elements.append(
                {
                    "element_id": f"p{page_number}-text",
                    "type": "text",
                    "page_number": page_number,
                    "text": text,
                    "provenance": {
                        "page_number": page_number,
                        "source": "docling",
                        "method": "docling",
                    },
                }
            )
        elements.extend(bucket["elements"])
        normalized.append(
            {
                "page_number": page_number,
                "text": text,
                "tables": bucket["tables"],
                "equations": bucket["equations"],
                "elements": elements,
                "extraction": extraction,
            }
        )
    return normalized


def extract_with_docling(pdf_path: Any) -> dict[str, Any]:
    """Convert a PDF with the optional Docling library.

    Returns ``{"ok": bool, "available": bool, "pages": [...], "error": ...}``.
    Missing libraries, import errors, and conversion errors are reported
    without raising.
    """
    if not is_docling_available():
        return {
            "ok": False,
            "available": False,
            "pages": [],
            "error": "Docling is not installed.",
        }
    try:
        from docling.document_converter import DocumentConverter
    except Exception as exc:
        return {
            "ok": False,
            "available": False,
            "pages": [],
            "error": f"Docling could not be imported: {exc}",
        }
    try:
        converter = DocumentConverter()
        result = converter.convert(str(Path(pdf_path)))
    except Exception as exc:
        return {
            "ok": False,
            "available": True,
            "pages": [],
            "error": f"Docling conversion failed: {exc}",
        }
    document = getattr(result, "document", result)
    try:
        pages = normalize_docling_document(document)
    except Exception as exc:
        return {
            "ok": False,
            "available": True,
            "pages": [],
            "error": f"Docling output could not be parsed: {exc}",
        }
    if not pages:
        return {
            "ok": False,
            "available": True,
            "pages": [],
            "error": "Docling returned no page content with usable provenance.",
        }
    return {
        "ok": True,
        "available": True,
        "pages": pages,
        "error": None,
    }


__all__ = [
    "OCR_ENGINE_NAME",
    "get_tesseract_command",
    "is_tesseract_available",
    "ocr_page_image",
    "ocr_page",
    "is_docling_available",
    "normalize_docling_document",
    "extract_with_docling",
]
