"""PDF text extraction with selective OCR, tables, equations, and provenance.

PyMuPDF remains the default local extractor, preserving the original
``extract_pdf()`` return contract (``file_name``, ``page_count``, ``pages``
with ``page_number``/``text``, and ``full_text``). New fields are additive:
per-page provenance, typed elements (text/table/equation), and an extraction
summary. Optional Tesseract OCR and Docling backends are imported lazily and
fall back safely when unavailable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Callable

import pymupdf

from ingestion import index_versioning, layout_adapters
from ingestion.structured_chunks import render_table_markdown

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PDF_OPTIONS: dict[str, Any] = {
    "ocr_enabled": True,
    "ocr_lang": "eng",
    "ocr_min_chars": 40,
    "ocr_dpi": 200,
    "ocr_max_pages": 50,
    "ocr_cache_enabled": True,
    "ocr_cache_dir": "artifacts/ocr_cache",
    "tables_enabled": True,
    "equations_enabled": True,
    "docling_enabled": False,
}

_MATH_INDICATOR_RE = re.compile(
    r"[=≈≠≤≥±∝∞∑∫√∂∇∆→←↔]|\^|_|\\[A-Za-z]+|[α-ωΑ-Ω]"
)
_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_SYMBOL_CHARS = set("=+-*/^_<>≤≥≈≠±()[]{}")
_MAX_EQUATIONS_PER_PAGE = 50


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def load_pdf_processing_options() -> dict[str, Any]:
    """Read PDF processing flags from the environment with safe defaults."""
    return {
        "ocr_enabled": _env_bool("PDF_OCR_ENABLED", True),
        "ocr_lang": str(os.getenv("PDF_OCR_LANG", "eng") or "eng").strip() or "eng",
        "ocr_min_chars": _env_int("PDF_OCR_MIN_CHARS", 40, minimum=1, maximum=2000),
        "ocr_dpi": _env_int("PDF_OCR_DPI", 200, minimum=72, maximum=600),
        "ocr_max_pages": _env_int("PDF_OCR_MAX_PAGES", 50, minimum=1, maximum=10000),
        "ocr_cache_enabled": _env_bool("PDF_OCR_CACHE_ENABLED", True),
        "ocr_cache_dir": str(
            os.getenv("PDF_OCR_CACHE_DIR", "artifacts/ocr_cache") or "artifacts/ocr_cache"
        ),
        "tables_enabled": _env_bool("PDF_TABLES_ENABLED", True),
        "equations_enabled": _env_bool("PDF_EQUATIONS_ENABLED", True),
        "docling_enabled": _env_bool("PDF_DOCLING_ENABLED", False),
    }


def _normalize_options(options: dict[str, Any] | None) -> dict[str, Any]:
    merged = load_pdf_processing_options()
    if isinstance(options, dict):
        for key, value in options.items():
            if key in merged and value is not None:
                merged[key] = value
    merged["ocr_lang"] = str(merged.get("ocr_lang") or "eng")
    for key, default, minimum, maximum in (
        ("ocr_min_chars", 40, 1, 2000),
        ("ocr_dpi", 200, 72, 600),
        ("ocr_max_pages", 50, 1, 10000),
    ):
        try:
            value = int(merged.get(key, default))
        except (TypeError, ValueError):
            value = default
        merged[key] = max(minimum, min(maximum, value))
    return merged


def _resolve_cache_dir(value: Any) -> Path:
    path = Path(str(value or "artifacts/ocr_cache")).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _cache_allowed(cache_dir: Path) -> bool:
    try:
        if index_versioning.is_protected_baseline(cache_dir, PROJECT_ROOT):
            return False
    except Exception:
        pass
    return True


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _ocr_cache_key(
    file_digest: str, page_number: int, *, dpi: int, lang: str
) -> str:
    raw = f"{file_digest}|{page_number}|{dpi}|{lang}|{layout_adapters.OCR_ENGINE_NAME}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_ocr_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    return payload


def _store_ocr_cache(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temp_path, path)
    except OSError:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def _bbox_to_list(bbox: Any) -> list[float] | None:
    if bbox is None:
        return None
    try:
        return [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _extract_tables(
    page: Any, page_number: int
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    finder = getattr(page, "find_tables", None)
    if not callable(finder):
        return [], ["Table detection is unavailable in this PyMuPDF build."]
    try:
        found = finder()
    except Exception as exc:
        return [], [f"Table detection failed: {exc}"]
    raw_tables = getattr(found, "tables", None)
    if raw_tables is None:
        try:
            raw_tables = list(found)
        except Exception:
            raw_tables = []
    tables: list[dict[str, Any]] = []
    for table in list(raw_tables or []):
        try:
            raw_rows = table.extract()
        except Exception as exc:
            warnings.append(f"Table extraction failed: {exc}")
            continue
        rows: list[list[str]] = []
        for row in raw_rows or []:
            if not isinstance(row, (list, tuple)):
                continue
            cells = [_clean_cell(cell) for cell in row]
            if any(cells):
                rows.append(cells)
        if not rows:
            continue
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        bbox = _bbox_to_list(getattr(table, "bbox", None))
        index = len(tables) + 1
        tables.append(
            {
                "element_id": f"p{page_number}-table-{index}",
                "type": "table",
                "page_number": page_number,
                "text": render_table_markdown(rows),
                "rows": rows,
                "row_count": len(rows),
                "column_count": width,
                "bbox": bbox,
                "provenance": {
                    "page_number": page_number,
                    "source": "native_layout",
                    "method": "pymupdf_find_tables",
                    "bbox": bbox,
                },
            }
        )
    return tables, warnings


def _native_text_lines(page: Any) -> list[tuple[str, Any]]:
    lines: list[tuple[str, Any]] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return lines
    for block in data.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") not in (0, None):
            continue
        for line in block.get("lines") or []:
            if not isinstance(line, dict):
                continue
            spans = line.get("spans") or []
            text = "".join(str(span.get("text") or "") for span in spans).strip()
            if text:
                lines.append((text, line.get("bbox")))
    return lines


def _looks_like_equation(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 2 or len(cleaned) > 300:
        return False
    if not _MATH_INDICATOR_RE.search(cleaned):
        return False
    words = _WORD_RE.findall(cleaned)
    if len(words) <= 3:
        return True
    if len(words) > 6:
        return False
    symbol_count = sum(1 for char in cleaned if char in _SYMBOL_CHARS)
    ratio = symbol_count / max(len(cleaned), 1)
    return ratio >= 0.18


def _extract_equations(
    page: Any,
    page_number: int,
    *,
    final_text: str,
    source: str,
    native_text: str,
    ocr_used: bool,
) -> list[dict[str, Any]]:
    if ocr_used or not native_text:
        lines: list[tuple[str, Any]] = [
            (line.strip(), None) for line in final_text.splitlines() if line.strip()
        ]
    else:
        lines = _native_text_lines(page)
        if not lines:
            lines = [
                (line.strip(), None)
                for line in native_text.splitlines()
                if line.strip()
            ]
    equations: list[dict[str, Any]] = []
    previous_text = None
    for text, bbox in lines:
        if not _looks_like_equation(text):
            previous_text = None
            continue
        if text == previous_text:
            continue
        previous_text = text
        bbox_value = _bbox_to_list(bbox)
        index = len(equations) + 1
        equations.append(
            {
                "element_id": f"p{page_number}-equation-{index}",
                "type": "equation",
                "page_number": page_number,
                "text": text,
                "provenance": {
                    "page_number": page_number,
                    "source": source,
                    "method": "line_heuristic",
                    "bbox": bbox_value,
                },
            }
        )
        if len(equations) >= _MAX_EQUATIONS_PER_PAGE:
            break
    return equations


def _page_needs_ocr(page: Any, native_text: str, min_chars: int) -> bool:
    """Selectively OCR low-text pages that contain embedded raster images."""
    if len(native_text) >= min_chars:
        return False
    try:
        return bool(page.get_images(full=False))
    except Exception:
        return False


def _call_ocr_engine(
    engine: Callable[..., Any], page: Any, *, dpi: int, lang: str
) -> dict[str, Any]:
    try:
        result = engine(page, dpi=dpi, lang=lang)
    except Exception as exc:
        return {
            "available": False,
            "text": "",
            "engine": layout_adapters.OCR_ENGINE_NAME,
            "error": f"OCR backend failed: {exc}",
        }
    if not isinstance(result, dict):
        return {
            "available": False,
            "text": "",
            "engine": layout_adapters.OCR_ENGINE_NAME,
            "error": "OCR backend returned an invalid result.",
        }
    text = str(result.get("text") or "").strip()
    available = (
        bool(result.get("available"))
        if "available" in result
        else bool(text)
    )
    return {
        "available": available,
        "text": text if available else "",
        "engine": str(result.get("engine") or layout_adapters.OCR_ENGINE_NAME),
        "error": None if available else str(result.get("error") or "OCR produced no text."),
    }


def _standardize_external_pages(
    pages: list[Any], *, backend: str
) -> list[dict[str, Any]]:
    """Standardize pages returned by an optional adapter (e.g. Docling).

    Pages without a real page number from the adapter are skipped rather than
    guessed; provenance is filled with the adapter name.
    """
    normalized_pages: list[dict[str, Any]] = []
    for raw_page in pages:
        if not isinstance(raw_page, dict):
            continue
        raw_number = raw_page.get("page_number")
        if isinstance(raw_number, bool):
            continue
        try:
            page_number = int(raw_number)
        except (TypeError, ValueError):
            continue
        if page_number <= 0:
            continue

        def _provenance(value: Any) -> dict[str, Any]:
            base = {"page_number": page_number, "source": backend, "method": backend}
            if isinstance(value, dict):
                for key, item in value.items():
                    if item is not None:
                        base[key] = item
            return base

        elements: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add_element(element: Any, fallback_type: str = "") -> None:
            if not isinstance(element, dict):
                return
            element_type = str(element.get("type") or fallback_type).lower()
            if element_type not in {"text", "table", "equation"}:
                return
            text = str(element.get("text") or "")
            rows = element.get("rows")
            if element_type == "table":
                if not text.strip() and isinstance(rows, list) and rows:
                    text = render_table_markdown(rows)
                if not text.strip():
                    return
            elif not text.strip():
                return
            element_id = str(
                element.get("element_id") or f"p{page_number}-{element_type}-{len(elements)}"
            )
            if element_id in seen_ids:
                element_id = f"{element_id}-{len(elements)}"
            seen_ids.add(element_id)
            normalized = dict(element)
            normalized.update(
                {
                    "element_id": element_id,
                    "type": element_type,
                    "page_number": page_number,
                    "text": text if element_type == "table" else text.strip(),
                    "provenance": _provenance(element.get("provenance")),
                }
            )
            if element_type == "table" and isinstance(rows, list):
                normalized.setdefault("row_count", len(rows))
                if rows:
                    normalized.setdefault(
                        "column_count",
                        max(
                            (len(row) for row in rows if isinstance(row, list)),
                            default=0,
                        ),
                    )
            elements.append(normalized)

        raw_elements = raw_page.get("elements")
        if isinstance(raw_elements, list):
            for element in raw_elements:
                _add_element(element)
        present_types = {str(element.get("type") or "") for element in elements}
        raw_tables = raw_page.get("tables")
        if isinstance(raw_tables, list) and "table" not in present_types:
            for table in raw_tables:
                _add_element(table, fallback_type="table")
        raw_equations = raw_page.get("equations")
        if isinstance(raw_equations, list) and "equation" not in present_types:
            for equation in raw_equations:
                _add_element(equation, fallback_type="equation")

        text = str(raw_page.get("text") or "").strip()
        if not text:
            text = "\n\n".join(
                element["text"]
                for element in elements
                if element.get("type") == "text"
            ).strip()
        if text and not any(element.get("type") == "text" for element in elements):
            elements.insert(
                0,
                {
                    "element_id": f"p{page_number}-text",
                    "type": "text",
                    "page_number": page_number,
                    "text": text,
                    "provenance": _provenance(None),
                },
            )
        tables = [element for element in elements if element.get("type") == "table"]
        equations = [
            element for element in elements if element.get("type") == "equation"
        ]
        raw_extraction = raw_page.get("extraction")
        extraction = {
            "method": backend,
            "source": backend,
            "ocr_attempted": False,
            "ocr_used": False,
            "ocr_engine": None,
            "ocr_from_cache": False,
            "native_chars": len(text),
            "final_chars": len(text),
            "warnings": [],
        }
        if isinstance(raw_extraction, dict):
            for key in (
                "method",
                "source",
                "ocr_attempted",
                "ocr_used",
                "ocr_engine",
                "ocr_from_cache",
                "warnings",
            ):
                if key in raw_extraction:
                    extraction[key] = raw_extraction[key]
        if not text and not tables and not equations:
            continue
        normalized_pages.append(
            {
                "page_number": page_number,
                "text": text,
                "tables": tables,
                "equations": equations,
                "elements": elements,
                "extraction": extraction,
            }
        )
    normalized_pages.sort(key=lambda item: item["page_number"])
    return normalized_pages


def _build_result(
    pdf_path: Path,
    pages: list[dict[str, Any]],
    *,
    page_count: int,
    backend: str,
    options: dict[str, Any],
    warnings: list[str],
    ocr_pages: list[int],
    ocr_available: bool,
) -> dict[str, Any]:
    all_elements: list[dict[str, Any]] = []
    all_tables: list[dict[str, Any]] = []
    all_equations: list[dict[str, Any]] = []
    for page in pages:
        page_tables = page.get("tables")
        page_equations = page.get("equations")
        if isinstance(page_tables, list):
            all_tables.extend(item for item in page_tables if isinstance(item, dict))
        if isinstance(page_equations, list):
            all_equations.extend(
                item for item in page_equations if isinstance(item, dict)
            )
        page_elements = page.get("elements")
        if isinstance(page_elements, list):
            all_elements.extend(
                item for item in page_elements if isinstance(item, dict)
            )
    full_text = "\n\n".join(
        str(page.get("text") or "")
        for page in pages
        if str(page.get("text") or "").strip()
    )
    if not full_text.strip():
        message = "No readable text found. This PDF may contain scanned images."
        ocr_enabled = bool(options.get("ocr_enabled", True))
        if not ocr_enabled:
            message += " OCR is disabled (PDF_OCR_ENABLED=false)."
        elif not ocr_available:
            message += (
                " OCR was requested but no usable OCR backend is available: "
                "install Tesseract and pytesseract, or set TESSERACT_CMD to the "
                "Tesseract executable."
            )
        else:
            message += (
                " OCR was available but produced no usable text on the affected pages."
            )
        ocr_warnings = [
            str(warning)
            for warning in warnings
            if "ocr" in str(warning).lower() or "tesseract" in str(warning).lower()
        ]
        if ocr_warnings:
            message += " " + " ".join(ocr_warnings[:2])
        raise ValueError(message)
    return {
        "file_name": pdf_path.name,
        "page_count": page_count,
        "pages": pages,
        "full_text": full_text,
        "elements": all_elements,
        "tables": all_tables,
        "equations": all_equations,
        "extraction": {
            "backend": backend,
            "ocr_enabled": bool(options.get("ocr_enabled", True)),
            "ocr_available": bool(ocr_available),
            "ocr_pages": sorted(set(ocr_pages)),
            "table_count": len(all_tables),
            "equation_count": len(all_equations),
            "warnings": list(warnings),
        },
    }


def extract_pdf(
    file_path: str | Path,
    *,
    ocr_engine: Callable[..., Any] | None = None,
    docling_adapter: Callable[[Path], Any] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract text and structured elements from a research paper PDF.

    Args:
        file_path: Path to a PDF file.
        ocr_engine: Optional OCR callable for tests/custom backends. It is
            called as ``ocr_engine(page, dpi=..., lang=...)`` and must return
            a dict with ``available`` and ``text`` keys.
        docling_adapter: Optional callable accepting the PDF path and
            returning a Docling-style result dict.
        options: Optional overrides for PDF processing flags.

    Returns:
        The historical keys ``file_name``, ``page_count``, ``pages`` (each
        with ``page_number`` and ``text``), and ``full_text``, plus additive
        ``elements``, ``tables``, ``equations``, and ``extraction`` metadata.
    """
    pdf_path = Path(file_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The uploaded file must be a PDF.")
    resolved_options = _normalize_options(options)
    warnings: list[str] = []

    with pymupdf.open(pdf_path) as document:
        page_count = len(document)

        if docling_adapter is not None or resolved_options.get("docling_enabled"):
            adapter = docling_adapter or layout_adapters.extract_with_docling
            try:
                docling_result = adapter(pdf_path)
            except Exception as exc:
                docling_result = {
                    "ok": False,
                    "available": False,
                    "pages": [],
                    "error": f"Docling adapter failed: {exc}",
                }
            if not isinstance(docling_result, dict):
                docling_result = {
                    "ok": False,
                    "error": "Docling adapter returned an invalid result.",
                }
            if docling_result.get("ok") and isinstance(
                docling_result.get("pages"), list
            ):
                standardized = _standardize_external_pages(
                    docling_result["pages"], backend="docling"
                )
                if standardized and any(
                    str(page.get("text") or "").strip()
                    or page.get("tables")
                    or page.get("equations")
                    for page in standardized
                ):
                    try:
                        docling_built = _build_result(
                            pdf_path,
                            standardized,
                            page_count=page_count,
                            backend="docling",
                            options=resolved_options,
                            warnings=warnings,
                            ocr_pages=[],
                            ocr_available=False,
                        )
                    except ValueError:
                        docling_built = None
                    if docling_built is not None:
                        return docling_built
                    warnings.append(
                        "Docling returned no readable text; falling back to PyMuPDF extraction."
                    )
                else:
                    warnings.append(
                        "Docling returned no usable page content; falling back to PyMuPDF extraction."
                    )
            else:
                error = docling_result.get("error") or "Docling is unavailable."
                warnings.append(
                    f"Docling extraction was not used ({error}); falling back to PyMuPDF extraction."
                )

        resolved_ocr_engine = ocr_engine or layout_adapters.ocr_page
        if ocr_engine is not None:
            ocr_available = True
        elif resolved_options.get("ocr_enabled"):
            try:
                ocr_available = layout_adapters.is_tesseract_available()
            except Exception:
                ocr_available = False
        else:
            ocr_available = False

        cache_dir = _resolve_cache_dir(resolved_options.get("ocr_cache_dir"))
        cache_usable = (
            bool(resolved_options.get("ocr_enabled"))
            and bool(resolved_options.get("ocr_cache_enabled"))
            and _cache_allowed(cache_dir)
        )
        file_digest: str | None = None
        if cache_usable:
            try:
                file_digest = _file_sha256(pdf_path)
            except OSError:
                file_digest = None
                cache_usable = False

        pages: list[dict[str, Any]] = []
        ocr_pages: list[int] = []
        ocr_attempts = 0
        for page_number, page in enumerate(document, start=1):
            native_text = page.get_text("text").strip()
            final_text = native_text
            method = "native"
            source = "native_text"
            ocr_attempted = False
            ocr_used = False
            ocr_from_cache = False
            ocr_engine_name: str | None = None
            page_warnings: list[str] = []

            if resolved_options.get("ocr_enabled") and _page_needs_ocr(
                page, native_text, int(resolved_options.get("ocr_min_chars", 40))
            ):
                max_pages = int(resolved_options.get("ocr_max_pages", 50))
                if ocr_attempts >= max_pages:
                    page_warnings.append(
                        f"OCR skipped: PDF_OCR_MAX_PAGES ({max_pages}) reached."
                    )
                else:
                    ocr_attempted = True
                    ocr_attempts += 1
                    ocr_text = ""
                    cache_path: Path | None = None
                    if cache_usable and file_digest:
                        cache_key = _ocr_cache_key(
                            file_digest,
                            page_number,
                            dpi=int(resolved_options.get("ocr_dpi", 200)),
                            lang=str(resolved_options.get("ocr_lang", "eng")),
                        )
                        cache_path = cache_dir / f"{cache_key}.json"
                        cached = _load_ocr_cache(cache_path)
                        if cached is not None:
                            ocr_text = str(cached.get("text") or "").strip()
                            ocr_from_cache = True
                            ocr_used = bool(ocr_text)
                            ocr_engine_name = str(
                                cached.get("engine")
                                or layout_adapters.OCR_ENGINE_NAME
                            )
                    if not ocr_from_cache:
                        ocr_result = _call_ocr_engine(
                            resolved_ocr_engine,
                            page,
                            dpi=int(resolved_options.get("ocr_dpi", 200)),
                            lang=str(resolved_options.get("ocr_lang", "eng")),
                        )
                        ocr_engine_name = str(
                            ocr_result.get("engine")
                            or layout_adapters.OCR_ENGINE_NAME
                        )
                        if ocr_result.get("available") and ocr_result.get("text"):
                            ocr_text = str(ocr_result["text"]).strip()
                            ocr_used = True
                            if cache_usable and cache_path is not None and file_digest:
                                _store_ocr_cache(
                                    cache_path,
                                    {
                                        "text": ocr_text,
                                        "page_number": page_number,
                                        "dpi": int(resolved_options.get("ocr_dpi", 200)),
                                        "lang": str(resolved_options.get("ocr_lang", "eng")),
                                        "engine": ocr_engine_name,
                                        "file_sha256": file_digest,
                                    },
                                )
                        else:
                            page_warnings.append(
                                str(
                                    ocr_result.get("error")
                                    or "OCR produced no text."
                                )
                            )
                    if ocr_used and ocr_text:
                        if not native_text or native_text in ocr_text:
                            final_text = ocr_text
                            method = "ocr"
                            source = "ocr_cache" if ocr_from_cache else "ocr"
                        elif ocr_text in native_text:
                            final_text = native_text
                            method = "native"
                            source = "native_text"
                            ocr_used = False
                        else:
                            final_text = f"{native_text}\n\n{ocr_text}".strip()
                            method = "native+ocr"
                            source = "ocr_cache" if (ocr_from_cache and not native_text) else "native+ocr"
                        ocr_pages.append(page_number)
                    elif ocr_attempted and not page_warnings:
                        page_warnings.append("OCR produced no text.")
                for warning in page_warnings:
                    warnings.append(f"Page {page_number}: {warning}")

            tables: list[dict[str, Any]] = []
            if resolved_options.get("tables_enabled"):
                tables, table_warnings = _extract_tables(page, page_number)
                for warning in table_warnings:
                    warnings.append(f"Page {page_number}: {warning}")

            equations: list[dict[str, Any]] = []
            if resolved_options.get("equations_enabled"):
                equations = _extract_equations(
                    page,
                    page_number,
                    final_text=final_text,
                    source=source,
                    native_text=native_text,
                    ocr_used=ocr_used,
                )

            elements: list[dict[str, Any]] = []
            if final_text.strip():
                text_provenance: dict[str, Any] = {
                    "page_number": page_number,
                    "source": source,
                    "method": method,
                }
                if ocr_engine_name and ocr_used:
                    text_provenance["engine"] = ocr_engine_name
                if ocr_from_cache and ocr_used:
                    text_provenance["from_cache"] = True
                elements.append(
                    {
                        "element_id": f"p{page_number}-text",
                        "type": "text",
                        "page_number": page_number,
                        "text": final_text,
                        "provenance": text_provenance,
                    }
                )
            elements.extend(tables)
            elements.extend(equations)

            page_extraction = {
                "method": method,
                "source": source,
                "ocr_attempted": ocr_attempted,
                "ocr_used": bool(ocr_used),
                "ocr_engine": ocr_engine_name if ocr_used else None,
                "ocr_from_cache": bool(ocr_from_cache and ocr_used),
                "native_chars": len(native_text),
                "final_chars": len(final_text),
                "warnings": page_warnings,
            }
            pages.append(
                {
                    "page_number": page_number,
                    "text": final_text,
                    "tables": tables,
                    "equations": equations,
                    "elements": elements,
                    "extraction": page_extraction,
                }
            )

        return _build_result(
            pdf_path,
            pages,
            page_count=page_count,
            backend="pymupdf",
            options=resolved_options,
            warnings=warnings,
            ocr_pages=ocr_pages,
            ocr_available=ocr_available,
        )
