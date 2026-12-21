"""Tests for Phase 4: selective OCR, tables, equations, and structured chunks."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw

from app.services.document_chat import (
    build_context_block,
    chunk_pages,
    source_record,
)
from app.services.pdf import (
    extract_uploaded_pdf,
    format_pdf_processing_summary,
    summarize_pdf_extraction,
)
from ingestion import layout_adapters
from ingestion.pdf_loader import extract_pdf, load_pdf_processing_options
from ingestion.structured_chunks import (
    chunk_structured_pages,
    render_table_markdown,
    summarize_structured_chunks,
)

native_text_1 = (
    "This randomized study reports improved outcomes across all cohorts "
    "with sufficient native text to skip OCR."
)


def _scan_png_bytes() -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (240, 90), "white")
    ImageDraw.Draw(image).text((10, 25), "scanned text", fill="black")
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _new_scan_page(document):
    page = document.new_page()
    page.insert_image(
        pymupdf.Rect(72, 72, 472, 232),
        stream=_scan_png_bytes(),
    )
    return page


def _make_native_pdf(path: Path, pages: list[str] | None = None) -> Path:
    pages = pages or [native_text_1, "The authors identify future limitations."]
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            page.insert_text((72, 72), text)
        pdf.save(path)
    return path


def _make_mixed_scan_pdf(path: Path) -> Path:
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), native_text_1)
        _new_scan_page(pdf)
        pdf.save(path)
    return path


def _make_rich_pdf(path: Path) -> Path:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 60),
            "This study reports a clear finding with enough native text to "
            "avoid OCR fallback entirely.",
        )
        page.insert_text((72, 110), "y = 2x + 3")
        page.insert_text((72, 135), "E = mc^2")
        xs = [72, 200, 350]
        ys = [170, 210, 250]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        page.insert_text((80, 196), "Method")
        page.insert_text((210, 196), "Accuracy")
        page.insert_text((80, 236), "Baseline")
        page.insert_text((210, 236), "0.91")
        pdf.save(path)
    return path


def test_native_extraction_preserves_legacy_contract_and_provenance(tmp_path):
    pdf_path = _make_native_pdf(tmp_path / "native.pdf")
    called = {"count": 0}

    def unexpected_ocr(*_args, **_kwargs):
        called["count"] += 1
        raise AssertionError("OCR must not run on pages with sufficient native text")

    result = extract_pdf(pdf_path, ocr_engine=unexpected_ocr)

    assert result["file_name"] == "native.pdf"
    assert result["page_count"] == 2
    assert [page["page_number"] for page in result["pages"]] == [1, 2]
    assert "improved outcomes" in result["pages"][0]["text"]
    assert "future limitations" in result["pages"][1]["text"]
    assert native_text_1 in result["full_text"]
    assert called["count"] == 0
    assert result["extraction"]["backend"] == "pymupdf"
    assert result["extraction"]["ocr_pages"] == []
    assert result["extraction"]["table_count"] == 0
    assert result["extraction"]["equation_count"] == 0
    assert result["extraction"]["warnings"] == []
    page = result["pages"][0]
    assert page["extraction"]["method"] == "native"
    assert page["extraction"]["ocr_used"] is False
    text_elements = [item for item in page["elements"] if item["type"] == "text"]
    assert len(text_elements) == 1
    assert text_elements[0]["provenance"]["page_number"] == 1
    assert text_elements[0]["provenance"]["source"] == "native_text"
    assert text_elements[0]["provenance"]["method"] == "native"


def test_selective_ocr_recovers_image_page_and_combines_low_text_header(tmp_path):
    scan_pdf = _make_mixed_scan_pdf(tmp_path / "mixed.pdf")
    seen_pages: list[int] = []

    def fake_ocr(page, *, dpi, lang):
        seen_pages.append(page.number + 1)
        if page.number == 1:
            return {
                "available": True,
                "text": "Scanned page recovered by OCR with key findings.",
                "engine": "fake-ocr",
            }
        return {"available": True, "text": "unexpected page", "engine": "fake-ocr"}

    result = extract_pdf(
        scan_pdf,
        ocr_engine=fake_ocr,
        options={"ocr_cache_enabled": False, "equations_enabled": False},
    )

    assert seen_pages == [2]
    first, second = result["pages"]
    assert first["extraction"]["method"] == "native"
    assert first["extraction"]["ocr_used"] is False
    assert second["extraction"]["method"] == "ocr"
    assert second["extraction"]["ocr_used"] is True
    assert second["extraction"]["ocr_engine"] == "fake-ocr"
    assert "recovered by OCR" in second["text"]
    assert result["full_text"].count("recovered by OCR") == 1
    assert result["extraction"]["ocr_pages"] == [2]
    assert result["extraction"]["ocr_available"] is True
    text_element = next(
        item for item in second["elements"] if item["type"] == "text"
    )
    assert text_element["provenance"]["page_number"] == 2
    assert text_element["provenance"]["source"] == "ocr"
    assert text_element["provenance"]["engine"] == "fake-ocr"

    # Low-text native header plus image -> combined provenance.
    combined_pdf = tmp_path / "combined.pdf"
    png = _scan_png_bytes()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 60), "Header")
        page.insert_image(pymupdf.Rect(72, 90, 472, 250), stream=png)
        pdf.save(combined_pdf)
    combined = extract_pdf(
        combined_pdf,
        ocr_engine=lambda page, *, dpi, lang: {
            "available": True,
            "text": "Long OCR body text recovered from the scanned figure area.",
        },
        options={"ocr_cache_enabled": False, "equations_enabled": False},
    )
    page = combined["pages"][0]
    assert page["extraction"]["method"] == "native+ocr"
    assert page["extraction"]["source"] == "native+ocr"
    assert "Header" in page["text"]
    assert "Long OCR body text" in page["text"]


def test_ocr_disabled_flag_skips_backend_and_error_behavior_is_preserved(tmp_path):
    scan_pdf = _make_mixed_scan_pdf(tmp_path / "mixed.pdf")
    called = {"count": 0}

    def fake_ocr(*_args, **_kwargs):
        called["count"] += 1
        return {"available": True, "text": "should not be called"}

    result = extract_pdf(
        scan_pdf,
        ocr_engine=fake_ocr,
        options={"ocr_enabled": False},
    )
    assert called["count"] == 0
    assert result["pages"][1]["text"] == ""
    assert result["pages"][1]["extraction"]["ocr_attempted"] is False
    assert result["extraction"]["ocr_enabled"] is False

    only_scan = tmp_path / "scan_only.pdf"
    with pymupdf.open() as pdf:
        _new_scan_page(pdf)
        pdf.save(only_scan)
    with pytest.raises(ValueError, match="No readable text found"):
        extract_pdf(only_scan, options={"ocr_enabled": False})


def test_no_text_error_explains_ocr_state(tmp_path):
    only_scan = tmp_path / "scan_only.pdf"
    with pymupdf.open() as pdf:
        _new_scan_page(pdf)
        pdf.save(only_scan)

    with pytest.raises(ValueError, match="OCR is disabled"):
        extract_pdf(only_scan, options={"ocr_enabled": False})

    def unavailable_ocr(*_args, **_kwargs):
        return {
            "available": False,
            "text": "",
            "engine": "tesseract",
            "error": "Tesseract OCR is unavailable: executable not found.",
        }

    with pytest.raises(ValueError, match="no usable text") as excinfo:
        extract_pdf(
            only_scan,
            ocr_engine=unavailable_ocr,
            options={"ocr_enabled": True, "ocr_cache_enabled": False},
        )
    assert "Tesseract OCR is unavailable" in str(excinfo.value)


def test_ocr_cache_prevents_repeat_calls_and_missing_backend_is_graceful(
    tmp_path, monkeypatch
):
    scan_pdf = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        _new_scan_page(pdf)
        pdf.save(scan_pdf)
    cache_dir = tmp_path / "ocr_cache"
    calls = {"count": 0}

    def fake_ocr(page, *, dpi, lang):
        calls["count"] += 1
        return {"available": True, "text": "Cached OCR text."}

    first = extract_pdf(
        scan_pdf,
        ocr_engine=fake_ocr,
        options={
            "ocr_cache_dir": str(cache_dir),
            "ocr_cache_enabled": True,
            "equations_enabled": False,
        },
    )
    assert calls["count"] == 1
    assert first["pages"][0]["text"] == "Cached OCR text."
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    cached_payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert cached_payload["text"] == "Cached OCR text."
    assert "page_number" in cached_payload and "dpi" in cached_payload

    def must_not_call(*_args, **_kwargs):
        raise AssertionError("OCR backend should not be called on a cache hit")

    second = extract_pdf(
        scan_pdf,
        ocr_engine=must_not_call,
        options={
            "ocr_cache_dir": str(cache_dir),
            "ocr_cache_enabled": True,
            "equations_enabled": False,
        },
    )
    assert second["pages"][0]["text"] == "Cached OCR text."
    assert second["pages"][0]["extraction"]["method"] == "ocr"
    assert second["pages"][0]["extraction"]["source"] == "ocr_cache"
    assert second["pages"][0]["extraction"]["ocr_from_cache"] is True
    assert second["pages"][0]["elements"][0]["provenance"]["from_cache"] is True

    # Missing Tesseract-style backend: native text survives and a warning is recorded.
    native_plus_image = tmp_path / "short_native.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 60), "Short")
        page.insert_image(
            pymupdf.Rect(72, 90, 472, 250), stream=_scan_png_bytes()
        )
        pdf.save(native_plus_image)
    monkeypatch.setattr(layout_adapters, "is_tesseract_available", lambda: False)
    monkeypatch.setattr(
        layout_adapters,
        "ocr_page",
        lambda page, *, dpi, lang: {
            "available": False,
            "text": "",
            "error": "Tesseract OCR is unavailable: simulated missing binary.",
        },
    )
    graceful = extract_pdf(
        native_plus_image,
        options={"ocr_cache_enabled": False, "equations_enabled": False},
    )
    assert graceful["pages"][0]["text"] == "Short"
    assert graceful["pages"][0]["extraction"]["method"] == "native"
    assert graceful["pages"][0]["extraction"]["ocr_attempted"] is True
    assert graceful["extraction"]["ocr_available"] is False
    assert any(
        "simulated missing binary" in warning
        for warning in graceful["extraction"]["warnings"]
    )


def test_tables_and_equations_are_preserved_as_typed_chunks(tmp_path):
    pdf_path = _make_rich_pdf(tmp_path / "rich.pdf")
    result = extract_pdf(pdf_path, options={"ocr_enabled": False})

    assert result["extraction"]["table_count"] == 1
    assert result["extraction"]["equation_count"] == 2
    table = result["tables"][0]
    assert table["rows"] == [["Method", "Accuracy"], ["Baseline", "0.91"]]
    assert table["row_count"] == 2
    assert table["column_count"] == 2
    assert table["provenance"]["page_number"] == 1
    assert table["provenance"]["method"] == "pymupdf_find_tables"
    assert "| Method | Accuracy |" in table["text"]
    assert "| Baseline | 0.91 |" in table["text"]

    equation_texts = [item["text"] for item in result["equations"]]
    assert "y = 2x + 3" in equation_texts
    assert "E = mc^2" in equation_texts
    for equation in result["equations"]:
        assert equation["type"] == "equation"
        assert equation["provenance"]["page_number"] == 1
        assert equation["provenance"]["source"] == "native_text"
        assert equation["provenance"]["method"] == "line_heuristic"
        assert "latex" not in equation

    chunks = chunk_pages(result["pages"], max_chars=200, overlap=40)
    by_type = summarize_structured_chunks(chunks)
    assert by_type["table"] == 1
    assert by_type["equation"] == 2
    assert by_type["text"] >= 1

    table_chunks = [chunk for chunk in chunks if chunk["chunk_type"] == "table"]
    assert len(table_chunks) == 1
    table_chunk = table_chunks[0]
    assert table_chunk["text"] == render_table_markdown(table["rows"])
    assert table_chunk["rows"] == table["rows"]
    assert table_chunk["row_count"] == 2
    assert table_chunk["page_number"] == 1
    assert table_chunk["provenance"]["method"] == "pymupdf_find_tables"
    assert table_chunk["chunk_id"].startswith("doc-p1-t")

    equation_chunks = [
        chunk for chunk in chunks if chunk["chunk_type"] == "equation"
    ]
    assert {chunk["text"] for chunk in equation_chunks} == {"y = 2x + 3", "E = mc^2"}
    for chunk in equation_chunks:
        assert chunk["chunk_id"].startswith("doc-p1-e")
        assert chunk["provenance"]["page_number"] == 1
        assert chunk["provenance"]["method"] == "line_heuristic"

    text_chunks = [chunk for chunk in chunks if chunk["chunk_type"] == "text"]
    assert all(chunk["chunk_id"].startswith("doc-p1-c") for chunk in text_chunks)
    assert all(chunk["source"] == "Uploaded Document" for chunk in chunks)
    assert all(chunk["section"] == "Uploaded PDF" for chunk in chunks)

    # Legacy chunk_pages call without extraction metadata still returns text chunks.
    legacy_chunks = chunk_structured_pages(
        [{"page_number": 3, "text": "Legacy page content."}]
    )
    assert len(legacy_chunks) == 1
    assert legacy_chunks[0]["chunk_type"] == "text"
    assert legacy_chunks[0]["chunk_id"] == "doc-p3-c0"

    # Table cells are escaped for Markdown pipes; content is not rewritten.
    messy = render_table_markdown([["a|b", "c"], ["<b>x</b>", "y"]])
    assert "a\\|b" in messy
    assert "<b>x</b>" in messy


def test_context_block_and_source_record_carry_provenance_without_label_changes(
    tmp_path,
):
    pdf_path = _make_rich_pdf(tmp_path / "rich.pdf")
    result = extract_pdf(pdf_path, options={"ocr_enabled": False})
    chunks = chunk_pages(result["pages"])
    table_chunk = next(chunk for chunk in chunks if chunk["chunk_type"] == "table")
    equation_chunk = next(
        chunk for chunk in chunks if chunk["chunk_type"] == "equation"
    )
    normal_hit = {"page_number": 4, "text": "Ordinary text passage."}

    context = build_context_block(
        [normal_hit, table_chunk, equation_chunk], []
    )
    assert "[Uploaded Document | page 4]\nOrdinary text passage." in context
    assert "[Uploaded Document | page 1 | Table]" in context
    assert "| Baseline | 0.91 |" in context
    assert "[Uploaded Document | page 1 | Equation]" in context

    table_record = source_record(table_chunk, uploaded=True)
    assert table_record["label"] == "Uploaded document · p. 1"
    assert table_record["content_type"] == "table"
    assert table_record["chunk_type"] == "table"
    assert table_record["provenance"]["page_number"] == 1

    legacy_record = source_record(normal_hit, uploaded=True)
    assert legacy_record["label"] == "Uploaded document · p. 4"
    assert legacy_record["content_type"] == "text"
    assert "provenance" not in legacy_record


def test_docling_adapter_is_optional_and_falls_back_safely(tmp_path):
    pdf_path = _make_native_pdf(tmp_path / "native.pdf")
    docling_pages = [
        {
            "page_number": 1,
            "text": "Docling extracted paragraph.\nx = y + 1",
            "elements": [
                {
                    "element_id": "docling-text-1",
                    "type": "text",
                    "text": "Docling extracted paragraph.\nx = y + 1",
                    "provenance": {
                        "page_number": 1,
                        "source": "docling",
                        "method": "docling",
                    },
                },
                {
                    "element_id": "docling-table-1",
                    "type": "table",
                    "text": "| A | B |\n| --- | --- |\n| 1 | 2 |",
                    "rows": [["A", "B"], ["1", "2"]],
                    "provenance": {
                        "page_number": 1,
                        "source": "docling",
                        "method": "docling_table",
                    },
                },
                {
                    "element_id": "docling-eq-1",
                    "type": "equation",
                    "text": "x = y + 1",
                    "provenance": {
                        "page_number": 1,
                        "source": "docling",
                        "method": "docling_label",
                    },
                },
            ],
        }
    ]
    adopted = extract_pdf(
        pdf_path,
        docling_adapter=lambda path: {
            "ok": True,
            "available": True,
            "pages": docling_pages,
            "error": None,
        },
        options={"ocr_enabled": False},
    )
    assert adopted["extraction"]["backend"] == "docling"
    assert adopted["page_count"] == 2
    assert adopted["extraction"]["table_count"] == 1
    assert adopted["extraction"]["equation_count"] == 1
    assert adopted["tables"][0]["provenance"]["source"] == "docling"
    assert adopted["equations"][0]["text"] == "x = y + 1"
    docling_chunks = chunk_pages(adopted["pages"])
    assert {chunk["chunk_type"] for chunk in docling_chunks} >= {
        "text",
        "table",
        "equation",
    }
    table_chunk = next(
        chunk for chunk in docling_chunks if chunk["chunk_type"] == "table"
    )
    assert table_chunk["provenance"]["source"] == "docling"
    assert table_chunk["provenance"]["method"] == "docling_table"

    def failing_adapter(_path):
        raise RuntimeError("docling failed to convert")

    fallback = extract_pdf(
        pdf_path,
        docling_adapter=failing_adapter,
        options={"ocr_enabled": False},
    )
    assert fallback["extraction"]["backend"] == "pymupdf"
    assert any(
        "Docling" in warning and "falling back" in warning
        for warning in fallback["extraction"]["warnings"]
    )
    assert "improved outcomes" in fallback["full_text"]

    # Docling document normalization uses only supplied provenance.
    class FakeDocument:
        def export_to_dict(self):
            return {
                "texts": [
                    {"text": "Body text on page two.", "prov": [{"page_no": 2}]},
                    {"text": "Text without provenance must not be guessed."},
                    {
                        "text": "z = 3",
                        "label": "equation",
                        "prov": [{"page_no": 2}],
                    },
                ],
                "tables": [
                    {
                        "data": {
                            "grid": [
                                [{"text": "A"}, {"text": "B"}],
                                [{"text": "1"}, {"text": "2"}],
                            ]
                        },
                        "prov": [{"page_no": 2}],
                    }
                ],
            }

    normalized = layout_adapters.normalize_docling_document(FakeDocument())
    assert len(normalized) == 1
    assert normalized[0]["page_number"] == 2
    assert "Body text on page two." in normalized[0]["text"]
    assert "Text without provenance" not in normalized[0]["text"]
    assert normalized[0]["tables"][0]["rows"] == [["A", "B"], ["1", "2"]]
    assert normalized[0]["equations"][0]["text"] == "z = 3"


def test_processing_options_uploaded_wrapper_and_summaries(tmp_path, monkeypatch):
    monkeypatch.setenv("PDF_OCR_ENABLED", "false")
    monkeypatch.setenv("PDF_DOCLING_ENABLED", "true")
    monkeypatch.setenv("PDF_OCR_MIN_CHARS", "17")
    monkeypatch.setenv("PDF_OCR_DPI", "9999")
    monkeypatch.setenv("PDF_TABLES_ENABLED", "false")
    options = load_pdf_processing_options()
    assert options["ocr_enabled"] is False
    assert options["docling_enabled"] is True
    assert options["ocr_min_chars"] == 17
    assert options["ocr_dpi"] == 600  # bounded to a safe maximum
    assert options["tables_enabled"] is False

    pdf_path = _make_rich_pdf(tmp_path / "rich.pdf")
    result = extract_pdf(
        pdf_path,
        options={
            "ocr_enabled": False,
            "tables_enabled": True,
            "docling_enabled": False,
        },
    )
    summary = summarize_pdf_extraction(result)
    assert summary["backend"] == "pymupdf"
    assert summary["table_count"] == 1
    assert summary["equation_count"] == 2
    summary_text = format_pdf_processing_summary(result)
    assert "Extraction: PyMuPDF" in summary_text
    assert "Tables: 1" in summary_text
    assert "Equations: 2" in summary_text

    legacy = summarize_pdf_extraction(
        {"file_name": "old.pdf", "page_count": 1, "pages": [{"page_number": 1, "text": "x"}], "full_text": "x"}
    )
    assert legacy["ocr_pages"] == []
    assert legacy["table_count"] == 0
    assert "OCR pages: none" in format_pdf_processing_summary(
        {"file_name": "old.pdf", "pages": [{"page_number": 1, "text": "x"}]}
    )

    pdf_bytes = pdf_path.read_bytes()

    class Uploaded:
        name = "uploaded-paper.pdf"

        def getbuffer(self):
            return pdf_bytes

    uploaded_result = extract_uploaded_pdf(
        Uploaded(),
        options={
            "ocr_enabled": False,
            "tables_enabled": True,
            "docling_enabled": False,
        },
    )
    assert uploaded_result["file_name"] == "uploaded-paper.pdf"
    assert uploaded_result["extraction"]["table_count"] == 1
    assert len(uploaded_result["tables"]) == 1

    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")
    with pytest.raises(ValueError, match="must be a PDF"):
        (tmp_path / "note.txt").write_text("text", encoding="utf-8")
        extract_pdf(tmp_path / "note.txt")


def test_pdf_preview_ui_escapes_untrusted_text_and_shows_summary():
    from streamlit.testing.v1 import AppTest

    data = {
        "file_name": "paper.pdf",
        "page_count": 1,
        "full_text": "<script>alert('pdf')</script>",
        "pages": [
            {
                "page_number": 1,
                "text": "<script>alert('pdf')</script>",
                "extraction": {"ocr_used": True, "method": "ocr"},
                "tables": [
                    {
                        "text": "| <img src=x onerror=alert(1)> | B |",
                        "row_count": 1,
                        "column_count": 2,
                    }
                ],
                "equations": [{"text": "<script>alert('eq')</script>"}],
            }
        ],
        "tables": [{"text": "| <img src=x onerror=alert(1)> | B |"}],
        "equations": [{"text": "<script>alert('eq')</script>"}],
        "extraction": {
            "backend": "pymupdf",
            "ocr_pages": [1],
            "table_count": 1,
            "equation_count": 1,
            "warnings": ["Page 1: <script>alert('warn')</script>"],
        },
    }
    script = r'''
import streamlit as st
from app.ui.components.components import render_pdf_preview
render_pdf_preview(st.session_state["pdf_data"])
'''
    app = AppTest.from_string(script, default_timeout=20)
    app.session_state["pdf_data"] = data
    app.run()
    assert not app.exception
    captions = "\n".join(item.value for item in app.caption)
    assert "Extraction: PyMuPDF" in captions
    assert "OCR pages: 1" in captions
    assert any("Tables on this page" in item.value for item in app.caption)
    assert any("Equations on this page" in item.value for item in app.caption)
    rendered_markdown = "\n".join(item.value for item in app.markdown)
    assert "<script>" not in rendered_markdown
    assert "<img" not in rendered_markdown
    text_values = "\n".join(str(item.value) for item in app.get("text"))
    assert "<script>alert('eq')</script>" in text_values
    assert app.text_area[0].value == "<script>alert('pdf')</script>"


def test_review_page_displays_structured_processing_summary():
    from streamlit.testing.v1 import AppTest

    script = r'''
import streamlit as st
from types import SimpleNamespace
import app.ui.pages.review_research as page
page.render_topbar = lambda *args: None
page.render_breadcrumb = lambda *args: None
page.render_page_header = lambda *args: None
page.render_divider = lambda *args: None
page.render_pdf_preview = lambda data: st.caption("mock preview")
page.render_pdf_uploader = lambda key: SimpleNamespace(
    name="structured.pdf", size=42, file_id="structured-v1"
)
page.extract_uploaded_pdf = lambda uploaded: {
    "file_name": "structured.pdf",
    "page_count": 2,
    "pages": [
        {"page_number": 1, "text": "Scanned page text."},
        {"page_number": 2, "text": "Native page text."},
    ],
    "full_text": "Scanned page text.\n\nNative page text.",
    "extraction": {
        "backend": "pymupdf",
        "ocr_pages": [1],
        "warnings": ["Page 1: simulated note"],
        "table_count": 1,
        "equation_count": 1,
    },
    "tables": [{"text": "| A | B |\n| --- | --- |\n| 1 | 2 |"}],
    "equations": [{"text": "x = 1"}],
}
page.render_review_research()
'''
    app = AppTest.from_string(script, default_timeout=20).run()
    app.run()
    assert not app.exception
    captions = "\n".join(item.value for item in app.caption)
    assert "OCR used on page(s): 1" in captions
    assert "Detected 1 table(s) and 1 equation(s)" in captions
    assert "PDF processing notes: 1" in captions
    assert any("structured.pdf" in item.value for item in app.markdown)
    assert not any(
        label in item.value
        for item in app.markdown
        for label in ("SUPPORT", "CONTRADICT", "NEI")
    )
