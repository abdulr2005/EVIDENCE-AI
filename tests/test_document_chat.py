"""Unit tests for session-scoped document-aware chat helpers."""

import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from app.services.document_chat import (  # noqa: E402
    build_context_block,
    build_question_prompt,
    chunk_pages,
    is_gap_question,
    prepare_document_index,
    source_record,
)


def _page(number, text):
    return {"page_number": number, "text": text}


def test_chunk_pages_preserves_page_numbers_and_content():
    text = "".join(f"Sentence {i} contains a finding. " for i in range(160))
    pages = [_page(2, text), _page(7, "A short final page about limitations.")]

    chunks = chunk_pages(pages, max_chars=900, overlap=120)

    assert chunks, "expected non-empty chunks"
    assert {chunk["page_number"] for chunk in chunks} == {2, 7}
    assert all(chunk["text"].strip() for chunk in chunks)
    assert all(len(chunk["text"]) <= 950 for chunk in chunks)
    assert chunks[0]["chunk_id"].startswith("doc-p2-")
    assert chunks[-1]["page_number"] == 7


def test_chunk_pages_skips_empty_pages():
    chunks = chunk_pages([_page(1, "   "), _page(2, "Useful text.")])
    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 2


def test_pdf_extraction_preserves_real_page_numbers(tmp_path):
    import pymupdf

    from ingestion.pdf_loader import extract_pdf

    pdf_path = tmp_path / "study.pdf"
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), "The study reports improved outcomes.")
        second = pdf.new_page()
        second.insert_text((72, 72), "The authors identify future limitations.")
        pdf.save(pdf_path)

    result = extract_pdf(pdf_path)
    chunks = chunk_pages(result["pages"])

    assert result["page_count"] == 2
    assert result["file_name"] == "study.pdf"
    assert [page["page_number"] for page in result["pages"]] == [1, 2]
    assert {chunk["page_number"] for chunk in chunks} == {1, 2}


def test_is_gap_question_detects_limitations_and_gaps():
    assert is_gap_question("What limitations did the authors mention?")
    assert is_gap_question("Identify research gaps in this paper.")
    assert not is_gap_question("Summarize the main findings.")


def test_context_block_labels_uploaded_and_library_sources():
    doc_hits = [{"page_number": 4, "chunk_id": "doc-p4-c0", "text": "Doc evidence."}]
    library_hits = [
        {
            "title": "A Library Paper",
            "publication_year": 2019,
            "section": "Results",
            "text": "Library evidence.",
        }
    ]

    block = build_context_block(doc_hits, library_hits)

    assert "UPLOADED DOCUMENT EXCERPTS" in block
    assert "page 4" in block
    assert "LOCAL RESEARCH LIBRARY EXCERPTS" in block
    assert "A Library Paper" in block
    assert "Doc evidence." in block
    assert "Library evidence." in block


def test_question_prompt_states_document_only_scope():
    prompt = build_question_prompt(
        "What are the limitations?",
        "EVIDENCE",
        has_document=True,
        document_name="paper.pdf",
        has_library=False,
        gap_mode=True,
    )
    assert "paper.pdf" in prompt
    assert "limited to the uploaded document" in prompt
    assert "gap-analysis" in prompt


def test_generate_answer_abstains_on_empty_retrieval_without_api_call(monkeypatch):
    from app.services import document_chat

    def unexpected(*_args, **_kwargs):
        raise AssertionError("empty evidence must not be sent to the model")

    monkeypatch.setattr(document_chat, "load_runtime_config", unexpected)
    answer = document_chat.generate_answer(
        "What happened?", [], [], has_document=True, document_name="paper.pdf"
    )

    assert "could not retrieve relevant passages" in answer
    assert "No evidence-grounded answer" in answer


def test_source_records_use_real_page_and_library_metadata():
    doc_source = source_record(
        {"page_number": 6, "text": "Doc excerpt", "similarity_score": 0.81}, uploaded=True
    )
    assert doc_source["label"] == "Uploaded document · p. 6"
    assert doc_source["page_number"] == 6

    library_source = source_record(
        {"title": "Paper", "publication_year": 2020, "section": "Methods", "text": "Excerpt"},
        uploaded=False,
    )
    assert "Local Research Library" in library_source["label"]
    assert library_source["page_number"] is None


def test_prepare_document_index_builds_memory_index(monkeypatch):
    from app.services import document_chat
    from app.services import retrieval

    class FakeClient:
        pass

    monkeypatch.setattr(retrieval, "get_embedding_client", lambda: FakeClient())

    def fake_embeddings(client, texts, task_type="RETRIEVAL_DOCUMENT"):
        vectors = []
        for index, _ in enumerate(texts):
            vector = [0.0] * 768
            vector[index % 768] = 1.0
            vectors.append(vector)
        return vectors

    monkeypatch.setattr(document_chat, "generate_embeddings", fake_embeddings)

    chunks = chunk_pages([_page(1, "A" * 700), _page(2, "B" * 700)], max_chars=600, overlap=50)
    index, vectors = prepare_document_index(chunks)

    assert index.ntotal == len(chunks)
    assert len(vectors) == len(chunks)
    assert index.d == 768


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
