"""Tests for adding a single document to the corpus without rebuilding it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ingestion import add_document
from ingestion import chunker
from ingestion import index_versioning as versioning
from retrieval.vector_store import build_faiss_index, save_vector_store


def _fake_group_by_section(article):
    return {
        "Abstract": [
            {
                "text": article.get("abstract", ""),
                "source_type": "abstract",
                "section": "Abstract",
            }
        ]
    }


def _fake_create_chunks(article, _sections, _tokenizer, chunk_size=200, overlap=40):
    chunks = []
    abstract = str(article.get("abstract") or "")
    lines = [line.strip() for line in abstract.split("\n") if line.strip()]
    for index, line in enumerate(lines, start=1):
        chunks.append(
            {
                "chunk_id": f"{article['doc_id']}_abstract_{index:03d}",
                "doc_id": article["doc_id"],
                "title": article.get("title", ""),
                "doi": article.get("doi"),
                "publication_year": article.get("publication_year"),
                "subject_areas": article.get("subject_areas", []),
                "section": "Abstract",
                "text": line,
                "source_type": "abstract",
                "chunk_index": index,
                "token_count": len(line.split()),
                "source": article.get("source", {}),
            }
        )
    return chunks


@pytest.fixture(autouse=True)
def _patch_chunker(monkeypatch):
    monkeypatch.setattr(chunker, "group_by_section", _fake_group_by_section)
    monkeypatch.setattr(chunker, "create_chunks", _fake_create_chunks)
    monkeypatch.setattr(chunker, "load_tokenizer", lambda: object())
    monkeypatch.delenv("INDEX_VERSIONING_ENABLED", raising=False)
    monkeypatch.delenv("FAISS_INDEX_PATH", raising=False)
    yield


class DummyTokenizer:
    is_fast = True


def _vector_for_text(text: str) -> list[float]:
    return [
        1.0 + float(sum(ord(char) for char in text) % 17),
        1.0 + float(len(text) % 13),
    ]


def _make_embed_logger(log: list[list[str]], *, failing: bool = False):
    def embed(_client, texts):
        log.append(list(texts))
        if failing:
            raise RuntimeError("embedding provider unavailable")
        return [_vector_for_text(text) for text in texts]

    return embed


def _paths(tmp_path: Path):
    pointer = tmp_path / "artifacts" / "active_index.json"
    versions = tmp_path / "artifacts" / "index_versions"
    baseline = tmp_path / "artifacts" / "faiss_qwen_5000"
    return pointer, versions, baseline


def _article(doc_id: str, lines: list[str], *, title: str | None = None) -> dict:
    return {
        "doc_id": doc_id,
        "title": title or f"Title {doc_id}",
        "publication_year": None,
        "authors": [],
        "subject_areas": [],
        "doi": None,
        "abstract": "\n".join(lines),
        "body_text": [],
        "references": [],
        "source": {"kind": "article_record"},
    }


def _build_baseline(baseline: Path, articles: list[dict]) -> list[dict]:
    chunks = []
    for article in articles:
        _, generated = add_document.normalized_article_to_chunks(
            article, tokenizer=DummyTokenizer()
        )
        chunks.extend(generated)
    index = build_faiss_index([_vector_for_text(chunk["text"]) for chunk in chunks])
    save_vector_store(index, chunks, baseline)
    return chunks


def _snapshot_dir(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    snapshot = {}
    for file in sorted(path.rglob("*")):
        if file.is_file():
            snapshot[file.relative_to(path).as_posix()] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()
    return snapshot


def test_add_document_reuses_existing_vectors_and_preserves_other_docs(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(
        baseline,
        [_article("A", ["Alpha finding."]), _article("B", ["Beta finding."])],
    )
    before = _snapshot_dir(baseline)
    embed_log: list[list[str]] = []

    summary = add_document.add_document_to_corpus(
        None,
        article=_article("NEW", ["New finding one.", "New finding two."]),
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="add-new",
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=_make_embed_logger(embed_log),
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=1,
        embedding_dimension=2,
        embedding_model="test-model",
    )
    assert summary["changed"] is True
    assert summary["promoted"] is False
    assert summary["plan"]["document_count_before"] == 2
    assert summary["plan"]["document_count_after"] == 3
    assert summary["reused_chunks"] == 2
    assert summary["embedded_chunks"] == 2
    embedded_texts = {text for batch in embed_log for text in batch}
    assert embedded_texts == {"New finding one.", "New finding two."}

    staged = Path(summary["staged_dir"])
    staged_chunks = json.loads((staged / "chunks.json").read_text(encoding="utf-8"))
    assert {chunk["doc_id"] for chunk in staged_chunks} == {"A", "B", "NEW"}
    # The baseline index is never modified.
    assert _snapshot_dir(baseline) == before
    # No pointer exists because promotion was not requested.
    assert not pointer.exists()


def test_add_document_replaces_same_doc_without_reembedding_identical_chunks(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(
        baseline,
        [_article("A", ["Alpha finding."]), _article("NEW", ["Stable passage."])],
    )
    embed_log: list[list[str]] = []
    summary = add_document.add_document_to_corpus(
        None,
        article=_article("NEW", ["Stable passage.", "Updated passage."]),
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="update-new",
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=_make_embed_logger(embed_log),
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=1,
        embedding_dimension=2,
        embedding_model="test-model",
    )
    assert summary["plan"]["document_count_before"] == 2
    assert summary["plan"]["document_count_after"] == 2
    assert summary["plan"]["chunk_count_after"] == 3
    assert summary["reused_chunks"] == 2  # A + the identical NEW chunk
    assert summary["embedded_chunks"] == 1
    embedded_texts = {text for batch in embed_log for text in batch}
    assert embedded_texts == {"Updated passage."}
    staged_chunks = json.loads(
        (Path(summary["staged_dir"]) / "chunks.json").read_text(encoding="utf-8")
    )
    assert sorted(chunk["text"] for chunk in staged_chunks) == [
        "Alpha finding.",
        "Stable passage.",
        "Updated passage.",
    ]


def test_failed_embedding_leaves_active_index_and_pointer_untouched(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(baseline, [_article("A", ["Alpha finding."])])
    before = _snapshot_dir(baseline)

    with pytest.raises(RuntimeError):
        add_document.add_document_to_corpus(
            None,
            article=_article("NEW", ["New finding."]),
            active_dir=baseline,
            pointer_path=pointer,
            versions_dir=versions,
            version_id="fail-new",
            promote=True,
            project_root=tmp_path,
            tokenizer=DummyTokenizer(),
            client=object(),
            embed_fn=_make_embed_logger([], failing=True),
            retry_sleep=lambda _delay: None,
            retry_attempts=1,
            batch_size=1,
            embedding_dimension=2,
            embedding_model="test-model",
        )
    assert _snapshot_dir(baseline) == before
    assert not pointer.exists()


def test_validation_failure_does_not_promote_or_touch_pointer(tmp_path, monkeypatch):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(baseline, [_article("A", ["Alpha finding."])])
    before = _snapshot_dir(baseline)

    def broken_validation(*_args, **_kwargs):
        return {"ok": False, "errors": ["synthetic validation failure"], "warnings": []}

    monkeypatch.setattr(versioning, "validate_index_version", broken_validation)
    with pytest.raises(versioning.IndexValidationError):
        add_document.add_document_to_corpus(
            None,
            article=_article("NEW", ["New finding."]),
            active_dir=baseline,
            pointer_path=pointer,
            versions_dir=versions,
            version_id="invalid-new",
            promote=True,
            project_root=tmp_path,
            tokenizer=DummyTokenizer(),
            client=object(),
            embed_fn=_make_embed_logger([]),
            retry_sleep=lambda _delay: None,
            retry_attempts=1,
            batch_size=1,
            embedding_dimension=2,
            embedding_model="test-model",
        )
    assert _snapshot_dir(baseline) == before
    assert not pointer.exists()


def test_promote_then_first_rollback_returns_to_baseline(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(
        baseline,
        [_article("A", ["Alpha finding."]), _article("B", ["Beta finding."])],
    )
    before = _snapshot_dir(baseline)

    summary = add_document.add_document_to_corpus(
        None,
        article=_article("NEW", ["New finding one."]),
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="promote-new",
        promote=True,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=_make_embed_logger([]),
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=1,
        embedding_dimension=2,
        embedding_model="test-model",
    )
    assert summary["promoted"] is True
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    assert pointer_data["active"]["version_id"] == "promote-new"
    assert pointer_data["active"]["document_count"] == 3
    assert [item["version_id"] for item in pointer_data["previous"]] == ["baseline"]

    resolved = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert resolved["source"] == "pointer"
    assert resolved["path"] == summary["staged_dir"]

    # The required first-promotion recovery path: rollback works immediately
    # and the original baseline is available and untouched.
    rollback = versioning.rollback_active_index(
        pointer_path=pointer, versions_dir=versions, project_root=tmp_path
    )
    assert rollback["active"]["version_id"] == "baseline"
    resolved_after = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert resolved_after["path"] == str(baseline.resolve(strict=False))
    assert _snapshot_dir(baseline) == before

    # Re-promoting the validated version restores the added document.
    versioning.promote_index(
        Path(summary["staged_dir"]),
        pointer_path=pointer,
        versions_dir=versions,
        version_id="promote-new",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
        require_manifest=True,
        baseline_index_path=baseline,
    )
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    assert pointer_data["active"]["version_id"] == "promote-new"


def test_dry_run_writes_nothing_and_embeds_nothing(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    _build_baseline(baseline, [_article("A", ["Alpha finding."])])
    before = _snapshot_dir(baseline)
    embed_log: list[list[str]] = []

    summary = add_document.add_document_to_corpus(
        None,
        article=_article("NEW", ["New finding one.", "New finding two."]),
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        dry_run=True,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        embed_fn=_make_embed_logger(embed_log),
        embedding_dimension=2,
    )
    assert summary["dry_run"] is True
    assert summary["added_document"]["chunk_count"] == 2
    assert embed_log == []
    assert not pointer.exists()
    assert not versions.exists()
    assert _snapshot_dir(baseline) == before


def test_missing_active_index_fails_before_writing_anything(tmp_path):
    pointer, versions, baseline = _paths(tmp_path)
    with pytest.raises(add_document.DocumentIngestionError):
        add_document.add_document_to_corpus(
            None,
            article=_article("NEW", ["New finding."]),
            active_dir=baseline,
            pointer_path=pointer,
            versions_dir=versions,
            project_root=tmp_path,
            tokenizer=DummyTokenizer(),
            embedding_dimension=2,
        )
    assert not pointer.exists()
    assert not versions.exists()


def test_page_attribution_is_only_set_when_text_is_found():
    pages = [
        {"page_number": 1, "text": "First page content about widgets."},
        {"page_number": 2, "text": "Second page content about gadgets."},
    ]
    chunks = [
        {"chunk_id": "c1", "text": "Second page content about gadgets.", "doc_id": "X"},
        {"chunk_id": "c2", "text": "Text not present anywhere in the pages.", "doc_id": "X"},
    ]
    add_document._attach_page_attribution(chunks, {"doc_id": "X"}, pages)
    assert chunks[0]["page_number"] == 2
    assert chunks[0]["page_start"] == 2 and chunks[0]["page_end"] == 2
    assert "page_start" not in chunks[1]
    assert "page_number" not in chunks[1]


def test_pdf_to_article_extracts_text_doi_and_pages_without_fabricating_metadata(tmp_path):
    import pymupdf

    pdf_path = tmp_path / "sample_paper.pdf"
    document = pymupdf.open()
    page_one = document.new_page()
    page_one.insert_text(
        (72, 72),
        "Abstract\nThis study examines widgets under load. doi:10.1234/example.5678\n"
        "Introduction\nWe describe the measurement setup.",
    )
    page_two = document.new_page()
    page_two.insert_text((72, 72), "Methods\nWe measured the widgets each day.\nResults\nThe widgets improved.")
    document.save(pdf_path)
    document.close()

    article = add_document.pdf_to_article(pdf_path)
    assert article["doc_id"].startswith("pdf-")
    assert len(article["doc_id"]) == len("pdf-") + 16
    assert article["doi"] == "10.1234/example.5678"
    # Missing metadata is not fabricated.
    assert article["publication_year"] is None
    assert article["authors"] == []
    assert article["title"] == "sample paper"
    assert article["source"]["sha256"] == add_document.file_sha256(pdf_path)
    assert article["source"]["page_count"] == 2
    sections = {unit["section"] for unit in article["body_text"]}
    assert "Methods" in sections and "Results" in sections
    assert all("page_number" in unit for unit in article["body_text"])
    assert any("widgets" in unit["sentence"] for unit in article["body_text"])
    # Deterministic stable ID for the same file.
    assert add_document.pdf_to_article(pdf_path)["doc_id"] == article["doc_id"]


def test_normalized_article_missing_required_fields_is_rejected():
    with pytest.raises(add_document.DocumentIngestionError):
        add_document.normalized_article_to_chunks(
            {"doc_id": "X"}, tokenizer=DummyTokenizer()
        )
    with pytest.raises(add_document.DocumentIngestionError):
        add_document.validate_document_id("bad id with spaces")
