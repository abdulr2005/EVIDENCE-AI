"""Tests for Phase 3: staged index versioning and incremental corpus sync."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import faiss
import numpy as np
import pytest

from ingestion import chunker
from ingestion import index_versioning as versioning
from ingestion import sync_corpus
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
    yield


class DummyTokenizer:
    is_fast = True


def _make_archive(path: Path, docs: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for doc_id, abstract in docs.items():
            archive.writestr(
                f"json/{doc_id}.json",
                json.dumps(
                    {
                        "docId": doc_id,
                        "metadata": {
                            "title": f"Title {doc_id}",
                            "pub_year": 2024,
                        },
                        "abstract": abstract,
                    },
                    ensure_ascii=False,
                ),
            )
    return path


def _vector_for_text(text: str) -> list[float]:
    return [
        1.0 + float(sum(ord(char) for char in text) % 17),
        1.0 + float(len(text) % 13),
    ]


def _chunks_for_docs(archive_path: Path, docs: dict[str, str]) -> list[dict]:
    chunks = []
    for doc_id in sorted(docs):
        article = sync_corpus.load_article_from_zip(archive_path, doc_id)
        article = dict(article)
        article["source"] = {"archive_member": f"json/{doc_id}.json"}
        chunks.extend(_fake_create_chunks(article, None, DummyTokenizer()))
    return chunks


def _make_legacy_index(path: Path, archive_path: Path, docs: dict[str, str]) -> None:
    chunks = _chunks_for_docs(archive_path, docs)
    vectors = [_vector_for_text(chunk["text"]) for chunk in chunks]
    index = build_faiss_index(vectors)
    save_vector_store(index, chunks, path)


def _make_versioned_index(
    path: Path,
    archive_path: Path,
    docs: dict[str, str],
    *,
    version_id: str = "v-test",
    dimension: int = 2,
    model: str = "test-model",
) -> Path:
    chunks = _chunks_for_docs(archive_path, docs)
    index = build_faiss_index([_vector_for_text(chunk["text"]) for chunk in chunks])
    save_vector_store(index, chunks, path)
    manifest = {
        "schema_version": 1,
        "version_id": version_id,
        "created_at": versioning.utc_now_iso(),
        "embedding": {
            "provider": "openrouter",
            "model": model,
            "dimension": dimension,
        },
        "counts": {
            "documents": len(docs),
            "chunks": len(chunks),
            "vectors": len(chunks),
        },
        "doc_fingerprints": {},
    }
    versioning.write_manifest(path, manifest)
    return path


def _snapshot_dir(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    snapshot = {}
    for file in sorted(path.rglob("*")):
        if file.is_file():
            relative = file.relative_to(path).as_posix()
            snapshot[relative] = hashlib.sha256(file.read_bytes()).hexdigest()
    return snapshot


def _make_embed_logger(log: list[list[str]]):
    def embed(_client, texts):
        log.append(list(texts))
        return [_vector_for_text(text) for text in texts]

    return embed


def _sync_paths(tmp_path: Path):
    pointer = tmp_path / "artifacts" / "active_index.json"
    versions = tmp_path / "artifacts" / "index_versions"
    baseline = tmp_path / "artifacts" / "faiss_qwen_5000"
    return pointer, versions, baseline


def test_index_validation_and_pointer_resolution(tmp_path, monkeypatch):
    archive = _make_archive(tmp_path / "articles.zip", {"A": "First passage."})
    valid_dir = _make_versioned_index(
        tmp_path / "versions" / "v1", archive, {"A": "First passage."}, version_id="v1"
    )

    report = versioning.validate_index_version(
        valid_dir,
        expected_dimension=2,
        embedding_model="test-model",
        require_manifest=True,
    )
    assert report["ok"] is True
    assert report["vector_count"] == 1
    assert report["chunk_count"] == 1
    assert report["document_count"] == 1
    assert report["version_id"] == "v1"

    wrong_dimension = versioning.validate_index_version(
        valid_dir, expected_dimension=3, require_manifest=True
    )
    assert wrong_dimension["ok"] is False
    assert any("dimension" in error for error in wrong_dimension["errors"])

    duplicate_chunks = json.loads((valid_dir / "chunks.json").read_text(encoding="utf-8"))
    duplicate_chunks.append(dict(duplicate_chunks[0]))
    duplicate_dir = tmp_path / "duplicate"
    duplicate_dir.mkdir()
    (duplicate_dir / "chunks.json").write_text(
        json.dumps(duplicate_chunks), encoding="utf-8"
    )
    import shutil

    shutil.copy2(valid_dir / "index.faiss", duplicate_dir / "index.faiss")
    duplicate_report = versioning.validate_index_version(duplicate_dir)
    assert duplicate_report["ok"] is False
    assert any("Duplicate chunk_id" in error for error in duplicate_report["errors"])

    count_mismatch = tmp_path / "mismatch"
    count_mismatch.mkdir()
    (count_mismatch / "index.faiss").write_bytes((valid_dir / "index.faiss").read_bytes())
    mismatch_chunks = json.loads((valid_dir / "chunks.json").read_text(encoding="utf-8"))
    mismatch_chunks.append({"chunk_id": "extra", "doc_id": "A", "text": "More text"})
    (count_mismatch / "chunks.json").write_text(
        json.dumps(mismatch_chunks), encoding="utf-8"
    )
    mismatch_report = versioning.validate_index_version(count_mismatch)
    assert mismatch_report["ok"] is False
    assert any("does not match" in error for error in mismatch_report["errors"])

    pointer, _versions, baseline = _sync_paths(tmp_path)
    info = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert info["source"] == "configured"
    assert info["path"] == str(baseline.resolve(strict=False))

    versions_dir = tmp_path / "artifacts" / "index_versions"
    promoted_dir = versions_dir / "v1"
    shutil.copytree(valid_dir, promoted_dir)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "active": {
                    "version_id": "v1",
                    "index_path": "index_versions/v1",
                },
                "previous": [],
            }
        ),
        encoding="utf-8",
    )
    resolved = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert resolved["source"] == "pointer"
    assert resolved["version_id"] == "v1"
    assert resolved["path"] == str(promoted_dir.resolve(strict=False))
    assert versioning.resolve_active_index_path(
        baseline, pointer_path=pointer, project_root=tmp_path
    ) == promoted_dir.resolve(strict=False)

    disabled = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path, enabled=False
    )
    assert disabled["source"] == "configured"

    (promoted_dir / "index.faiss").unlink()
    missing = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert missing["source"] == "configured"
    assert "missing" in missing["fallback_reason"]

    pointer.write_text("{not valid json", encoding="utf-8")
    malformed = versioning.resolve_active_index_info(
        baseline, pointer_path=pointer, project_root=tmp_path
    )
    assert malformed["source"] == "configured"
    assert "invalid pointer" in malformed["fallback_reason"]


def test_bootstrap_sync_stages_validates_and_promotes_without_touching_baseline(
    tmp_path, monkeypatch
):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Alpha finding.", "B": "Beta finding."},
    )
    _make_legacy_index(baseline, archive, {"A": "Alpha finding.", "B": "Beta finding."})
    baseline_before = _snapshot_dir(baseline)
    embed_log: list[list[str]] = []
    embed_calls: list[list[str]] = []

    def embed(client, texts):
        embed_log.append(list(texts))
        embed_calls.append(list(texts))
        return [_vector_for_text(text) for text in texts]

    # Legacy index without fingerprint manifest: accurate chunk-level plan.
    legacy_plan = sync_corpus.plan_corpus_sync(
        archive,
        baseline,
        tokenizer=DummyTokenizer(),
    )
    assert legacy_plan["planning_mode"] == "legacy_chunk_level"
    assert legacy_plan["changed"] is False
    assert sorted(legacy_plan["unchanged_docs"]) == ["A", "B"]
    assert embed_log == []

    # Update B with an extra chunk and add a new document C.
    _make_archive(
        tmp_path / "articles.zip",
        {
            "A": "Alpha finding.",
            "B": "Beta finding.\nBeta second passage.",
            "C": "Gamma finding.",
        },
    )
    stage_only = sync_corpus.sync_corpus(
        tmp_path / "articles.zip",
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=1,
        embedding_model="test-model",
        embedding_dimension=2,
        version_id="v1",
    )
    assert stage_only["changed"] is True
    assert stage_only["promoted"] is False
    staged_dir = Path(stage_only["staged_dir"])
    assert staged_dir.is_file() is False and staged_dir.is_dir()
    assert staged_dir.parent.name == ".staging"
    assert pointer.exists() is False
    assert stage_only["validation"]["ok"] is True
    embedded_texts = {text for batch in embed_log for text in batch}
    assert "Alpha finding." not in embedded_texts
    assert "Beta finding." not in embedded_texts
    assert "Beta second passage." in embedded_texts
    assert "Gamma finding." in embedded_texts
    staged_chunks = json.loads((staged_dir / "chunks.json").read_text(encoding="utf-8"))
    assert {chunk["doc_id"] for chunk in staged_chunks} == {"A", "B", "C"}
    assert {chunk["chunk_id"] for chunk in staged_chunks} == {
        "A_abstract_001",
        "B_abstract_001",
        "B_abstract_002",
        "C_abstract_001",
    }
    manifest = json.loads((staged_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version_id"] == "v1"
    assert manifest["counts"]["chunks"] == 4
    assert manifest["sync_stats"]["reused_chunks"] == 2
    assert manifest["sync_stats"]["embedded_this_run"] == 2
    assert set(manifest["doc_fingerprints"]) == {"A", "B", "C"}
    assert _snapshot_dir(baseline) == baseline_before

    promotion = versioning.promote_index(
        staged_dir,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="v1",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
        require_manifest=True,
    )
    assert promotion["version_id"] == "v1"
    final_dir = versions / "v1"
    assert Path(promotion["index_dir"]) == final_dir
    assert final_dir.is_dir() and not staged_dir.exists()
    assert pointer.exists()
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    assert pointer_data["active"]["version_id"] == "v1"
    # First promotion records the configured baseline as an explicit rollback
    # target so the original index can always be restored.
    assert [item["version_id"] for item in pointer_data["previous"]] == ["baseline"]
    assert pointer_data["previous"][0]["origin"] == "configured_baseline"
    assert pointer_data["previous"][0]["document_count"] == 2
    assert versioning.resolve_active_index_path(
        baseline, pointer_path=pointer, project_root=tmp_path
    ) == final_dir.resolve(strict=False)
    assert _snapshot_dir(baseline) == baseline_before

    # The first-promotion recovery path: roll back to the untouched baseline.
    rollback = versioning.rollback_active_index(
        pointer_path=pointer, versions_dir=versions, project_root=tmp_path
    )
    assert rollback["active"]["version_id"] == "baseline"
    assert Path(rollback["index_dir"]).resolve(strict=False) == baseline.resolve(strict=False)
    assert versioning.resolve_active_index_path(
        baseline, pointer_path=pointer, project_root=tmp_path
    ) == baseline.resolve(strict=False)
    assert _snapshot_dir(baseline) == baseline_before

    # Re-promoting the validated version restores it exactly.
    versioning.promote_index(
        final_dir,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="v1",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
        require_manifest=True,
    )
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    assert pointer_data["active"]["version_id"] == "v1"

    status = versioning.get_index_status(
        pointer_path=pointer, versions_dir=versions, project_root=tmp_path
    )
    assert status["pointer"]["valid"] is True
    assert status["resolved"]["version_id"] == "v1"
    assert status["versions"][0]["active"] is True
    assert status["versions"][0]["chunk_count"] == 4


def test_incremental_sync_is_idempotent_updates_reuses_and_rolls_back(tmp_path):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Alpha first line.", "B": "Beta line."},
    )
    embed_log: list[list[str]] = []
    embed = _make_embed_logger(embed_log)

    first = sync_corpus.sync_corpus(
        archive,
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=2,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
        version_id="v1",
    )
    assert first["promoted"] is True
    assert first["total_chunks"] == 2
    calls_after_first = len(embed_log)
    pointer_after_first = pointer.read_bytes()

    # Second run with the same archive is a strict no-op.
    second = sync_corpus.sync_corpus(
        archive,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=2,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
    )
    assert second["changed"] is False
    assert second["promoted"] is False
    assert second["embedded_chunks"] == 0
    assert len(embed_log) == calls_after_first
    assert pointer.read_bytes() == pointer_after_first
    assert [
        child.name
        for child in versions.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    ] == ["v1"]

    old_index = faiss.read_index(str(versions / "v1" / "index.faiss"))
    old_chunks = json.loads((versions / "v1" / "chunks.json").read_text(encoding="utf-8"))
    old_positions = {chunk["chunk_id"]: position for position, chunk in enumerate(old_chunks)}
    old_alpha_vector = old_index.reconstruct(old_positions["A_abstract_001"])

    # Update A (keep old chunk text, add a new chunk), remove B, add C.
    archive = _make_archive(
        tmp_path / "articles.zip",
        {
            "A": "Alpha first line.\nAlpha new line.",
            "C": "Gamma line.",
        },
    )
    third = sync_corpus.sync_corpus(
        archive,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=2,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
        version_id="v2",
    )
    assert third["promoted"] is True
    assert third["version_id"] == "v2"
    plan = third["plan"]
    assert plan["added_docs"] == ["C"]
    assert plan["updated_docs"] == ["A"]
    assert plan["removed_docs"] == ["B"]
    assert plan["unchanged_docs"] == []
    new_embed_texts = [text for batch in embed_log[calls_after_first:] for text in batch]
    assert sorted(new_embed_texts) == ["Alpha new line.", "Gamma line."]
    assert third["reused_chunks"] == 1
    assert third["embedded_chunks"] == 2
    assert third["total_chunks"] == 3
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    assert pointer_data["active"]["version_id"] == "v2"
    assert [item["version_id"] for item in pointer_data["previous"]] == ["v1"]
    assert (versions / "v1" / "index.faiss").is_file()
    new_chunks = json.loads((versions / "v2" / "chunks.json").read_text(encoding="utf-8"))
    assert {chunk["chunk_id"] for chunk in new_chunks} == {
        "A_abstract_001",
        "A_abstract_002",
        "C_abstract_001",
    }
    new_index = faiss.read_index(str(versions / "v2" / "index.faiss"))
    new_positions = {chunk["chunk_id"]: position for position, chunk in enumerate(new_chunks)}
    new_alpha_vector = new_index.reconstruct(new_positions["A_abstract_001"])
    assert np.allclose(old_alpha_vector, new_alpha_vector)

    # Roll back to v1; v2 remains on disk and pointer validation protects it.
    rollback = versioning.rollback_active_index(
        pointer_path=pointer, versions_dir=versions, project_root=tmp_path
    )
    assert rollback["active"]["version_id"] == "v1"
    assert rollback["rolled_back_from"]["version_id"] == "v2"
    rolled_pointer = versioning.read_pointer(pointer, tmp_path)
    assert rolled_pointer["active"]["version_id"] == "v1"
    assert rolled_pointer["previous"] == []
    assert [item["version_id"] for item in rolled_pointer["reverted"]] == ["v2"]
    assert (versions / "v2" / "index.faiss").is_file()
    assert versioning.resolve_active_index_path(
        baseline, pointer_path=pointer, project_root=tmp_path
    ) == (versions / "v1").resolve(strict=False)

    pointer_before_failed_rollback = pointer.read_bytes()
    with pytest.raises(versioning.IndexVersioningError):
        versioning.rollback_active_index(
            pointer_path=pointer, versions_dir=versions, project_root=tmp_path
        )
    assert pointer.read_bytes() == pointer_before_failed_rollback

    # A corrupted rollback target is rejected without changing the pointer.
    pointer_data = versioning.read_pointer(pointer, tmp_path)
    pointer_data["previous"] = [
        {"version_id": "v2", "index_path": "index_versions/v2", "dimension": 2}
    ]
    versioning.write_pointer(pointer_data, pointer, tmp_path)
    (versions / "v2" / "chunks.json").write_text("not-json", encoding="utf-8")
    corrupt_pointer_bytes = pointer.read_bytes()
    with pytest.raises(versioning.IndexValidationError):
        versioning.rollback_active_index(
            pointer_path=pointer, versions_dir=versions, project_root=tmp_path
        )
    assert pointer.read_bytes() == corrupt_pointer_bytes


def test_subset_sync_preserves_unselected_documents(tmp_path):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Alpha line.", "B": "Beta line.", "C": "Gamma line."},
    )
    embed_log: list[list[str]] = []
    embed = _make_embed_logger(embed_log)
    sync_corpus.sync_corpus(
        archive,
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
        version_id="v1",
    )

    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Alpha updated.", "B": "Beta line.", "C": "Gamma line."},
    )
    subset = sync_corpus.sync_corpus(
        archive,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
        doc_ids=["A"],
        version_id="v2",
    )
    assert subset["plan"]["subset"] is True
    assert subset["plan"]["updated_docs"] == ["A"]
    assert subset["plan"]["removed_docs"] == []
    chunks = json.loads(
        (versions / "v2" / "chunks.json").read_text(encoding="utf-8")
    )
    assert {chunk["doc_id"] for chunk in chunks} == {"A", "B", "C"}
    manifest = json.loads((versions / "v2" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["doc_fingerprints"]) == {"A", "B", "C"}


def test_sync_checkpoint_resumes_after_embedding_failure(tmp_path):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Line one.\nLine two.", "B": "Line three."},
    )
    first_run_log: list[list[str]] = []
    call_counter = {"count": 0}

    def failing_embed(_client, texts):
        call_counter["count"] += 1
        first_run_log.append(list(texts))
        if call_counter["count"] == 2:
            raise RuntimeError("embedding provider unavailable")
        return [_vector_for_text(text) for text in texts]

    with pytest.raises(RuntimeError, match="embedding provider unavailable"):
        sync_corpus.sync_corpus(
            archive,
            active_dir=baseline,
            pointer_path=pointer,
            versions_dir=versions,
            project_root=tmp_path,
            tokenizer=DummyTokenizer(),
            client=object(),
            embed_fn=failing_embed,
            retry_sleep=lambda _delay: None,
            retry_attempts=1,
            batch_size=1,
            embedding_model="test-model",
            embedding_dimension=2,
            promote=False,
            version_id="v1",
        )
    checkpoint_root = versions / ".checkpoints"
    checkpoint_dirs = [child for child in checkpoint_root.iterdir() if child.is_dir()]
    assert len(checkpoint_dirs) == 1
    assert (checkpoint_dirs[0] / "batch_000000.json").is_file()
    assert not (versions / ".staging" / "v1").exists()
    assert not pointer.exists()

    second_run_log: list[list[str]] = []

    def succeeding_embed(_client, texts):
        second_run_log.append(list(texts))
        return [_vector_for_text(text) for text in texts]

    result = sync_corpus.sync_corpus(
        archive,
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=succeeding_embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        batch_size=1,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=False,
        version_id="v1",
    )
    assert result["validation"]["ok"] is True
    assert result["new_chunks"] == 3
    assert result["cached_checkpoint_chunks"] == 1
    assert result["embedded_chunks"] == 2
    resumed_texts = [text for batch in second_run_log for text in batch]
    assert resumed_texts == ["Line two.", "Line three."]
    assert not checkpoint_root.exists() or list(checkpoint_root.iterdir()) == []


def test_dry_run_and_cli_dry_run_do_not_write_or_embed(tmp_path, capsys):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(
        tmp_path / "articles.zip", {"A": "Alpha line.", "B": "Beta line."}
    )
    embed_log: list[list[str]] = []
    embed = _make_embed_logger(embed_log)
    sync_corpus.sync_corpus(
        archive,
        active_dir=baseline,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        tokenizer=DummyTokenizer(),
        client=object(),
        embed_fn=embed,
        retry_sleep=lambda _delay: None,
        retry_attempts=1,
        embedding_model="test-model",
        embedding_dimension=2,
        promote=True,
        version_id="v1",
    )
    # Rewrite archive with a new document; dry run must detect it without writes.
    archive = _make_archive(
        tmp_path / "articles.zip",
        {"A": "Alpha line.", "B": "Beta line.", "C": "Gamma line."},
    )
    before_tree = _snapshot_dir(tmp_path / "artifacts")
    before_calls = len(embed_log)
    dry_run = sync_corpus.sync_corpus(
        archive,
        pointer_path=pointer,
        versions_dir=versions,
        project_root=tmp_path,
        dry_run=True,
        embed_fn=embed,
        embedding_model="test-model",
        embedding_dimension=2,
    )
    assert dry_run["dry_run"] is True
    assert dry_run["changed"] is True
    assert dry_run["plan"]["added_docs"] == ["C"]
    assert dry_run["plan"]["planning_mode"] == "manifest_fingerprints"
    assert len(embed_log) == before_calls
    assert _snapshot_dir(tmp_path / "artifacts") == before_tree

    exit_code = sync_corpus.main(
        [
            "--archive",
            str(archive),
            "--pointer",
            str(pointer),
            "--versions-dir",
            str(versions),
            "--dry-run",
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["plan"]["added_docs"] == ["C"]
    assert _snapshot_dir(tmp_path / "artifacts") == before_tree

    conflict_code = sync_corpus.main(
        [
            "--archive",
            str(archive),
            "--pointer",
            str(pointer),
            "--versions-dir",
            str(versions),
            "--dry-run",
            "--promote",
        ]
    )
    assert conflict_code == 2


def test_promote_refuses_baseline_and_invalid_or_colliding_versions(tmp_path):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(tmp_path / "articles.zip", {"A": "Alpha line."})
    _make_versioned_index(
        baseline, archive, {"A": "Alpha line."}, version_id="baseline"
    )
    baseline_before = _snapshot_dir(baseline)

    with pytest.raises(versioning.IndexVersioningError, match="read-only baseline"):
        versioning.promote_index(
            baseline,
            pointer_path=pointer,
            versions_dir=versions,
            version_id="v1",
            project_root=tmp_path,
            expected_dimension=2,
            embedding_model="test-model",
        )
    assert _snapshot_dir(baseline) == baseline_before
    assert not pointer.exists()

    staged = tmp_path / "staged" / "v1"
    _make_versioned_index(staged, archive, {"A": "Alpha line."}, version_id="v1")
    failed = tmp_path / "staged" / "bad"
    failed.mkdir(parents=True)
    (failed / "chunks.json").write_text("[]", encoding="utf-8")
    with pytest.raises(versioning.IndexValidationError):
        versioning.promote_index(
            failed,
            pointer_path=pointer,
            versions_dir=versions,
            version_id="bad",
            project_root=tmp_path,
            expected_dimension=2,
            embedding_model="test-model",
        )
    assert not (versions / "bad").exists()
    assert not pointer.exists()

    promoted = versioning.promote_index(
        staged,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="v1",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
    )
    assert promoted["version_id"] == "v1"
    pointer_after = pointer.read_bytes()

    colliding = tmp_path / "staged-second" / "v1"
    _make_versioned_index(colliding, archive, {"A": "Alpha line."}, version_id="v1")
    with pytest.raises(versioning.IndexVersioningError, match="already exists"):
        versioning.promote_index(
            colliding,
            pointer_path=pointer,
            versions_dir=versions,
            version_id="v1",
            project_root=tmp_path,
            expected_dimension=2,
            embedding_model="test-model",
        )
    assert pointer.read_bytes() == pointer_after
    assert _snapshot_dir(baseline) == baseline_before

    with pytest.raises(Exception):
        versioning.promote_index(
            tmp_path / "does-not-exist",
            pointer_path=pointer,
            versions_dir=versions,
            version_id="v3",
            project_root=tmp_path,
        )
    assert pointer.read_bytes() == pointer_after


def test_index_versioning_cli_status_list_validate_and_rollback(tmp_path, capsys):
    pointer, versions, baseline = _sync_paths(tmp_path)
    archive = _make_archive(tmp_path / "articles.zip", {"A": "Alpha line."})
    v1 = tmp_path / "staged-a" / "v1"
    v2 = tmp_path / "staged-b" / "v2"
    _make_versioned_index(v1, archive, {"A": "Alpha line."}, version_id="v1")
    _make_versioned_index(v2, archive, {"A": "Alpha line."}, version_id="v2")
    versioning.promote_index(
        v1,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="v1",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
    )
    versioning.promote_index(
        v2,
        pointer_path=pointer,
        versions_dir=versions,
        version_id="v2",
        project_root=tmp_path,
        expected_dimension=2,
        embedding_model="test-model",
    )

    assert versioning.main(
        [
            "status",
            "--pointer",
            str(pointer),
            "--versions-dir",
            str(versions),
            "--configured-path",
            str(baseline),
            "--json",
        ]
    ) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["resolved"]["version_id"] == "v2"
    assert status["pointer"]["previous_versions"] == ["v1"]

    assert versioning.main(
        [
            "list",
            "--pointer",
            str(pointer),
            "--versions-dir",
            str(versions),
            "--json",
        ]
    ) == 0
    versions_payload = json.loads(capsys.readouterr().out)
    assert {item["version_id"] for item in versions_payload} == {"v1", "v2"}
    assert next(item for item in versions_payload if item["version_id"] == "v2")["active"]

    assert versioning.main(
        [
            "validate",
            "--index",
            str(versions / "v1"),
            "--expected-dimension",
            "2",
            "--embedding-model",
            "test-model",
            "--require-manifest",
            "--json",
        ]
    ) == 0
    validation = json.loads(capsys.readouterr().out)
    assert validation["ok"] is True

    assert versioning.main(
        [
            "rollback",
            "--pointer",
            str(pointer),
            "--versions-dir",
            str(versions),
            "--json",
        ]
    ) == 0
    rollback_payload = json.loads(capsys.readouterr().out)
    assert rollback_payload["active"]["version_id"] == "v1"
    assert versioning.read_pointer(pointer, tmp_path)["active"]["version_id"] == "v1"
