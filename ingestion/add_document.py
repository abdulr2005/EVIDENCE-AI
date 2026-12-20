"""Add a single document to the active RAG corpus without rebuilding it.

This pipeline treats the active index as the source of truth. It extracts one
PDF (or accepts a normalized article record), chunks it with the existing
chunker, reuses every existing embedding for unchanged chunks, embeds only the
new document's chunks, writes a staged version, validates it, and optionally
promotes it through the pointer-based version manager. The configured baseline
(``artifacts/faiss_qwen_5000``) is never modified.

Data-integrity rules enforced here:

- A one-document upload is never interpreted as the complete corpus: all other
  documents are carried over with their original vectors.
- Existing chunks are not re-embedded; their vectors are reconstructed from
  the active FAISS index.
- Missing DOI/authors/year are never fabricated. Only values actually present
  in the supplied metadata or PDF text are stored.
- Page attribution is kept per generated chunk when it can be established.
- A failed extraction, embedding, validation, or promotion leaves the active
  pointer untouched: staged output is written next to, not over, live data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from ingestion import chunker
from ingestion import index_versioning as versioning
from ingestion import sync_corpus
from retrieval import embeddings as embedding_module
from retrieval.vector_store import load_vector_store, normalize_embeddings, save_vector_store


class DocumentIngestionError(ValueError):
    """Raised when a document cannot be added to the corpus safely."""


_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE)

_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[\.\)]?\s+)?"
    r"(abstract|introduction|background|related work|literature review|"
    r"methods?|methodology|materials and methods|experimental (?:setup|design|section|"
    r"procedure)|study design|participants|results?|findings?|discussion|conclusions?|"
    r"limitations?|future work|references|bibliography|acknowledge?ments?|appendix)"
    r"\s*:?\s*$",
    re.IGNORECASE,
)

_SKIP_SECTIONS = {"references", "bibliography", "acknowledgements", "acknowledgments", "appendix"}
_CANONICAL_SECTION = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Background",
    "related work": "Related Work",
    "literature review": "Related Work",
    "method": "Methods",
    "methods": "Methods",
    "methodology": "Methods",
    "materials and methods": "Methods",
    "experimental setup": "Methods",
    "experimental design": "Methods",
    "study design": "Methods",
    "participants": "Methods",
    "result": "Results",
    "results": "Results",
    "finding": "Results",
    "findings": "Results",
    "discussion": "Discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "limitation": "Limitations",
    "limitations": "Limitations",
    "future work": "Future Work",
}


def validate_document_id(doc_id: Any) -> str:
    value = str(doc_id or "").strip()
    if not value or not _DOC_ID_RE.match(value):
        raise DocumentIngestionError(
            "Document IDs must be 1-128 characters using letters, digits, '.', '_', ':' or '-'."
        )
    return value


def file_sha256(path: Any) -> str:
    hasher = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _pdf_metadata_title(pdf_path: Path) -> str | None:
    """Return a PDF metadata title only when it is meaningful."""
    try:
        import pymupdf

        with pymupdf.open(pdf_path) as document:
            metadata = document.metadata or {}
            title = str(metadata.get("title") or "").strip()
    except Exception:
        return None
    if not title or len(title) < 8:
        return None
    lowered = title.casefold()
    if lowered in {"untitled", "microsoft word", "article template"}:
        return None
    if lowered.endswith((".doc", ".docx", ".tex", ".pdf")):
        return None
    return title


def _find_doi(text: str) -> str | None:
    match = _DOI_RE.search(str(text or ""))
    if not match:
        return None
    doi = match.group(0).rstrip(".,;)")
    return doi or None


def _split_sentences(text: str) -> list[str]:
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\s{2,}", cleaned)
    return [part.strip() for part in parts if part.strip()]


def pdf_to_article(
    pdf_path: Any,
    *,
    doc_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Convert one PDF into the normalized article structure the corpus uses.

    No DOI, author, or year is invented: DOI is only read from the first-page
    text when literally present, the title falls back to PDF metadata and then
    the file name, and authors/publication year stay absent when unknown.
    """
    from ingestion.pdf_loader import extract_pdf

    path = Path(pdf_path)
    if not path.exists():
        raise DocumentIngestionError(f"PDF file not found: {path}")
    extraction = extract_pdf(path)
    pages = [
        page
        for page in (extraction.get("pages") or [])
        if isinstance(page, dict) and str(page.get("text") or "").strip()
    ]
    if not pages:
        raise DocumentIngestionError(
            "No extractable text was found in this PDF; the document was not added."
        )

    digest = file_sha256(path)
    resolved_doc_id = validate_document_id(doc_id or f"pdf-{digest[:16]}")
    resolved_title = (
        str(title).strip()
        if isinstance(title, str) and title.strip()
        else (_pdf_metadata_title(path) or path.stem.replace("_", " ").strip() or path.name)
    )
    doi = _find_doi(str(pages[0].get("text") or ""))
    body_text: list[dict[str, Any]] = []
    abstract_units: list[str] = []
    current_section = "Body text"
    for page in pages:
        page_number = int(page.get("page_number") or 0)
        page_text = str(page.get("text") or "")
        if not page_text.strip():
            continue
        offset = 0
        for line in page_text.splitlines():
            raw_line = line.strip()
            if not raw_line:
                offset += len(line) + 1
                continue
            heading = _HEADING_RE.match(raw_line)
            if heading:
                key = " ".join(heading.group(1).casefold().split())
                current_section = _CANONICAL_SECTION.get(key, raw_line.title())
                offset += len(line) + 1
                continue
            if current_section.casefold() in _SKIP_SECTIONS:
                offset += len(line) + 1
                continue
            for sentence in _split_sentences(raw_line):
                body_text.append(
                    {
                        "sentence": sentence,
                        "section": current_section,
                        "section_title": current_section,
                        "parent_sections": [],
                        "start_offset": offset,
                        "end_offset": offset + len(sentence),
                        "page_number": page_number,
                        "source_type": "body_text",
                    }
                )
                if current_section == "Abstract":
                    abstract_units.append(sentence)
            offset += len(line) + 1

    if not body_text:
        raise DocumentIngestionError(
            "The extracted text did not contain usable body content; the document was not added."
        )

    return {
        "doc_id": resolved_doc_id,
        "title": resolved_title,
        "publication_year": None,
        "authors": [],
        "subject_areas": [],
        "keywords": [],
        "doi": doi,
        "abstract": " ".join(abstract_units),
        "body_text": body_text,
        "references": [],
        "source": {
            "kind": "pdf",
            "file_name": path.name,
            "sha256": digest,
            "page_count": int(extraction.get("page_count") or len(pages)),
            "extraction_backend": (extraction.get("extraction") or {}).get("backend"),
        },
        # Private extraction detail used to attach page provenance to chunks;
        # removed before anything is written to disk.
        "_extracted_pages": pages,
    }


def _normalize_for_page_lookup(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _attach_page_attribution(chunks: list[dict[str, Any]], article: dict[str, Any], pages: list[dict]) -> None:
    """Attach page_start/page_end when the chunk text can be located in pages.

    Page attribution is only set when it can be established; nothing is guessed.
    """
    page_norms = [
        (int(page.get("page_number") or 0), _normalize_for_page_lookup(page.get("text")))
        for page in pages
    ]
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        if not text:
            continue
        start_probe = _normalize_for_page_lookup(text[:64])
        end_probe = _normalize_for_page_lookup(text[-64:])
        start_page = next(
            (number for number, norm in page_norms if start_probe and start_probe in norm),
            None,
        )
        end_page = next(
            (number for number, norm in reversed(page_norms) if end_probe and end_probe in norm),
            None,
        )
        if start_page is not None:
            chunk["page_number"] = start_page
            chunk["page_start"] = start_page
            chunk["page_end"] = end_page if end_page is not None else start_page


def normalized_article_to_chunks(
    article: dict[str, Any],
    *,
    tokenizer: Any,
    chunk_size: int = 200,
    overlap: int = 40,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chunk a normalized article record with the shared corpus chunker."""
    if not isinstance(article, dict):
        raise DocumentIngestionError("Article record must be a mapping.")
    doc_id = validate_document_id(article.get("doc_id"))
    normalized = dict(article)
    normalized["doc_id"] = doc_id
    normalized.setdefault("source", {})
    sections = chunker.group_by_section(normalized)
    chunks = chunker.create_chunks(
        normalized, sections, tokenizer, chunk_size=chunk_size, overlap=overlap
    )
    if not isinstance(chunks, list) or not chunks:
        raise DocumentIngestionError(
            f"The chunker produced no chunks for document {doc_id}."
        )
    seen: set[str] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise DocumentIngestionError("Chunker produced an invalid chunk record.")
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id or chunk_id in seen:
            raise DocumentIngestionError(f"Chunker produced a duplicate or empty chunk_id: {chunk_id!r}")
        seen.add(chunk_id)
        if not str(chunk.get("text") or "").strip():
            raise DocumentIngestionError(f"Chunker produced an empty chunk text for {chunk_id}.")
    return normalized, chunks


def _load_active_store(active_path: Path) -> tuple[Any, list[dict[str, Any]]]:
    if not all((active_path / name).is_file() for name in versioning.REQUIRED_INDEX_FILES):
        raise DocumentIngestionError(
            f"Active index is incomplete or missing at {active_path}; refusing to update."
        )
    index, chunks = load_vector_store(str(active_path))
    return index, [chunk for chunk in chunks if isinstance(chunk, dict)]


def _doc_fingerprints_for_output(
    output_chunks: list[dict[str, Any]],
    existing_manifest: dict[str, Any] | None,
) -> dict[str, str]:
    existing = {}
    if isinstance(existing_manifest, dict):
        mapping = existing_manifest.get("doc_fingerprints")
        if isinstance(mapping, dict):
            existing = {
                str(doc_id): str(fingerprint)
                for doc_id, fingerprint in mapping.items()
                if isinstance(fingerprint, str)
            }
    grouped = sync_corpus._existing_chunks_by_doc(output_chunks)
    fingerprints: dict[str, str] = {}
    for doc_id, doc_chunks in grouped.items():
        fingerprints[doc_id] = existing.get(doc_id) or sync_corpus._doc_chunks_fingerprint(doc_chunks)
    return fingerprints


def add_document_to_corpus(
    source: Any,
    *,
    doc_id: str | None = None,
    title: str | None = None,
    article: dict[str, Any] | None = None,
    active_dir: Any = None,
    pointer_path: Any = None,
    versions_dir: Any = None,
    version_id: str | None = None,
    promote: bool = False,
    dry_run: bool = False,
    tokenizer: Any = None,
    client: Any = None,
    embed_fn: Callable[[Any, list[str]], Any] | None = None,
    batch_size: int = 32,
    retry_attempts: int = 5,
    retry_sleep: Callable[[float], Any] = time.sleep,
    embedding_model: str | None = None,
    embedding_dimension: int | None = None,
    project_root: Any = None,
    checkpoint_dir: Any = None,
    keep_checkpoint: bool = False,
    allow_replace: bool = True,
) -> dict[str, Any]:
    """Add one PDF or normalized article to the active corpus.

    The configured active index is read only. A new staged version is written,
    validated, and optionally promoted; existing documents keep their vectors.
    """
    root = Path(project_root) if project_root is not None else versioning.PROJECT_ROOT
    pointer = versioning.resolve_pointer_path(pointer_path, root)
    versions_root = versioning.resolve_versions_dir(
        versions_dir, pointer_path=pointer, project_root=root
    )
    versioning.ensure_not_protected(pointer, "write the index pointer", root)
    versioning.ensure_not_protected(versions_root, "stage an index version", root)

    if active_dir is not None:
        active_path = versioning.resolve_path(active_dir, root)
    else:
        active_path = versioning.resolve_active_index_path(
            pointer_path=pointer, project_root=root
        )
    model_name = str(embedding_model or embedding_module.MODEL_NAME)
    dimension = int(embedding_dimension or embedding_module.EMBEDDING_DIMENSION)
    if dimension <= 0:
        raise DocumentIngestionError("embedding_dimension must be positive.")
    if int(batch_size) <= 0:
        raise DocumentIngestionError("batch_size must be a positive integer.")
    batch_size = int(batch_size)

    if article is not None:
        resolved_article = dict(article)
        if doc_id:
            resolved_article["doc_id"] = doc_id
        if title:
            resolved_article["title"] = title
    else:
        resolved_article = pdf_to_article(source, doc_id=doc_id, title=title)

    if dry_run:
        generated = None
        if tokenizer is None:
            try:
                tokenizer = chunker.load_tokenizer()
            except Exception as exc:
                raise DocumentIngestionError(
                    f"Failed to load the chunking tokenizer required for ingestion: {exc}"
                ) from exc
        _, generated = normalized_article_to_chunks(resolved_article, tokenizer=tokenizer)
        return {
            "changed": False,
            "dry_run": True,
            "promoted": False,
            "version_id": None,
            "staged_dir": None,
            "active_index_dir": str(active_path),
            "embedded_chunks": 0,
            "reused_chunks": 0,
            "added_document": {
                "doc_id": resolved_article.get("doc_id"),
                "title": resolved_article.get("title"),
                "chunk_count": len(generated),
                "source": resolved_article.get("source"),
            },
            "plan": {"chunk_count": len(generated)},
        }

    if tokenizer is None:
        try:
            tokenizer = chunker.load_tokenizer()
        except Exception as exc:
            raise DocumentIngestionError(
                f"Failed to load the chunking tokenizer required for ingestion: {exc}"
            ) from exc

    existing_index, existing_chunks = _load_active_store(active_path)
    if existing_index is not None and int(existing_index.d) != dimension:
        raise DocumentIngestionError(
            f"Active index dimension ({int(existing_index.d)}) does not match "
            f"embedding dimension ({dimension})."
        )

    resolved_article, generated_chunks = normalized_article_to_chunks(
        resolved_article, tokenizer=tokenizer
    )
    added_doc_id = str(resolved_article["doc_id"])
    extracted_pages = resolved_article.pop("_extracted_pages", None)
    if extracted_pages:
        _attach_page_attribution(generated_chunks, resolved_article, extracted_pages)

    existing_doc_ids = {
        str(chunk.get("doc_id") or "") for chunk in existing_chunks if chunk.get("doc_id")
    }
    if added_doc_id in existing_doc_ids and not allow_replace:
        raise DocumentIngestionError(
            f"Document {added_doc_id} already exists in the active index and allow_replace is disabled."
        )

    existing_position_by_id: dict[str, int] = {}
    existing_chunk_by_id: dict[str, dict[str, Any]] = {}
    for position, chunk in enumerate(existing_chunks):
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if chunk_id and chunk_id not in existing_position_by_id:
            existing_position_by_id[chunk_id] = position
            existing_chunk_by_id[chunk_id] = chunk

    output_chunks: list[dict[str, Any]] = []
    vector_sources: list[tuple[str, Any]] = []
    used_existing_positions: set[int] = set()
    reused_chunk_count = 0

    # Carry over every other document with its original vector.
    for position, chunk in enumerate(existing_chunks):
        if str(chunk.get("doc_id") or "") == added_doc_id:
            continue
        output_chunks.append(chunk)
        vector_sources.append(("existing", position))
        used_existing_positions.add(position)
        reused_chunk_count += 1

    new_chunks: list[dict[str, Any]] = []
    new_chunk_ids: set[str] = set()
    for chunk in generated_chunks:
        chunk = dict(chunk)
        chunk_id = str(chunk.get("chunk_id")).strip()
        text = str(chunk.get("text") or "")
        old_position = existing_position_by_id.get(chunk_id)
        old_chunk = existing_chunk_by_id.get(chunk_id)
        if (
            old_chunk is not None
            and old_position is not None
            and old_position not in used_existing_positions
            and str(old_chunk.get("text") or "") == text
        ):
            output_chunks.append(chunk)
            vector_sources.append(("existing", old_position))
            used_existing_positions.add(old_position)
            reused_chunk_count += 1
        else:
            if chunk_id in new_chunk_ids:
                raise DocumentIngestionError(f"Duplicate generated chunk_id: {chunk_id}")
            output_chunks.append(chunk)
            vector_sources.append(("new", chunk_id))
            new_chunks.append(chunk)
            new_chunk_ids.add(chunk_id)

    if not output_chunks:
        raise DocumentIngestionError("No chunks would remain; refusing to stage an empty index.")
    output_doc_ids = sorted(
        {
            str(chunk.get("doc_id") or "").strip()
            for chunk in output_chunks
            if str(chunk.get("doc_id") or "").strip()
        }
    )

    resolved_version_id = versioning.validate_version_id(
        version_id or versioning.generate_version_id()
    )
    staged_path = versioning.staging_dir(versions_root, resolved_version_id)
    versioning.ensure_not_protected(staged_path, "stage an index version", root)
    if staged_path.exists():
        if staged_path.resolve(strict=False).parent.name != ".staging":
            raise versioning.IndexVersioningError(
                f"Refusing to replace unexpected staging path: {staged_path}"
            )
        shutil.rmtree(staged_path)

    # Embed only the new document's chunks, resuming checkpoints when present.
    embed_callable = embed_fn or sync_corpus._default_embed_fn
    cache_key = sync_corpus._checkpoint_key(
        new_chunks, embedding_model=model_name, embedding_dimension=dimension
    )
    checkpoint_metadata = {
        "provider": "openrouter",
        "model": model_name,
        "dimension": dimension,
        "cache_key": cache_key,
    }
    if checkpoint_dir is not None:
        auto_checkpoint = False
        checkpoint_path = versioning.resolve_path(checkpoint_dir, root)
    else:
        auto_checkpoint = True
        checkpoint_path = versions_root / ".checkpoints" / cache_key
    versioning.ensure_not_protected(checkpoint_path, "write ingestion checkpoints", root)

    cached_vectors: dict[str, tuple[str, Any]] = {}
    if new_chunks:
        cached_vectors, _ = sync_corpus._load_embedding_checkpoint(
            checkpoint_path, checkpoint_metadata
        )
    vector_by_chunk_id: dict[str, Any] = {}
    pending_chunks: list[dict[str, Any]] = []
    for chunk in new_chunks:
        chunk_id = str(chunk.get("chunk_id"))
        text_hash = sync_corpus._sha256_text(str(chunk.get("text") or ""))
        cached = cached_vectors.get(chunk_id)
        if cached is not None and cached[0] == text_hash:
            vector_by_chunk_id[chunk_id] = cached[1]
        else:
            pending_chunks.append(chunk)

    if pending_chunks:
        if client is None and embed_fn is None:
            client = embedding_module.initialize_embedding_client()
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        sync_corpus._write_checkpoint_metadata(checkpoint_path, checkpoint_metadata)
        next_batch = 0
        for batch in [
            pending_chunks[index : index + batch_size]
            for index in range(0, len(pending_chunks), batch_size)
        ]:
            batch_records = [
                {
                    "chunk_id": str(chunk.get("chunk_id")),
                    "text_sha256": sync_corpus._sha256_text(str(chunk.get("text") or "")),
                }
                for chunk in batch
            ]
            texts = [str(chunk.get("text") or "") for chunk in batch]
            vectors = sync_corpus._embed_with_retries(
                embed_callable,
                client,
                texts,
                embedding_dimension=dimension,
                attempts=int(retry_attempts),
                sleep=retry_sleep,
            )
            sync_corpus._save_embedding_batch(checkpoint_path, next_batch, batch_records, vectors)
            for record, vector in zip(batch_records, vectors):
                vector_by_chunk_id[record["chunk_id"]] = vector
            next_batch += 1

    import faiss
    import numpy as np

    index = faiss.IndexFlatIP(dimension)
    assemble_batch: list[Any] = []
    assemble_limit = max(batch_size, 256)
    for position, (kind, reference) in enumerate(vector_sources):
        if kind == "existing":
            vector = np.asarray(
                existing_index.reconstruct(int(reference)), dtype=np.float32
            ).reshape(-1)
        else:
            chunk_id = str(reference)
            if chunk_id not in vector_by_chunk_id:
                raise DocumentIngestionError(f"Missing embedding for new chunk: {chunk_id}")
            vector = np.asarray(vector_by_chunk_id[chunk_id], dtype=np.float32).reshape(-1)
        if vector.shape[0] != dimension:
            raise DocumentIngestionError(
                f"Vector {position} has dimension {vector.shape[0]}, expected {dimension}."
            )
        assemble_batch.append(vector)
        if len(assemble_batch) >= assemble_limit:
            index.add(normalize_embeddings(np.stack(assemble_batch)))
            assemble_batch.clear()
    if assemble_batch:
        index.add(normalize_embeddings(np.stack(assemble_batch)))
    if int(index.ntotal) != len(output_chunks):
        raise DocumentIngestionError(
            f"Assembled index vector count ({int(index.ntotal)}) does not match "
            f"output chunk count ({len(output_chunks)})."
        )

    save_vector_store(index, output_chunks, staged_path)

    try:
        existing_manifest = versioning.read_manifest(active_path)
    except Exception:
        existing_manifest = None
    doc_fingerprints = _doc_fingerprints_for_output(output_chunks, existing_manifest)
    corpus_fingerprint = sync_corpus._sha256_json(
        [[doc_id, doc_fingerprints[doc_id]] for doc_id in sorted(doc_fingerprints)]
    )
    manifest = {
        "schema_version": 1,
        "version_id": resolved_version_id,
        "created_at": versioning.utc_now_iso(),
        "kind": "document_add",
        "embedding": {
            "provider": "openrouter",
            "model": model_name,
            "dimension": dimension,
        },
        "counts": {
            "documents": len(output_doc_ids),
            "chunks": len(output_chunks),
            "vectors": int(index.ntotal),
        },
        "ingestion_stats": {
            "reused_chunks": int(reused_chunk_count),
            "new_chunks": len(new_chunks),
            "embedded_this_run": len(pending_chunks),
            "cached_checkpoint_chunks": len(new_chunks) - len(pending_chunks),
            "replaced_existing_document": added_doc_id in existing_doc_ids,
        },
        "corpus_fingerprint": corpus_fingerprint,
        "doc_fingerprints": doc_fingerprints,
        "added_document": {
            "doc_id": added_doc_id,
            "title": resolved_article.get("title"),
            "doi": resolved_article.get("doi"),
            "source": resolved_article.get("source") or {},
            "chunk_count": len(generated_chunks),
        },
        "based_on": {
            "index_dir": str(active_path),
            "document_count": len(existing_doc_ids),
            "chunk_count": len(existing_chunks),
        },
    }
    versioning.write_manifest(staged_path, manifest, project_root=root)
    validation = versioning.validate_index_version(
        staged_path,
        expected_dimension=dimension,
        embedding_model=model_name,
        require_manifest=True,
    )
    if not validation["ok"]:
        raise versioning.IndexValidationError(
            "Staged document ingestion failed validation: " + "; ".join(validation["errors"]),
            validation,
        )

    if promote:
        promotion = versioning.promote_index(
            staged_path,
            pointer_path=pointer,
            versions_dir=versions_root,
            version_id=resolved_version_id,
            project_root=root,
            expected_dimension=dimension,
            embedding_model=model_name,
            require_manifest=True,
            baseline_index_path=active_path,
        )
        final_index_dir = promotion["index_dir"]
        active_index_dir = promotion["index_dir"]
    else:
        promotion = None
        final_index_dir = str(staged_path)
        active_index_dir = str(active_path)

    if auto_checkpoint and not keep_checkpoint:
        versioning.ensure_not_protected(checkpoint_path, "clean ingestion checkpoints", root)
        if checkpoint_path.resolve(strict=False) != versions_root.resolve(strict=False):
            try:
                shutil.rmtree(checkpoint_path, ignore_errors=True)
                if (
                    checkpoint_path.parent.name == ".checkpoints"
                    and checkpoint_path.parent.is_dir()
                    and not any(checkpoint_path.parent.iterdir())
                ):
                    checkpoint_path.parent.rmdir()
            except OSError:
                pass
    if promote:
        staging_parent = versions_root / ".staging"
        try:
            if staging_parent.is_dir() and not any(staging_parent.iterdir()):
                staging_parent.rmdir()
        except OSError:
            pass

    return {
        "changed": True,
        "dry_run": False,
        "promoted": bool(promote),
        "version_id": resolved_version_id,
        "staged_dir": final_index_dir,
        "active_index_dir": active_index_dir,
        "embedded_chunks": len(pending_chunks),
        "new_chunks": len(new_chunks),
        "reused_chunks": int(reused_chunk_count),
        "total_chunks": len(output_chunks),
        "total_documents": len(output_doc_ids),
        "added_document": manifest["added_document"],
        "plan": {
            "document_count_before": len(existing_doc_ids),
            "document_count_after": len(output_doc_ids),
            "chunk_count_before": len(existing_chunks),
            "chunk_count_after": len(output_chunks),
        },
        "validation": validation,
        "promotion": promotion,
    }


def _parse_args(argv: Iterable[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add one PDF or normalized article to the active FAISS corpus."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", help="Path to a PDF research paper.")
    source.add_argument("--article-json", help="Path to a normalized article JSON record.")
    parser.add_argument("--doc-id", default=None, help="Explicit stable document ID.")
    parser.add_argument("--title", default=None, help="Explicit document title.")
    parser.add_argument("--active-index", default=None, help="Active index directory override.")
    parser.add_argument("--pointer", default=None, help="Path to active_index.json.")
    parser.add_argument("--versions-dir", default=None, help="Directory for versioned indexes.")
    parser.add_argument("--version-id", default=None, help="Explicit version ID for staging.")
    parser.add_argument("--promote", action="store_true", help="Promote after validation.")
    parser.add_argument("--dry-run", action="store_true", help="Report chunks without writes.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--keep-checkpoint", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print a JSON summary.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.article_json:
            article = json.loads(Path(args.article_json).read_text(encoding="utf-8"))
            summary = add_document_to_corpus(
                None,
                article=article,
                doc_id=args.doc_id,
                title=args.title,
                active_dir=args.active_index,
                pointer_path=args.pointer,
                versions_dir=args.versions_dir,
                version_id=args.version_id,
                promote=args.promote,
                dry_run=args.dry_run,
                batch_size=args.batch_size,
                checkpoint_dir=args.checkpoint_dir,
                keep_checkpoint=args.keep_checkpoint,
            )
        else:
            summary = add_document_to_corpus(
                args.pdf,
                doc_id=args.doc_id,
                title=args.title,
                active_dir=args.active_index,
                pointer_path=args.pointer,
                versions_dir=args.versions_dir,
                version_id=args.version_id,
                promote=args.promote,
                dry_run=args.dry_run,
                batch_size=args.batch_size,
                checkpoint_dir=args.checkpoint_dir,
                keep_checkpoint=args.keep_checkpoint,
            )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        if summary.get("dry_run"):
            print(
                f"Dry run: document {summary['added_document']['doc_id']} would add "
                f"{summary['added_document']['chunk_count']} chunks. No files written."
            )
        else:
            plan = summary.get("plan") or {}
            print(f"Added document: {summary['added_document']['doc_id']}")
            print(
                f"Documents: {plan.get('document_count_before')} -> "
                f"{plan.get('document_count_after')} · "
                f"Chunks: {plan.get('chunk_count_before')} -> {plan.get('chunk_count_after')}"
            )
            print(
                f"Embedded {summary['embedded_chunks']} new chunks; reused "
                f"{summary['reused_chunks']} existing chunks."
            )
            if summary.get("promoted"):
                print(f"Promoted and activated version: {summary['version_id']}")
            else:
                print(f"Staged (not promoted) version: {summary['version_id']}")
            print(f"Index directory: {summary['staged_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
