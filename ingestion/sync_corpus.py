"""Incremental, resumable corpus sync into staged FAISS index versions.

The sync compares the JSON article archive with the active index, reuses
embeddings for unchanged chunks, embeds only new or changed chunks with
resumable checkpoints, writes a staged index, validates it, and optionally
promotes it through the pointer-based version manager. The previously active
index (including the original baseline) is never modified or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable
from zipfile import ZipFile

from ingestion import chunker
from ingestion import index_versioning as versioning
from ingestion.article_loader import load_article_from_zip
from retrieval import embeddings as embedding_module
from retrieval.vector_store import load_vector_store, normalize_embeddings, save_vector_store


_CHUNK_COMPARE_FIELDS = (
    "chunk_id",
    "doc_id",
    "title",
    "doi",
    "publication_year",
    "subject_areas",
    "section",
    "text",
    "source_type",
    "chunk_index",
    "token_count",
)


def _utc_now_iso() -> str:
    return versioning.utc_now_iso()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _chunk_signature(chunk: dict[str, Any]) -> str:
    return _sha256_json([chunk.get(field) for field in _CHUNK_COMPARE_FIELDS])


def _doc_chunks_fingerprint(chunks: Iterable[dict[str, Any]]) -> str:
    signatures = sorted(
        _chunk_signature(chunk)
        for chunk in chunks
        if isinstance(chunk, dict)
    )
    return _sha256_json(["chunks", signatures])


def list_archive_members(archive_path: Any) -> list[str]:
    path = Path(archive_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {path}")
    with ZipFile(path, "r") as archive:
        return sorted(
            name
            for name in archive.namelist()
            if name.startswith("json/") and name.endswith(".json")
        )


def scan_archive(
    archive_path: Any,
    *,
    doc_ids: Iterable[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """List selected archive documents and hash their raw JSON contents."""
    path = Path(archive_path)
    if limit is not None:
        limit = int(limit)
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
    requested: set[str] | None = None
    if doc_ids is not None:
        requested = {str(value).strip() for value in doc_ids if str(value).strip()}
        if not requested:
            raise ValueError("doc_ids must contain at least one document ID.")
    with ZipFile(path, "r") as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if name.startswith("json/") and name.endswith(".json")
        )
        member_by_doc: dict[str, str] = {}
        for member in members:
            doc_id = Path(member).stem
            if doc_id in member_by_doc:
                raise ValueError(f"Duplicate document ID in archive: {doc_id}")
            member_by_doc[doc_id] = member
        if requested is not None:
            missing = sorted(requested - set(member_by_doc))
            if missing:
                raise ValueError(
                    "Requested document IDs not found in archive: " + ", ".join(missing)
                )
            selected_ids = sorted(requested)
        else:
            selected_ids = sorted(member_by_doc)
        if limit is not None:
            selected_ids = selected_ids[:limit]
        subset = requested is not None or limit is not None
        documents: list[dict[str, Any]] = []
        fingerprints: dict[str, str] = {}
        for doc_id in selected_ids:
            member = member_by_doc[doc_id]
            hasher = hashlib.sha256()
            size = 0
            with archive.open(member) as handle:
                while True:
                    block = handle.read(1024 * 1024)
                    if not block:
                        break
                    hasher.update(block)
                    size += len(block)
            fingerprint = hasher.hexdigest()
            documents.append(
                {
                    "doc_id": doc_id,
                    "member": member,
                    "fingerprint": fingerprint,
                    "size": size,
                }
            )
            fingerprints[doc_id] = fingerprint
    return {
        "archive_path": str(path),
        "total_document_count": len(members),
        "selected_document_count": len(selected_ids),
        "subset": subset,
        "documents": documents,
        "doc_ids": selected_ids,
        "fingerprints": fingerprints,
    }


def _active_index_exists(active_dir: Path | None) -> bool:
    if active_dir is None:
        return False
    path = Path(active_dir)
    if not path.exists():
        return False
    if not path.is_dir():
        raise ValueError(f"Active index path is not a directory: {path}")
    missing = [
        name
        for name in versioning.REQUIRED_INDEX_FILES
        if not (path / name).is_file()
    ]
    if missing:
        raise ValueError(
            f"Active index directory is incomplete ({path}); missing: "
            + ", ".join(missing)
        )
    return True


def _manifest_fingerprints(active_dir: Path | None) -> dict[str, str] | None:
    if active_dir is None:
        return None
    try:
        manifest = versioning.read_manifest(active_dir)
    except Exception:
        return None
    if not isinstance(manifest, dict):
        return None
    mapping = manifest.get("doc_fingerprints")
    if not isinstance(mapping, dict) or not mapping:
        return None
    normalized = {}
    for doc_id, fingerprint in mapping.items():
        if not str(doc_id).strip() or not isinstance(fingerprint, str):
            return None
        normalized[str(doc_id)] = fingerprint
    return normalized


def _read_chunks_light(active_dir: Path | None) -> list[dict[str, Any]]:
    if not _active_index_exists(active_dir):
        return []
    chunks_path = Path(active_dir) / "chunks.json"
    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"chunks.json in {active_dir} must contain a JSON list.")
    return [chunk for chunk in payload if isinstance(chunk, dict)]


def _existing_chunks_by_doc(
    chunks: Iterable[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or "").strip()
        if doc_id:
            grouped.setdefault(doc_id, []).append(chunk)
    return grouped


def _chunks_match(existing: list[dict[str, Any]], generated: list[dict[str, Any]]) -> bool:
    if len(existing) != len(generated):
        return False
    existing_map = {
        str(chunk.get("chunk_id") or ""): _chunk_signature(chunk)
        for chunk in existing
    }
    generated_map = {
        str(chunk.get("chunk_id") or ""): _chunk_signature(chunk)
        for chunk in generated
    }
    if len(existing_map) != len(existing) or len(generated_map) != len(generated):
        return False
    return existing_map == generated_map


def _generate_article_chunks(
    archive_path: Path,
    doc_id: str,
    member: str | None,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    article = load_article_from_zip(archive_path, doc_id)
    if not isinstance(article, dict):
        raise ValueError(f"Article loader returned no article for {doc_id}.")
    article = dict(article)
    article["source"] = {
        "archive_member": member or f"json/{doc_id}.json",
    }
    sections = chunker.group_by_section(article)
    chunks = chunker.create_chunks(article, sections, tokenizer)
    if not isinstance(chunks, list):
        raise ValueError(f"Chunker returned no chunk list for {doc_id}.")
    return chunks


def plan_corpus_sync(
    archive_path: Any,
    active_dir: Any = None,
    *,
    doc_ids: Iterable[str] | None = None,
    limit: int | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Classify archive documents as added, updated, unchanged, or removed.

    When the active index has a sync manifest with document fingerprints, the
    plan is computed without chunking unchanged articles. For legacy indexes
    without fingerprints, chunk-level comparison is used when a tokenizer is
    supplied; otherwise document-level pessimistic planning is returned (the
    build still reuses unchanged chunk embeddings safely).
    """
    archive = Path(archive_path)
    scan = scan_archive(archive, doc_ids=doc_ids, limit=limit)
    active_path = Path(active_dir) if active_dir is not None else None
    has_active = _active_index_exists(active_path)
    selected_ids = list(scan["doc_ids"])
    selected_set = set(selected_ids)

    added_docs: list[str] = []
    updated_docs: list[str] = []
    unchanged_docs: list[str] = []
    removed_docs: list[str] = []
    planning_mode = "bootstrap"

    manifest_fingerprints = _manifest_fingerprints(active_path) if has_active else None
    if has_active and manifest_fingerprints:
        planning_mode = "manifest_fingerprints"
        existing_ids = set(manifest_fingerprints)
        for doc_id in selected_ids:
            if doc_id not in existing_ids:
                added_docs.append(doc_id)
            elif manifest_fingerprints.get(doc_id) == scan["fingerprints"][doc_id]:
                unchanged_docs.append(doc_id)
            else:
                updated_docs.append(doc_id)
        if not scan["subset"]:
            removed_docs = sorted(existing_ids - selected_set)
    elif has_active:
        existing_chunks_list = _read_chunks_light(active_path)
        grouped_existing = _existing_chunks_by_doc(existing_chunks_list)
        existing_ids = set(grouped_existing)
        if tokenizer is None:
            planning_mode = "legacy_doc_level"
            for doc_id in selected_ids:
                if doc_id not in existing_ids:
                    added_docs.append(doc_id)
                else:
                    updated_docs.append(doc_id)
        else:
            planning_mode = "legacy_chunk_level"
            members = {doc["doc_id"]: doc["member"] for doc in scan["documents"]}
            for doc_id in selected_ids:
                if doc_id not in existing_ids:
                    added_docs.append(doc_id)
                    continue
                generated = _generate_article_chunks(
                    archive, doc_id, members.get(doc_id), tokenizer
                )
                if _chunks_match(grouped_existing.get(doc_id, []), generated):
                    unchanged_docs.append(doc_id)
                else:
                    updated_docs.append(doc_id)
        if not scan["subset"]:
            removed_docs = sorted(existing_ids - selected_set)
    else:
        planning_mode = "bootstrap"
        added_docs = list(selected_ids)

    changed = bool(added_docs or updated_docs or removed_docs)
    return {
        "archive_path": str(archive),
        "active_index_dir": str(active_path) if active_path is not None else None,
        "subset": scan["subset"],
        "planning_mode": planning_mode,
        "added_docs": added_docs,
        "updated_docs": updated_docs,
        "removed_docs": removed_docs,
        "unchanged_docs": unchanged_docs,
        "changed": changed,
        "counts": {
            "added": len(added_docs),
            "updated": len(updated_docs),
            "removed": len(removed_docs),
            "unchanged": len(unchanged_docs),
            "selected": len(selected_ids),
        },
        "_archive_scan": scan,
    }


def summarize_sync_plan(plan: dict[str, Any]) -> dict[str, Any]:
    scan = plan.get("_archive_scan") or {}
    return {
        "archive_path": plan.get("archive_path"),
        "active_index_dir": plan.get("active_index_dir"),
        "subset": bool(plan.get("subset")),
        "planning_mode": plan.get("planning_mode"),
        "changed": bool(plan.get("changed")),
        "added_docs": list(plan.get("added_docs") or []),
        "updated_docs": list(plan.get("updated_docs") or []),
        "removed_docs": list(plan.get("removed_docs") or []),
        "unchanged_docs": list(plan.get("unchanged_docs") or []),
        "counts": dict(plan.get("counts") or {}),
        "archive": {
            "total_documents": scan.get("total_document_count"),
            "selected_documents": scan.get("selected_document_count"),
        },
    }


def _embed_with_retries(
    embed_fn: Callable[[Any, list[str]], Any],
    client: Any,
    texts: list[str],
    *,
    embedding_dimension: int,
    attempts: int,
    sleep: Callable[[float], Any],
) -> Any:
    import numpy as np

    if attempts <= 0:
        raise ValueError("Embedding retry attempts must be positive.")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            vectors = embed_fn(client, texts)
            array = np.asarray(vectors, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(texts):
                raise ValueError(
                    f"Embedding provider returned shape {array.shape} for {len(texts)} texts."
                )
            if array.shape[1] != int(embedding_dimension):
                raise ValueError(
                    f"Embedding provider returned dimension {array.shape[1]}, "
                    f"expected {embedding_dimension}."
                )
            return array
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                raise
            sleep(min(2 ** attempt, 30))
    if last_error is not None:  # pragma: no cover - defensive
        raise last_error
    raise RuntimeError("Embedding failed without an error.")  # pragma: no cover


def _default_embed_fn(client: Any, texts: list[str]) -> Any:
    return embedding_module.generate_embeddings(
        client, texts, task_type="RETRIEVAL_DOCUMENT"
    )


def _write_checkpoint_metadata(checkpoint_dir: Path, metadata: dict[str, Any]) -> None:
    path = checkpoint_dir / "metadata.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != metadata:
            raise ValueError(
                "Checkpoint embeddings were created with a different provider, "
                "model, dimension, or sync plan."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _load_embedding_checkpoint(
    checkpoint_dir: Path, expected_metadata: dict[str, Any]
) -> tuple[dict[str, tuple[str, Any]], int]:
    import numpy as np

    directory = Path(checkpoint_dir)
    cached: dict[str, tuple[str, Any]] = {}
    next_batch = 0
    if not directory.exists():
        return cached, next_batch
    metadata_path = directory / "metadata.json"
    batch_jsons = sorted(directory.glob("batch_*.json"))
    batch_npys = sorted(directory.glob("batch_*.npy"))
    if not metadata_path.exists():
        if batch_jsons or batch_npys:
            raise ValueError(
                "Checkpoint has no embedding metadata and cannot be safely reused. "
                "Use a fresh checkpoint directory."
            )
        return cached, next_batch
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError(
            "Checkpoint embeddings were created with a different provider, "
            "model, dimension, or sync plan."
        )
    for chunk_path in batch_jsons:
        vector_path = chunk_path.with_suffix(".npy")
        if not vector_path.exists():
            continue  # incomplete write; the batch will be recomputed
        records = json.loads(chunk_path.read_text(encoding="utf-8"))
        vectors = np.load(vector_path)
        if not isinstance(records, list) or len(records) != len(vectors):
            continue
        for record, vector in zip(records, vectors):
            if not isinstance(record, dict):
                continue
            chunk_id = str(record.get("chunk_id") or "")
            text_hash = str(record.get("text_sha256") or "")
            if chunk_id and text_hash:
                cached[chunk_id] = (text_hash, np.asarray(vector, dtype=np.float32))
        try:
            batch_number = int(chunk_path.stem.split("_")[-1])
        except ValueError:
            continue
        next_batch = max(next_batch, batch_number + 1)
    return cached, next_batch


def _save_embedding_batch(
    checkpoint_dir: Path,
    batch_number: int,
    records: list[dict[str, Any]],
    vectors: Any,
) -> None:
    import numpy as np

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = checkpoint_dir / f"batch_{batch_number:06d}.json"
    vector_path = checkpoint_dir / f"batch_{batch_number:06d}.npy"
    chunk_temp = chunk_path.with_suffix(".json.tmp")
    vector_temp = vector_path.with_suffix(".npy.tmp")
    chunk_temp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    with vector_temp.open("wb") as handle:
        np.save(handle, np.asarray(vectors, dtype=np.float32))
    os.replace(chunk_temp, chunk_path)
    os.replace(vector_temp, vector_path)


def _checkpoint_key(
    new_chunks: list[dict[str, Any]],
    *,
    embedding_model: str,
    embedding_dimension: int,
) -> str:
    items = [
        [str(chunk.get("chunk_id")), _sha256_text(str(chunk.get("text") or ""))]
        for chunk in new_chunks
    ]
    return _sha256_json(
        {
            "items": sorted(items),
            "model": embedding_model,
            "dimension": int(embedding_dimension),
        }
    )


def sync_corpus(
    archive_path: Any,
    *,
    active_dir: Any = None,
    pointer_path: Any = None,
    versions_dir: Any = None,
    version_id: str | None = None,
    dry_run: bool = False,
    promote: bool = False,
    force: bool = False,
    doc_ids: Iterable[str] | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    tokenizer: Any = None,
    client: Any = None,
    embed_fn: Callable[[Any, list[str]], Any] | None = None,
    checkpoint_dir: Any = None,
    retry_sleep: Callable[[float], Any] = time.sleep,
    retry_attempts: int = 5,
    embedding_model: str | None = None,
    embedding_dimension: int | None = None,
    project_root: Any = None,
    keep_checkpoint: bool = False,
) -> dict[str, Any]:
    """Synchronize the archive into a staged index, optionally promoting it."""
    root = Path(project_root) if project_root is not None else versioning.PROJECT_ROOT
    archive = Path(archive_path)
    if not archive.is_absolute():
        archive = root / archive
    pointer = versioning.resolve_pointer_path(pointer_path, root)
    versions_root = versioning.resolve_versions_dir(
        versions_dir, pointer_path=pointer, project_root=root
    )
    versioning.ensure_not_protected(
        pointer, "write the index pointer", root
    )
    versioning.ensure_not_protected(
        versions_root, "stage an index version", root
    )

    if active_dir is not None:
        active_path = versioning.resolve_path(active_dir, root)
    else:
        active_path = versioning.resolve_active_index_path(
            pointer_path=pointer, project_root=root
        )
    model_name = str(embedding_model or embedding_module.MODEL_NAME)
    dimension = int(embedding_dimension or embedding_module.EMBEDDING_DIMENSION)
    if dimension <= 0:
        raise ValueError("embedding_dimension must be positive.")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be a positive integer.")
    batch_size = int(batch_size)

    if dry_run:
        plan = plan_corpus_sync(
            archive,
            active_path,
            doc_ids=doc_ids,
            limit=limit,
            tokenizer=tokenizer if tokenizer is not None else None,
        )
        return {
            "changed": bool(plan["changed"]),
            "dry_run": True,
            "promoted": False,
            "version_id": None,
            "staged_dir": None,
            "active_index_dir": str(active_path),
            "embedded_chunks": 0,
            "reused_chunks": 0,
            "plan": summarize_sync_plan(plan),
        }

    if tokenizer is None:
        try:
            tokenizer = chunker.load_tokenizer()
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the chunking tokenizer required for corpus sync: "
                f"{exc}"
            ) from exc

    plan = plan_corpus_sync(
        archive,
        active_path,
        doc_ids=doc_ids,
        limit=limit,
        tokenizer=tokenizer,
    )
    scan = plan["_archive_scan"]
    plan_summary = summarize_sync_plan(plan)
    if not plan["changed"] and not force:
        return {
            "changed": False,
            "dry_run": False,
            "promoted": False,
            "version_id": None,
            "staged_dir": None,
            "active_index_dir": str(active_path),
            "embedded_chunks": 0,
            "reused_chunks": 0,
            "plan": plan_summary,
        }

    existing_index = None
    existing_chunks: list[dict[str, Any]] = []
    if _active_index_exists(active_path):
        existing_index, existing_chunks = load_vector_store(str(active_path))
        if existing_index is not None and int(existing_index.d) != dimension:
            raise ValueError(
                f"Active index dimension ({int(existing_index.d)}) does not match "
                f"embedding dimension ({dimension})."
            )

    existing_position_by_id: dict[str, int] = {}
    existing_chunk_by_id: dict[str, dict[str, Any]] = {}
    for position, chunk in enumerate(existing_chunks):
        if not isinstance(chunk, dict):
            continue
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if chunk_id and chunk_id not in existing_position_by_id:
            existing_position_by_id[chunk_id] = position
            existing_chunk_by_id[chunk_id] = chunk

    changed_doc_ids = (
        set(plan["added_docs"]) | set(plan["updated_docs"]) | set(plan["removed_docs"])
    )
    output_chunks: list[dict[str, Any]] = []
    vector_sources: list[tuple[str, Any]] = []
    used_existing_positions: set[int] = set()
    reused_chunk_count = 0
    new_chunks: list[dict[str, Any]] = []
    new_chunk_ids: set[str] = set()

    # Preserve existing chunks for documents that are not being replaced/removed.
    for position, chunk in enumerate(existing_chunks):
        if not isinstance(chunk, dict):
            continue
        doc_id = str(chunk.get("doc_id") or "").strip()
        if doc_id in changed_doc_ids:
            continue
        output_chunks.append(chunk)
        vector_sources.append(("existing", position))
        used_existing_positions.add(position)
        reused_chunk_count += 1

    members = {doc["doc_id"]: doc["member"] for doc in scan["documents"]}
    selected_doc_ids = list(scan["doc_ids"])
    unchanged_set = set(plan["unchanged_docs"])
    for doc_id in selected_doc_ids:
        if doc_id in unchanged_set and doc_id not in changed_doc_ids:
            continue  # retained above with its existing vectors
        if doc_id in changed_doc_ids:
            generated_chunks = _generate_article_chunks(
                archive, doc_id, members.get(doc_id), tokenizer
            )
            for chunk in generated_chunks:
                if not isinstance(chunk, dict):
                    continue
                chunk = dict(chunk)
                chunk_id = str(chunk.get("chunk_id") or "").strip()
                if not chunk_id:
                    raise ValueError(
                        f"Chunker produced a chunk without chunk_id for document {doc_id}."
                    )
                text = chunk.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                if chunk_id in new_chunk_ids:
                    raise ValueError(f"Duplicate generated chunk_id: {chunk_id}")
                old_chunk = existing_chunk_by_id.get(chunk_id)
                old_position = existing_position_by_id.get(chunk_id)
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
                    output_chunks.append(chunk)
                    vector_sources.append(("new", chunk_id))
                    new_chunks.append(chunk)
                    new_chunk_ids.add(chunk_id)
        elif doc_id in unchanged_set:
            # Kept for clarity; unchanged selected docs were retained above.
            continue

    if not output_chunks:
        raise ValueError(
            "No chunks would remain after synchronization; refusing to stage an empty index."
        )
    output_doc_ids = sorted(
        {
            str(chunk.get("doc_id") or "").strip()
            for chunk in output_chunks
            if str(chunk.get("doc_id") or "").strip()
        }
    )
    output_doc_set = set(output_doc_ids)

    existing_fingerprints = _manifest_fingerprints(active_path) or {}
    grouped_existing_chunks = _existing_chunks_by_doc(existing_chunks)
    doc_fingerprints: dict[str, str] = {}
    for doc_id in output_doc_ids:
        if doc_id in scan["fingerprints"]:
            doc_fingerprints[doc_id] = scan["fingerprints"][doc_id]
        elif doc_id in existing_fingerprints:
            doc_fingerprints[doc_id] = existing_fingerprints[doc_id]
        else:
            doc_fingerprints[doc_id] = _doc_chunks_fingerprint(
                grouped_existing_chunks.get(doc_id, [])
            )
    corpus_fingerprint = _sha256_json(
        [[doc_id, doc_fingerprints[doc_id]] for doc_id in sorted(doc_fingerprints)]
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

    # Embed only new chunks, resuming any previously checkpointed batches.
    embed_callable = embed_fn or _default_embed_fn
    cache_key = _checkpoint_key(
        new_chunks,
        embedding_model=model_name,
        embedding_dimension=dimension,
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
    versioning.ensure_not_protected(
        checkpoint_path, "write sync checkpoints", root
    )

    cached_vectors: dict[str, tuple[str, Any]] = {}
    next_batch = 0
    if new_chunks:
        cached_vectors, next_batch = _load_embedding_checkpoint(
            checkpoint_path, checkpoint_metadata
        )
    vector_by_chunk_id: dict[str, Any] = {}
    pending_chunks: list[dict[str, Any]] = []
    for chunk in new_chunks:
        chunk_id = str(chunk.get("chunk_id"))
        text_hash = _sha256_text(str(chunk.get("text") or ""))
        cached = cached_vectors.get(chunk_id)
        if cached is not None and cached[0] == text_hash:
            vector_by_chunk_id[chunk_id] = cached[1]
        else:
            pending_chunks.append(chunk)

    if pending_chunks:
        if client is None and embed_fn is None:
            client = embedding_module.initialize_embedding_client()
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        _write_checkpoint_metadata(checkpoint_path, checkpoint_metadata)
        pending_batches = [
            pending_chunks[index : index + batch_size]
            for index in range(0, len(pending_chunks), batch_size)
        ]
        for batch in pending_batches:
            batch_records = [
                {
                    "chunk_id": str(chunk.get("chunk_id")),
                    "text_sha256": _sha256_text(str(chunk.get("text") or "")),
                }
                for chunk in batch
            ]
            texts = [str(chunk.get("text") or "") for chunk in batch]
            vectors = _embed_with_retries(
                embed_callable,
                client,
                texts,
                embedding_dimension=dimension,
                attempts=int(retry_attempts),
                sleep=retry_sleep,
            )
            _save_embedding_batch(
                checkpoint_path, next_batch, batch_records, vectors
            )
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
            if existing_index is None:
                raise ValueError(
                    "Cannot reuse an existing vector without an active index."
                )
            vector = np.asarray(
                existing_index.reconstruct(int(reference)), dtype=np.float32
            ).reshape(-1)
        else:
            chunk_id = str(reference)
            if chunk_id not in vector_by_chunk_id:
                raise RuntimeError(f"Missing embedding for new chunk: {chunk_id}")
            vector = np.asarray(vector_by_chunk_id[chunk_id], dtype=np.float32).reshape(-1)
        if vector.shape[0] != dimension:
            raise ValueError(
                f"Vector {position} has dimension {vector.shape[0]}, expected {dimension}."
            )
        assemble_batch.append(vector)
        if len(assemble_batch) >= assemble_limit:
            index.add(normalize_embeddings(np.stack(assemble_batch)))
            assemble_batch.clear()
    if assemble_batch:
        index.add(normalize_embeddings(np.stack(assemble_batch)))
    if int(index.ntotal) != len(output_chunks):
        raise ValueError(
            f"Assembled index vector count ({int(index.ntotal)}) does not match "
            f"output chunk count ({len(output_chunks)})."
        )

    save_vector_store(index, output_chunks, staged_path)

    manifest = {
        "schema_version": 1,
        "version_id": resolved_version_id,
        "created_at": _utc_now_iso(),
        "kind": "corpus_sync",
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
        "sync_stats": {
            "reused_chunks": int(reused_chunk_count),
            "new_chunks": len(new_chunks),
            "embedded_this_run": len(pending_chunks),
            "cached_checkpoint_chunks": len(new_chunks) - len(pending_chunks),
            "added_docs": len(plan["added_docs"]),
            "updated_docs": len(plan["updated_docs"]),
            "removed_docs": len(plan["removed_docs"]),
            "unchanged_docs": len(plan["unchanged_docs"]),
            "forced": bool(force),
        },
        "corpus_fingerprint": corpus_fingerprint,
        "archive": {
            "name": archive.name,
            "total_documents": scan["total_document_count"],
            "selected_documents": scan["selected_document_count"],
            "subset": bool(scan["subset"]),
        },
        "doc_fingerprints": doc_fingerprints,
        "sync": {
            "added_docs": list(plan["added_docs"]),
            "updated_docs": list(plan["updated_docs"]),
            "removed_docs": list(plan["removed_docs"]),
            "unchanged_doc_count": len(plan["unchanged_docs"]),
            "planning_mode": plan["planning_mode"],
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
            "Generated staged index failed validation: "
            + "; ".join(validation["errors"]),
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
        active_info = versioning.resolve_active_index_info(
            pointer_path=pointer, project_root=root
        )
        active_index_dir = active_info["path"]

    if auto_checkpoint and not keep_checkpoint:
        versioning.ensure_not_protected(
            checkpoint_path, "clean sync checkpoints", root
        )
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
        "cached_checkpoint_chunks": len(new_chunks) - len(pending_chunks),
        "total_chunks": len(output_chunks),
        "total_documents": len(output_doc_ids),
        "plan": plan_summary,
        "validation": validation,
        "promotion": promotion,
    }


def _parse_doc_ids(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [part.strip() for part in value.split(",") if part.strip()]
    return items or None


def _format_sync_summary(summary: dict[str, Any]) -> str:
    plan = summary.get("plan") or {}
    counts = plan.get("counts") or {}
    lines = []
    if summary.get("dry_run"):
        lines.append("Dry run: no files were written and no embeddings were requested.")
    elif not summary.get("changed"):
        lines.append("Corpus is already in sync with the active index; nothing to do.")
    if summary.get("changed") or summary.get("dry_run"):
        lines.append(
            "Document changes: "
            f"added={counts.get('added', 0)}, "
            f"updated={counts.get('updated', 0)}, "
            f"removed={counts.get('removed', 0)}, "
            f"unchanged={counts.get('unchanged', 0)}"
        )
        lines.append(f"Planning mode: {plan.get('planning_mode')}")
    if summary.get("staged_dir"):
        action = "Promoted" if summary.get("promoted") else "Staged (not promoted)"
        lines.append(f"{action} version: {summary.get('version_id')}")
        lines.append(f"Index directory: {summary.get('staged_dir')}")
        lines.append(
            f"Chunks: {summary.get('total_chunks')} "
            f"(embedded={summary.get('embedded_chunks')}, "
            f"reused={summary.get('reused_chunks')}) · "
            f"documents={summary.get('total_documents')}"
        )
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Incrementally synchronize the article archive into a staged FAISS index version."
    )
    parser.add_argument(
        "--archive",
        default=os.getenv("ELSEVIER_ARCHIVE_PATH", "data/raw/articles_json.zip"),
        help="Path to the Elsevier JSON ZIP archive.",
    )
    parser.add_argument(
        "--active-index",
        default=None,
        help="Explicit active index directory (defaults to pointer resolution / FAISS_INDEX_PATH).",
    )
    parser.add_argument(
        "--pointer",
        default=None,
        help="Path to active_index.json (default: INDEX_POINTER_PATH or artifacts/active_index.json).",
    )
    parser.add_argument(
        "--versions-dir",
        default=None,
        help="Directory for staged/versioned indexes.",
    )
    parser.add_argument("--version-id", default=None, help="Explicit version ID for the staged index.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report document changes without writing files or requesting embeddings.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote and activate the validated staged index after building it.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Build a new version even when no document changes are detected.",
    )
    parser.add_argument(
        "--doc-ids",
        default=None,
        help="Comma-separated subset of document IDs to synchronize (preserves other indexed docs).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Bound synchronization to the first N selected documents (preserves other indexed docs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks embedded per batch (default: 32).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Explicit embedding checkpoint directory.",
    )
    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="Keep the embedding checkpoint directory after a successful sync.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dry_run and args.promote:
        print("Error: --dry-run cannot be combined with --promote.", file=sys.stderr)
        return 2
    try:
        summary = sync_corpus(
            args.archive,
            active_dir=args.active_index,
            pointer_path=args.pointer,
            versions_dir=args.versions_dir,
            version_id=args.version_id,
            dry_run=args.dry_run,
            promote=args.promote,
            force=args.force,
            doc_ids=_parse_doc_ids(args.doc_ids),
            limit=args.limit,
            batch_size=args.batch_size,
            checkpoint_dir=args.checkpoint_dir,
            keep_checkpoint=args.keep_checkpoint,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(_format_sync_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
