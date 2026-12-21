"""Staged, validated, pointer-based FAISS index versioning.

The submitted baseline index (``artifacts/faiss_qwen_5000``) is treated as a
read-only artifact by this module. New indexes are built into staging
directories, validated, moved into an immutable version directory, and only
then activated by atomically replacing a small JSON pointer file. Previous
versions are kept on disk so activation can be rolled back without rewriting
or deleting any index files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_PATH = "artifacts/faiss_qwen_5000"
DEFAULT_POINTER_RELATIVE = Path("artifacts") / "active_index.json"
PROTECTED_BASELINE_RELATIVE = Path("artifacts") / "faiss_qwen_5000"
POINTER_SCHEMA_VERSION = 1
MAX_HISTORY_SNAPSHOTS = 10
REQUIRED_INDEX_FILES = ("index.faiss", "chunks.json")
_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class IndexVersioningError(Exception):
    """Base error for index version management failures."""


class IndexPointerError(IndexVersioningError):
    """Raised when an index pointer file is unreadable or malformed."""


class IndexValidationError(IndexVersioningError):
    """Raised when an index fails validation; ``report`` holds the details."""

    def __init__(self, message: str, report: dict[str, Any] | None = None):
        super().__init__(message)
        self.report = report or {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _resolve_against(value: str | os.PathLike[str], base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path


def resolve_path(value: str | os.PathLike[str], base: Any = None) -> Path:
    """Resolve a possibly relative path against a project root (not the CWD)."""
    root = Path(base) if base is not None else PROJECT_ROOT
    return _resolve_against(value, root)


def resolve_pointer_path(pointer_path: Any = None, project_root: Any = None) -> Path:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    if pointer_path is not None:
        return _resolve_against(pointer_path, root)
    configured = os.getenv("INDEX_POINTER_PATH")
    if configured:
        return _resolve_against(configured, root)
    return root / DEFAULT_POINTER_RELATIVE


def resolve_versions_dir(
    versions_dir: Any = None,
    *,
    pointer_path: Any = None,
    project_root: Any = None,
) -> Path:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    if versions_dir is not None:
        return _resolve_against(versions_dir, root)
    configured = os.getenv("INDEX_VERSIONS_DIR")
    if configured:
        return _resolve_against(configured, root)
    pointer = resolve_pointer_path(pointer_path, root)
    return pointer.parent / "index_versions"


def staging_dir(versions_dir: Any, version_id: str) -> Path:
    validate_version_id(version_id)
    return Path(versions_dir) / ".staging" / version_id


def validate_version_id(version_id: Any) -> str:
    value = str(version_id or "").strip()
    if not value or not _VERSION_ID_RE.match(value):
        raise ValueError(
            "Version IDs must be 1-128 characters using letters, digits, '.', '_' or '-'."
        )
    return value


def generate_version_id(now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    return moment.strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


def _is_within(path: Any, parent: Any) -> bool:
    try:
        candidate = os.path.normcase(str(Path(path).resolve(strict=False)))
        root = os.path.normcase(str(Path(parent).resolve(strict=False)))
        return os.path.commonpath([candidate, root]) == root
    except (ValueError, OSError):
        return False


def is_protected_baseline(path: Any, project_root: Any = None) -> bool:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    baseline = root / PROTECTED_BASELINE_RELATIVE
    return _is_within(path, baseline)


def ensure_not_protected(path: Any, operation: str, project_root: Any = None) -> None:
    if is_protected_baseline(path, project_root):
        raise IndexVersioningError(
            f"Refusing to {operation} inside the read-only baseline index "
            f"({PROTECTED_BASELINE_RELATIVE.as_posix()})."
        )


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(
        f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    )
    try:
        temp_path.write_text(content, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )


def read_pointer(
    pointer_path: Any = None, project_root: Any = None
) -> dict[str, Any] | None:
    path = resolve_pointer_path(pointer_path, project_root)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IndexPointerError(f"Index pointer is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise IndexPointerError("Index pointer must be a JSON object.")
    active = payload.get("active")
    if active is not None:
        if not isinstance(active, dict):
            raise IndexPointerError("Index pointer 'active' must be an object.")
        if not str(active.get("version_id") or "").strip():
            raise IndexPointerError("Index pointer active entry is missing version_id.")
        if not str(active.get("index_path") or "").strip():
            raise IndexPointerError("Index pointer active entry is missing index_path.")
    previous = payload.get("previous")
    if previous is not None and not isinstance(previous, list):
        raise IndexPointerError("Index pointer 'previous' must be a list.")
    reverted = payload.get("reverted")
    if reverted is not None and not isinstance(reverted, list):
        raise IndexPointerError("Index pointer 'reverted' must be a list.")
    return payload


def write_pointer(
    pointer_data: dict[str, Any],
    pointer_path: Any = None,
    project_root: Any = None,
) -> Path:
    path = resolve_pointer_path(pointer_path, project_root)
    ensure_not_protected(path, "write the index pointer", project_root)
    payload = dict(pointer_data)
    payload["schema_version"] = POINTER_SCHEMA_VERSION
    payload["updated_at"] = utc_now_iso()
    _atomic_write_json(path, payload)
    return path


def _stored_index_path(pointer_path: Path, snapshot: dict[str, Any]) -> Path:
    stored = Path(str(snapshot.get("index_path") or ""))
    if stored.is_absolute():
        return stored.resolve(strict=False)
    return (pointer_path.parent / stored).resolve(strict=False)


def _relative_index_path(target: Path, pointer_path: Path) -> str:
    try:
        relative = os.path.relpath(
            str(target.resolve(strict=False)),
            str(pointer_path.parent.resolve(strict=False)),
        )
    except ValueError:
        return str(target.resolve(strict=False))
    return Path(relative).as_posix()


def _has_required_index_files(index_dir: Path) -> bool:
    return all((index_dir / name).is_file() for name in REQUIRED_INDEX_FILES)


def read_manifest(index_dir: Any) -> dict[str, Any] | None:
    path = Path(index_dir) / "manifest.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise IndexVersioningError("Index manifest must be a JSON object.")
    return payload


def write_manifest(index_dir: Any, manifest: dict[str, Any], project_root: Any = None) -> Path:
    directory = Path(index_dir)
    ensure_not_protected(directory, "write an index manifest", project_root)
    path = directory / "manifest.json"
    _atomic_write_json(path, manifest)
    return path


def validate_index_version(
    index_dir: Any,
    *,
    expected_dimension: int | None = None,
    embedding_model: str | None = None,
    require_manifest: bool = False,
    sample_size: int = 64,
) -> dict[str, Any]:
    """Validate a FAISS index directory without modifying any file.

    Checks file presence, readable chunks, vector/chunk count agreement,
    unique non-empty chunk IDs and text, optional manifest consistency, and a
    bounded sample of finite, non-zero vectors.
    """
    directory = Path(index_dir)
    errors: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "ok": False,
        "index_dir": str(directory),
        "errors": errors,
        "warnings": warnings,
        "vector_count": None,
        "chunk_count": None,
        "document_count": None,
        "dimension": None,
        "embedding_model": None,
        "version_id": None,
        "chunks_sha256": None,
        "validated_at": utc_now_iso(),
    }

    def fail(message: str) -> None:
        errors.append(message)

    if not directory.is_dir():
        fail(f"Index directory does not exist: {directory}")
        return report

    index_path = directory / "index.faiss"
    chunks_path = directory / "chunks.json"
    for required in REQUIRED_INDEX_FILES:
        if not (directory / required).is_file():
            fail(f"Missing required index file: {required}")

    chunks: list[Any] | None = None
    chunks_bytes: bytes | None = None
    if chunks_path.is_file():
        try:
            chunks_bytes = chunks_path.read_bytes()
            parsed = json.loads(chunks_bytes.decode("utf-8"))
            if not isinstance(parsed, list):
                fail("chunks.json must contain a JSON list.")
            else:
                chunks = parsed
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            fail(f"Unable to read chunks.json: {exc}")

    if chunks is not None:
        report["chunks_sha256"] = (
            hashlib.sha256(chunks_bytes).hexdigest() if chunks_bytes is not None else None
        )
        report["chunk_count"] = len(chunks)
        if not chunks:
            fail("chunks.json contains no chunks.")
        seen_ids: set[str] = set()
        doc_ids: set[str] = set()
        invalid_records = 0
        for position, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                invalid_records += 1
                if len(errors) < 25:
                    fail(f"Chunk at position {position} is not an object.")
                continue
            chunk_id = str(chunk.get("chunk_id") or "").strip()
            doc_id = str(chunk.get("doc_id") or "").strip()
            text = chunk.get("text")
            if not chunk_id:
                invalid_records += 1
                if len(errors) < 25:
                    fail(f"Chunk at position {position} is missing chunk_id.")
            elif chunk_id in seen_ids:
                invalid_records += 1
                if len(errors) < 25:
                    fail(f"Duplicate chunk_id in chunks.json: {chunk_id}")
            else:
                seen_ids.add(chunk_id)
            if not doc_id:
                invalid_records += 1
                if len(errors) < 25:
                    fail(f"Chunk at position {position} is missing doc_id.")
            if not isinstance(text, str) or not text.strip():
                invalid_records += 1
                if len(errors) < 25:
                    fail(f"Chunk at position {position} has empty text.")
            if not str(chunk.get("title") or "").strip():
                if len(warnings) < 10:
                    warnings.append(f"Chunk at position {position} has no title.")
            if doc_id:
                doc_ids.add(doc_id)
        if invalid_records > 25:
            fail(f"{invalid_records} chunk validation issues were found in total.")
        report["document_count"] = len(doc_ids)

    index = None
    if index_path.is_file():
        try:
            import faiss

            index = faiss.read_index(str(index_path))
        except Exception as exc:  # pragma: no cover - depends on faiss errors
            fail(f"Unable to read index.faiss: {exc}")
        else:
            report["vector_count"] = int(index.ntotal)
            report["dimension"] = int(index.d)
            if index.ntotal <= 0:
                fail("FAISS index contains no vectors.")
            if chunks is not None and int(index.ntotal) != len(chunks):
                fail(
                    f"Vector count ({int(index.ntotal)}) does not match "
                    f"chunk count ({len(chunks)})."
                )

    manifest: dict[str, Any] | None = None
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = read_manifest(directory)
        except Exception as exc:
            fail(f"Unable to read manifest.json: {exc}")
        else:
            if manifest is not None:
                report["version_id"] = manifest.get("version_id")
                embedding = manifest.get("embedding")
                if isinstance(embedding, dict):
                    report["embedding_model"] = embedding.get("model")
                    manifest_dimension = embedding.get("dimension")
                    if manifest_dimension is not None and index is not None:
                        try:
                            if int(manifest_dimension) != int(index.d):
                                fail(
                                    f"Manifest embedding dimension ({manifest_dimension}) "
                                    f"does not match index dimension ({int(index.d)})."
                                )
                        except (TypeError, ValueError):
                            fail("Manifest embedding.dimension is not an integer.")
                    if (
                        embedding_model
                        and embedding.get("model")
                        and str(embedding.get("model")) != str(embedding_model)
                    ):
                        fail(
                            f"Manifest embedding model ({embedding.get('model')}) does not "
                            f"match expected model ({embedding_model})."
                        )
                counts = manifest.get("counts")
                if isinstance(counts, dict):
                    manifest_chunks = counts.get("chunks")
                    manifest_vectors = counts.get("vectors", manifest_chunks)
                    manifest_docs = counts.get("documents")
                    if manifest_chunks is not None and chunks is not None:
                        try:
                            if int(manifest_chunks) != len(chunks):
                                fail(
                                    f"Manifest chunk count ({manifest_chunks}) does not "
                                    f"match chunks.json ({len(chunks)})."
                                )
                        except (TypeError, ValueError):
                            fail("Manifest counts.chunks is not an integer.")
                    if manifest_vectors is not None and index is not None:
                        try:
                            if int(manifest_vectors) != int(index.ntotal):
                                fail(
                                    f"Manifest vector count ({manifest_vectors}) does not "
                                    f"match index ({int(index.ntotal)})."
                                )
                        except (TypeError, ValueError):
                            fail("Manifest counts.vectors is not an integer.")
                    if (
                        manifest_docs is not None
                        and report["document_count"] is not None
                    ):
                        try:
                            if int(manifest_docs) != int(report["document_count"]):
                                fail(
                                    f"Manifest document count ({manifest_docs}) does not "
                                    f"match chunks.json ({report['document_count']})."
                                )
                        except (TypeError, ValueError):
                            fail("Manifest counts.documents is not an integer.")
    elif require_manifest:
        fail("Missing required manifest.json.")

    if expected_dimension is not None and index is not None:
        try:
            expected_value = int(expected_dimension)
        except (TypeError, ValueError):
            fail("Expected dimension must be an integer.")
        else:
            if int(index.d) != expected_value:
                fail(
                    f"Index dimension ({int(index.d)}) does not match expected "
                    f"dimension ({expected_value})."
                )

    if index is not None and int(index.ntotal) > 0:
        try:
            import numpy as np

            total = int(index.ntotal)
            wanted = max(1, min(int(sample_size or 64), total))
            if wanted == total:
                positions = list(range(total))
            else:
                positions = sorted(
                    {
                        round(i * (total - 1) / (wanted - 1))
                        for i in range(wanted)
                    }
                )
            non_unit_reported = False
            for position in positions:
                try:
                    vector = np.asarray(index.reconstruct(int(position)), dtype=np.float32)
                except Exception as exc:
                    fail(f"Unable to reconstruct vector {position}: {exc}")
                    break
                if not np.isfinite(vector).all():
                    fail(f"Vector {position} contains non-finite values.")
                    break
                norm = float(np.linalg.norm(vector))
                if norm == 0.0:
                    fail(f"Vector {position} has zero norm.")
                    break
                if abs(norm - 1.0) > 0.02 and not non_unit_reported:
                    warnings.append(
                        f"Sampled vector {position} is not unit-normalized (norm={norm:.4f})."
                    )
                    non_unit_reported = True
        except ImportError as exc:
            fail(f"numpy is required for vector validation: {exc}")

    report["ok"] = not errors
    return report


def resolve_active_index_info(
    configured_path: Any = None,
    *,
    pointer_path: Any = None,
    project_root: Any = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Resolve the active index directory, preferring a valid pointer.

    If versioning is disabled, no pointer exists, the pointer is malformed, or
    the pointed-to index files are missing, resolution safely falls back to the
    configured ``FAISS_INDEX_PATH`` (or the default baseline path).
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    configured_value = (
        configured_path
        if configured_path is not None
        else os.getenv("FAISS_INDEX_PATH", DEFAULT_INDEX_PATH)
    )
    configured = _resolve_against(configured_value, root).resolve(strict=False)
    pointer = resolve_pointer_path(pointer_path, root)
    info: dict[str, Any] = {
        "path": str(configured),
        "source": "configured",
        "version_id": None,
        "pointer_path": str(pointer),
        "configured_path": str(configured),
        "fallback_reason": None,
    }
    if enabled is None:
        enabled = _env_flag("INDEX_VERSIONING_ENABLED", True)
    if not enabled:
        info["fallback_reason"] = "index versioning disabled"
        return info
    try:
        pointer_data = read_pointer(pointer, root)
    except IndexPointerError as exc:
        info["fallback_reason"] = f"invalid pointer: {exc}"
        return info
    if not pointer_data or not pointer_data.get("active"):
        if not pointer.exists():
            info["fallback_reason"] = "no pointer file"
        else:
            info["fallback_reason"] = "pointer has no active version"
        return info
    active = pointer_data["active"]
    target = _stored_index_path(pointer, active)
    if not _has_required_index_files(target):
        info["fallback_reason"] = "pointed index files are missing"
        return info
    info.update(
        {
            "path": str(target),
            "source": "pointer",
            "version_id": active.get("version_id"),
            "fallback_reason": None,
            "active": dict(active),
        }
    )
    return info


def resolve_active_index_path(
    configured_path: Any = None,
    *,
    pointer_path: Any = None,
    project_root: Any = None,
    enabled: bool | None = None,
) -> Path:
    info = resolve_active_index_info(
        configured_path,
        pointer_path=pointer_path,
        project_root=project_root,
        enabled=enabled,
    )
    return Path(info["path"])


def _snapshot_for_pointer(
    version_id: str,
    index_dir: Path,
    pointer_path: Path,
    report: dict[str, Any],
    manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    embedding = (manifest or {}).get("embedding") if isinstance(manifest, dict) else None
    embedding_model = None
    if isinstance(embedding, dict):
        embedding_model = embedding.get("model")
    if embedding_model is None:
        embedding_model = report.get("embedding_model")
    return {
        "version_id": version_id,
        "index_path": _relative_index_path(index_dir, pointer_path),
        "activated_at": utc_now_iso(),
        "chunk_count": report.get("chunk_count"),
        "vector_count": report.get("vector_count"),
        "document_count": report.get("document_count"),
        "dimension": report.get("dimension"),
        "embedding_model": embedding_model,
        "corpus_fingerprint": (manifest or {}).get("corpus_fingerprint"),
        "chunks_sha256": report.get("chunks_sha256"),
    }


def _light_index_summary(index_dir: Path) -> dict[str, Any]:
    """Read counts/dimension from an index without full chunk validation.

    Used only to snapshot a trusted, read-only baseline for rollback so the
    first promotion can always return to the configured index.
    """
    summary: dict[str, Any] = {
        "vector_count": None,
        "chunk_count": None,
        "document_count": None,
        "dimension": None,
    }
    index_path = index_dir / "index.faiss"
    chunks_path = index_dir / "chunks.json"
    if index_path.is_file():
        try:
            import faiss

            index = faiss.read_index(str(index_path))
            summary["vector_count"] = int(index.ntotal)
            summary["dimension"] = int(index.d)
        except Exception:
            return summary
    if chunks_path.is_file():
        try:
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return summary
        if isinstance(chunks, list):
            summary["chunk_count"] = len(chunks)
            summary["document_count"] = len(
                {
                    str(chunk.get("doc_id"))
                    for chunk in chunks
                    if isinstance(chunk, dict) and str(chunk.get("doc_id") or "").strip()
                }
            )
    return summary


def _fallback_baseline_snapshot(
    pointer: Path,
    root: Path,
    baseline_index_path: Any = None,
) -> dict[str, Any] | None:
    """Build a rollback snapshot for the configured baseline index.

    When a promotion happens before any pointer exists, there is no active
    pointer entry to push onto the rollback history. Recording the configured
    index (``FAISS_INDEX_PATH``, default ``artifacts/faiss_qwen_5000``) as a
    ``baseline`` snapshot guarantees the first promotion can be rolled back to
    the original, untouched index. The baseline itself is only read.
    """
    value = (
        baseline_index_path
        if baseline_index_path is not None
        else os.getenv("FAISS_INDEX_PATH", DEFAULT_INDEX_PATH)
    )
    candidate = _resolve_against(value, root).resolve(strict=False)
    if not _has_required_index_files(candidate):
        return None
    summary = _light_index_summary(candidate)
    if not summary.get("dimension"):
        return None
    return {
        "version_id": "baseline",
        "index_path": _relative_index_path(candidate, pointer),
        "activated_at": utc_now_iso(),
        "chunk_count": summary.get("chunk_count"),
        "vector_count": summary.get("vector_count"),
        "document_count": summary.get("document_count"),
        "dimension": summary.get("dimension"),
        "embedding_model": None,
        "corpus_fingerprint": None,
        "chunks_sha256": None,
        "origin": "configured_baseline",
        "description": (
            "Original configured index captured automatically so the first "
            "promotion can be rolled back. Never modified by versioning."
        ),
    }


def promote_index(
    staged_dir: Any,
    *,
    pointer_path: Any = None,
    versions_dir: Any = None,
    version_id: str | None = None,
    project_root: Any = None,
    expected_dimension: int | None = None,
    embedding_model: str | None = None,
    require_manifest: bool = False,
    baseline_index_path: Any = None,
) -> dict[str, Any]:
    """Validate a staged index and activate it via the pointer file.

    The staged directory is moved into ``versions_dir/<version_id>`` before
    the pointer is updated. The previously active snapshot is pushed onto the
    rollback history. When no pointer existed before (the first promotion),
    the configured baseline index is recorded as a rollback target so the
    original index can always be restored. The baseline is never modified or
    deleted.
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    pointer = resolve_pointer_path(pointer_path, root)
    versions_root = resolve_versions_dir(
        versions_dir, pointer_path=pointer, project_root=root
    )
    ensure_not_protected(pointer, "write the index pointer", root)
    ensure_not_protected(versions_root, "stage an index version", root)

    staged = _resolve_against(staged_dir, root)
    ensure_not_protected(staged, "promote an index version", root)
    resolved_version_id = validate_version_id(version_id or staged.name)
    destination = versions_root / resolved_version_id
    ensure_not_protected(destination, "promote an index version", root)

    report = validate_index_version(
        staged,
        expected_dimension=expected_dimension,
        embedding_model=embedding_model,
        require_manifest=require_manifest,
    )
    if not report["ok"]:
        raise IndexValidationError(
            "Staged index failed validation: " + "; ".join(report["errors"]),
            report,
        )

    if staged.resolve(strict=False) != destination.resolve(strict=False):
        if destination.exists():
            raise IndexVersioningError(
                f"Index version already exists: {resolved_version_id}. "
                "Use a new version ID."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            staged.rename(destination)
        except OSError:
            import shutil

            shutil.move(str(staged), str(destination))
        final_dir = destination
    else:
        final_dir = destination

    manifest = None
    try:
        manifest = read_manifest(final_dir)
    except Exception:
        manifest = None
    if manifest is not None:
        manifest["version_id"] = resolved_version_id
        manifest["validated_at"] = report.get("validated_at")
        manifest["validation"] = {
            "ok": True,
            "chunk_count": report.get("chunk_count"),
            "vector_count": report.get("vector_count"),
            "dimension": report.get("dimension"),
        }
        write_manifest(final_dir, manifest, project_root=root)

    existing_pointer: dict[str, Any] | None
    try:
        existing_pointer = read_pointer(pointer, root)
    except IndexPointerError:
        raise
    previous = list((existing_pointer or {}).get("previous") or [])
    reverted = list((existing_pointer or {}).get("reverted") or [])
    old_active = (existing_pointer or {}).get("active")
    if isinstance(old_active, dict) and old_active.get("version_id"):
        if old_active.get("version_id") != resolved_version_id:
            previous.append(dict(old_active))
            previous = previous[-MAX_HISTORY_SNAPSHOTS:]
    else:
        # First promotion: record the configured baseline as the rollback
        # target so the original index remains recoverable.
        baseline_snapshot = _fallback_baseline_snapshot(pointer, root, baseline_index_path)
        if baseline_snapshot is not None and not any(
            item.get("version_id") == baseline_snapshot["version_id"]
            for item in previous
            if isinstance(item, dict)
        ):
            previous.insert(0, baseline_snapshot)
            previous = previous[-MAX_HISTORY_SNAPSHOTS:]
    snapshot = _snapshot_for_pointer(
        resolved_version_id, final_dir, pointer, report, manifest
    )
    payload = {
        "schema_version": POINTER_SCHEMA_VERSION,
        "active": snapshot,
        "previous": previous,
        "reverted": reverted[-MAX_HISTORY_SNAPSHOTS:],
        "updated_at": utc_now_iso(),
    }
    write_pointer(payload, pointer, root)
    return {
        "version_id": resolved_version_id,
        "index_dir": str(final_dir),
        "pointer_path": str(pointer),
        "active": snapshot,
        "previous_count": len(previous),
        "validation": report,
    }


def rollback_active_index(
    *,
    pointer_path: Any = None,
    versions_dir: Any = None,
    project_root: Any = None,
    target_version: str | None = None,
) -> dict[str, Any]:
    """Re-activate a previous validated index version via the pointer file."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    pointer = resolve_pointer_path(pointer_path, root)
    ensure_not_protected(pointer, "write the index pointer", root)
    pointer_data = read_pointer(pointer, root)
    if not pointer_data or not pointer_data.get("active"):
        raise IndexVersioningError("No active pointer version is available to roll back.")
    active = dict(pointer_data["active"])
    previous = list(pointer_data.get("previous") or [])
    reverted = list(pointer_data.get("reverted") or [])
    if not previous and not target_version:
        raise IndexVersioningError("No previous index version is available for rollback.")

    target_index_in_previous = None
    if target_version:
        requested = validate_version_id(target_version)
        for index in range(len(previous) - 1, -1, -1):
            if previous[index].get("version_id") == requested:
                target_index_in_previous = index
                break
        if target_index_in_previous is None:
            raise IndexVersioningError(
                f"Version {requested} is not in the rollback history."
            )
    else:
        target_index_in_previous = len(previous) - 1
    target_snapshot = dict(previous[target_index_in_previous])
    target_id = validate_version_id(target_snapshot.get("version_id"))

    target_path = _stored_index_path(pointer, target_snapshot)
    if not _has_required_index_files(target_path):
        raise IndexValidationError(
            f"Previous version {target_id} is missing its index files; "
            "pointer was not changed.",
            {
                "ok": False,
                "index_dir": str(target_path),
                "errors": ["Previous version index files are missing."],
                "warnings": [],
            },
        )
    report = validate_index_version(
        target_path,
        expected_dimension=target_snapshot.get("dimension"),
        embedding_model=target_snapshot.get("embedding_model"),
        require_manifest=False,
    )
    if not report["ok"]:
        raise IndexValidationError(
            f"Previous version {target_id} failed validation; pointer was not changed: "
            + "; ".join(report["errors"]),
            report,
        )

    new_active = dict(target_snapshot)
    new_active["activated_at"] = utc_now_iso()
    new_previous = (
        previous[:target_index_in_previous] + previous[target_index_in_previous + 1 :]
    )
    reverted.append({**active, "rolled_back_at": utc_now_iso()})
    payload = {
        "schema_version": POINTER_SCHEMA_VERSION,
        "active": new_active,
        "previous": new_previous[-MAX_HISTORY_SNAPSHOTS:],
        "reverted": reverted[-MAX_HISTORY_SNAPSHOTS:],
        "updated_at": utc_now_iso(),
    }
    write_pointer(payload, pointer, root)
    return {
        "active": new_active,
        "rolled_back_from": active,
        "index_dir": str(target_path),
        "pointer_path": str(pointer),
        "validation": report,
    }


def list_index_versions(
    *,
    pointer_path: Any = None,
    versions_dir: Any = None,
    project_root: Any = None,
) -> list[dict[str, Any]]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    pointer = resolve_pointer_path(pointer_path, root)
    versions_root = resolve_versions_dir(
        versions_dir, pointer_path=pointer, project_root=root
    )
    active_version = None
    try:
        pointer_data = read_pointer(pointer, root)
    except IndexPointerError:
        pointer_data = None
    if pointer_data and pointer_data.get("active"):
        active_version = pointer_data["active"].get("version_id")
    results: list[dict[str, Any]] = []
    if versions_root.is_dir():
        for child in sorted(versions_root.iterdir(), key=lambda item: item.name):
            if not child.is_dir() or child.name.startswith("."):
                continue
            manifest = None
            try:
                manifest = read_manifest(child)
            except Exception:
                manifest = None
            counts = (manifest or {}).get("counts") or {}
            embedding = (manifest or {}).get("embedding") or {}
            results.append(
                {
                    "version_id": child.name,
                    "index_dir": str(child),
                    "complete": _has_required_index_files(child),
                    "active": child.name == active_version,
                    "chunk_count": counts.get("chunks"),
                    "document_count": counts.get("documents"),
                    "dimension": embedding.get("dimension"),
                    "embedding_model": embedding.get("model"),
                    "created_at": (manifest or {}).get("created_at"),
                }
            )
    return results


def get_index_status(
    *,
    pointer_path: Any = None,
    versions_dir: Any = None,
    project_root: Any = None,
    configured_path: Any = None,
) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    pointer = resolve_pointer_path(pointer_path, root)
    versions_root = resolve_versions_dir(
        versions_dir, pointer_path=pointer, project_root=root
    )
    pointer_info: dict[str, Any] = {
        "path": str(pointer),
        "exists": pointer.exists(),
        "valid": False,
        "error": None,
        "active_version": None,
        "previous_versions": [],
        "reverted_versions": [],
    }
    try:
        pointer_data = read_pointer(pointer, root)
    except IndexPointerError as exc:
        pointer_info["error"] = str(exc)
        pointer_data = None
    if pointer_data is not None:
        pointer_info["valid"] = True
        active = pointer_data.get("active")
        if isinstance(active, dict):
            pointer_info["active_version"] = active.get("version_id")
        pointer_info["previous_versions"] = [
            item.get("version_id")
            for item in pointer_data.get("previous") or []
            if isinstance(item, dict)
        ]
        pointer_info["reverted_versions"] = [
            item.get("version_id")
            for item in pointer_data.get("reverted") or []
            if isinstance(item, dict)
        ]
    resolved = resolve_active_index_info(
        configured_path, pointer_path=pointer, project_root=root
    )
    versions = list_index_versions(
        pointer_path=pointer, versions_dir=versions_root, project_root=root
    )
    return {
        "pointer": pointer_info,
        "resolved": resolved,
        "configured_exists": _has_required_index_files(Path(resolved["configured_path"])),
        "versions_dir": str(versions_root),
        "versions": versions,
    }


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--pointer",
        default=None,
        help="Path to active_index.json (default: INDEX_POINTER_PATH or artifacts/active_index.json).",
    )
    common.add_argument(
        "--versions-dir",
        default=None,
        help="Directory for versioned indexes (default: INDEX_VERSIONS_DIR or beside the pointer).",
    )
    common.add_argument("--json", action="store_true", help="Print JSON output.")

    parser = argparse.ArgumentParser(
        description="Manage staged, validated FAISS index versions and rollback."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status", parents=[common], help="Show pointer and active index status."
    )
    status_parser.add_argument("--configured-path", default=None)

    subparsers.add_parser(
        "list", parents=[common], help="List versioned index directories."
    )

    validate_parser = subparsers.add_parser(
        "validate", parents=[common], help="Validate an index directory without modifying it."
    )
    validate_parser.add_argument("--index", required=True)
    validate_parser.add_argument("--expected-dimension", type=int, default=None)
    validate_parser.add_argument("--embedding-model", default=None)
    validate_parser.add_argument("--require-manifest", action="store_true")

    promote_parser = subparsers.add_parser(
        "promote",
        parents=[common],
        help="Validate and activate a staged or existing version.",
    )
    promote_parser.add_argument("--version-id", required=True)
    promote_parser.add_argument("--staged", default=None)
    promote_parser.add_argument("--expected-dimension", type=int, default=None)
    promote_parser.add_argument("--embedding-model", default=None)
    promote_parser.add_argument("--require-manifest", action="store_true")
    promote_parser.add_argument(
        "--baseline-index",
        default=None,
        help=(
            "Configured index captured as the rollback target for a first "
            "promotion (default: FAISS_INDEX_PATH)."
        ),
    )

    rollback_parser = subparsers.add_parser(
        "rollback", parents=[common], help="Roll back to the previous validated version."
    )
    rollback_parser.add_argument("--to", dest="target_version", default=None)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "status":
            result = get_index_status(
                pointer_path=args.pointer,
                versions_dir=args.versions_dir,
                configured_path=args.configured_path,
            )
            if args.json:
                _print_json(result)
            else:
                resolved = result["resolved"]
                pointer = result["pointer"]
                print(f"Active index: {resolved['path']}")
                print(f"Resolution source: {resolved['source']}")
                if resolved.get("version_id"):
                    print(f"Active version: {resolved['version_id']}")
                if resolved.get("fallback_reason"):
                    print(f"Fallback reason: {resolved['fallback_reason']}")
                print(f"Pointer: {pointer['path']} (exists={pointer['exists']}, valid={pointer['valid']})")
                if pointer.get("error"):
                    print(f"Pointer error: {pointer['error']}")
                if pointer.get("previous_versions"):
                    print("Rollback history: " + ", ".join(pointer["previous_versions"]))
                print(f"Versions directory: {result['versions_dir']}")
                print(f"Version count: {len(result['versions'])}")
            return 0
        if args.command == "list":
            versions = list_index_versions(
                pointer_path=args.pointer, versions_dir=args.versions_dir
            )
            if args.json:
                _print_json(versions)
            elif not versions:
                print("No versioned indexes found.")
            else:
                for item in versions:
                    marker = "*" if item.get("active") else " "
                    status = "complete" if item.get("complete") else "incomplete"
                    print(
                        f"{marker} {item['version_id']} · {status} · "
                        f"chunks={item.get('chunk_count')} · "
                        f"model={item.get('embedding_model')}"
                    )
            return 0
        if args.command == "validate":
            report = validate_index_version(
                args.index,
                expected_dimension=args.expected_dimension,
                embedding_model=args.embedding_model,
                require_manifest=args.require_manifest,
            )
            if args.json:
                _print_json(report)
            else:
                print("Valid" if report["ok"] else "Invalid")
                for error in report["errors"]:
                    print(f"Error: {error}")
                for warning in report["warnings"]:
                    print(f"Warning: {warning}")
            return 0 if report["ok"] else 1
        if args.command == "promote":
            pointer = resolve_pointer_path(args.pointer)
            versions_root = resolve_versions_dir(
                args.versions_dir, pointer_path=pointer
            )
            version_id = validate_version_id(args.version_id)
            staged = Path(args.staged) if args.staged else None
            if staged is None:
                candidate = versions_root / ".staging" / version_id
                if candidate.is_dir():
                    staged = candidate
                elif (versions_root / version_id).is_dir():
                    staged = versions_root / version_id
                else:
                    raise IndexVersioningError(
                        f"Staged index not found for version {version_id}: {candidate}"
                    )
            result = promote_index(
                staged,
                pointer_path=pointer,
                versions_dir=versions_root,
                version_id=version_id,
                expected_dimension=args.expected_dimension,
                embedding_model=args.embedding_model,
                require_manifest=args.require_manifest,
                baseline_index_path=args.baseline_index,
            )
            if args.json:
                _print_json(
                    {
                        "version_id": result["version_id"],
                        "index_dir": result["index_dir"],
                        "pointer_path": result["pointer_path"],
                        "active": result["active"],
                    }
                )
            else:
                print(f"Promoted and activated version: {result['version_id']}")
                print(f"Index: {result['index_dir']}")
                print(f"Pointer: {result['pointer_path']}")
            return 0
        if args.command == "rollback":
            result = rollback_active_index(
                pointer_path=args.pointer,
                versions_dir=args.versions_dir,
                target_version=args.target_version,
            )
            if args.json:
                _print_json(
                    {
                        "active": result["active"],
                        "rolled_back_from": result["rolled_back_from"],
                        "index_dir": result["index_dir"],
                        "pointer_path": result["pointer_path"],
                    }
                )
            else:
                print(
                    f"Rolled back from {result['rolled_back_from'].get('version_id')} "
                    f"to {result['active'].get('version_id')}"
                )
                print(f"Index: {result['index_dir']}")
                print(f"Pointer: {result['pointer_path']}")
            return 0
    except (IndexVersioningError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
