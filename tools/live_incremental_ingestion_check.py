"""Live acceptance check: add one PDF to the real 5,000-document baseline.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe tools\\live_incremental_ingestion_check.py

The script performs the QA acceptance test against the configured baseline
index and prints a JSON report (also saved to
``artifacts/incremental_ingestion_acceptance.json``):

1. Preflight: report baseline document/chunk counts from the real index.
2. Add exactly one PDF and promote the staged version.
3. Verify: 5,000 -> 5,001 documents; existing vectors reused; only new chunks
   embedded; baseline untouched; existing and new documents searchable.
4. Roll back to the recorded baseline snapshot and verify recovery.
5. Re-promote the new version to restore the added document.
6. Failure path: an invalid upload leaves the active pointer untouched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.config import load_runtime_config  # noqa: E402
from ingestion import add_document  # noqa: E402
from ingestion import index_versioning as versioning  # noqa: E402
from retrieval import embeddings as embedding_module  # noqa: E402
from retrieval.retriever import search_chunks  # noqa: E402
from retrieval.vector_store import load_vector_store  # noqa: E402


def _file_state(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _baseline_summary(baseline: Path) -> dict:
    """Load the baseline once: counts, one sample chunk, one sample doc id."""
    import faiss

    index = faiss.read_index(str(baseline / "index.faiss"))
    chunks = json.loads((baseline / "chunks.json").read_text(encoding="utf-8"))
    doc_ids = sorted(
        {str(chunk.get("doc_id")) for chunk in chunks if chunk.get("doc_id")}
    )
    sample = next(
        (
            chunk
            for chunk in chunks[len(chunks) // 2 :]
            if isinstance(chunk, dict) and str(chunk.get("text") or "").strip()
        ),
        None,
    )
    summary = {
        "vector_count": int(index.ntotal),
        "chunk_count": len(chunks),
        "document_count": len(doc_ids),
        "dimension": int(index.d),
        "sample_doc_id": sample.get("doc_id") if sample else None,
        "sample_text": str(sample.get("text") or "")[:220] if sample else "",
        "sample_title": sample.get("title") if sample else None,
    }
    del chunks
    return summary


def _search_checks(queries: list[tuple[str, str | None]], index_dir: Path, *, top_k: int = 8) -> list[dict]:
    """Load the index once and run each query; returns one report per query."""
    client = embedding_module.initialize_embedding_client()
    index, chunks = load_vector_store(str(index_dir))
    checks = []
    for query, expect_doc_id in queries:
        results = search_chunks(query, client, index, chunks, top_k=top_k)
        doc_ids = [item.get("doc_id") for item in results]
        checks.append(
            {
                "query": query[:120],
                "top_doc_ids": doc_ids,
                "top_scores": [
                    round(float(item.get("similarity_score", 0)), 4) for item in results
                ],
                "expected_doc_id": expect_doc_id,
                "expected_found": (expect_doc_id in doc_ids) if expect_doc_id else None,
            }
        )
    return checks


def main() -> int:
    load_runtime_config()
    report: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    baseline = versioning.resolve_path("artifacts/faiss_qwen_5000", ROOT)
    pointer = versioning.resolve_pointer_path(None, ROOT)
    versions = versioning.resolve_versions_dir(None, pointer_path=pointer, project_root=ROOT)
    pdf_path = ROOT / "cjch.pdf"
    failures: list[str] = []

    def check(condition: bool, label: str, detail=None) -> None:
        entry = {"label": label, "ok": bool(condition)}
        if detail is not None:
            entry["detail"] = detail
        report.setdefault("checks", []).append(entry)
        if not condition:
            failures.append(label)

    try:
        baseline_files_before = {
            "index.faiss": _file_state(baseline / "index.faiss"),
            "chunks.json": _file_state(baseline / "chunks.json"),
        }
        report["baseline_path"] = str(baseline)
        report["baseline_files_before"] = baseline_files_before

        print("[1/6] Reading the real baseline index...")
        before = _baseline_summary(baseline)
        report["baseline_summary"] = before
        check(before["document_count"] == 5000, "baseline has 5,000 documents", before["document_count"])
        check(before["chunk_count"] == 237185, "baseline has 237,185 chunks", before["chunk_count"])
        check(before["dimension"] == 768, "baseline dimension is 768", before["dimension"])
        docs_before = int(before["document_count"])

        active_info = versioning.resolve_active_index_info(
            baseline, pointer_path=pointer, project_root=ROOT
        )
        report["active_before"] = active_info
        check(active_info["source"] in {"configured", "pointer"}, "active index resolved")

        print("[2/6] Dry run of the new PDF...")
        dry = add_document.add_document_to_corpus(
            pdf_path, dry_run=True, project_root=ROOT
        )
        report["dry_run"] = dry
        new_doc_id = dry["added_document"]["doc_id"]
        new_chunks = int(dry["added_document"]["chunk_count"])
        check(new_chunks > 0, "PDF produced chunks", new_chunks)

        print("[3/6] Adding one PDF, reusing the other 5,000 documents...")
        started = time.perf_counter()
        summary = add_document.add_document_to_corpus(
            pdf_path,
            promote=True,
            version_id=f"add-cjch-{time.strftime('%Y%m%d%H%M%S')}",
            project_root=ROOT,
        )
        elapsed = time.perf_counter() - started
        report["add_summary"] = {
            key: summary.get(key)
            for key in (
                "promoted",
                "version_id",
                "staged_dir",
                "active_index_dir",
                "embedded_chunks",
                "new_chunks",
                "reused_chunks",
                "total_chunks",
                "total_documents",
                "plan",
            )
        }
        report["add_seconds"] = round(elapsed, 1)
        check(summary["promoted"] is True, "version promoted")
        check(
            summary["plan"]["document_count_before"] == docs_before
            and summary["plan"]["document_count_after"] == docs_before + 1,
            "documents 5000 -> 5001 (on the pristine baseline)",
            summary["plan"],
        )
        check(
            summary["plan"]["chunk_count_before"] == 237185,
            "all baseline chunks carried over",
            summary["plan"]["chunk_count_before"],
        )
        check(
            summary["reused_chunks"] == 237185,
            "existing vectors reused (no re-embedding)",
            summary["reused_chunks"],
        )
        check(
            summary["embedded_chunks"] == new_chunks,
            "only the new paper's chunks embedded",
            summary["embedded_chunks"],
        )
        check(
            summary["plan"]["chunk_count_after"] == 237185 + new_chunks,
            "chunk delta equals only the new paper",
            summary["plan"]["chunk_count_after"],
        )
        manifest = versioning.read_manifest(summary["staged_dir"])
        doc_fingerprints = manifest.get("doc_fingerprints") or {}
        check(
            new_doc_id in doc_fingerprints and len(doc_fingerprints) == 5001,
            "manifest fingerprints cover 5,001 documents including the new paper",
            len(doc_fingerprints),
        )
        pointer_data = versioning.read_pointer(pointer, ROOT)
        report["pointer_after_add"] = {
            "active": pointer_data["active"]["version_id"],
            "previous": [item.get("version_id") for item in pointer_data.get("previous") or []],
        }
        check(
            pointer_data["active"]["document_count"] == docs_before + 1,
            "pointer records the new document count",
            pointer_data["active"]["document_count"],
        )
        previous_ids = [
            item.get("version_id") for item in pointer_data.get("previous") or []
        ]
        check(
            "baseline" in previous_ids,
            "baseline rollback target present after promotion",
            previous_ids,
        )
        baseline_files_after = {
            "index.faiss": _file_state(baseline / "index.faiss"),
            "chunks.json": _file_state(baseline / "chunks.json"),
        }
        report["baseline_files_after"] = baseline_files_after
        check(
            baseline_files_before == baseline_files_after,
            "baseline index files untouched",
        )
        new_index_dir = Path(summary["staged_dir"])
        check(
            before["sample_doc_id"] is not None
            and str(new_index_dir) != str(baseline),
            "new version staged separately from the baseline",
        )

        print("[4/6] Search checks against the promoted index...")
        # Query with the new document's own indexed passage so searchability is
        # established without relying on external subject knowledge, then query
        # with a real baseline passage to confirm existing documents survive.
        new_version_chunks = json.loads(
            (new_index_dir / "chunks.json").read_text(encoding="utf-8")
        )
        new_passage = next(
            (
                str(chunk.get("text") or "")
                for chunk in new_version_chunks
                if chunk.get("doc_id") == new_doc_id and str(chunk.get("text") or "").strip()
            ),
            "",
        )
        del new_version_chunks
        search_reports = _search_checks(
            [
                (new_passage[:180], new_doc_id),
                (
                    before["sample_text"][:180]
                    or str(before["sample_title"] or "machine learning"),
                    str(before["sample_doc_id"]),
                ),
            ],
            new_index_dir,
        )
        report["search_new_document"], report["search_existing_document"] = search_reports
        check(
            search_reports[0]["expected_found"] is True,
            "newly added paper appears in promoted-index search",
            search_reports[0]["top_doc_ids"],
        )
        check(
            search_reports[1]["expected_found"] is True,
            "existing baseline document remains searchable",
            search_reports[1]["top_doc_ids"],
        )

        print("[5/6] Rolling back to the baseline and re-promoting...")
        rollback = versioning.rollback_active_index(
            pointer_path=pointer, versions_dir=versions, project_root=ROOT
        )
        report["rollback"] = {
            "active": rollback["active"]["version_id"],
            "index_dir": rollback["index_dir"],
            "rolled_back_from": rollback["rolled_back_from"]["version_id"],
        }
        check(rollback["active"]["version_id"] == "baseline", "rollback activated the baseline")
        resolved_after_rollback = versioning.resolve_active_index_info(
            baseline, pointer_path=pointer, project_root=ROOT
        )
        check(
            Path(resolved_after_rollback["path"]).resolve(strict=False)
            == baseline.resolve(strict=False),
            "resolved active index is the original baseline after rollback",
            resolved_after_rollback,
        )
        check(
            rollback["active"].get("document_count") == docs_before,
            "baseline snapshot still describes 5,000 documents",
        )
        baseline_files_after_rollback = {
            "index.faiss": _file_state(baseline / "index.faiss"),
            "chunks.json": _file_state(baseline / "chunks.json"),
        }
        check(
            baseline_files_before == baseline_files_after_rollback,
            "baseline untouched through promotion and rollback",
        )

        versioning.promote_index(
            new_index_dir,
            pointer_path=pointer,
            versions_dir=versions,
            version_id=summary["version_id"],
            project_root=ROOT,
            expected_dimension=768,
            embedding_model="qwen/qwen3-embedding-8b",
            require_manifest=True,
            baseline_index_path=baseline,
        )
        pointer_data = versioning.read_pointer(pointer, ROOT)
        report["pointer_after_restore"] = {
            "active": pointer_data["active"]["version_id"],
            "previous": [item.get("version_id") for item in pointer_data.get("previous") or []],
        }
        check(
            pointer_data["active"]["version_id"] == summary["version_id"],
            "re-promotion restored the added document",
        )

        print("[6/6] Failure path: invalid upload must not change the active index...")
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid_upload.pdf"
            invalid.write_text("This is not a PDF file.", encoding="utf-8")
            pointer_before_failure = versioning.read_pointer(pointer, ROOT)["active"]["version_id"]
            failed = False
            try:
                add_document.add_document_to_corpus(
                    invalid,
                    promote=True,
                    version_id="invalid-upload-attempt",
                    project_root=ROOT,
                )
            except Exception as exc:  # noqa: BLE001
                failed = True
                report["failure_path_error"] = f"{type(exc).__name__}: {exc}"
            check(failed, "invalid upload raises an error")
            pointer_after_failure = versioning.read_pointer(pointer, ROOT)["active"]["version_id"]
            check(
                pointer_before_failure == pointer_after_failure,
                "failed update leaves the active index untouched",
                {"before": pointer_before_failure, "after": pointer_after_failure},
            )

        report["ok"] = not failures
        report["failures"] = failures
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["failures"] = failures + [f"unhandled: {exc}"]
        report["traceback"] = traceback.format_exc()
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    out_path = ROOT / "artifacts" / "incremental_ingestion_acceptance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for entry in report.get("checks", []):
        marker = "PASS" if entry["ok"] else "FAIL"
        print(f"[{marker}] {entry['label']}" + (f" -> {entry.get('detail')}" if not entry["ok"] and "detail" in entry else ""))
    print()
    print(json.dumps({k: report.get(k) for k in ("ok", "failures", "baseline_summary")}, indent=2, default=str))
    print(f"Report saved to {out_path}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
