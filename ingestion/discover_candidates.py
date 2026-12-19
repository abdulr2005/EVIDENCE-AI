"""Provider-driven discovery and review queue for new corpus candidates.

This module implements the discovery half of the incremental corpus pipeline:
saved research topics/queries are run against the configured scholarly
providers (OpenAlex, Crossref, Europe PMC), results are normalized and
compared against the active local index and the existing queue, and genuinely
new records are appended to a local review queue.

Safety rules enforced here:

- Only bibliographic metadata and abstracts are ever requested. No publisher
  PDFs are downloaded, and no paywalls are bypassed. Queue records therefore
  carry ``availability`` of ``abstract`` or ``metadata_only`` only.
- The active index and its pointer are never modified. The queue is a plain
  JSON file under an ignored artifacts path.
- The queue is the default landing place for candidates (status ``pending``).
  Approval/rejection is an explicit review decision; even approved records
  remain discovery records and are *not* treated as indexed full text. Full
  text can only enter the index through the authorized archive sync path
  (``ingestion.sync_corpus``).
- Re-running the same discovery is idempotent: duplicates against the corpus,
  the queue, or other providers in the same run are skipped.
- ``--dry-run`` performs no writes at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from app.services.evidence_fusion import (
    normalize_doi_key,
    normalize_title_key,
    source_identity_keys,
)
from ingestion import index_versioning as versioning
from research.providers import base as provider_base
from research.providers import registry as provider_registry

DEFAULT_QUEUE_PATH = "artifacts/discovery/candidate_queue.json"
QUEUE_SCHEMA_VERSION = 1
MAX_QUERIES = 25
MAX_QUERY_CHARS = 800
MAX_ABSTRACT_CHARS = 1200
CANDIDATE_STATUSES = ("pending", "approved", "rejected")


def _utc_now_iso() -> str:
    return versioning.utc_now_iso()


def _resolve_against_root(value: Any, root: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = root / path
    return path


# ---------------------------------------------------------------------------
# Corpus comparison
# ---------------------------------------------------------------------------


def load_corpus_identity_keys(index_dir: Any) -> set[str]:
    """Collect de-duplication keys for every chunk in an index directory.

    Uses DOI, provider IDs, normalized title, and document ID keys from
    ``chunks.json``. A missing or unreadable file yields an empty set so the
    caller degrades to queue-only de-duplication.
    """
    chunks_path = Path(index_dir) / "chunks.json"
    keys: set[str] = set()
    try:
        with chunks_path.open("r", encoding="utf-8") as handle:
            chunks = json.load(handle)
    except (OSError, ValueError):
        return keys
    if not isinstance(chunks, list):
        return keys
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        keys.update(source_identity_keys(chunk))
    return keys


# ---------------------------------------------------------------------------
# Queue persistence
# ---------------------------------------------------------------------------


def empty_queue() -> dict[str, Any]:
    return {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "created_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
        "candidates": [],
    }


def load_queue(queue_path: Any) -> dict[str, Any]:
    """Load the review queue, tolerating a missing or malformed file."""
    path = Path(queue_path)
    if not path.exists():
        return empty_queue()
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return empty_queue()
    if not isinstance(payload, dict):
        return empty_queue()
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    queue = {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "created_at": payload.get("created_at") or _utc_now_iso(),
        "updated_at": payload.get("updated_at") or _utc_now_iso(),
        "candidates": [item for item in candidates if isinstance(item, dict)],
    }
    return queue


def save_queue(queue_path: Any, queue: dict[str, Any]) -> None:
    """Atomically persist the review queue."""
    path = Path(queue_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(queue)
    payload["schema_version"] = QUEUE_SCHEMA_VERSION
    payload["updated_at"] = _utc_now_iso()
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        delete=False,
        dir=str(path.parent),
        prefix=path.name + ".",
        suffix=".tmp",
    )
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise
    queue["updated_at"] = payload["updated_at"]


def queue_identity_keys(candidate: dict[str, Any]) -> set[str]:
    return set(source_identity_keys(candidate))


def _queue_identity_index(queue: dict[str, Any]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for candidate in queue.get("candidates", []):
        candidate_id = str(candidate.get("candidate_id") or "").strip()
        if not candidate_id:
            continue
        index[candidate_id] = queue_identity_keys(candidate)
    return index


def _matching_candidate_id(
    keys: set[str],
    identity_index: dict[str, set[str]],
) -> Optional[str]:
    for candidate_id, existing_keys in identity_index.items():
        if keys and existing_keys.intersection(keys):
            return candidate_id
    return None


# ---------------------------------------------------------------------------
# Candidate construction
# ---------------------------------------------------------------------------


def candidate_id_for(source: dict[str, Any]) -> str:
    """Build a stable candidate ID from the strongest real identifier."""
    keys = source_identity_keys(source)
    if keys:
        material = keys[0]
    else:
        material = json.dumps(
            {
                "title": source.get("title"),
                "year": source.get("year") or source.get("publication_year"),
                "provider": source.get("provider"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    digest = hashlib.sha256(material.encode("utf-8", errors="ignore")).hexdigest()
    return f"cand-{digest[:16]}"


def _clean_authors(authors: Any) -> list[str]:
    if isinstance(authors, (list, tuple)):
        values = authors
    elif isinstance(authors, str):
        values = [part for part in authors.split(",")]
    else:
        return []
    cleaned: list[str] = []
    for author in values:
        text = str(author or "").strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned[:40]


def candidate_from_source(
    source: dict[str, Any],
    *,
    matched_query: str,
    retrieved_at: Optional[str] = None,
) -> dict[str, Any]:
    """Build a review-queue record from a normalized provider source.

    Missing fields stay missing; nothing is invented. Availability is capped
    at ``abstract`` because these adapters never retrieve full text.
    """
    availability = str(source.get("availability") or "metadata_only")
    if availability not in {"abstract", "metadata_only"}:
        availability = "metadata_only"
    excerpt = str(source.get("excerpt") or source.get("abstract") or "").strip()
    if len(excerpt) > MAX_ABSTRACT_CHARS:
        excerpt = excerpt[: MAX_ABSTRACT_CHARS - 1].rstrip() + "…"
    year = source.get("year") or source.get("publication_year")
    providers = source.get("providers")
    if not isinstance(providers, (list, tuple)) or not providers:
        provider = str(source.get("provider") or "").strip()
        providers = [provider] if provider else []
    provider_ids = source.get("provider_ids")
    if not isinstance(provider_ids, dict):
        provider_ids = {}
    doi = normalize_doi_key(source.get("doi"))
    now = retrieved_at or _utc_now_iso()
    return {
        "candidate_id": candidate_id_for(source),
        "title": str(source.get("title") or "Untitled").strip() or "Untitled",
        "authors": _clean_authors(source.get("authors")),
        "year": int(year) if isinstance(year, int) else None,
        "venue": str(source.get("venue") or "").strip() or None,
        "doi": doi,
        "url": str(source.get("url") or "").strip() or None,
        "availability": availability,
        "abstract_excerpt": excerpt or None,
        "providers": [str(item).strip() for item in providers if str(item).strip()],
        "provider_ids": {
            str(key).strip(): str(value).strip()
            for key, value in provider_ids.items()
            if str(key).strip() and str(value).strip()
        },
        "matched_queries": [matched_query] if matched_query else [],
        "retrieved_at": now,
        "status": "pending",
        "decided_at": None,
        "decision_note": None,
        "full_text_fetched": False,
    }


# ---------------------------------------------------------------------------
# Discovery run
# ---------------------------------------------------------------------------


def clean_queries(queries: Iterable[Any]) -> list[str]:
    cleaned: list[str] = []
    for value in queries or []:
        text = " ".join(str(value or "").split()).strip()[:MAX_QUERY_CHARS]
        if text and text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        raise ValueError("At least one non-empty discovery query is required.")
    if len(cleaned) > MAX_QUERIES:
        raise ValueError(f"Too many discovery queries (maximum {MAX_QUERIES}).")
    return cleaned


def load_discovery_provider_config(
    *,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    mailto: Optional[str] = None,
) -> provider_base.ProviderConfig:
    """Build provider settings from the shared EXTERNAL_SEARCH_* variables."""
    def _env_float(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return default

    def _env_int(name: str, default: int) -> int:
        try:
            return int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return default

    return provider_base.ProviderConfig(
        timeout=timeout if timeout is not None else _env_float("EXTERNAL_SEARCH_TIMEOUT_SECONDS", 10.0),
        max_retries=max_retries if max_retries is not None else _env_int("EXTERNAL_SEARCH_MAX_RETRIES", 2),
        cache_ttl=_env_int("EXTERNAL_SEARCH_CACHE_TTL_SECONDS", 3600),
        mailto=mailto if mailto is not None else os.getenv("EXTERNAL_SEARCH_MAILTO") or None,
    )


def build_discovery_providers(
    providers: Optional[Iterable[str]] = None,
    *,
    config: Optional[provider_base.ProviderConfig] = None,
) -> list[provider_base.ScholarlyProvider]:
    names = provider_registry.normalize_provider_names(providers)
    return provider_registry.build_providers(names, config=config or load_discovery_provider_config())


def discover_candidates(
    queries: Iterable[Any],
    *,
    provider_instances: Optional[Iterable[provider_base.ScholarlyProvider]] = None,
    providers: Optional[Iterable[str]] = None,
    limit: int = provider_base.DEFAULT_MAX_RESULTS,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    queue_path: Any = None,
    index_dir: Any = None,
    project_root: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run discovery queries and append genuinely new candidates to the queue.

    Returns a summary dict describing queries, per-provider result counts,
    additions, skips, provider errors, and the queue location/status.
    """
    root = Path(project_root) if project_root is not None else versioning.PROJECT_ROOT
    resolved_queue_path = _resolve_against_root(
        queue_path if queue_path is not None else os.getenv("DISCOVERY_QUEUE_PATH", DEFAULT_QUEUE_PATH),
        root,
    )
    if index_dir is None:
        index_dir = versioning.resolve_active_index_path(project_root=root)
    bounded_limit = min(max(int(limit), 1), provider_base.MAX_RESULTS_LIMIT)
    cleaned_queries = clean_queries(queries)
    instances = list(provider_instances) if provider_instances is not None else build_discovery_providers(providers)
    if not instances:
        raise ValueError("No scholarly providers are available for discovery.")

    queue = load_queue(resolved_queue_path)
    corpus_keys = load_corpus_identity_keys(index_dir)
    identity_index = _queue_identity_index(queue)

    summary: dict[str, Any] = {
        "queries": cleaned_queries,
        "providers": [getattr(item, "name", "provider") for item in instances],
        "limit": bounded_limit,
        "year_from": year_from,
        "year_to": year_to,
        "queue_path": str(resolved_queue_path),
        "index_dir": str(index_dir),
        "dry_run": bool(dry_run),
        "added": [],
        "skipped_in_corpus": 0,
        "skipped_existing": 0,
        "skipped_duplicate_in_run": 0,
        "provider_results": {},
        "errors": [],
    }

    seen_keys: set[str] = set()
    seen_candidate_ids: set[str] = set()
    for provider in instances:
        provider_name = str(getattr(provider, "name", "provider"))
        summary["provider_results"].setdefault(provider_name, {})
        for query in cleaned_queries:
            try:
                response = provider.search(
                    query,
                    limit=bounded_limit,
                    year_from=year_from,
                    year_to=year_to,
                )
            except Exception as exc:  # provider failures must not abort the run
                summary["errors"].append(
                    {
                        "provider": provider_name,
                        "query": query,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                summary["provider_results"][provider_name][query] = 0
                continue
            sources = list(getattr(response, "sources", []) or [])
            summary["provider_results"][provider_name][query] = len(sources)
            for source in sources:
                if not isinstance(source, dict):
                    continue
                keys = set(source_identity_keys(source))
                if keys and keys.intersection(corpus_keys):
                    summary["skipped_in_corpus"] += 1
                    continue
                if keys and keys.intersection(seen_keys):
                    summary["skipped_duplicate_in_run"] += 1
                    continue
                existing_id = _matching_candidate_id(keys, identity_index)
                if existing_id is not None:
                    summary["skipped_existing"] += 1
                    candidate = next(
                        (
                            item
                            for item in queue["candidates"]
                            if item.get("candidate_id") == existing_id
                        ),
                        None,
                    )
                    if candidate is not None and query not in candidate.setdefault("matched_queries", []):
                        candidate["matched_queries"].append(query)
                        summary.setdefault("updated_matched_queries", []).append(existing_id)
                    continue
                candidate = candidate_from_source(source, matched_query=query)
                candidate_id = candidate["candidate_id"]
                if candidate_id in identity_index or candidate_id in seen_candidate_ids:
                    summary["skipped_existing"] += 1
                    continue
                if not dry_run:
                    queue["candidates"].append(candidate)
                    identity_index[candidate_id] = queue_identity_keys(candidate)
                if keys:
                    seen_keys.update(keys)
                seen_candidate_ids.add(candidate_id)
                summary["added"].append(
                    {
                        "candidate_id": candidate_id,
                        "title": candidate["title"],
                        "doi": candidate["doi"],
                        "year": candidate["year"],
                        "availability": candidate["availability"],
                        "providers": candidate["providers"],
                        "matched_query": query,
                    }
                )

    if not dry_run and (summary["added"] or summary.get("updated_matched_queries")):
        save_queue(resolved_queue_path, queue)
    summary["queue_summary"] = queue_summary(queue)
    summary["queue_size"] = len(queue["candidates"])
    return summary


# ---------------------------------------------------------------------------
# Review decisions
# ---------------------------------------------------------------------------


def queue_summary(queue: dict[str, Any]) -> dict[str, int]:
    counts = {status: 0 for status in CANDIDATE_STATUSES}
    for candidate in queue.get("candidates", []):
        status = str(candidate.get("status") or "pending")
        if status not in counts:
            status = "pending"
        counts[status] += 1
    counts["total"] = sum(counts[status] for status in CANDIDATE_STATUSES)
    return counts


def _resolve_candidate_ids(queue: dict[str, Any], identifiers: Iterable[Any]) -> tuple[list[str], list[str]]:
    known = [
        str(candidate.get("candidate_id"))
        for candidate in queue.get("candidates", [])
        if candidate.get("candidate_id")
    ]
    matched: list[str] = []
    missing: list[str] = []
    for raw in identifiers:
        value = str(raw or "").strip()
        if not value:
            continue
        if value in known:
            if value not in matched:
                matched.append(value)
            continue
        prefix_matches = [item for item in known if item.startswith(value)]
        if len(prefix_matches) == 1:
            if prefix_matches[0] not in matched:
                matched.append(prefix_matches[0])
        else:
            missing.append(value)
    return matched, missing


def update_candidate_status(
    queue: dict[str, Any],
    identifiers: Iterable[Any],
    *,
    status: str,
    note: Optional[str] = None,
    decided_at: Optional[str] = None,
) -> dict[str, Any]:
    """Apply a review decision (approved/rejected) to queue candidates."""
    if status not in {"approved", "rejected"}:
        raise ValueError("status must be 'approved' or 'rejected'.")
    matched, missing = _resolve_candidate_ids(queue, identifiers)
    if not matched:
        return {"updated": [], "missing": missing, "status": status}
    now = decided_at or _utc_now_iso()
    cleaned_note = " ".join(str(note or "").split()).strip()[:500] or None
    for candidate in queue.get("candidates", []):
        if candidate.get("candidate_id") in matched:
            candidate["status"] = status
            candidate["decided_at"] = now
            candidate["decision_note"] = cleaned_note
    return {"updated": matched, "missing": missing, "status": status, "decided_at": now}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_queries_file(path: Any) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _format_summary(summary: dict[str, Any]) -> str:
    lines = [
        "Discovery run" + (" (dry run; no writes)" if summary.get("dry_run") else ""),
        f"  Queries: {', '.join(summary.get('queries', []))}",
        f"  Providers: {', '.join(summary.get('providers', []))}",
        f"  New candidates added: {len(summary.get('added', []))}",
        f"  Skipped (already in local corpus): {summary.get('skipped_in_corpus', 0)}",
        f"  Skipped (already in queue): {summary.get('skipped_existing', 0)}",
        f"  Skipped (duplicate within run): {summary.get('skipped_duplicate_in_run', 0)}",
        f"  Queue: {summary.get('queue_path')} ({summary.get('queue_size', 0)} records)",
    ]
    counts = summary.get("queue_summary") or {}
    lines.append(
        "  Queue status: "
        f"pending={counts.get('pending', 0)} approved={counts.get('approved', 0)} "
        f"rejected={counts.get('rejected', 0)}"
    )
    errors = summary.get("errors") or []
    if errors:
        lines.append(f"  Provider errors: {len(errors)}")
        for error in errors[:5]:
            lines.append(
                f"    - {error.get('provider')} / {error.get('query')}: {error.get('error')}"
            )
    for item in summary.get("added", [])[:20]:
        lines.append(
            f"    + {item['candidate_id']} | {item['title'][:80]} | "
            f"{item.get('year') or 'n.d.'} | {item.get('availability')}"
        )
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Discover new scholarly records for the corpus review queue "
            "(metadata/abstract only; never downloads full text)."
        )
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="Discovery topic/query. Repeat for multiple queries.",
    )
    parser.add_argument(
        "--queries-file",
        default=None,
        help="Text file with one discovery query per line.",
    )
    parser.add_argument(
        "--providers",
        default=os.getenv("EXTERNAL_SEARCH_PROVIDERS", "openalex,crossref,europepmc"),
        help="Comma-separated providers (default: EXTERNAL_SEARCH_PROVIDERS).",
    )
    parser.add_argument("--limit", type=int, default=5, help="Results per provider per query (1-10).")
    parser.add_argument("--year-from", type=int, default=None, help="Earliest publication year.")
    parser.add_argument("--year-to", type=int, default=None, help="Latest publication year.")
    parser.add_argument(
        "--queue-path",
        default=os.getenv("DISCOVERY_QUEUE_PATH", DEFAULT_QUEUE_PATH),
        help=f"Review queue JSON path (default: {DEFAULT_QUEUE_PATH}).",
    )
    parser.add_argument(
        "--index-dir",
        default=None,
        help="Active index directory for corpus comparison (default: pointer resolution).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report proposed additions without writing the queue.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print queue status and exit (no network access).",
    )
    parser.add_argument(
        "--approve",
        nargs="+",
        default=None,
        metavar="ID",
        help="Mark candidate ID(s) (or unique prefixes) as approved.",
    )
    parser.add_argument(
        "--reject",
        nargs="+",
        default=None,
        metavar="ID",
        help="Mark candidate ID(s) (or unique prefixes) as rejected.",
    )
    parser.add_argument("--note", default=None, help="Optional decision note for approve/reject.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = versioning.PROJECT_ROOT
    queue_path = _resolve_against_root(args.queue_path, root)

    if args.status or args.approve or args.reject:
        queue = load_queue(queue_path)
        payload: dict[str, Any] = {
            "queue_path": str(queue_path),
            "queue_summary": queue_summary(queue),
        }
        if args.approve:
            result = update_candidate_status(queue, args.approve, status="approved", note=args.note)
            payload["approve"] = result
        if args.reject:
            result = update_candidate_status(queue, args.reject, status="rejected", note=args.note)
            payload["reject"] = result
        if args.approve or args.reject:
            missing = list(payload.get("approve", {}).get("missing", [])) + list(
                payload.get("reject", {}).get("missing", [])
            )
            updated = list(payload.get("approve", {}).get("updated", [])) + list(
                payload.get("reject", {}).get("updated", [])
            )
            if updated:
                save_queue(queue_path, queue)
            if not updated:
                print(
                    "Error: no candidates matched: " + ", ".join(missing),
                    file=sys.stderr,
                )
                return 2
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            counts = payload["queue_summary"]
            print(f"Queue: {payload['queue_path']}")
            print(
                "  pending={pending} approved={approved} rejected={rejected} total={total}".format(
                    **counts
                )
            )
            for action in ("approve", "reject"):
                if action in payload:
                    print(
                        f"  {action}: updated={len(payload[action]['updated'])} "
                        f"missing={len(payload[action]['missing'])}"
                    )
        return 0

    queries = list(args.query or [])
    if args.queries_file:
        try:
            queries.extend(_read_queries_file(args.queries_file))
        except OSError as exc:
            print(f"Error: cannot read queries file: {exc}", file=sys.stderr)
            return 2
    try:
        summary = discover_candidates(
            queries,
            providers=provider_registry.normalize_provider_names(args.providers),
            limit=args.limit,
            year_from=args.year_from,
            year_to=args.year_to,
            queue_path=queue_path,
            index_dir=args.index_dir,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(_format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
