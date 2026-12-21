"""Tests for provider-driven discovery and the candidate review queue.

All tests use deterministic fake providers; no network access is performed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingestion import discover_candidates as discovery
from research.providers import base as provider_base


class FakeProvider(provider_base.ScholarlyProvider):
    """Deterministic provider double that never touches the network."""

    def __init__(self, name: str, sources_by_query: dict | None = None, *, error: Exception | None = None):
        super().__init__(provider_base.ProviderConfig())
        self.name = name
        self._sources_by_query = sources_by_query or {}
        self._error = error
        self.calls: list[tuple] = []

    def search(self, query, *, limit=5, year_from=None, year_to=None, use_cache=True):
        self.calls.append((query, limit, year_from, year_to))
        if self._error is not None:
            raise self._error
        sources = [dict(item) for item in self._sources_by_query.get(query, [])]
        return provider_base.ProviderResponse(
            provider=self.name,
            query=query,
            sources=sources,
            raw_count=len(sources),
        )


def _source(**overrides):
    payload = {
        "provider": "fake",
        "title": "Reliable discovery of candidate research records",
        "authors": ["A. Author", "B. Author"],
        "year": 2024,
        "doi": "10.1000/example",
        "url": "https://example.org/paper",
        "abstract": "We present a deterministic discovery pipeline for testing.",
    }
    payload.update(overrides)
    return provider_base.build_external_source(**payload)


def _write_corpus_index(tmp_path: Path, chunks: list[dict]) -> Path:
    index_dir = tmp_path / "active_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    return index_dir


def test_discovery_adds_new_candidates_and_is_idempotent(tmp_path):
    index_dir = _write_corpus_index(
        tmp_path,
        [
            {"chunk_id": "c1", "doc_id": "S001", "title": "Already indexed paper", "doi": "10.1000/indexed"},
        ],
    )
    queue_path = tmp_path / "queue" / "candidate_queue.json"

    indexed = _source(title="Already indexed paper", doi="10.1000/indexed")
    new_a = _source(title="Novel protein folding prediction with transformers", doi="10.1000/new-a")
    new_b = _source(
        title="Novel protein folding prediction with transformers",
        doi=None,
        provider="crossref",
    )
    provider = FakeProvider("fake", {"folding": [indexed, new_a, new_b]})

    summary = discovery.discover_candidates(
        ["folding"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    assert summary["skipped_in_corpus"] == 1
    assert summary["skipped_duplicate_in_run"] == 1  # same title via a second provider
    assert len(summary["added"]) == 1
    assert summary["queue_size"] == 1

    queue = discovery.load_queue(queue_path)
    candidate = queue["candidates"][0]
    assert candidate["doi"] == "10.1000/new-a"
    assert candidate["status"] == "pending"
    assert candidate["full_text_fetched"] is False
    assert candidate["availability"] in {"abstract", "metadata_only"}

    # Re-running the identical discovery must not duplicate queue records.
    second = discovery.discover_candidates(
        ["folding"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    assert second["added"] == []
    assert second["skipped_existing"] == 2  # DOI match plus title match on the queued record
    assert second["skipped_in_corpus"] == 1
    assert discovery.load_queue(queue_path)["candidates"] == queue["candidates"]


def test_discovery_records_matched_queries_on_repeat_runs(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    source = _source(doi="10.1000/multi-query")
    provider = FakeProvider("fake", {"first topic": [source], "second topic": [source]})

    first = discovery.discover_candidates(
        ["first topic"], provider_instances=[provider],
        queue_path=queue_path, index_dir=index_dir, project_root=tmp_path,
    )
    assert len(first["added"]) == 1

    second = discovery.discover_candidates(
        ["second topic"], provider_instances=[provider],
        queue_path=queue_path, index_dir=index_dir, project_root=tmp_path,
    )
    assert second["added"] == []
    assert second["skipped_existing"] == 1
    queue = discovery.load_queue(queue_path)
    assert queue["candidates"][0]["matched_queries"] == ["first topic", "second topic"]


def test_dry_run_does_not_write_queue(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    provider = FakeProvider("fake", {"topic": [_source(doi="10.1000/dry")]})

    summary = discovery.discover_candidates(
        ["topic"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert len(summary["added"]) == 1
    assert not queue_path.exists()

    # Duplicates within a dry run are still collapsed.
    duplicate_run = discovery.discover_candidates(
        ["topic"],
        provider_instances=[FakeProvider("fake", {"topic": [_source(doi="10.1000/dry"), _source(doi="10.1000/dry")]})],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
        dry_run=True,
    )
    assert len(duplicate_run["added"]) == 1
    assert duplicate_run["skipped_duplicate_in_run"] == 1
    assert not queue_path.exists()


def test_provider_failure_yields_partial_results_and_errors(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    failing = FakeProvider("failing", error=provider_base.ProviderRequestError("failing HTTP 503"))
    working = FakeProvider("working", {"topic": [_source(doi="10.1000/partial")]})

    summary = discovery.discover_candidates(
        ["topic"],
        provider_instances=[failing, working],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    assert len(summary["errors"]) == 1
    assert summary["errors"][0]["provider"] == "failing"
    assert len(summary["added"]) == 1
    assert discovery.load_queue(queue_path)["candidates"][0]["doi"] == "10.1000/partial"


def test_missing_metadata_is_not_fabricated(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    sparse = provider_base.build_external_source(
        provider="openalex",
        title="Sparse record without identifiers",
        authors=None,
        year=None,
        venue=None,
        doi=None,
        url=None,
        abstract=None,
    )
    provider = FakeProvider("openalex", {"topic": [sparse]})

    discovery.discover_candidates(
        ["topic"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    candidate = discovery.load_queue(queue_path)["candidates"][0]
    assert candidate["year"] is None
    assert candidate["doi"] is None
    assert candidate["url"] is None
    assert candidate["venue"] is None
    assert candidate["abstract_excerpt"] is None
    assert candidate["authors"] == []
    assert candidate["availability"] == "metadata_only"
    assert candidate["full_text_fetched"] is False


def test_external_availability_is_capped_at_abstract(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    source = _source(doi="10.1000/capped")
    source["availability"] = "full_text"  # must never be trusted from a provider record
    provider = FakeProvider("fake", {"topic": [source]})

    discovery.discover_candidates(
        ["topic"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    candidate = discovery.load_queue(queue_path)["candidates"][0]
    assert candidate["availability"] in {"abstract", "metadata_only"}


def test_queue_tolerates_missing_and_malformed_files(tmp_path):
    missing = tmp_path / "missing.json"
    queue = discovery.load_queue(missing)
    assert queue["candidates"] == []

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert discovery.load_queue(corrupt)["candidates"] == []

    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"candidates": "nope"}), encoding="utf-8")
    assert discovery.load_queue(wrong_shape)["candidates"] == []


def test_update_candidate_status_and_summary(tmp_path):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    provider = FakeProvider(
        "fake",
        {"topic": [_source(doi="10.1000/one"), _source(doi="10.1000/two", title="Second distinct record about testing")]},
    )
    discovery.discover_candidates(
        ["topic"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    queue = discovery.load_queue(queue_path)
    first_id, second_id = (item["candidate_id"] for item in queue["candidates"])

    approved = discovery.update_candidate_status(queue, [first_id[:12]], status="approved", note="relevant to project")
    assert approved["updated"] == [first_id]
    rejected = discovery.update_candidate_status(queue, [second_id], status="rejected")
    assert rejected["updated"] == [second_id]
    discovery.save_queue(queue_path, queue)

    reloaded = discovery.load_queue(queue_path)
    by_id = {item["candidate_id"]: item for item in reloaded["candidates"]}
    assert by_id[first_id]["status"] == "approved"
    assert by_id[first_id]["decision_note"] == "relevant to project"
    assert by_id[second_id]["status"] == "rejected"
    counts = discovery.queue_summary(reloaded)
    assert counts == {"pending": 0, "approved": 1, "rejected": 1, "total": 2}

    with pytest.raises(ValueError):
        discovery.update_candidate_status(reloaded, [first_id], status="maybe")


def test_clean_queries_validation():
    assert discovery.clean_queries(["  topic  ", "topic", ""]) == ["topic"]
    with pytest.raises(ValueError):
        discovery.clean_queries([])
    with pytest.raises(ValueError):
        discovery.clean_queries([f"topic {index}" for index in range(discovery.MAX_QUERIES + 1)])


def test_cli_status_approve_reject_flow(tmp_path, capsys):
    index_dir = _write_corpus_index(tmp_path, [])
    queue_path = tmp_path / "candidate_queue.json"
    provider = FakeProvider("fake", {"topic": [_source(doi="10.1000/cli")]})
    discovery.discover_candidates(
        ["topic"],
        provider_instances=[provider],
        queue_path=queue_path,
        index_dir=index_dir,
        project_root=tmp_path,
    )
    candidate_id = discovery.load_queue(queue_path)["candidates"][0]["candidate_id"]

    exit_code = discovery.main(["--status", "--queue-path", str(queue_path), "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["queue_summary"]["pending"] == 1

    exit_code = discovery.main(
        ["--approve", candidate_id, "--note", "looks relevant", "--queue-path", str(queue_path)]
    )
    assert exit_code == 0
    assert discovery.load_queue(queue_path)["candidates"][0]["status"] == "approved"

    exit_code = discovery.main(["--reject", "cand-does-not-exist", "--queue-path", str(queue_path)])
    assert exit_code == 2


def test_cli_rejects_empty_queries_without_network(tmp_path):
    exit_code = discovery.main(
        ["--queue-path", str(tmp_path / "queue.json"), "--index-dir", str(tmp_path)]
    )
    assert exit_code == 1


def test_corpus_keys_loaded_from_chunks_json(tmp_path):
    index_dir = _write_corpus_index(
        tmp_path,
        [
            {"chunk_id": "c1", "doc_id": "S1", "doi": "https://doi.org/10.1000/X", "title": "A sufficiently long indexed title"},
            "not a chunk",
        ],
    )
    keys = discovery.load_corpus_identity_keys(index_dir)
    assert "doi:10.1000/x" in keys
    assert "doc:s1" in keys
    assert any(key.startswith("title:") for key in keys)
    assert discovery.load_corpus_identity_keys(tmp_path / "does-not-exist") == set()
