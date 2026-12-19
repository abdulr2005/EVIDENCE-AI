# Incremental Corpus Sync and Index Versioning

EVIDENCE-AI 2.0 adds an incremental, resumable corpus synchronization pipeline
and a pointer-based index activation mechanism. It keeps the submitted FAISS
format (`index.faiss` + `chunks.json`), the Qwen3 embedding configuration
(`qwen/qwen3-embedding-8b`, 768 dimensions), and the existing retrieval code
unchanged.

## Safety model

- `artifacts/faiss_qwen_5000` (or whatever `FAISS_INDEX_PATH` points to) is
  treated as **read-only** by the sync and versioning tools. Promotion refuses
  to write, move, or activate an index inside the baseline directory.
- New indexes are built in
  `artifacts/index_versions/.staging/<version_id>/`, validated, and only then
  moved to `artifacts/index_versions/<version_id>/`.
- Activation is a single atomic JSON pointer update at
  `artifacts/active_index.json` (`INDEX_POINTER_PATH`). The pointer records the
  active version, the previous-version stack for rollback, and reverted
  snapshots for audit.
- Previously active version directories are never deleted. Rolling back only
  rewrites the pointer after re-validating the target version.
- If the pointer is missing, malformed, or points to incomplete files, active
  index resolution falls back safely to `FAISS_INDEX_PATH` (or the default
  baseline path). Setting `INDEX_VERSIONING_ENABLED=false` disables pointer
  resolution entirely.

## Directory layout

```text
artifacts/
  faiss_qwen_5000/           # original baseline (read-only)
  active_index.json          # pointer to the active version
  index_versions/
    v20261219T120000Z-a1b2c3/
      index.faiss
      chunks.json
      manifest.json
    .staging/<version_id>/   # in-progress staged index
    .checkpoints/<key>/      # resumable embedding batches
```

`manifest.json` records the embedding model/dimension, document/chunk/vector
counts, corpus fingerprint, document fingerprints, archive selection metadata,
and sync statistics (added/updated/removed/unchanged documents, reused and
newly embedded chunks). It does not contain credentials.

## Incremental sync behavior

`ingestion/sync_corpus.py` compares the JSON article ZIP archive with the active
index:

1. The archive is scanned and each selected member is fingerprinted with
   SHA-256. When the active version was produced by sync, its manifest
   fingerprints classify documents as added, updated, unchanged, or removed
   without re-chunking unchanged articles.
2. For legacy indexes without fingerprints, chunk-level comparison is used when
   a tokenizer is available. If no tokenizer is supplied during a dry run,
   document-level pessimistic planning is reported; the real build still reuses
   unchanged chunk embeddings by matching `chunk_id` and exact chunk text.
3. Only new or changed chunk texts are sent to the embedding provider. Reused
   chunks reconstruct their normalized vectors from the active FAISS index.
4. New chunks are embedded in bounded batches with retries. Each batch is
   written atomically to a resumable checkpoint keyed by the new-chunk set and
   embedding model/dimension. If embedding fails midway, the active pointer is
   untouched and rerunning the same sync resumes from the saved batches.
5. The staged index is written, its manifest validated, and the output index is
   checked for vector/chunk count agreement, unique non-empty chunk IDs/doc IDs,
   non-empty text, finite non-zero sampled vectors, and dimension/model
   consistency. Only a valid index can be promoted.
6. Running sync again with no archive changes is a strict no-op: no embedding
   calls, no staged files, and no pointer update. `--force` builds a new version
   from the same corpus.
7. Full-archive sync drops documents no longer present in the archive. Subset
   syncs (`--doc-ids` or `--limit`) preserve all unselected indexed documents.

## Commands

Dry run (no writes, no embeddings, works with the manifest fast path):

```powershell
python -m ingestion.sync_corpus --archive data/raw/articles_json.zip --dry-run
```

Build and validate a staged index without activating it:

```powershell
python -m ingestion.sync_corpus --archive data/raw/articles_json.zip --version-id v20261219
```

Build, validate, and activate the new version:

```powershell
python -m ingestion.sync_corpus --archive data/raw/articles_json.zip --promote
```

Bound a sync to selected documents while preserving the rest of the index:

```powershell
python -m ingestion.sync_corpus --archive data/raw/articles_json.zip --doc-ids S001,S002 --promote
python -m ingestion.sync_corpus --archive data/raw/articles_json.zip --limit 100 --promote
```

Manage versions and rollback:

```powershell
python -m ingestion.index_versioning status
python -m ingestion.index_versioning list
python -m ingestion.index_versioning validate --index artifacts/index_versions/<version_id> --require-manifest
python -m ingestion.index_versioning promote --version-id <staged_version_id>
python -m ingestion.index_versioning rollback
python -m ingestion.index_versioning rollback --to <previous_version_id>
```

All commands accept `--pointer PATH` and `--versions-dir PATH` overrides plus
`--json` for machine-readable output. `--dry-run` cannot be combined with
`--promote`.

## Configuration variables

Only variable names are documented here; no values or secrets are committed:

- `ELSEVIER_ARCHIVE_PATH` — JSON article ZIP archive used as the sync source.
- `FAISS_INDEX_PATH` — fallback/baseline index directory when no valid pointer
  exists.
- `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` — Qwen3 embedding model/dimension
  (defaults are retained).
- `INDEX_VERSIONING_ENABLED` — pointer-based resolution flag (default true).
- `INDEX_POINTER_PATH` — active pointer JSON path (default
  `artifacts/active_index.json`).
- `INDEX_VERSIONS_DIR` — version directory root (default
  `artifacts/index_versions`).

## Pointer format

```json
{
  "schema_version": 1,
  "active": {
    "version_id": "20261219T120000Z-a1b2c3",
    "index_path": "index_versions/20261219T120000Z-a1b2c3",
    "activated_at": "2026-12-19T12:00:00+00:00",
    "chunk_count": 123,
    "vector_count": 123,
    "document_count": 10,
    "dimension": 768,
    "embedding_model": "qwen/qwen3-embedding-8b",
    "corpus_fingerprint": "...",
    "chunks_sha256": "..."
  },
  "previous": [],
  "reverted": [],
  "updated_at": "2026-12-19T12:00:00+00:00"
}
```

## Limitations

- Sync is a single-writer CLI workflow; it does not implement distributed
  locking for concurrent sync/promote invocations.
- Embedding a very large first sync still requires calling the configured
  OpenRouter embedding provider for every new chunk; unchanged chunks are not
  re-embedded.
- Old version directories are retained for rollback and are not pruned
  automatically; administrators should remove obsolete local artifacts
  deliberately after confirming rollback is no longer needed.
- The sync pipeline covers the JSON article archive corpus. PDF OCR/layout
  handling and claim-verification calibration are separate phases.
