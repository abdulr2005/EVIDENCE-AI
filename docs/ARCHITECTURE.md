# EVIDENCE-AI 2.0 / Verity Research: Architecture

## Scope and implementation boundary

This document describes the source currently present on the `feature/evidence-ai-2.0`
branch. The Streamlit entry point is `app.py`; the app title is “Verity Research.”
The application routes to the Workspace, Research Assistant, Literature Explorer
(Research Library), Claim Verification, Review My Research, External Research,
Settings, and Paper Details page functions. `app/ui/pages/dashboard.py` exists in
the tree but is not in the current route map. The current source is authoritative
where older reports or notebook notes disagree.

The application remains a single-process Streamlit app. The UI calls application
services; page files do not implement retrieval, provider, OCR, indexing, or model
logic directly. There are two model service boundaries: OpenRouter is used for
text embeddings and configured chat-model generation/extraction; DeBERTa inference
is loaded from a local checkpoint. FAISS indexes and the associated JSON passages
are local files. Streamlit version 1.65 is pinned in the local environment; the
redesign uses supported Streamlit primitives plus escaped HTML/CSS and does not
require Components V2, so it keeps working if the optional custom-component API is
unavailable.

## Complete system architecture

```mermaid
flowchart LR
    User[Researcher] --> Streamlit[Streamlit app.py]
    Streamlit --> Pages[app/ui/pages]
    Pages --> UIComponents[app/ui/components and app/styles/theme.py]
    Pages --> Renderer[response_renderer: structured blocks and source cards]
    Renderer --> Schema[response_schema: validated responses and sources]
    Pages --> Services[app/services]
    Services --> History[Session state: bounded chats and active PDF context]
    Services --> Planner[query_planner: local deterministic plan]
    Services --> AgentService[app/services/agent.py]
    AgentService --> Runtime[agent/runtime.py]
    Runtime --> Graph[LangGraph workflow]
    Graph --> Retrieval[retrieval/retriever.py]
    Retrieval --> Embeddings[OpenRouter Qwen3 embeddings]
    Embeddings --> IndexResolve[index_versioning: pointer resolution]
    IndexResolve --> FAISS[(Local FAISS index)]
    FAISS --> ChunkJSON[(chunks.json passage metadata)]
    Graph --> ExternalSearch[scholarly_search + research/providers]
    ExternalSearch --> Fusion[evidence_fusion]
    Fusion --> Renderer
    Graph --> Relevance[Local relevance gate]
    Relevance --> DeBERTa[Local SciFact DeBERTa checkpoint]
    DeBERTa --> Calibration[Optional guarded calibration]
    Graph --> ChatModel[OpenRouter chat model]
    ChatModel --> Renderer
    Pages --> PDFService[app/services/pdf.py]
    PDFService --> PDFLoader[ingestion/pdf_loader: native text, optional OCR, tables, equations]
    PDFLoader --> StructuredChunks[structured_chunks: typed chunks]
    StructuredChunks --> Consent{Explicit consent in document chat}
    Consent -->|Yes| TemporaryFAISS[(Session-scoped FAISS index)]
    TemporaryFAISS --> Embeddings
    TemporaryFAISS --> ChatModel
    Pages --> ClaimExtraction[Review My Research service]
    ClaimExtraction --> ChatModel
    ClaimExtraction --> Validation[Local source-excerpt matching and validation]
    Validation --> Downloads[JSON / CSV download data]
    CLI[ingestion.sync_corpus / discover_candidates CLIs] --> IndexResolve
    CLI --> Queue[(Discovery review queue)]
```

The diagram shows logical dependencies, not network calls from every page. The
standard Claim Verification page uses the retrieval service and local verifier
directly; only graph calls made with the explicit verification intent pass through
the LangGraph classifier node. The corpus-sync and discovery CLIs run outside the
Streamlit request lifecycle.

## Module responsibilities

| Module/path | Responsibility |
|---|---|
| `app.py` | Streamlit page setup, shared styling/theme initialization, sidebar navigation, and route dispatch. |
| `app/ui/components/` | Sidebar (compact navigation, chat history, New Chat), shared presentation components, and page-level controls. |
| `app/ui/components/response_renderer.py` | Escaped HTML rendering of validated response blocks, per-message RTL/LTR layout, source cards, Markdown fallback. |
| `app/styles/theme.py` | Theme state, CSS custom properties (light/dark), and shared CSS/rendering helpers. |
| `app/ui/pages/workspace.py` | Workspace landing view and navigation into the research assistant/tools. |
| `app/ui/pages/research_assistant.py` | Single native `st.chat_input`, conversation history rendering, PDF attachment/consent, research scope control, staged streaming status, structured rendering, source panel. |
| `app/ui/pages/explore_library.py` | Local corpus search and result display. |
| `app/ui/pages/claim_verification.py` | Direct local library retrieval, relevance classification, passage-level result rendering, calibration status notice. |
| `app/ui/pages/review_research.py` | PDF review interaction, consent, candidate results, and downloadable JSON/CSV. |
| `app/ui/pages/external_research.py` | Opt-in external metadata search interface with consent, availability labels, and source cards. |
| `app/ui/pages/settings.py` | Runtime/index/model/external-search/calibration status display, index version status, and session clearing. |
| `app/services/response_schema.py` | Pydantic response/source models, language detection, bidi-aware inline formatting, safe URL handling, Markdown fallback construction. |
| `app/services/chat_history.py` | Session-state conversation and message behavior shared by chat UI; validated/bounded through `session_safety`. |
| `app/services/session_safety.py` | Bounded conversation/message limits, malformed session-state repair, and explicit session clearing. |
| `app/services/agent.py` | Agent service configuration and ordinary/streaming LangGraph call adapters; event contract `status`/`token`/`error`/`update`/`final`. |
| `app/services/query_planner.py` | Local deterministic query plan (normalized query, ≤3 search queries, key terms, year bounds, analysis type); no network or model calls. |
| `app/services/scholarly_search.py` | External search orchestration over provider adapters with settings, consent gating, caching, error collection, and fusion. |
| `app/services/evidence_fusion.py` | Deterministic local/external de-duplication and provenance-preserving fusion. |
| `app/services/retrieval.py` | Cached local index/chunk loading (via pointer resolution) and library search service. |
| `app/services/document_chat.py` | Typed page-aware chunking, transient PDF index, document/library retrieval, evidence prompt, and OpenRouter response generation. |
| `app/services/pdf.py`, `ingestion/pdf_loader.py` | Temporary upload handling and local page-wise PDF extraction with selective OCR, tables, equations, and provenance. |
| `ingestion/structured_chunks.py` | Typed chunk construction (text windows, atomic Markdown tables, verbatim equations) with page provenance. |
| `ingestion/layout_adapters.py` | Optional Tesseract OCR and Docling adapters; lazy imports with safe unavailability reporting. |
| `app/services/relevance.py`, `app/services/verification.py` | Relevance gate and local model invocation/result grouping for claim-evidence passages; optional calibrated fields when an artifact is active. |
| `ml/deberta_verifier.py` | Local-only loading and inference for the SciFact DeBERTa NLI checkpoint; raw label/confidence/probabilities preserved. |
| `ml/calibration.py`, `ml/fit_calibration.py` | Temperature-scaling artifact validation/scaling/metrics and guarded `diagnose`/`fit` CLIs. |
| `app/services/claim_extraction.py`, `ingestion/claim_extractor.py` | OpenRouter-assisted page claim candidate extraction, source matching, validation, reconciliation, and JSON/CSV serialization. |
| `agent/state.py`, `agent/prompts.py`, `agent/nodes.py`, `agent/graph.py`, `agent/runtime.py` | Agent state, prompts, plan/retrieve/external-search/classify/generate nodes, graph topology, and dependency initialization. |
| `retrieval/embeddings.py` | OpenRouter-compatible Qwen3 embedding client and query/document formatting. |
| `retrieval/retriever.py` | FAISS search result ranking, metadata joining, and source summaries. |
| `retrieval/vector_store.py` | Vector normalization, FAISS index construction, serialization, and index/chunk count checks. |
| `retrieval/index_corpus.py` | Stratified corpus sampling, article chunking, resumable embedding checkpoints, and FAISS index creation. |
| `research/providers/` | OpenAlex, Crossref, and Europe PMC metadata adapters with shared retry/timeout/cache primitives and a registry. |
| `ingestion/index_versioning.py` | Pointer-based active-index resolution, staging/validation/promotion, rollback, and version status. |
| `ingestion/sync_corpus.py` | Incremental archive→staged-index sync with fingerprint comparison, reused embeddings, resumable checkpoints, validation, and optional promotion. |
| `ingestion/discover_candidates.py` | Provider-driven discovery of new records into a local review queue (metadata/abstract only; never downloads full text). |
| `tools/` | Command-line entry points for evidence search, evidence classification, PDF claim extraction, and the page smoke test. |

## Structured response pipeline

The Research Assistant renders answers through a validated representation instead
of raw model HTML:

1. `app/services/response_schema.py` defines `StructuredResponse`
   (`schema_version: "1.0"`, `language`, `blocks`, `sources`) and block models
   (`summary`, `heading`, `paragraph`, `list`, `table`, `code`, `math`, `callout`,
   `sources`) plus `SourceRecord` with stable `S1`, `S2`, … IDs. Validation never
   raises on untrusted input: malformed or unknown content degrades to escaped
   paragraphs, and executable markup (script/iframe) is stripped.
2. The generation path streams plain Markdown tokens; when a turn completes,
   `build_structured_response()` converts the completed answer plus source records
   into bounded blocks and the validated structure is stored on the message.
   `structured_from_dict()` validates provider-returned JSON when a structured
   payload is present, so the contract is ready for structured generation without
   adding a second formatting model call.
3. `app/ui/components/response_renderer.py` renders blocks to escaped HTML
   fragments. All text passes through `escape_text`/`format_inline_text`, which
   additionally bidi-isolates technical tokens (`<bdi dir="ltr">`) inside RTL
   messages. Code and math blocks always render LTR. Links are emitted only for
   http/https URLs; `javascript:` and `data:` URLs are rejected.
4. Direction is resolved per message: Arabic messages render RTL, English LTR, and
   mixed messages keep readable isolation without forcing the whole conversation
   into one direction.
5. Source cards distinguish origin (`Local Research Library`, `Uploaded document`,
   `External source · <provider>`) and availability (`Full text`, `Abstract only`,
   `Metadata only`) and show DOI/URL links, page/section/chunk details, and the
   genuine retrieved excerpt when one exists. Missing authors, DOIs, dates, or
   excerpts are never invented.

## Agent and RAG workflow

`agent.runtime.create_agent()` reads `.env` through `python-dotenv`, initializes
OpenRouter embedding/chat clients, resolves the active local FAISS index through
`ingestion.index_versioning.resolve_active_index_path()` (honoring a validated
pointer, falling back to `FAISS_INDEX_PATH`), reads `RETRIEVAL_TOP_K`, and supplies
the default local DeBERTa predictor unless one was injected. `agent.graph.build_graph()`
compiles a LangGraph whose node set adapts to the supplied optional callables:

1. `plan` (only when a planner callable is configured via
   `QUERY_PLANNING_ENABLED=true`): produce the deterministic `QueryPlan` and store
   `query_plan`/`search_queries` on state. Planner failure degrades to the single
   original query.
2. `retrieve`: embed the query/plan and search the configured FAISS index, attaching
   matching passage records with origin/availability metadata.
3. `external_search` (only when an external-search callable is supplied and the
   invocation sets `use_external_search=True`): query the enabled providers, record
   `external_evidence`/`external_sources`/`external_errors`, and never crash the run
   when a provider fails.
4. `classify` (only when `intent == "claim_verification"` and a predictor is
   present): apply the relevance gate and send relevant evidence/claim pairs to the
   supplied verifier. External metadata/abstract records are never passed to the
   verifier as local evidence.
5. `generate`: fuse local and external sources with `evidence_fusion.fuse_sources`
   (local records keep precedence and may gain missing bibliographic fields;
   external availability is capped at `abstract`), then produce a grounded answer
   with the configured OpenRouter chat model, emitting status/token events when
   streaming is enabled.

Without optional callables the graph keeps the original
`retrieve -> (classify) -> generate` behavior, so existing local-only usage is
unaffected.

```mermaid
flowchart TD
    Start([START]) --> Plan[Optional local deterministic query plan]
    Plan --> Retrieve[Retrieve query-matched local passages]
    Retrieve --> ExtCheck{External search enabled and opted in?}
    ExtCheck -->|Yes| External[Query selected providers and fuse sources]
    ExtCheck -->|No| Route{Claim verification intent and predictor?}
    External --> Route
    Route -->|Yes| Classify[Gate relevance and classify eligible passages]
    Route -->|No| Generate[Generate evidence-grounded report]
    Classify --> Generate
    Generate --> Output[Structured answer, source records, optional stream events]
    Output --> End([END])
```

### RAG index construction and search

The corpus index builder reads `data/raw/articles_json.zip` without extracting every
archive member to disk, samples distinct articles by subject area with a seed,
chunks article sections using the tokenizer in `ingestion/chunker.py`, embeds
batches, and writes resumable batch pairs (`batch_*.json` and `batch_*.npy`) under a
checkpoint directory. Embedding metadata records the provider, model, dimension, and
sampled-document hash so an incompatible checkpoint is rejected. The builder saves
`index.faiss`, `chunks.json`, and `sample_manifest.json` in its output directory.

The embedding implementation has source constants `qwen/qwen3-embedding-8b` and 768
dimensions. Query strings are prefixed with a Qwen retrieval instruction.
`vector_store.py` stores L2-normalized vectors in FAISS `IndexFlatIP`, so inner
product is used on normalized vectors. On loading, it verifies that the number of
indexed vectors equals the number of chunk records. The application reads the active
local index; it does not build or modify it for normal library search.

### Index versioning, incremental sync, and discovery

`ingestion/index_versioning.py` implements pointer-based activation. New indexes are
built under `artifacts/index_versions/.staging/<version_id>/`, validated (file
presence, chunk/vector alignment, unique non-empty IDs and text, finite non-zero
sampled vectors, dimension/model consistency, optional manifest), and moved to
`artifacts/index_versions/<version_id>/`. Activation rewrites only the atomic pointer
`artifacts/active_index.json`, which records the previous-version stack for rollback.
The original `artifacts/faiss_qwen_5000` directory is protected read-only: promotion
refuses to touch it, and invalid or missing pointers fall back safely to
`FAISS_INDEX_PATH`.

`ingestion/sync_corpus.py` compares the article archive with the active index using
document fingerprints (manifest fast path), reuses embeddings for unchanged chunks,
embeds only new/changed chunks in bounded batches with resumable checkpoints, stages
and validates the result, and promotes only on explicit `--promote`. Running the
same sync twice is a strict no-op. `ingestion/add_document.py` applies the same
staging/validation/promotion path to a single PDF or normalized article record:
the stable `pdf-<sha256>` document ID, page-attributed chunks, full carry-over of
every other document with reconstructed vectors, and embedding only the new
document's chunks. The first promotion automatically records the configured
baseline as a `baseline` rollback target, so rolling back always restores the
original index. `ingestion/discover_candidates.py` runs saved
research topics against the scholarly providers and files genuinely new
metadata/abstract records into a review queue (default
`artifacts/discovery/candidate_queue.json`) with `pending → approved/rejected`
review decisions; it never downloads full text, and approved records remain
discovery records until their full text enters the corpus through the authorized
archive sync or single-document ingestion path. See
[CORPUS_SYNC.md](CORPUS_SYNC.md) for commands and formats.

## Claim verification and calibration

The page `app/ui/pages/claim_verification.py` accepts one claim and a selected
retrieval count, obtains passages from the local corpus, and calls
`app.services.verification.classify_evidence()`. The relevance gate in
`app/services/relevance.py` avoids calling the classifier on clearly unrelated
passages. Ambiguous passages are displayed as NEI/needs-review without a DeBERTa
prediction. Relevant passages are batched through `ml/deberta_verifier.predict_batch()`.

The verifier loads `artifacts/models/scifact_deberta` with `local_files_only=True`;
it checks the checkpoint label map (0 CONTRADICT, 1 SUPPORT, 2 NOINFO), uses evidence
as premise and claim as hypothesis, truncates at 256 tokens, and runs on CUDA when
available or CPU otherwise. NOINFO is exposed as NEI. Raw fields (`label`,
`confidence` as maximum softmax, `probabilities`) are always preserved.

Evidence groups are reported as passage counts and unique-paper counts
(`retrieval.retriever.summarize_passage_group`, grouped by `doc_id` then DOI), for
example "6 supporting passages from 3 papers". Multiple passages from one paper
are never presented as independent studies; per-passage NLI labels, excerpts,
source attribution, and the uncalibrated-softmax disclaimer are retained.

`ml/calibration.py` adds optional temperature scaling behind `CALIBRATION_ENABLED`
(default false) and `CALIBRATION_ARTIFACT_PATH`. Calibrated fields
(`calibrated_label`, `calibrated_confidence`, `calibrated_probabilities`,
`calibration`) are attached only when a validated artifact is active; otherwise the
UI labels the displayed value as an uncalibrated model score. `ml/fit_calibration.py`
provides guarded `diagnose` and `fit` commands: fitting refuses to run without
`--confirm-held-out` and checks claim-level overlap against training data. The Phase
5 audit found no untouched held-out labeled dataset in the repository, so `diagnose`
reports `properly_heldout_dataset_available: false` and no calibration artifact is
shipped. See [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md).

```mermaid
flowchart TD
    Input[Claim text] --> Query[Embed claim and search local FAISS corpus]
    Query --> Retrieved[Retrieved passages with source metadata]
    Retrieved --> Gate[Assess evidence relevance]
    Gate --> Irrelevant[Irrelevant passages excluded]
    Gate --> Ambiguous[Ambiguous passages set to NEI / needs review]
    Gate --> Eligible[Relevant passage texts]
    Eligible --> Model[Local DeBERTa NLI: evidence premise, claim hypothesis]
    Model --> Raw[Raw label / softmax / probabilities always preserved]
    Raw --> CalCheck{Validated calibration artifact active?}
    CalCheck -->|Yes| Calibrated[Additive calibrated fields]
    CalCheck -->|No| Uncalibrated[Labeled uncalibrated model score]
    Irrelevant --> Display[Display passage groups and source metadata]
    Ambiguous --> Display
    Calibrated --> Display
    Uncalibrated --> Display
```

## PDF processing and document chat

The chat composer uses Streamlit's native file-accepting `st.chat_input` and accepts
PDF files. `app/services/pdf.py` writes the upload to a named temporary `.pdf`, calls
`ingestion.pdf_loader.extract_pdf()`, and removes the temporary path in a `finally`
block. Extraction routing per page:

1. PyMuPDF native text extraction always runs first and remains the default fast path.
2. Pages with insufficient native text (`PDF_OCR_MIN_CHARS`, default 40) that contain
   embedded images can be routed to optional Tesseract OCR via
   `ingestion/layout_adapters.py` (`PDF_OCR_ENABLED`, default true; bounded by
   `PDF_OCR_MAX_PAGES`). OCR results can be cached under `PDF_OCR_CACHE_DIR`
   (ignored). If Tesseract/pytesseract is unavailable or fails, extraction continues
   with warnings — application startup never depends on OCR.
3. Table detection (PyMuPDF table finder, `PDF_TABLES_ENABLED`) emits table elements
   with Markdown rows; equation-like lines are preserved verbatim as equation
   elements (`PDF_EQUATIONS_ENABLED`). These are heuristics and never invent cells or
   symbols.
4. Optional Docling layout handling (`PDF_DOCLING_ENABLED`, default false) is used
   only when explicitly enabled and installed; otherwise the pipeline falls back to
   PyMuPDF with warnings.

`extract_pdf()` keeps its historical return keys (`file_name`, `page_count`, `pages`
with `page_number`/`text`, `full_text`) and adds structured `elements`, `tables`,
`equations`, and an `extraction` summary. Every page/element carries provenance
(page number, source, method `native_text`/`ocr`/`layout_parser`, optional bbox,
OCR engine/cache flags) and extraction warnings.

`ingestion/structured_chunks.py` converts structured pages into typed chunks: text
windows (default max 1,100 characters, 180 overlap), atomic Markdown table chunks
(never split), and verbatim equation chunks, each retaining document ID, page,
section, element ID, and provenance. `document_chat` embeds chunks after consent and
builds a session-scoped in-memory FAISS index. Only selected excerpts and up to six
recent chat messages are sent to the configured OpenRouter chat model; the full PDF
is not included in the request. Removing/replacing the active paper clears the active
context while earlier turns remain in history.

```mermaid
flowchart TD
    File[PDF upload] --> Temp[Temporary local PDF file]
    Temp --> Extract[PyMuPDF native text per page]
    Extract --> Enough{Usable native text?}
    Enough -->|Yes| Elements[Tables and equations elements]
    Enough -->|No and images| OCR{OCR backend available?}
    OCR -->|Yes| OcrText[Selective page OCR with cache and provenance]
    OCR -->|No| Warning[Warning; page kept as-is]
    OcrText --> Elements
    Elements --> Split[Typed chunks: text windows, tables, equations]
    Split --> Consent{User consent enabled?}
    Consent -->|No| Local[Keep parsed data in session; do not embed or generate]
    Consent -->|Yes| Embed[OpenRouter document embeddings in batches]
    Embed --> Index[Session-scoped in-memory FAISS]
    Query[Chat question] --> DocSearch[Retrieve document passages]
    Index --> DocSearch
    DocSearch --> Context[Selected passages with page provenance and recent turns]
    Context --> LLM[OpenRouter chat completion, streamed]
    LLM --> Result[Answer and source records]
```

### Review My Research

Review My Research is not the document-chat index path. The page extracts the PDF
locally, asks for user consent, and calls the OpenRouter-backed
`app/services/claim_extraction` service. `ingestion.claim_extractor` processes page
text, validates model-produced candidates and page/source excerpts, tracks failed
pages and needs-review/rejected candidates, and serializes accepted results for
JSON/CSV downloads. One canonical outcome applies per candidate:

- **Accepted** — structural/OCR checks passed and the source excerpt matched the
  extracted page (exact or high-coverage normalized/fuzzy match). Traceability
  only; never presented as scientific truth.
- **Rejected** — a clear structural failure: fragment, unusably short text,
  invalid structure, placeholder, corrupted notation, or duplicate/prior-work
  policy.
- **Needs Review** — source matching was ambiguous or unsuccessful, or extraction
  artifacts prevent reliable verification. An unmatched excerpt is never treated
  as evidence that a claim is false.

Category roles include `main_finding`, `supporting_finding`, `background`,
`hypothesis`, `methods` (study design), `interpretation`, and `limitation`.
Explicit hypothesis markers (`H1:`, "we hypothesize/predict", …) and explicit
study-design descriptions are corrected deterministically for author-attributed
claims; ambiguous text keeps its model-assigned role. The page presents the
categories as tabs with counts (Overview, Main Findings, Supporting Findings,
Background, Hypotheses, Methods & Study Design, Interpretations, Limitations,
Needs Review, Rejected Candidates) and keeps JSON/CSV export.

## External scholarly search

`research/providers/` implements three metadata adapters over a shared base class
(`ProviderConfig` timeouts 1–30 s, bounded retries with backoff and `Retry-After`,
a small TTL cache, polite `User-Agent` plus optional `mailto`):

| Provider | Endpoint | Notes |
|---|---|---|
| OpenAlex | `https://api.openalex.org/works` | `search`, `per-page` (≤10), `select`, `filter=from_publication_date:/to_publication_date:`; abstracts reconstructed from the inverted index. |
| Crossref | `https://api.crossref.org/works` | `query.bibliographic`, `rows` (≤10), `select`, date filters; DOI as primary identifier. |
| Europe PMC | `https://www.ebi.ac.uk/europepmc/webservices/rest/search` | `query` with `PUB_YEAR:[x TO y]` clauses, `pageSize` (≤10), `resultType=core`. |

All adapters retrieve metadata/abstracts only; they never fetch publisher PDFs and
never bypass paywalls. `app/services/scholarly_search.py` orchestrates searches
behind `EXTERNAL_SEARCH_ENABLED` (default false) with per-provider result limits,
year filters, caching, per-provider error collection (partial results survive a
failed provider), and normalization into the shared source-record shape
(`origin="external_provider"`, `availability` capped at `abstract`).
`app/services/evidence_fusion.py` then de-duplicates by DOI, provider IDs, and
normalized title, preserving provenance through every step.

Consent is contextual and per-question. The Research Assistant always searches the
local library first; when the strongest local passage falls below
`LOCAL_EVIDENCE_MIN_SIMILARITY` (default 0.45) and external search is configured,
`app/services/local_evidence.py` produces the insufficiency explanation and the UI
offers an inline choice ("Yes, Search External Sources" / "No, Continue with Local
Library Only"). Providers are invoked only after an explicit Yes for that exact
question, the decision is consumed once, a previous Yes never authorizes a later
question, and a No answer records a visible local-evidence limitation note. The
standalone External Research page keeps manual searching with its own consent
checkbox and shows provider/configuration status (including the disabled state).
External records are labeled as metadata/abstract-only sources in answers and
source cards and are never presented as local corpus content.

## Configuration and local assets

`app/services/config.py` and `agent/runtime.py` read dotenv settings. The primary
operational values are `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `FAISS_INDEX_PATH`,
and `RETRIEVAL_TOP_K`. Feature flags and their defaults are documented in
`.env.example`: `QUERY_PLANNING_ENABLED` (true), `EXTERNAL_SEARCH_*` (disabled),
`INDEX_VERSIONING_ENABLED`/`INDEX_POINTER_PATH`/`INDEX_VERSIONS_DIR`,
`DISCOVERY_QUEUE_PATH`, `PDF_OCR_*`/`PDF_TABLES_ENABLED`/`PDF_EQUATIONS_ENABLED`/
`PDF_DOCLING_ENABLED`/`TESSERACT_CMD`, and `CALIBRATION_ENABLED`/
`CALIBRATION_ARTIFACT_PATH`. `.env.example` also documents `EMBEDDING_MODEL`,
`EMBEDDING_DIMENSION`, and `ML_MODEL_PATH`, but the current implementation uses
embedding constants and a fixed local DeBERTa directory respectively.

Required local assets for this checkout's common workflows:

- Active corpus: resolved from `artifacts/active_index.json` when a valid pointer
  exists, otherwise `artifacts/faiss_qwen_5000/index.faiss`, `chunks.json`, and
  `sample_manifest.json` (the baseline is read-only).
- Local classifier: `artifacts/models/scifact_deberta/config.json`,
  `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`.
- Corpus rebuild/sync: `data/raw/articles_json.zip` and an authorized OpenRouter
  key; resumable shards can be kept under `artifacts/checkpoints/`.
- Research/ML reproducibility: SciFact claim/corpus/split files under
  `data/raw/scifact/`, processed CSVs under `data/processed/`, and the final
  notebooks in `notebooks/`.

No checkpoint or dataset download link is defined in the source. Current
dependencies are described by the unpinned `requirements.txt`; it omits direct
imports of PyTorch, Transformers, pytesseract, and Docling. See the README for the
Windows setup and known setup caveats.

## Testing map

The protected 102-test baseline remains intact, and 2.0 adds focused suites:

| Area | Tests |
|---|---|
| Structured responses, RTL/LTR, escaping, source cards | `tests/test_response_rendering.py` |
| Query planner, providers, fusion, external research | `tests/test_external_research.py`, `tests/test_external_research_ui.py` |
| External consent flow (local-first, per-question, No never queries) | `tests/test_external_research_ui.py` |
| Corpus sync, versioning, rollback, discovery queue | `tests/test_sync_corpus.py`, `tests/test_discover_candidates.py` |
| Single-document incremental ingestion and recovery | `tests/test_add_document.py`, `tools/live_incremental_ingestion_check.py` |
| Source matching, claim status logic, category roles | `tests/test_claim_status_logic.py`, `tests/test_claim_extractor.py` |
| Claim verification passage/unique-paper counts | `tests/test_claim_verification_counts.py`, `tests/test_retriever_relevance.py` |
| Library card interaction and Paper Details navigation | `tests/test_library_navigation_ui.py` |
| Light Mode design tokens and Dark Mode preservation | `tests/test_light_theme.py` |
| Local evidence sufficiency gate | `tests/test_local_evidence.py` |
| PDF v2: OCR routing, tables, equations, provenance | `tests/test_pdf_processing_v2.py`, `tests/test_pdf_loader.py` |
| Calibration artifacts, metrics, guarded fitting | `tests/test_calibration.py` |
| Session safeguards and settings | `tests/test_session_safety.py` |
| Page smoke test (manual) | `tools/smoke_test_pages.py` |

## Repository map

The exact current tree and manual artifact audit are maintained in
[REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md). Source folders are `agent/`, `app/`,
`ingestion/`, `ml/`, `research/`, `retrieval/`, `tests/`, and `tools/`; notebooks
and data/artifacts support training, evaluation, and local execution. Additional
2.0 documents: [CORPUS_SYNC.md](CORPUS_SYNC.md),
[CALIBRATION_REPORT.md](CALIBRATION_REPORT.md), and
[EVIDENCE_AI_2_0_IMPLEMENTATION_NOTES.md](EVIDENCE_AI_2_0_IMPLEMENTATION_NOTES.md).
