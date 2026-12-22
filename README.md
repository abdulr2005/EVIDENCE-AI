# EVIDENCE-AI 2.0 / Verity Research

EVIDENCE-AI is a Streamlit research workspace built around a local scientific-paper corpus. It retrieves passages from a FAISS index, renders answers with cited source cards, compares a user-entered claim with retrieved evidence using a locally stored SciFact DeBERTa classifier, and supports document-grounded PDF chat and claim-extraction review.

EVIDENCE-AI 2.0 keeps the original model and storage stack: Qwen3 embeddings through OpenRouter (`qwen/qwen3-embedding-8b`, 768 dimensions), FAISS `index.faiss` + `chunks.json`, OpenRouter chat generation, and the local DeBERTa verifier. The 2.0 work adds a redesigned structured UI, deterministic query planning, opt-in external scholarly metadata search, staged index versioning with incremental sync, an upgraded PDF pipeline with optional OCR and structured elements, guarded calibration support, documentation, and low-risk session safeguards.

The project addresses a practical research problem: language-model answers are easier to assess when their evidence is retrieved from a defined corpus and displayed alongside the response. Retrieval, claim verification, and claim extraction are separate workflows; their outputs are research assistance, not proof that a statement is scientifically true.

## Features

- **Research Workspace:** shared conversation history and entry point into the research tools.
- **Research Assistant:** redesigned Streamlit chat workspace with one composer, shared session conversation history, safe structured-response rendering (paragraphs, lists, tables, code, math, callouts), per-message English/Arabic RTL handling, cited source cards, streamed answers, and PDF attachment. Uploaded papers stay local until the user consents to send selected passages to OpenRouter.
- **Research Library / Explore Library:** searches the configured local FAISS paper index and displays matching passages with source metadata.
- **Claim Verification:** retrieves local-corpus passages, gates them for relevance, and classifies relevant passages as SUPPORT, CONTRADICT, or NEI with the local DeBERTa checkpoint. Ambiguous passages are marked `needs_review` and are not sent to the verifier. Raw `label`, `confidence` (softmax), and `probabilities` are always preserved.
- **Calibration support (disabled by default):** optional temperature scaling is wired behind `CALIBRATION_ENABLED=false` and `CALIBRATION_ARTIFACT_PATH`. No calibration artifact is shipped, and calibrated output stays disabled because the local audit found no untouched, claim-level held-out dataset. See [docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md).
- **Query planning:** local, deterministic planning extracts explicit year bounds and a small bounded set of real search strings. It makes no network or model calls and can be disabled with `QUERY_PLANNING_ENABLED=false`.
- **External Research (opt-in):** disabled by default (`EXTERNAL_SEARCH_ENABLED=false`). When enabled and explicitly confirmed per question, queries OpenAlex, Crossref, and/or Europe PMC for bibliographic metadata and abstracts only. Results are cached with bounded timeouts/retries, fused and de-duplicated with local evidence, and never presented as local full text or publisher PDFs. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **Incremental corpus sync and staged index versioning:** builds new FAISS indexes in a staging area, validates them, promotes through an atomic pointer (`artifacts/active_index.json`), and supports rollback. The baseline `artifacts/faiss_qwen_5000` directory is treated as read-only. `ingestion/discover_candidates.py` runs saved research topics against the scholarly providers and files genuinely new metadata/abstract records into a review queue (pending → approved/rejected) without ever downloading PDFs or touching the active index. See [docs/CORPUS_SYNC.md](docs/CORPUS_SYNC.md).
- **PDF processing v2:** PyMuPDF extraction remains the default. Low-text image pages can be routed to optional OCR (Tesseract via `pytesseract`), extracted tables are emitted as Markdown table chunks, equation-like lines are preserved as verbatim equation chunks, and each page/element carries extraction provenance and warnings. Optional Docling layout handling is off by default. Missing OCR/Docling backends fall back safely and never fail application startup.
- **Review My Research:** extracts PDF text locally, requests candidate claims from the configured OpenRouter model after user action/consent, checks candidate excerpts against extracted page text, separates accepted/needs-review/rejected candidates, and offers JSON/CSV downloads.
- **Settings, External Research, and Paper Details pages:** inspect runtime/index/model/external-search/calibration status, manage local versions through the CLI, or inspect paper details.
- **Session safeguards (low-risk):** conversation history is validated, repaired, de-duplicated, and bounded in session state (maximum 50 conversations and 200 messages per conversation). Settings provides an explicit "Clear session state" action with a session-only privacy notice. Multi-user accounts and persistent storage are intentionally out of scope for 2.0.

## System architecture

The application is a single Streamlit process. The UI calls Python services; retrieval uses OpenRouter Qwen3 embeddings and a local FAISS index plus JSON chunk metadata (with safe pointer-based version resolution). The configured OpenRouter chat model generates research and document-chat responses. The local DeBERTa model is used by claim verification and is loaded from disk. Optional external metadata search only runs when enabled and consented.

```mermaid
flowchart LR
    User --> UI[Streamlit app.py and routed pages]
    UI --> Services[app/services]
    UI --> Components[Structured renderer and theme]
    Services --> Session[Session-only bounded chat and document state]
    Services --> Planner[Deterministic local query planner]
    Services --> Agent[Agent service and LangGraph]
    Agent --> Embed[OpenRouter Qwen3 embeddings]
    Embed --> IndexResolve[Index version pointer resolver]
    IndexResolve --> FAISS[(Local FAISS index)]
    FAISS --> Metadata[(chunks.json metadata and text)]
    Agent --> Verify[Relevance gate and local DeBERTa verifier]
    Verify --> Calibration[Optional guarded calibration]
    Agent --> External[Opt-in external metadata providers]
    External --> Fusion[Evidence fusion and source cards]
    Agent --> LLM[OpenRouter chat model]
    LLM --> Renderer[Safe structured responses and sources]
    Renderer --> UI
    Services --> Pdf[Local PDF extraction with optional OCR and structured elements]
    Pdf --> TempIndex[Session-scoped temporary FAISS]
    TempIndex --> Embed
    UI --> Review[Review My Research]
    Review --> LocalPdf[Local PDF extraction and excerpt matching]
    Review --> LLM
```

For module-level diagrams and responsibilities, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Additional 2.0 documentation:

- [docs/CORPUS_SYNC.md](docs/CORPUS_SYNC.md) — incremental sync, staging, pointer format, rollback.
- [docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md) — held-out data audit, disabled-by-default calibration, future fitting procedure.
- [docs/EVIDENCE_AI_2_0_IMPLEMENTATION_NOTES.md](docs/EVIDENCE_AI_2_0_IMPLEMENTATION_NOTES.md) — phase plan and implementation notes.
- [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md) — historical baseline repository audit.

### Agent and LangGraph workflow

`agent/runtime.py` loads environment configuration, initializes OpenRouter clients, resolves the active local vector store (honoring a validated version pointer), and supplies the local DeBERTa prediction adapter. `agent/graph.py` builds a compiled LangGraph with retrieval and generation, plus optional planning, external-search, and classification nodes:

- A local query `plan` node is added when `QUERY_PLANNING_ENABLED` is true and the planner callable loads.
- `retrieve` embeds the query/plan and searches the active local FAISS index.
- `external_search` runs only when the external-search callable is supplied (enabled configuration) **and** the invocation explicitly sets `use_external_search=True`.
- `classify` runs only when `intent="claim_verification"` and a predictor is available.
- `generate` answers from retrieved evidence and preserves source records.

When optional callables are absent, the graph keeps the original `retrieve -> (classify) -> generate` path. External records are labeled as metadata/abstract-only sources and are not passed to claim verification as local evidence; evidence fusion gives local records precedence and may enrich missing bibliographic fields.

```mermaid
flowchart TD
    Start([START]) --> Plan[Optional local deterministic query plan]
    Plan --> Retrieve[Embed query and retrieve top-k local passages]
    Retrieve --> ExtCheck{External search enabled and opted in?}
    ExtCheck -->|Yes| External[Query selected metadata providers and fuse sources]
    ExtCheck -->|No| Route{Claim verification intent and predictor?}
    External --> Route
    Route -->|Yes| Classify[Relevance gate and classify relevant passages]
    Route -->|No| Generate[Generate grounded response from evidence]
    Classify --> Generate
    Generate --> Result[Structured answer, source records, optional stream events]
    Result --> End([END])
```

### Structured UI and source cards

`app/services/response_schema.py` validates structured responses and source records with Pydantic models, detects Arabic/English/mixed text direction, and converts Markdown or provider-returned JSON into bounded blocks. `app/ui/components/response_renderer.py` escapes untrusted text before emitting controlled HTML, renders per-message RTL/LTR layout, and displays source cards with origin labels (`Local Research Library`, `Uploaded document`, `External source`), DOI links, and availability labels. Malformed or unknown content degrades to plain escaped text; executable HTML, scripts, and `javascript:`/`data:` URLs are never emitted. Streaming remains Markdown/token based.

The interface ships two palettes in `app/styles/theme.py`. Dark Mode keeps its original navy/gold identity; Light Mode uses the approved "Arctic Research + Titanium Gold" tokens (background `#F2F6F9`, surfaces `#FFFFFF`, primary text `#243746`, secondary text `#668091`, borders `#DCE5EB`, brand gold `#D6B77C`). Gold is the single action color and is always paired with dark navy text; links, focus rings, and body text stay navy for contrast. Assistant responses use the full workspace width (tables and code blocks stretch; prose keeps a readable measure), the loading state is one compact animated three-dot "Thinking…" line, and generating answers no longer stack redundant status messages.

## Retrieval, FAISS, and index versioning

`retrieval/embeddings.py` calls the OpenAI-compatible OpenRouter API using `qwen/qwen3-embedding-8b` and a 768-dimensional output. Query text receives the Qwen retrieval-query instruction; corpus text is embedded as retrieval documents. `retrieval/vector_store.py` normalizes vectors, builds a FAISS `IndexFlatIP`, and stores the index in `index.faiss` with aligned chunk records in `chunks.json`. `retrieval/retriever.py` ranks and diversifies the retrieved chunks. The application loads the configured index as a local asset; it does not build the large corpus index at app startup.

`retrieval/index_corpus.py` can build a full index from `data/raw/articles_json.zip`. It selects a reproducible stratified sample (default 5,000 articles), chunks articles, batches embedding requests, and writes resumable JSON/NumPy checkpoint shards. Index construction requires network access to the embedding provider and can consume substantial disk space and API quota.

EVIDENCE-AI 2.0 adds `ingestion/index_versioning.py`, `ingestion/sync_corpus.py`, and `ingestion/add_document.py`:

- The configured baseline index (`FAISS_INDEX_PATH`, normally `artifacts/faiss_qwen_5000`) is never written, moved, or deleted by these tools.
- New indexes are built in `artifacts/index_versions/.staging/<version_id>/`, validated (counts, IDs, finite non-zero vectors, model/dimension consistency, manifest), and moved to `artifacts/index_versions/<version_id>/`.
- Activation updates only the atomic pointer JSON at `artifacts/active_index.json` (`INDEX_POINTER_PATH`), recording previous versions for rollback. Invalid or missing pointers fall back safely to `FAISS_INDEX_PATH`. The first promotion automatically records the configured baseline as a `baseline` rollback target, so rollback works immediately.
- Sync reuses embeddings for unchanged chunks, re-embeds only new/changed chunks with resumable checkpoints, and is a strict no-op when nothing changed. Existing version directories are retained for rollback and are not pruned automatically.
- `ingestion/add_document.py` adds a single PDF (or normalized article) to the active corpus: stable `pdf-<sha256>` IDs, page-attributed chunks, all other documents carried over with their original vectors, only the new paper's chunks embedded, staged + validated + optionally promoted. Metadata that is absent from the file is never fabricated.

## Claim verification and calibration

The Claim Verification page retrieves passages from the local index. `app/services/relevance.py` marks each passage relevant, irrelevant, or ambiguous; irrelevant passages are excluded and ambiguous passages are marked needs-review. Only relevant passages are sent to `ml/deberta_verifier.py`. The adapter loads `artifacts/models/scifact_deberta` locally with `local_files_only=True`, uses evidence as the premise and the claim as the hypothesis, and maps model labels to SUPPORT, CONTRADICT, or NEI. A passage label is not an aggregate verdict about the claim or the literature.

Displayed confidence is the maximum softmax output and is explicitly labeled uncalibrated unless calibration is enabled with a valid artifact. `ml/calibration.py` implements temperature-scaling artifact validation, status reporting, probability metrics, atomic artifact writing, and deterministic scaling helpers; `ml/fit_calibration.py` provides guarded `diagnose` and `fit` commands. Calibration is disabled by default (`CALIBRATION_ENABLED=false`) and no calibration metrics are fabricated. The Phase 5 audit found that the shipped checkpoint used all labeled SciFact train/dev claims for training or checkpoint selection, so there is no untouched held-out calibration set; `diagnose` reports `properly_heldout_dataset_available: false` and `calibration_metrics: null`. When calibration is later enabled with a genuinely held-out artifact, additive `calibrated_label`, `calibrated_confidence`, `calibrated_probabilities`, and `calibration` fields are attached while raw fields remain intact; `needs_review` passages remain uncalibrated.

## PDF processing and document chat

`app/services/pdf.py` writes an upload temporarily, calls `ingestion/pdf_loader.extract_pdf()`, and removes the temporary path in a `finally` block. PyMuPDF extracts native page text. The 2.0 loader adds:

- **Selective OCR:** low-text pages containing embedded raster images can be routed to optional Tesseract OCR (via `pytesseract` and a local Tesseract binary or `TESSERACT_CMD`). OCR pages can be cached under `PDF_OCR_CACHE_DIR` (default ignored `artifacts/ocr_cache`). If the OCR backend is unavailable or fails, extraction continues with warnings and whatever text/elements exist.
- **Tables and equations:** PyMuPDF's table finder emits table elements (Markdown rows); equation-like lines are preserved verbatim as equation chunks. These are heuristics and do not invent coefficients, cells, or symbols.
- **Provenance and warnings:** every page/element carries page number, source, method, and optional bbox; the result keeps the original keys (`file_name`, `page_count`, `pages` with `page_number`/`text`, `full_text`) and adds structured elements and extraction summary metadata.
- **Optional Docling:** disabled by default (`PDF_DOCLING_ENABLED=false`); when requested and installed it can supply layout pages, falling back to PyMuPDF with warnings if unavailable.

The Research Assistant splits structured pages into typed chunks (text windows default max 1,100 characters / 180 overlap, atomic Markdown tables, verbatim equations) with page provenance. Papers are extracted locally; document chunks are embedded and indexed in a session-scoped in-memory FAISS only after explicit consent. With consent, the user may optionally include local library passages in the document-grounded turn (via a separate checkbox). Questions retrieve relevant passages and send only selected excerpts plus recent chat history to the configured OpenRouter model. Removing/replacing an active paper clears the active document context while earlier turns remain in history.

Review My Research is a related but separate flow: it extracts PDF text locally, then on explicit user action/consent submits page text for model-assisted candidate-claim extraction. Source excerpts are matched back to extracted page text; candidates are validated/reconciled into one of three outcomes — Accepted (structure passed and the excerpt matched; traceability only), Rejected (clear structural failure), or Needs Review (ambiguous/unsuccessful source matching or artifacts that prevent reliable verification; an unmatched excerpt never means the claim is false). Accepted claims are grouped into category tabs (Main Findings, Supporting Findings, Background, Hypotheses, Methods & Study Design, Interpretations, Limitations) with counts, and JSON/CSV download data is generated in memory.

## Technology stack

- Python 3.10+ (validated in the current environment on Python 3.10.8)
- Streamlit 1.65 for the user interface and `streamlit.testing.v1.AppTest` UI tests
- LangGraph and LangChain/OpenAI-compatible interfaces for the agent integration
- OpenRouter chat and embedding APIs through `openai`
- Qwen3 embeddings (`qwen/qwen3-embedding-8b`, 768 dimensions) via OpenRouter
- FAISS CPU, NumPy, and JSON metadata for vector search
- PyMuPDF for PDF text/table extraction; optional Tesseract/pytesseract OCR and optional Docling
- PyTorch and Transformers for local DeBERTa inference
- Pydantic 2 for structured response/source validation
- pandas, scikit-learn, SciPy, and Jupyter notebooks for ML/data workflows
- pytest for automated tests

`requirements.txt` is currently unpinned and repeats `faiss-cpu` and `openai`. The code also imports `torch` and `transformers`, which are not listed in that file. Install compatible PyTorch and Transformers distributions for the target platform before using model/indexing workflows; the exact PyTorch wheel depends on CPU/GPU and platform. Optional OCR requires system Tesseract and its language data; optional Docling requires installing `docling`. There is no lock file in the current repository inventory.

## Repository structure

This tree describes the current checkout, excluding `.git`, the local `.venv`, Python bytecode caches, and pytest cache. Artifact and data subtrees are summarized because they contain large model/index files and resumable shards; artifact contents are ignored by git.

```text
.
├── .env.example
├── .gitignore
├── README.md
├── CONTRIBUTING.md
├── DELIVERY_REPORT.md
├── app.py
├── requirements.txt
├── agent/                 # LangGraph state, nodes, prompts, runtime
├── api/README.md          # API placeholder documentation
├── app/
│   ├── services/          # Agent, retrieval, PDF, chat, verification, config,
│   │                      # response schema, query planner, scholarly search,
│   │                      # evidence fusion, session safety
│   ├── styles/            # Theme and shared Streamlit styling
│   └── ui/                # Components, response renderer, and routed pages
├── artifacts/             # Ignored local assets: FAISS indexes, checkpoints,
│                          # staged versions/pointer, DeBERTa model, OCR cache,
│                          # calibration artifacts
├── configs/README.md
├── data/                  # Ignored raw/processed datasets
├── docs/                  # Architecture, sync, calibration, audit, implementation notes
├── ingestion/             # Article, chunk, claim, PDF, structured-chunk, sync,
│                          # layout-adapter, and index-versioning modules
├── ml/
│   ├── deberta_verifier.py
│   ├── calibration.py
│   └── fit_calibration.py
├── notebooks/             # SciFact ML notebooks and notebook README
├── research/providers/    # OpenAlex, Crossref, Europe PMC metadata adapters
├── retrieval/             # Embeddings, indexing, retrieval, vector store
├── screenshots/           # UI screenshots
├── tests/                 # Automated unit and Streamlit workflow tests
└── tools/                 # Evidence search, classification, PDF claim CLI tools
```

## Installation and setup (Windows PowerShell)

Run these commands from the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install platform-compatible PyTorch and Transformers packages if not already available (`ml/deberta_verifier.py` uses PyTorch/Transformers; `ingestion/chunker.py` uses Transformers). Optional OCR additionally needs the Tesseract executable and Python package support for it; optional Docling is only used when explicitly enabled.

### Optional OCR setup (Windows)

Verified working setup for scanned-PDF OCR (English and Arabic):

```powershell
# 1) Install the Tesseract engine (UB Mannheim build) and the Python binding
winget install --id UB-Mannheim.TesseractOCR -e
.\.venv\Scripts\python.exe -m pip install pytesseract

# 2) Point the app at the executable when it is not on PATH
#    (add to .env): TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

# 3) For Arabic (or other) languages, place traineddata in a user-writable
#    tessdata directory and set TESSDATA_PREFIX to that directory (Tesseract 5):
$tessdata = "$env:LOCALAPPDATA\tesseract-tessdata"
New-Item -ItemType Directory -Force -Path $tessdata
Copy-Item "C:\Program Files\Tesseract-OCR\tessdata\eng.traineddata" $tessdata
Invoke-WebRequest "https://github.com/tesseract-ocr/tessdata_fast/raw/main/ara.traineddata" -OutFile "$tessdata\ara.traineddata"
#    (add to .env): TESSDATA_PREFIX=%LOCALAPPDATA%\tesseract-tessdata
```

Without Tesseract the app still starts; scanned pages report an explanatory
"no readable text / OCR unavailable" message instead of failing. Optional
Docling (`pip install docling`, `PDF_DOCLING_ENABLED=true`) adds layout-aware
parsing but downloads layout models on first use and is noticeably slower than
the PyMuPDF default; keep it disabled unless layout quality is required.

Create a private local configuration file from the template, then edit it in a text editor:

```powershell
Copy-Item .env.example .env
```

Do not commit `.env`; `.gitignore` excludes it. Only configuration variable names are documented here — no secrets are committed. Key variables:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Credential for OpenRouter embeddings and chat-model calls. |
| `OPENROUTER_MODEL` | OpenRouter chat model identifier used for generation and claim extraction. |
| `EMBEDDING_MODEL` | Documented embedding model setting; the current embedding implementation uses the source constant `qwen/qwen3-embedding-8b`. |
| `EMBEDDING_DIMENSION` | Documented dimension setting; the current embedding implementation uses the source constant `768`. |
| `ELSEVIER_ARCHIVE_PATH` | Input archive path for corpus-index construction/sync; default `data/raw/articles_json.zip`. |
| `FAISS_INDEX_PATH` | Baseline/fallback local index directory. Runtime defaults to `artifacts/faiss_qwen_5000`; the builder CLI defaults to `artifacts/faiss_index`. Set it explicitly to the intended existing baseline index. |
| `ML_MODEL_PATH` | Legacy documented setting; the current DeBERTa adapter uses the fixed local `artifacts/models/scifact_deberta` path. |
| `RETRIEVAL_TOP_K` | Default number of library passages retrieved; default `5`. |
| `RETRIEVAL_ARTICLE_LIMIT` | Number of articles used by the corpus index-builder CLI; default `5000`. |
| `QUERY_PLANNING_ENABLED` | Enable the local deterministic query planner (default `true`; no network calls). |
| `EXTERNAL_SEARCH_ENABLED` | Opt in to external scholarly metadata search (default `false`). |
| `EXTERNAL_SEARCH_PROVIDERS` | Comma-separated providers from `openalex,crossref,europepmc`. |
| `EXTERNAL_SEARCH_MAX_RESULTS` | Per-provider result limit (1–10; default `5`). |
| `EXTERNAL_SEARCH_TIMEOUT_SECONDS` | Per-request timeout bound (default `10`). |
| `EXTERNAL_SEARCH_MAX_RETRIES` | Retry bound for external metadata requests (default `2`). |
| `EXTERNAL_SEARCH_CACHE_TTL_SECONDS` | In-memory provider cache TTL (default `3600`). |
| `EXTERNAL_SEARCH_MAILTO` | Optional contact email for providers supporting polite pools. |
| `INDEX_VERSIONING_ENABLED` | Enable pointer-based index resolution (default `true`). |
| `INDEX_POINTER_PATH` | Atomic active-index pointer JSON (default `artifacts/active_index.json`). |
| `INDEX_VERSIONS_DIR` | Root directory for staged/promoted index versions (default `artifacts/index_versions`). |
| `PDF_OCR_ENABLED` | Allow selective OCR fallback on low-text image pages (default `true`). |
| `PDF_OCR_LANG` | Tesseract language string (default `eng`). |
| `PDF_OCR_MIN_CHARS` | Native-text threshold below which OCR may run (default `40`). |
| `PDF_OCR_DPI` | Render DPI for OCR pages (default `200`). |
| `PDF_OCR_MAX_PAGES` | Maximum OCR pages per document (default `50`). |
| `PDF_OCR_CACHE_ENABLED` | Cache OCR results on disk for reuse (default `true`). |
| `PDF_OCR_CACHE_DIR` | Ignored OCR cache directory (default `artifacts/ocr_cache`). |
| `PDF_TABLES_ENABLED` | Enable table detection/extraction (default `true`). |
| `PDF_EQUATIONS_ENABLED` | Enable verbatim equation-line preservation (default `true`). |
| `PDF_DOCLING_ENABLED` | Enable optional Docling layout adapter when installed (default `false`). |
| `TESSERACT_CMD` | Optional path to the Tesseract executable when not on `PATH`. |
| `CALIBRATION_ENABLED` | Enable validated temperature-scaling calibration (default `false`). |
| `CALIBRATION_ARTIFACT_PATH` | Calibration artifact path (default ignored `artifacts/calibration/deberta_temperature.json`). |

The `.env.example` default for `FAISS_INDEX_PATH` and the application runtime default differ; configure the path explicitly to avoid loading a nonexistent directory.

### Required local assets and providers

- **OpenRouter (required for normal retrieval/generation):** a configured `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`; network access to OpenRouter. Embeddings use `qwen/qwen3-embedding-8b` with 768 dimensions; generation uses the configured chat model.
- **Research Assistant and library search:** a compatible FAISS directory containing `index.faiss` and `chunks.json`. The current main index is `artifacts/faiss_qwen_5000/`; its manifest is `sample_manifest.json`.
- **Claim Verification:** `artifacts/models/scifact_deberta/config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`. The adapter loads these locally and does not download a replacement.
- **External metadata search (optional):** network access to the selected providers' HTTPS endpoints; no provider API key is required. OpenAlex, Crossref, and Europe PMC return bibliographic metadata/abstracts only. No paywall bypass or publisher PDF download is attempted.
- **OCR/Docling (optional):** Tesseract binary/language data for OCR; Docling package only if `PDF_DOCLING_ENABLED=true`. Missing optional backends produce warnings/fallbacks, not startup failures.
- **Index rebuild/sync:** `data/raw/articles_json.zip`, compatible tokenizer/model dependencies, an OpenRouter key, and sufficient storage for checkpoint shards and the resulting index.
- **ML notebook reproduction:** SciFact files under `data/raw/scifact/` and processed CSVs under `data/processed/` as referenced by the notebooks.

The current local main FAISS directory is approximately 1,027 MiB, and the DeBERTa model weights are approximately 704 MiB. `data/raw/articles_json.zip` is approximately 962 MiB. These measured local sizes are approximate and can vary if artifacts are replaced. No API key, checkpoint, index, calibration artifact, or dataset download URL is supplied by this repository documentation; obtain artifacts through the project's authorized source/distribution.

## Launch and common commands

Launch the Streamlit application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

External search remains disabled by default; to opt in, set the variables in `.env` (for example `EXTERNAL_SEARCH_ENABLED=true`) and restart/reload the app. External queries still require per-question consent.

Corpus sync/versioning commands (see [docs/CORPUS_SYNC.md](docs/CORPUS_SYNC.md) for details):

```powershell
.\.venv\Scripts\python.exe -m ingestion.sync_corpus --archive data/raw/articles_json.zip --dry-run
.\.venv\Scripts\python.exe -m ingestion.sync_corpus --archive data/raw/articles_json.zip --promote
.\.venv\Scripts\python.exe -m ingestion.index_versioning status
.\.venv\Scripts\python.exe -m ingestion.index_versioning rollback
```

Discovery review queue (metadata/abstract only; never downloads full text):

```powershell
.\.venv\Scripts\python.exe -m ingestion.discover_candidates --query "your research topic" --dry-run
.\.venv\Scripts\python.exe -m ingestion.discover_candidates --queries-file topics.txt
.\.venv\Scripts\python.exe -m ingestion.discover_candidates --status
.\.venv\Scripts\python.exe -m ingestion.discover_candidates --approve <candidate_id> --note "in scope"
.\.venv\Scripts\python.exe -m ingestion.discover_candidates --reject <candidate_id>
```

Calibration diagnostics/fitting (see [docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md)):

```powershell
.\.venv\Scripts\python.exe -m ml.fit_calibration diagnose --json
# Fit is guarded: requires a genuinely held-out labeled dataset, --confirm-held-out,
# and(optionally) --training-data overlap checking. Prefer --dry-run first.
```

## Automated tests

Run the full suite from the repository root:

```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m pytest -q
```

The original 102-test baseline regression suite is preserved without deleting or weakening tests. Phase 1–6 additions plus the consolidated QA pass bring the suite to cover structured rendering/RTL, external research providers/contextual consent UI, corpus sync/versioning, single-document incremental ingestion and first-promotion recovery, source matching/claim status logic, category roles, passage-vs-paper counting, retrieval relevance, library card interactions and Paper Details navigation, Light Mode tokens, local evidence sufficiency, PDF processing v2, calibration, and session safeguards. Some tests construct small temporary indexes/artifacts (for example under ignored `artifacts/faiss_index_test`); none modify `artifacts/faiss_qwen_5000`. The full suite passes in the current environment; `tools/live_incremental_ingestion_check.py` performs the real-baseline acceptance and rollback test.

## Limitations

- Retrieval quality depends on the available local corpus, its indexing sample, embedding model compatibility, and top-k configuration.
- OpenRouter requests require network access, a configured API key, and a model identifier accepted by that service.
- The local verifier classifies individual retrieved passages. Its maximum softmax score is uncalibrated by default, and no calibrated artifact is shipped. The Phase 5 data audit found no untouched held-out labeled dataset, so calibration diagnostics report no calibration metrics. Calibration, if enabled later, affects confidence only and cannot fix label bias, retrieval errors, or global truth.
- External scholarly search is opt-in metadata/abstract-only search. The Research Assistant searches the local library first and only offers an inline per-question choice when local evidence is weak; a previous approval never authorizes a later question. Provider records can be incomplete, stale, duplicated, or rate-limited; fusion/deduplication is heuristic; external abstracts are not claim-verified evidence and no publisher PDFs are fetched.
- PDF OCR requires an installed Tesseract backend and language data; without it scanned/image-only pages may remain empty with extraction warnings. Table/equation detection is heuristic and may miss or misread content. Docling is optional and disabled by default. OCR caches, if enabled, are stored locally under an ignored path.
- PDF-chat embeddings and indexes are session-scoped, but selected passage text is sent to OpenRouter after consent. Review My Research sends text for claim extraction after the user requests extraction and consents in its workflow.
- The active FAISS index and local checkpoint are distribution-time assets; setup does not download them, and sync/versioning never modifies the baseline index. Index sync is a single-writer CLI workflow; old versions are not pruned automatically, and rollback depends on retained valid version directories. Pointer corruption/missing files fall back to the baseline index.
- The application remains a single-process Streamlit app with no accounts, authentication, or database persistence; multi-user SaaS features are deferred. Session state is bounded but lives only for the browser session and is lost when the session ends or is cleared.
- `requirements.txt` is unpinned, repeats entries, and omits direct `torch`/`transformers` (and optional OCR/Docling) imports. Reproduction requires environment-specific dependency resolution.

## Privacy and responsible use

Uploaded PDFs are extracted locally with PyMuPDF and the temporary upload file is removed after extraction. OCR, when used, runs locally (cache files stay under the local ignored path). In Research Assistant, document passages are not embedded or sent for answer generation until the user enables the consent control. External metadata search is disabled by default and requires explicit per-question confirmation; when enabled, the question is sent to the selected external providers. After consent, selected text is sent to OpenRouter for embeddings and retrieved excerpts for generation. Review My Research uses OpenRouter for model-assisted extraction after user action and consent. Do not submit confidential or restricted material unless its disclosure to the configured external service is authorized.

Conversation history, active document state, and external search results are held in Streamlit session state only. The app repairs/bounds this state and Settings provides "Clear session state" to remove it from the current session; no account or persistent conversation storage is implemented. The shared corpus index and local model are process-level read-only resources.

Use outputs as research assistance, not as a substitute for reading the source papers, expert review, or scientific judgment. Verify quotations, citations, and conclusions against original publications.

## Academic disclaimer

This repository is an academic project and its outputs are experimental. Retrieval coverage, extraction quality, external metadata, and passage-level model predictions may be incomplete or incorrect. No medical, legal, policy, or other professional advice is provided, and no claim should be treated as established solely because the application assigns a label, returns a source card, or produces a generated answer.

---

## License

This project is licensed under the MIT License.

Copyright (c) 2026 Abdelrahman Mohamed Elsayed Elissawi

See the [LICENSE](LICENSE) file for details.
