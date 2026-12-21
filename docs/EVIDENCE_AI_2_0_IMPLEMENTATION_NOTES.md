# EVIDENCE-AI 2.0 — Implementation Notes

## Phase 0 — Baseline audit

### Repository state

- Baseline commit: `4108128` (`Finalize EVIDENCE-AI graduation project`).
- `origin/main` verified at the same commit before branching; no divergence.
- Development branch: `feature/evidence-ai-2.0` (branched from `4108128`).
- Working tree at audit time: clean.
- Protected regression suite: **102 passed** (`python -m pytest -q`).

### Environment and version constraints

| Component | Observed version / state |
|---|---|
| Python | 3.10.8 (`.venv`) |
| Streamlit | 1.65.0 |
| Pydantic | 2.14.4 |
| pytest | 9.2.0 |
| PyMuPDF | 1.28.2 (`Page.find_tables` available) |
| requests | 2.34.2 |
| PyTorch / Transformers | 2.14.1+cpu / 5.20.2 |
| Tesseract OCR | Not installed in the audit environment |
| Docling | Not installed in the audit environment |

Streamlit 1.65 supports the existing primitives used by the app (`st.chat_input`
with `accept_file`, `st.status`, `st.write_stream`, `st.container(key=...)`,
`st.pills`/widgets). The redesign uses supported Streamlit primitives plus
escaped HTML/CSS, so no Components V2 dependency is required and the app keeps
working if the optional custom-component API is unavailable.

### Current entry points and contracts

- `app.py` — Streamlit entry point; page router with `current_page` session key.
- `app/ui/components/components.py` — sidebar navigation, shared components.
- `app/styles/theme.py` — CSS custom-property palettes (light/dark) and
  allowed-HTML content renderers (`render_page_header`, `render_notice`, ...).
- `app/ui/pages/research_assistant.py` — single composer; native `st.chat_input`
  with `accept_file=True`; stores turns through `app/services/chat_history.py`.
  Streams answers from `app/services/agent.py` (LangGraph) or
  `app/services/document_chat.py` (uploaded PDFs). Explicit consent before
  document embeddings/generation.
- `app/services/agent.py` — UI-facing wrapper around `agent/runtime.py`.
  Event contract: `status`, `token`, `error`, `update`, `final`.
- `agent/graph.py`, `agent/nodes.py`, `agent/state.py`, `agent/runtime.py` —
  LangGraph `retrieve -> (classify) -> generate`; optional claim verification
  only when `intent == "claim_verification"` and a predictor is supplied.
  `agent/state.py` carries `retrieved_evidence`, `classified_evidence`,
  `final_report`, `sources`, `errors`.
- `app/services/retrieval.py` — cached FAISS load and library search; index path
  from `FAISS_INDEX_PATH` (default `artifacts/faiss_qwen_5000`).
- `app/services/document_chat.py` — local PDF page chunking, session-scoped
  FAISS index, streamed OpenRouter generation, `source_record` display
  contract (`source`, `label`, `page_number`, `title`, `doc_id`, `chunk_id`,
  `doi`, `section`, `text`, `similarity_score`).
- `app/services/verification.py` + `app/services/relevance.py` — relevance gate
  then local DeBERTa passage classification. Labels `SUPPORT`, `CONTRADICT`,
  `NEI`; ambiguous passages are `needs_review` and never sent to the model.
- `ml/deberta_verifier.py` — local checkpoint `artifacts/models/scifact_deberta`
  loaded with `local_files_only=True`; returns `label`, `confidence`
  (uncalibrated max softmax), `probabilities`.
- `retrieval/embeddings.py` — Qwen3 embeddings via OpenRouter
  (`qwen/qwen3-embedding-8b`, 768 dimensions); instruction-aware query format.
- `retrieval/retriever.py` — cosine candidate pool, duplicate removal,
  document-diverse selection, source summary.
- `retrieval/vector_store.py` — `index.faiss` + `chunks.json` aligned pairs.
- `retrieval/index_corpus.py` — resumable stratified 5,000-paper index builder.
- `ingestion/pdf_loader.py` — PyMuPDF native text extraction; raises when no
  text is found (no OCR).
- `ingestion/article_loader.py`, `ingestion/chunker.py` — Elsevier JSON ZIP
  article loading and token-window chunking.
- `ingestion/claim_extractor.py` — page-aware claim extraction, source excerpt
  matching, reconciliation, JSON/CSV export.
- `app/ui/pages/explore_library.py`, `claim_verification.py`,
  `review_research.py`, `paper_details.py`, `settings.py`,
  `external_research.py` (currently a non-functional roadmap page).
- `.env.example` documents OpenRouter, embedding, dataset, index, ML, and
  retrieval variables. `.env` is ignored by git and was only inspected for
  variable names (never values).
- Existing tests: 102 tests across agent RAG, retrieval/embeddings/vector
  store, chunking/loading, document chat, claim verification/extraction/UI,
  DeBERTa adapter, review-research UI, workspace chat UI, Streamlit imports.

### Existing contracts that must be preserved

- `source_record()` display keys and labels (existing tests assert
  `Uploaded document · p. N` and `Local Research Library`).
- `run_research_query` / `run_research_query_stream` signatures and event
  types.
- Graph node functions and default graph behavior without external providers.
- `search_chunks`, `load_vector_store`, `save_vector_store`, `generate_embeddings`
  signatures and index format.
- `extract_pdf()` return keys (`file_name`, `page_count`, `pages`, `full_text`)
  and page keys (`page_number`, `text`).
- `append_message()` current keyword contract; new fields are additive.
- Existing UI test hooks: `assistant_suggestion_*` buttons, single
  `st.chat_input`, no `file_uploader` on the Research Assistant page,
  `workspace_*` sidebar keys, claim verification group subheaders.

### Files expected to change / be added

**Phase 1 — Research Assistant UI 2.0 + structured responses**

- Add `app/services/response_schema.py` (Pydantic response/source schema,
  language detection, Markdown fallback, safe escaping helpers).
- Add `app/ui/components/response_renderer.py` (block renderer, per-message
  RTL/LTR, source cards, safe Markdown fallback).
- Update `app/services/chat_history.py` (optional structured message data).
- Update `app/ui/pages/research_assistant.py` (redesigned layout, research
  scope control, status stages, structured rendering, source cards).
- Update `app/ui/components/components.py` and `app/styles/theme.py` (compact
  sidebar labels, conversation layout, responsive composer/source styles).
- Update `app/services/document_chat.py` / `agent/nodes.py` to expose source
  provenance fields without changing existing contracts.

**Phase 2 — Query planning + external scholarly search + fusion**

- Add `research/` package (`providers/base.py`, `openalex.py`, `crossref.py`,
  `europepmc.py`, `registry.py`) with bounded retries, timeouts, caching.
- Add `app/services/query_planner.py`, `app/services/scholarly_search.py`,
  `app/services/evidence_fusion.py`.
- Extend `agent/state.py`, `agent/nodes.py`, `agent/graph.py`, `agent/runtime.py`
  with optional planner / external-search nodes (disabled when callables are
  not supplied so existing graph tests remain valid).
- Update `app/services/agent.py`, `research_assistant.py`,
  `app/ui/pages/external_research.py`, `settings.py`, `.env.example`.

**Phase 3 — Incremental corpus sync**

- Add `ingestion/sync_corpus.py`, `ingestion/index_versioning.py`,
  `ingestion/discover_candidates.py` (provider-driven discovery + review
  queue; metadata/abstract only) and `docs/CORPUS_SYNC.md`.
- Add pointer-based active index resolution (original artifacts untouched).
- Add `tests/test_sync_corpus.py`, `tests/test_discover_candidates.py`.

**Phase 4 — OCR, layout, tables, equations**

- Update `ingestion/pdf_loader.py` (per-page native/OCR routing, cache,
  optional Docling adapter, table/equation elements, provenance).
- Add `ingestion/structured_chunks.py` and layout adapters.
- Update `app/services/pdf.py`, `app/services/document_chat.py`,
  `app/ui/pages/review_research.py`, `app/ui/components/components.py`.
- Add `tests/test_pdf_processing_v2.py`.

**Phase 5 — DeBERTa calibration**

- Add `ml/calibration.py`, `ml/fit_calibration.py`, `docs/CALIBRATION_REPORT.md`.
- Update `ml/deberta_verifier.py`, `app/services/verification.py`,
  `app/ui/pages/claim_verification.py` (raw scores preserved; calibrated fields
  only when an artifact exists and is enabled).

**Phase 6 — Docs, regression, smoke checks**

- Update `README.md`, `docs/ARCHITECTURE.md`, `docs/CORPUS_SYNC.md`,
  `.env.example`, `requirements.txt` (optional extras documented as comments).
- Add `app/services/session_safety.py`, `tests/test_session_safety.py`
  (bounded/validated session state, explicit session clearing), and
  `tools/smoke_test_pages.py` (renders every routed page through
  `streamlit.testing.v1.AppTest`).
- Add `ingestion/discover_candidates.py`, `tests/test_discover_candidates.py`
  (provider-driven discovery review queue; metadata/abstract only).
- Run full suite and manual Streamlit smoke checks; record results in the
  final agent report.

### Guardrails / non-goals

- `main` is never modified; all work stays on `feature/evidence-ai-2.0`.
- Qwen3 embedding config, FAISS format, OpenRouter generation path, and local
  DeBERTa checkpoint are retained.
- No alternative model/embedding/vector-database comparisons.
- Active index `artifacts/faiss_qwen_5000` is only read; new indexes are staged
  separately and promoted via a pointer.
- New capabilities are feature-flagged with safe local fallbacks.
- No secrets, model weights, indexes, datasets, or OCR caches are committed.

## Consolidated QA fixes pass (post-manual testing)

The manual QA pass after Phase 6 produced a second implementation round. The
same guardrails apply; `main` remains at `4108128` and every change below stays
on `feature/evidence-ai-2.0`.

| QA finding | Implementation |
|---|---|
| Light Mode redesign ("Arctic Research + Titanium Gold") | `app/styles/theme.py`: approved tokens (`#F2F6F9`/`#FFFFFF`/`#243746`/`#668091`/`#DCE5EB`), single brand gold `#D6B77C` as the action color with derived hover tints, gold primary buttons/nav-active rails/tab indicators/checkbox accents/chat send button, all paired with navy text. Dark Mode palette unchanged. |
| Assistant loading experience and icons | One compact animated three-dot `Thinking…` / `Thinking — making your answer better` state replaces `st.status` multi-line output (`app/ui/pages/research_assistant.py`); every chat turn uses the shared `account_circle` / `assistant` avatar scheme. |
| Assistant width and directionality | Chat message containers are full width, the 100ch cap is removed, prose keeps a 118ch readable measure while tables/code/cards stretch; existing per-message RTL/LTR rendering is preserved and extended to lists/tables. |
| Library result cards | Whole card is one accessible click target via a full-card button overlay; a separate `View Paper Details` action opens the detail page; hover/focus/selected states added (`app/ui/pages/explore_library.py`, theme CSS). |
| Paper Details navigation | `← Back to Search Results` above the tabs plus session-preserved query/results/selection, `paper_return_target`, and a best-effort scroll restore to the selected card. |
| Claim Verification counting | `summarize_passage_group`/`group_passages_by_document` (doc_id → DOI → chunk) display both passage and unique-paper counts ("6 supporting passages from 3 papers"); per-passage labels, excerpts, confidence, and the uncalibrated-softmax disclaimer remain. |
| Review My Research categories | Category tabs with counts (Overview, Main Findings, Supporting Findings, Background, Hypotheses, Methods & Study Design, Interpretations, Limitations, Needs Review, Rejected Candidates); JSON/CSV exports preserved; new `hypothesis`/`methods` roles plus narrow deterministic marker corrections (`ingestion/claim_extractor.py`). |
| Source matching and claim status | Structural failures are Rejected; ambiguous/unsuccessful source matches become Needs Review (never Rejected); normalization folds quotes/dashes/ligatures/soft hyphens and matching adds character-coverage fallback; legacy stored results are migrated in `reconcile_claim_result`; export fields record method/score and category notes. |
| Contextual external consent | Local-first flow with `app/services/local_evidence.py` sufficiency gate; inline Yes/No offer rendered only when local evidence is weak and external search is configured; decisions are per-question and consumed once; No records a visible limitation note; blanket consent checkbox removed. Standalone External Research page now shows configuration status (enabled/limits/cache) in both states. |
| Retrieval relevance | Query topic gating in `retrieval/retriever.py`: passages without a query bigram and with too few content terms must stay within `TOPIC_GAP_WITHOUT_MATCH` of the top score, so weakly related papers (e.g. Spatial Transformer for a self-attention question) are dropped while genuinely close semantic matches survive. |
| Incremental ingestion (one paper) | `ingestion/add_document.py` (PDF or normalized article → stable `pdf-<sha256>` ID, page-attributed chunks, all other documents carried over with reconstructed vectors, only new chunks embedded, staged/validated/promoted), CLI, and acceptance tool. `promote_index` records the configured baseline as a `baseline` rollback target when no pointer exists, so first-promotion rollback always restores the original index. |
| Tests | New suites: `test_claim_status_logic.py`, `test_add_document.py`, `test_local_evidence.py`, `test_retriever_relevance.py`, `test_claim_verification_counts.py`, `test_library_navigation_ui.py`, `test_light_theme.py`; updated sync/UI tests for the mandated behavior changes; `tools/smoke_test_pages.py` now checks every page in both themes; `tools/live_incremental_ingestion_check.py` runs the real-baseline acceptance + rollback. |
