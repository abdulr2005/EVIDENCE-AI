# EVIDENCE-AI 2.0 — Consolidated QA Fixes Implementation Report

Branch: `feature/evidence-ai-2.0` · Baseline: `main` @ `4108128` (untouched)
Implementation commit on the feature branch: `75bbfb5317fbdde50f4e5b86411732a1a8aacd05` (`fix(qa): consolidated 2.0 manual-testing fixes…`)
Full test suite: **262 passed** (`python -m pytest -q`)

## 1. Summary of implemented fixes

| QA finding | Status | Result |
|---|---|---|
| Light Mode visual redesign | Done | Approved "Arctic Research + Titanium Gold" palette applied across pages, cards, buttons, inputs, tables, dialogs, navigation, badges, and empty states; single brand gold `#D6B77C` used only as the action color with navy text; Dark Mode palette pinned unchanged. |
| Assistant loading experience | Done | One compact animated three-dot indicator with "Thinking…" / "Thinking — making your answer better" replaces stacked status output; internal stage tracking preserved; chat avatars unified (`account_circle` / `assistant`). |
| Assistant width and directionality | Done | Fixed 100ch chat cap removed; messages use the full workspace width; tables/code/cards stretch; prose keeps a 118ch readable measure; Arabic RTL / English LTR preserved and verified live. |
| Library result cards | Done | Entire card is one keyboard-accessible click target that selects the paper and updates Selected Evidence; hover/pointer/focus states added; separate `View Paper Details` action opens the full page. |
| Paper Details navigation | Done | `← Back to Search Results` above the detail tabs; query, results, selected evidence preserved; best-effort scroll restore to the selected card. |
| Claim Verification counting | Done | Evidence grouped by document (doc_id → DOI → chunk) with both counts shown, e.g. "6 supporting passages from 3 papers"; per-passage labels, excerpts, source attribution, confidence, and uncalibrated-softmax disclaimer retained. |
| Review My Research layout | Done | Category tabs with counts (Overview, Main Findings, Supporting Findings, Background, Hypotheses, Methods & Study Design, Interpretations, Limitations, Needs Review, Rejected Candidates); JSON/CSV export, expandable details, and source-match explanations preserved. |
| Category classification | Done | `hypothesis` and `methods` roles added to prompt/schema; explicit H1/H2/H3 and "we hypothesize/predict" markers plus explicit study-design descriptions are corrected deterministically for author-attributed claims; ambiguous text keeps its model role. |
| Source matching / claim status | Done | Structural failures remain Rejected; ambiguous/unsuccessful source matches become Needs Review (never Rejected); normalization folds unicode punctuation/ligatures/soft hyphens/line-break hyphenation; character-coverage fallback matching; legacy stored source-match rejections migrate to Needs Review; method/score recorded in exports. |
| Contextual external consent | Done | Local-first search, sufficiency gate, inline Yes/No offer for the current question only; No records a visible limitation note and never contacts providers; a previous Yes never authorizes a later question; blanket consent checkbox removed. |
| Standalone External Research page | Done | Kept; now shows explicit provider/configuration status in both disabled and enabled states with clear error feedback; manual consent-gated search retained. |
| Retrieval relevance | Done | Query topic gating demotes weakly related sources (e.g. Spatial Transformer for a self-attention question) while keeping genuinely close semantic matches, the top match, and useful diversity. |
| Incremental ingestion (one paper) | Done | `ingestion/add_document.py` + CLI + live acceptance: one PDF added to the real 5,000-doc baseline with zero re-embedding of existing chunks; first-promotion rollback to the baseline tested successfully; failed updates leave the active index untouched. |

## 2. Files and modules changed

**Frontend / design**
- `app/styles/theme.py` — new light palette + action tokens, gold button/tab/checkbox/chat-input/sidebar states, three-dot thinking animation, full-width chat CSS, interactive result-card CSS, back-navigation styles, review-tab hooks.
- `app/ui/pages/research_assistant.py` — thinking indicator, unified avatars, contextual external-consent flow, local-evidence probe, per-question decisions, limitation notes.
- `app/ui/pages/explore_library.py` — whole-card selection overlay, separate details action, context/scroll restoration.
- `app/ui/pages/paper_details.py` — `← Back to Search Results`.
- `app/ui/pages/claim_verification.py` — passage/unique-paper group counts.
- `app/ui/pages/review_research.py` — category tab interface with counts and empty states.
- `app/ui/pages/external_research.py` — status/configuration panels and copy updates.
- `app/ui/components/response_renderer.py` — limitation-note rendering.
- `app/services/chat_history.py` — additive `info_notice`/`title`/`limitations` message fields.

**Backend**
- `app/services/local_evidence.py` (new) — local evidence sufficiency gate.
- `app/services/retrieval.py` — pointer-aware resolution before caching so promoted versions are used without restart.
- `retrieval/retriever.py` — topic-gated relevance selection, passage/paper grouping helpers.
- `ingestion/claim_extractor.py` — new roles, prompt updates, role corrections, normalization/matching, status logic, reconciliation/export fields.
- `ingestion/add_document.py` (new) — single-document incremental ingestion.
- `ingestion/index_versioning.py` — first-promotion baseline snapshot for guaranteed rollback; `--baseline-index` CLI.
- `ingestion/sync_corpus.py` — passes the active index as the baseline target on promotion.

**Docs / tooling / tests**
- `README.md`, `docs/ARCHITECTURE.md`, `docs/CORPUS_SYNC.md`, `docs/EVIDENCE_AI_2_0_IMPLEMENTATION_NOTES.md`, `.env.example` updated.
- `tools/live_incremental_ingestion_check.py`, `tools/visual_review_light.py` (new); `tools/smoke_test_pages.py` extended to both themes.
- Updated tests: `tests/test_external_research_ui.py`, `tests/test_review_research_ui.py`, `tests/test_sync_corpus.py` (contract updates mandated by the QA findings, not weakened).
- New tests: `tests/test_add_document.py`, `tests/test_claim_status_logic.py`, `tests/test_claim_verification_counts.py`, `tests/test_light_theme.py`, `tests/test_library_navigation_ui.py`, `tests/test_local_evidence.py`, `tests/test_retriever_relevance.py`, `tests/test_index_resolution_refresh.py`.

## 3. Important architectural changes

- **Per-question external consent**: consent state lives on the conversation as a single pending decision/question pair that is consumed exactly once; there is no persistent "external on" flag.
- **First-promotion recovery**: `promote_index()` records the configured/active index as a `baseline` snapshot when no pointer exists, so `rollback` always has a valid target even before any prior version existed.
- **Single-document ingestion pipeline**: PDF/article → stable doc ID → page-attributed chunks → staged version with full carry-over of other documents → validation → atomic pointer promotion; embeddings are reused per chunk id + exact text.
- **Claim status semantics**: traceability failures (source matching) and structural failures are now separate classes with different UI treatment and honest explanations.
- **Cache-aware index resolution**: active index path resolution happens before `st.cache_resource`, making promoted versions usable immediately.

## 4. Light Mode design implementation

- Approved tokens: application background `#F2F6F9`, surfaces `#FFFFFF`, primary text `#243746`, secondary text `#668091`, borders `#DCE5EB`, brand gold `#D6B77C`.
- Gold is the **single** action color: primary buttons, sidebar-active rail, tab indicator, checkbox accent, chat-input send button, selected-card rail, scope chips, and summary accents. Hover tints are derived with `color-mix` from the same gold (no second gold hex anywhere).
- Gold surfaces always pair with dark navy text `#243746`; links, focus rings, and body text remain navy for contrast.
- Dark Mode palette values are pinned by tests and visually regression-captured (`screenshots/qa-fixes/10-assistant-dark.png`, `11-library-dark.png`).

## 5. Backend logic corrections

- **Source matching**: normalization now folds unicode quotes/dashes/ellipsis, zero-width/soft hyphens, NFKC ligatures, and line-break hyphenation. Matching falls back to character-coverage similarity (≥92% accepted as matched, 70–92% ambiguous, <70% failed).
- **Status logic**: structural failures → Rejected; ambiguous/unsuccessful matches → Needs Review with reasons that state an unmatched excerpt does not mean the claim is false; accepted = structure + sufficient source match (traceability only, never scientific truth).
- **Category roles**: `hypothesis` and `methods` added; deterministic, narrow corrections with `category_note` records; cited-prior-work policy unchanged; ambiguous cases keep the model role.
- **Evidence counting**: `group_passages_by_document` / `summarize_passage_group` produce passage + unique-paper counts used by the UI; messages explicitly say passages are not independent studies.
- **Relevance**: query-bigram/content-term gating limits weakly related candidates to a narrow score gap; single-term queries skip gating to protect recall.

## 6. External Research integration behavior

- Default state remains **disabled** (`EXTERNAL_SEARCH_ENABLED=false`); nothing is sent anywhere by default.
- Research Assistant flow: ask → local retrieval → if strongest local passage is below `LOCAL_EVIDENCE_MIN_SIMILARITY` (default 0.45) and external search is configured → explain insufficiency → inline **"Yes, Search External Sources" / "No, Continue with Local Library Only"**.
- Yes applies only to that exact question and is consumed once; No continues local-only with a visible limitation note; a new question always asks again.
- Provider results (OpenAlex, Crossref, Europe PMC) are labeled `External source · <provider>` with `Abstract only`/`Metadata only` badges, DOIs/URLs, and retrieval timestamps; they are never presented as local corpus content or claim-verified evidence; no paywalls are bypassed.
- The standalone page retains provider status, configuration status, manual consent-gated search, and error feedback.

## 7. Incremental ingestion and recovery results (real baseline)

Executed with `tools/live_incremental_ingestion_check.py`; report: `artifacts/incremental_ingestion_acceptance.json` (ok = true; 25/25 checks).

- Baseline: 5,000 documents / 237,185 chunks / 768 dimensions.
- Added `cjch.pdf` (14 pages) → 29 new chunks embedded via OpenRouter.
- Result: **5,001 documents / 237,214 chunks**; reused 237,185 vectors; embedded only the new paper's 29 chunks (67 s total including index assembly and validation).
- Baseline files untouched (size + mtime unchanged); new version staged under `artifacts/index_versions/add-cjch-20261220142512`.
- Search verification on the promoted index: the new paper's passage query returns the new document; a baseline document remains searchable.
- Rollback: pointer restored the original baseline (resolved path = `artifacts/faiss_qwen_5000`); re-promotion restored the added document (`active=add-cjch-20261220142512`, `previous=['baseline']`).
- Failure path: invalid upload raises an error and leaves the active pointer untouched.
- Final active state: the promoted version with 5,001 documents, with the original baseline recorded as the rollback target.

## 8. Full test results

- `python -m pytest -q` → **262 passed** (baseline 205 preserved; new QA suites added; updated existing tests reflect mandated behavior changes).
- New coverage: claim status/source matching regression, category assignment, passage vs unique-paper counts, external consent (including "No never invokes providers" and "previous Yes does not persist"), external attribution, incremental ingestion + embedding reuse + index promotion + first-promotion recovery, Light Mode tokens, Dark Mode preservation, library card interaction, Paper Details back navigation, local evidence sufficiency, retrieval relevance, index resolution refresh.
- Manual tooling: `tools/smoke_test_pages.py` (all 8 pages × light/dark = 16 renders, all OK in this environment).

## 9. Manual UI verification results

- Page smoke: all routed pages render without exceptions in both themes (AppTest).
- Playwright captures (`screenshots/qa-fixes/`): every page in Light Mode (desktop), the assistant and library at tablet width (834px), Dark Mode regression shots for assistant + library, the compact thinking state, a completed English answer with sources, and an Arabic RTL answer.
- Library interaction: clicking a card selects it and updates Selected Evidence; `View Paper Details` opens the page; `← Back to Search Results` restores the previous query/results/selection (AppTest-covered).
- Claim Verification: grouped captions render, e.g. "3 supporting passages from 2 papers — passages are retrieval units, not independent scientific studies".
- Review My Research: category tabs with counts render; empty categories show a clear empty state; needs-review and rejected candidates are separated.

## 10. Unresolved issues and limitations

- External search remains disabled by default in this environment (`EXTERNAL_SEARCH_ENABLED=false`); the contextual consent flow is implemented and tested, but live provider queries require the operator to enable the feature flag.
- Scroll restoration after returning to the search results is best-effort (component-based `scrollIntoView`); query/results/selection are fully preserved regardless.
- The live acceptance added `cjch.pdf` to the corpus as requested by the QA acceptance test; the version remains on disk (`artifacts/index_versions/`) and is the current active index, with the original baseline as the rollback target.
- Topic gating thresholds are conservative; very vague multi-term questions may retrieve fewer distinct documents. Thresholds are constants in `retrieval/retriever.py` and can be tuned.
- The "44 source-match errors" from the original manual test could not be re-run against the same document because the test PDF and its model extraction were not stored in the repository; the failure classes (line breaks, hyphenation, page boundaries, whitespace, ligatures, unicode punctuation) are reproduced in `tests/test_claim_status_logic.py`, and any remaining unmatched excerpts now surface as Needs Review rather than Rejected.

## 11. Git state

- Branch: `feature/evidence-ai-2.0`
- Implementation commit: `75bbfb5317fbdde50f4e5b86411732a1a8aacd05`; this documentation-only commit records that hash.
- `main` remains at `4108128` (not merged, not rewritten).
- `artifacts/faiss_qwen_5000` preserved and verified untouched across promotion/rollback.
- Generated indexes/pointer/report files live under the ignored `artifacts/` directory and are not committed.
