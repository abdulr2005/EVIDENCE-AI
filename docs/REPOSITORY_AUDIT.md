# Repository Audit and Manual Cleanup Review

**Audit date:** 2026-12-17  
**Scope:** current `C:\Users\abdul\EVIDENCE-AI` checkout. This was a read-only inventory except for the authorized documentation updates to `README.md`, `docs/ARCHITECTURE.md`, and this file. No candidate was deleted, moved, renamed, or modified. The local `.env` file was not opened or inspected.

## Method and limits

The audit enumerated tracked and untracked working-tree files, reviewed relevant source/configuration/tests, checked file sizes and hashes for screenshots, and searched source/tests for references to likely artifacts. Large artifact folders were summarized by count and total size rather than printing the thousands of shard names. “Candidate” means a path for the owner to review manually; it is not an instruction or automated cleanup operation. An unreferenced script or document may still support manual work, reproducibility, or project provenance.

The existing checkout already contained unrelated modified and untracked project files. They were preserved; this documentation does not claim those pre-existing changes were made by this audit. The focused UI tests described below were run with pytest's cache disabled and Python bytecode writing disabled.

## A. Safe candidates for manual deletion

These are generated caches, OS metadata sidecars, an empty directory, or byte-identical screenshot copies. They are candidates only; no cleanup was performed.

### Generated caches

- `.pytest_cache/` (including `.pytest_cache/v/cache/`): pytest's regenerable cache.
- `__pycache__/`
- `agent/__pycache__/`
- `app/__pycache__/`
- `app/services/__pycache__/`
- `app/styles/__pycache__/`
- `app/ui/__pycache__/`
- `app/ui/components/__pycache__/`
- `app/ui/pages/__pycache__/`
- `ingestion/__pycache__/`
- `ml/__pycache__/`
- `retrieval/__pycache__/`
- `tests/__pycache__/`
- `tools/__pycache__/`

These contain generated Python bytecode. The scan excluded `.venv` internals from this list; do not confuse its package cache directories with repository source caches.

### Exact duplicate screenshot copies

SHA-256 hashes showed the following pairs are byte-identical. At most one file from each pair is redundant; retain whichever capture is useful:

- `screenshots/workspace_dark_1366x768.png` = `screenshots/workspace_final_dark_1366x768.png`
- `screenshots/workspace_dark_1920x1080.png` = `screenshots/workspace_final_dark_1920x1080.png`
- `screenshots/workspace_final_light_1366x768.png` = `screenshots/workspace_light_1366x768.png`
- `screenshots/workspace_final_light_1920x1080.png` = `screenshots/workspace_light_1920x1080.png`

All other screenshot captures should be reviewed for their value as design history or graduation evidence; no other duplicate hash group was found in `screenshots/`.

### OS metadata sidecars and empty folder

- `data/raw/._data`: AppleDouble sidecar metadata, not a project data file.
- `data/raw/scifact/cross_validation/._fold_1`: AppleDouble sidecar metadata.
- `data/raw/scifact/cross_validation/._fold_4`: AppleDouble sidecar metadata.
- `screenshots/_validation/`: present as an empty directory at audit time; no file contents were found.

## B. Review before deletion

These may be useful for reproducibility, evidence, future re-indexing, manual QA, or provenance. Their role should be confirmed by the owner before any removal.

### Screenshots, sample PDFs, and inspection tools

- `screenshots/explorer_dark.png`
- `screenshots/explorer_light.png`
- `screenshots/paper_details_dark.png`
- `screenshots/paper_details_light.png`
- `screenshots/research_assistant_answer.png`
- `screenshots/research_assistant_consent.png`
- `screenshots/research_assistant_dark.png`
- `screenshots/research_assistant_followup.png`
- `screenshots/research_assistant_light.png`
- `screenshots/research_assistant_removed.png`
- `screenshots/research_assistant_sources.png`
- `screenshots/sidebar_collapsed.png`
- `screenshots/sidebar_restored.png`
- `screenshots/workspace_dark.png`
- `screenshots/workspace_light.png`
- `screenshots/workspace_dark_1366x768.png`
- `screenshots/workspace_dark_1920x1080.png`
- `screenshots/workspace_light_1366x768.png`
- `screenshots/workspace_light_1920x1080.png`
- `screenshots/workspace_final_dark_1366x768.png`
- `screenshots/workspace_final_dark_1920x1080.png`
- `screenshots/workspace_final_light_1366x768.png`
- `screenshots/workspace_final_light_1920x1080.png`

These are development/product screenshots and may be useful as visual acceptance evidence. The four exact duplicate pairs are listed in category A.

- `cjch.pdf`: root-level sample PDF with no direct source/test reference located. Its provenance and purpose are unclear.
- `test_review_2pages.pdf`: a two-page sample PDF. `DELIVERY_REPORT.md` references it as a manual QA example; automated tests construct mocked uploads and do not require this file. Retain if it is an intended demonstration fixture.
- `inspect_corpus.py`: corpus inspection utility; no import/reference was found in application code or tests. It may still support manual data exploration.
- `inspect_elsevier.py`: archive inspection utility; no import/reference was found in application code or tests. It may document a one-off data investigation.

### Potentially obsolete or unreferenced source/documentation

- `app/ui/pages/dashboard.py`: contains a dashboard renderer but is not referenced by the current `app.py` route table; the routed landing page is `app/ui/pages/workspace.py`. Confirm whether it is retained for a planned route/history before considering removal.
- `api/README.md`: says an optional FastAPI entry point “may be added”; no API implementation directory files were found beyond this placeholder README.
- `configs/README.md`: generic configuration note; no configuration files are present under `configs/` in the audited tree.
- `notebooks/README.md`: describes notebook names that do not match the current numbered SciFact notebooks; replace/update rather than assume it is safe to discard.
- `CONTRIBUTING.md`: small contribution note; review against the intended submission workflow.
- `DELIVERY_REPORT.md`: historical delivery/status report containing project decisions and a manual PDF QA reference. It may be provenance rather than active documentation.
- `artifacts/faiss_qwen_pilot_5/`: a small five-article pilot index (about 1.14 MiB). It is separate from the main configured index and may be evaluation evidence.
- `artifacts/checkpoints/qwen_pilot_5/`: pilot embedding checkpoint files; retain if the pilot build is to be reproducible.
- `artifacts/checkpoints/faiss_pilot_5/`: pilot-related checkpoint directory; inspect its contents/role before removing.
- `artifacts/faiss_index_test/`: small test-generated index (about 0.02 MiB). `tests/test_retriever.py` and `tests/test_faiss_real_embeddings.py` refer to this path. Preserve the tests; if the test artifact is removed, verify those tests still set up their output safely.
- `data/processed/dev_processed.csv`
- `data/processed/test_claims_processed.csv`
- `data/processed/train_processed.csv`
- `data/processed/.gitkeep`

The processed CSVs are derived data but may be inputs to notebooks or ML experiments. Check notebook cells and intended reproducibility before removal. `.gitkeep` preserves the otherwise-empty directory if processed files are moved or regenerated.

### Large resumable and intermediate data

- `artifacts/checkpoints/qwen_5000/`: 14,896 files, about 999.25 MiB. It contains thousands of paired JSON/NumPy embedding batches plus checkpoint metadata used by `retrieval/index_corpus.py` to resume corpus embedding. The final main FAISS index exists, but these checkpoints are not interchangeable with it when resuming a build; deletion would force recomputation of cached embedding batches.
- `artifacts/checkpoints/qwen_pilot_5/`: pilot checkpoint state, subject to the same reproducibility consideration.
- `artifacts/checkpoints/faiss_pilot_5/`: pilot checkpoint state; inspect before removal.
- `data/raw/articles_json.zip`: 1,008,401,964 bytes (about 961.69 MiB). The source corpus archive used for index construction; not needed to query the already-built index, but needed to rebuild it.
- `data/processed/`: four files total, about 6.59 MiB. Derived data with possible notebook use.
- `.venv/`: local Python environment, not application source. It is not committed according to `.gitignore`, but deleting it affects this checkout's working setup and requires reinstallation; do not treat as a repository cleanup target without confirming.

### Dependency review

- `requirements.txt` lists `faiss-cpu` twice and `openai` twice. These repeated declarations appear redundant, but no dependency removal or version/pinning decision was made.
- `requirements.txt` does not list direct imports `torch` or `transformers` even though `ml/deberta_verifier.py` and `ingestion/chunker.py` use them. This is an environment/documentation gap, not a recommendation to remove dependencies.
- Requirements are unpinned. Reproducibility may improve with a reviewed lock/constraints strategy, but dependency files are outside the authorized documentation-only edit scope.

## C. Must be preserved

These files/directories implement the application, preserve essential tests/reproducibility, or provide project configuration and provenance. Do not classify the whole tests directory as removable.

### Application and backend source

- `app.py`
- `agent/__init__.py`, `agent/graph.py`, `agent/nodes.py`, `agent/prompts.py`, `agent/runtime.py`, `agent/state.py`
- `app/__init__.py`
- `app/services/__init__.py`, `app/services/agent.py`, `app/services/chat_history.py`, `app/services/claim_extraction.py`, `app/services/config.py`, `app/services/document_chat.py`, `app/services/pdf.py`, `app/services/relevance.py`, `app/services/retrieval.py`, `app/services/verification.py`
- `app/styles/__init__.py`, `app/styles/theme.py`
- `app/ui/__init__.py`, `app/ui/components/__init__.py`, `app/ui/components/components.py`
- `app/ui/pages/__init__.py`, `app/ui/pages/claim_verification.py`, `app/ui/pages/dashboard.py`, `app/ui/pages/explore_library.py`, `app/ui/pages/external_research.py`, `app/ui/pages/paper_details.py`, `app/ui/pages/research_assistant.py`, `app/ui/pages/review_research.py`, `app/ui/pages/settings.py`, `app/ui/pages/workspace.py`
- `ingestion/article_loader.py`, `ingestion/chunker.py`, `ingestion/claim_extractor.py`, `ingestion/pdf_loader.py`
- `ml/deberta_verifier.py`
- `retrieval/__init__.py`, `retrieval/embeddings.py`, `retrieval/evaluate_retrieval.py`, `retrieval/index_corpus.py`, `retrieval/retriever.py`, `retrieval/vector_store.py`
- `tools/__init__.py`, `tools/classify_evidence.py`, `tools/extract_claims_pdf.py`, `tools/search_evidence.py`

### Tests, fixtures, notebooks, and project configuration

- Preserve `tests/` and its full current suite:
  `tests/test_agent_rag.py`, `tests/test_article_loader.py`, `tests/test_chat_history.py`, `tests/test_chunker.py`, `tests/test_claim_export_cli.py`, `tests/test_claim_extractor.py`, `tests/test_claim_verification.py`, `tests/test_claim_verification_ui.py`, `tests/test_deberta_verifier.py`, `tests/test_document_chat.py`, `tests/test_embeddings.py`, `tests/test_faiss_real_embeddings.py`, `tests/test_index_corpus.py`, `tests/test_openrouter_embeddings.py`, `tests/test_pdf_loader.py`, `tests/test_project_scaffold.py`, `tests/test_real_chunk_embeddings.py`, `tests/test_retriever.py`, `tests/test_review_research_ui.py`, `tests/test_stratified_sampling.py`, `tests/test_streamlit_ui.py`, `tests/test_vector_store.py`, `tests/test_workspace_chat_ui.py`.
- `requirements.txt`, `.env.example`, `.gitignore`
- `notebooks/01_SciFact_Data_Exploration.ipynb`, `notebooks/02_SciFact_Baseline_Models.ipynb`, `notebooks/03_SciFact_Final_Models.ipynb`, `notebooks/04_SciFact_DeBERTa_NLI.ipynb`
- SciFact source data under `data/raw/scifact/`, including `claims_train.jsonl`, `claims_dev.jsonl`, `claims_test.jsonl`, `corpus.jsonl`, and all five `cross_validation/fold_N/` train/dev splits.
- `data/processed/train_processed.csv`, `data/processed/dev_processed.csv`, and `data/processed/test_claims_processed.csv` pending confirmation that the final notebooks no longer require them.
- `CONTRIBUTING.md` and `DELIVERY_REPORT.md` until the project owner decides whether historical submission context should be retained.

### Required runtime assets

These are not disposable caches for a runnable local deployment:

- `artifacts/faiss_qwen_5000/index.faiss` (728,632,365 bytes): main FAISS index used for local library retrieval.
- `artifacts/faiss_qwen_5000/chunks.json` (347,221,958 bytes): passage text and metadata aligned row-for-row with the FAISS vectors.
- `artifacts/faiss_qwen_5000/sample_manifest.json` (1,417,842 bytes): selected corpus sample and subject-area manifest.
- `artifacts/models/scifact_deberta/config.json`, `model.safetensors` (737,722,356 bytes), `tokenizer.json` (8,339,973 bytes), `tokenizer_config.json`: local classifier configuration, weights, and tokenizer. `ml/deberta_verifier.py` loads from this directory and requires local files.
- `artifacts/.gitkeep`, `data/raw/.gitkeep`, `data/processed/.gitkeep`: preserve directory scaffolding if the ignored local datasets/indexes are absent or moved during controlled setup.

`data/raw/articles_json.zip` is additionally required to **rebuild** the main index but not for querying an already-provided index. The SciFact files are needed for the training/evaluation notebooks and research reproducibility, not normal UI retrieval. The checkpoint shards in `artifacts/checkpoints/qwen_5000/` are required only to resume the current index build; they are not needed to query a finished index.

## D. Required/conditional runtime assets

| Path | Role | Runtime condition |
|---|---|---|
| `artifacts/faiss_qwen_5000/index.faiss` | Local nearest-neighbor index for the current corpus. | Needed for app library retrieval and agent RAG when this is the configured index. |
| `artifacts/faiss_qwen_5000/chunks.json` | Passage text and source metadata, aligned with index entries. | Needed with the index; loader rejects mismatched counts. |
| `artifacts/models/scifact_deberta/` | Local DeBERTa checkpoint/tokenizer. | Needed for Claim Verification; loaded locally on CPU or CUDA. |
| `.env` (file name only; contents not inspected) | Local API/model/index configuration. | OpenRouter retrieval/generation/extraction requires `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`; never commit secrets. |
| `data/raw/articles_json.zip` | Source corpus archive. | Needed to rebuild the index, not to query the existing index. |
| `artifacts/checkpoints/qwen_5000/` | Paired batch embeddings and chunk shards for resumable indexing. | Needed only to resume an interrupted compatible build; can be expensive to regenerate. |
| `data/raw/scifact/` and `data/processed/` | SciFact datasets and processed training/evaluation tables. | Needed for notebook/ML reproduction, not ordinary app operation. |

## Large files and directory totals

Sizes are measured in this checkout and rounded; paths may change if the owner refreshes assets.

| Path | Size/count | Purpose / review note |
|---|---:|---|
| `artifacts/checkpoints/` | 14,896 files; ~999.25 MiB | Mainly resumable `qwen_5000` embedding shards; expensive to recreate. |
| `artifacts/faiss_qwen_5000/index.faiss` | 728,632,365 bytes (~694.88 MiB) | Main local vector index. |
| `artifacts/faiss_qwen_5000/chunks.json` | 347,221,958 bytes (~331.14 MiB) | Main index's text and source metadata. |
| `artifacts/models/scifact_deberta/model.safetensors` | 737,722,356 bytes (~703.55 MiB) | DeBERTa weights required for local claim classification. |
| `data/raw/articles_json.zip` | 1,008,401,964 bytes (~961.69 MiB) | Source archive for corpus-index building. |
| `data/raw/` | 20 files; ~973.99 MiB | Article archive plus SciFact source/split files and OS sidecars. |
| `data/processed/` | 4 files; ~6.59 MiB | Processed SciFact data and `.gitkeep`. |
| `artifacts/faiss_qwen_pilot_5/` | 2 files; ~1.14 MiB | Small pilot index. |
| `artifacts/faiss_index_test/` | 2 files; ~0.02 MiB | Test index output. |
| `screenshots/` | 23 PNG files, ~3.2 MiB | UI evidence; includes four byte-identical pairs. |

The complete `artifacts/models/` directory was about 711.5 MiB (four files); the main `artifacts/faiss_qwen_5000/` directory was about 1,027.37 MiB (three files). These directory totals do not mean each file is independently required for every page.

## Exact repository tree at audit time

The tree below is the current source/artifact layout. `.git`, `.venv`, `.pytest_cache`, Python `__pycache__` directories, and `.env` are omitted. `.env` was confirmed to exist by name only; its contents were not read. Thousands of shard filenames and raw data rows are represented by their containing directory to keep the inventory readable.

```text
.
├── .env.example
├── .gitignore
├── README.md
├── CONTRIBUTING.md
├── DELIVERY_REPORT.md
├── app.py
├── cjch.pdf
├── inspect_corpus.py
├── inspect_elsevier.py
├── requirements.txt
├── test_review_2pages.pdf
├── agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── nodes.py
│   ├── prompts.py
│   ├── runtime.py
│   └── state.py
├── api/README.md
├── app/
│   ├── __init__.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── agent.py
│   │   ├── chat_history.py
│   │   ├── claim_extraction.py
│   │   ├── config.py
│   │   ├── document_chat.py
│   │   ├── pdf.py
│   │   ├── relevance.py
│   │   ├── retrieval.py
│   │   └── verification.py
│   ├── styles/{__init__.py,theme.py}
│   └── ui/
│       ├── __init__.py
│       ├── components/{__init__.py,components.py}
│       └── pages/
│           ├── __init__.py
│           ├── claim_verification.py
│           ├── dashboard.py
│           ├── explore_library.py
│           ├── external_research.py
│           ├── paper_details.py
│           ├── research_assistant.py
│           ├── review_research.py
│           ├── settings.py
│           └── workspace.py
├── artifacts/
│   ├── .gitkeep
│   ├── checkpoints/{faiss_pilot_5,qwen_5000,qwen_pilot_5}/
│   ├── faiss_index_test/
│   ├── faiss_qwen_5000/{chunks.json,index.faiss,sample_manifest.json}
│   ├── faiss_qwen_pilot_5/
│   └── models/scifact_deberta/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}
├── configs/README.md
├── data/
│   ├── processed/{.gitkeep,dev_processed.csv,test_claims_processed.csv,train_processed.csv}
│   └── raw/
│       ├── .gitkeep
│       ├── articles_json.zip
│       └── scifact/
│           ├── claims_{train,dev,test}.jsonl
│           ├── corpus.jsonl
│           └── cross_validation/fold_{1..5}/{claims_train_N,claims_dev_N}.jsonl
├── docs/{ARCHITECTURE.md,REPOSITORY_AUDIT.md}
├── ingestion/{article_loader.py,chunker.py,claim_extractor.py,pdf_loader.py}
├── ml/deberta_verifier.py
├── notebooks/
│   ├── 01_SciFact_Data_Exploration.ipynb
│   ├── 02_SciFact_Baseline_Models.ipynb
│   ├── 03_SciFact_Final_Models.ipynb
│   ├── 04_SciFact_DeBERTa_NLI.ipynb
│   └── README.md
├── retrieval/{__init__.py,embeddings.py,evaluate_retrieval.py,index_corpus.py,retriever.py,vector_store.py}
├── screenshots/
│   ├── explorer_{dark,light}.png
│   ├── paper_details_{dark,light}.png
│   ├── research_assistant_{answer,consent,dark,followup,light,removed,sources}.png
│   ├── sidebar_{collapsed,restored}.png
│   ├── workspace_{dark,light}.png
│   ├── workspace_{dark,light}_{1366x768,1920x1080}.png
│   ├── workspace_final_{dark,light}_{1366x768,1920x1080}.png
│   └── _validation/ (empty)
├── tests/
│   ├── test_agent_rag.py
│   ├── test_article_loader.py
│   ├── test_chat_history.py
│   ├── test_chunker.py
│   ├── test_claim_export_cli.py
│   ├── test_claim_extractor.py
│   ├── test_claim_verification.py
│   ├── test_claim_verification_ui.py
│   ├── test_deberta_verifier.py
│   ├── test_document_chat.py
│   ├── test_embeddings.py
│   ├── test_faiss_real_embeddings.py
│   ├── test_index_corpus.py
│   ├── test_openrouter_embeddings.py
│   ├── test_pdf_loader.py
│   ├── test_project_scaffold.py
│   ├── test_real_chunk_embeddings.py
│   ├── test_retriever.py
│   ├── test_review_research_ui.py
│   ├── test_stratified_sampling.py
│   ├── test_streamlit_ui.py
│   ├── test_vector_store.py
│   └── test_workspace_chat_ui.py
└── tools/{__init__.py,classify_evidence.py,extract_claims_pdf.py,search_evidence.py}
```

The shorthand brace forms above represent the exact file names listed in the corresponding sections. For example, `claims_{train,dev,test}.jsonl` means `claims_train.jsonl`, `claims_dev.jsonl`, and `claims_test.jsonl`.

## Tests run for this documentation task

Command used from the repository root with `.venv` Python 3.10.8, `PYTHONDONTWRITEBYTECODE=1`, and pytest's cache plugin disabled:

```text
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/test_chat_history.py tests/test_workspace_chat_ui.py tests/test_review_research_ui.py tests/test_claim_verification_ui.py
```

**Result:** 15 passed in 11.11 seconds. The full suite was not run. The focused test set includes Streamlit AppTest UI/workflow tests; this audit did not launch a browser-rendered Streamlit session.

## Documentation and audit limitations

- Artifact sizes and the working-tree inventory are a snapshot from 2026-12-17 and may change after the owner manually reviews the candidates.
- The `.env` contents were deliberately not inspected. Variable names and purposes were derived from `.env.example` and source access sites only.
- The full test suite was not run because some tests write into `artifacts/faiss_index_test`; only the focused UI/workflow set above was executed.
- No live OpenRouter call, full index rebuild, or DeBERTa inference was performed during the audit.
- The screenshot hash check establishes exact duplicate files but does not evaluate whether nonduplicate screenshots are obsolete or appropriate for final submission.
- The source shows current module behavior, but external provider retention policies and dataset redistribution rights were not independently assessed.
