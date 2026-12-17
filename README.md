# EVIDENCE-AI / Verity Research

Verity Research is a Streamlit research assistant built around a local scientific-paper corpus. It retrieves passages from a FAISS index, presents them with source metadata, and can compare a user-entered claim with retrieved evidence using a locally stored SciFact DeBERTa classifier. Users can also attach a PDF for document-grounded chat or review a paper for candidate claims.

The project addresses a practical research problem: language-model answers are easier to assess when their evidence is retrieved from a defined corpus and displayed alongside the response. Retrieval, claim verification, and claim extraction are separate workflows; their outputs should not be interpreted as proof that a statement is scientifically true.

## Features

- **Research Workspace:** entry point for the shared conversation history and research tools.
- **Research Assistant:** one Streamlit chat composer, conversation history, library-grounded questions, source display, streamed answers, and PDF attachment. The PDF workflow asks for consent before embeddings or selected passages are sent to OpenRouter.
- **Explore Library:** searches the configured local FAISS paper index and displays matching passages.
- **Claim Verification:** retrieves local-corpus passages, gates them for relevance, and classifies relevant passages as SUPPORT, CONTRADICT, or NEI with the local DeBERTa checkpoint. Ambiguous relevance results are marked for review rather than sent to the verifier.
- **Review My Research:** extracts PDF text locally, requests candidate claims from the configured OpenRouter model after user consent, checks candidate excerpts against extracted page text, and offers JSON/CSV downloads.
- **Settings, paper details, and external-research page:** supporting UI pages; the external-research page is an interface and does not implement a separate external scholarly search integration.

## System architecture

The application is a single Streamlit process. The UI calls Python services; retrieval uses OpenRouter embeddings and a local FAISS index plus JSON chunk metadata. The configured OpenRouter chat model generates research and document-chat responses. The local DeBERTa model is used by claim verification and is loaded from disk.

```mermaid
flowchart LR
    User --> UI[Streamlit app.py and routed pages]
    UI --> Services[app/services]
    Services --> History[Session-backed conversation history]
    Services --> Agent[Agent service]
    Agent --> Graph[LangGraph retrieve / classify / generate]
    Graph --> Embed[OpenRouter Qwen3 embeddings]
    Embed --> FAISS[(Local FAISS index)]
    FAISS --> Metadata[(chunks.json metadata and text)]
    Graph --> Verify[Local DeBERTa verifier when verification intent is selected]
    Graph --> LLM[OpenRouter chat model]
    LLM --> UI
    Services --> Pdf[Local PyMuPDF extraction and page chunks]
    Pdf --> TempIndex[Session-scoped temporary FAISS]
    TempIndex --> Embed
    TempIndex --> LLM
    UI --> Review[Review My Research]
    Review --> LocalPdf[Local PDF extraction and excerpt matching]
    Review --> LLM
```

The app also has a direct Claim Verification page: it searches the library through the retrieval service, then calls the relevance gate and DeBERTa adapter. It is distinct from ordinary research-answer generation.

### Agent and LangGraph workflow

`agent/runtime.py` loads environment configuration, initializes OpenRouter clients, loads the local vector store, and supplies the prediction adapter. `agent/graph.py` builds a compiled LangGraph with retrieval, optional classification, and answer-generation nodes. The graph only routes through classification when the caller specifies `intent="claim_verification"` and a predictor is available. The regular UI Claim Verification page has its own explicit service path described above.

```mermaid
flowchart TD
    Start([START]) --> Retrieve[Embed query and retrieve top-k local passages]
    Retrieve --> Route{intent is claim_verification and predictor exists?}
    Route -->|No| Generate[Generate grounded response from retrieved passages]
    Route -->|Yes| Classify[Relevance gate, then classify relevant evidence]
    Classify --> Generate
    Generate --> Result[Return report and source records]
    Result --> End([END])
```

The graph nodes can emit status/token events when streaming is requested. The UI consumes the stream and stores completed messages and their source records in the existing Streamlit session state.

## Retrieval and FAISS

`retrieval/embeddings.py` calls the OpenAI-compatible OpenRouter API using `qwen/qwen3-embedding-8b` and a 768-dimensional output. Query text receives the Qwen retrieval-query instruction; corpus text is embedded as retrieval documents. `retrieval/vector_store.py` normalizes vectors, builds a FAISS `IndexFlatIP`, and stores the index in `index.faiss` with aligned chunk records in `chunks.json`. `retrieval/retriever.py` ranks and diversifies the retrieved chunks. The application loads the configured index as a local asset; it does not build the large corpus index at app startup.

`retrieval/index_corpus.py` can build an index from `data/raw/articles_json.zip`. It selects a reproducible stratified sample (default 5,000 articles), chunks articles, batches embedding requests, and writes resumable JSON/NumPy checkpoint shards. Index construction requires network access to the embedding provider and can consume substantial disk space and API quota.

## Claim verification pipeline

The Claim Verification page retrieves passages from the local index. `app/services/relevance.py` marks each passage relevant, irrelevant, or ambiguous; irrelevant passages are excluded and ambiguous passages are marked needs-review. Only relevant passages are sent to `ml/deberta_verifier.py`. The adapter loads `artifacts/models/scifact_deberta` locally with `local_files_only=True`, uses evidence as the premise and the claim as the hypothesis, and maps model labels to SUPPORT, CONTRADICT, or NEI. The reported maximum softmax score is not calibrated confidence. A passage label is not an aggregate verdict about the claim or the literature.

```mermaid
flowchart LR
    Claim[User claim] --> Query[Embed claim and retrieve local passages]
    Query --> Gate[Assess passage relevance]
    Gate --> Exclude[Irrelevant: exclude from classification]
    Gate --> Review[Ambiguous: NEI / needs manual review]
    Gate --> DeBERTa[Relevant: local SciFact DeBERTa inference]
    DeBERTa --> Label[SUPPORT / CONTRADICT / NEI per passage]
    Exclude --> Results[Display groups with source metadata]
    Review --> Results
    Label --> Results
```

## PDF ingestion and document chat

`app/services/pdf.py` writes an upload temporarily, extracts page text with PyMuPDF, then removes the temporary file. Scanned/image-only PDFs without a text layer are rejected; OCR is not implemented. The Research Assistant splits pages into overlapping, page-labelled chunks (default maximum 1,100 characters and 180-character overlap), embeds them after consent, and builds a session-scoped in-memory FAISS index. In the current UI, document questions retrieve from the uploaded PDF only; the service has a library-retrieval helper, but the current page dispatches document questions with library inclusion disabled. Only selected excerpts and relevant recent chat history are sent to the configured OpenRouter chat model. The persistent library index is read-only in this flow.

```mermaid
flowchart TD
    Upload[PDF attached in native Streamlit chat input] --> Temp[Temporary file]
    Temp --> Extract[PyMuPDF page text extraction]
    Extract --> Chunks[Page-preserving overlapping chunks]
    Chunks --> Consent{User permits selected passages to be sent?}
    Consent -->|No| Wait[Keep extracted context local; do not embed or generate]
    Consent -->|Yes| Embed[OpenRouter document embeddings]
    Embed --> Memory[Session-scoped FAISS index]
    Question[Question] --> Retrieve[Retrieve relevant document passages]
    Memory --> Retrieve
    Retrieve --> Prompt[Document evidence excerpts plus recent history]
    Prompt --> Generate[Stream answer from configured OpenRouter model]
    Generate --> Sources[Display answer and page/library source records]
```

Review My Research is a related but separate flow: it extracts PDF text locally, then on explicit user action submits page text for model-assisted candidate-claim extraction. Source excerpts are matched back to extracted page text, candidates are validated/reconciled, and JSON/CSV download data is generated in memory.

## Technology stack

- Python 3.10+ (the current environment was Python 3.10.8)
- Streamlit for the user interface
- LangGraph and LangChain/OpenAI-compatible interfaces for the agent integration
- OpenRouter chat and embedding APIs through `openai`
- FAISS CPU, NumPy, and JSON metadata for vector search
- PyMuPDF for PDF text extraction
- PyTorch and Transformers for local DeBERTa inference
- pandas, scikit-learn, SciPy, and Jupyter notebooks for ML/data workflows
- pytest for automated tests

`requirements.txt` is currently unpinned and repeats `faiss-cpu` and `openai`. The code also imports `torch` and `transformers`, which are not listed in that file. Install compatible PyTorch and Transformers distributions for the target platform before using model/indexing workflows; the exact PyTorch wheel depends on CPU/GPU and platform. There is no lock file in the current repository inventory.

## Repository structure

This tree describes the current checkout, excluding `.git`, the local `.venv`, Python bytecode caches, and pytest cache. Artifact and data subtrees are summarized because they contain large model/index files and thousands of resumable shards.

```text
.
├── .env.example
├── .gitignore
├── README.md
├── CONTRIBUTING.md
├── DELIVERY_REPORT.md
├── app.py
├── cjch.pdf
├── test_review_2pages.pdf
├── requirements.txt
├── agent/                 # LangGraph state, nodes, prompts, runtime
├── api/README.md          # API placeholder documentation
├── app/
│   ├── services/          # Agent, retrieval, PDF, chat, verification, config
│   ├── styles/             # Theme and shared Streamlit styling
│   │   ├── __init__.py
│   │   └── theme.py
│   └── ui/                # Components and routed pages
├── artifacts/
│   ├── checkpoints/       # Resumable embedding batches (pilot and qwen_5000)
│   ├── faiss_index_test/  # Small test-generated index
│   ├── faiss_qwen_5000/   # Main local FAISS index and chunk metadata
│   ├── faiss_qwen_pilot_5/
│   └── models/scifact_deberta/ # Local DeBERTa checkpoint and tokenizer
├── configs/README.md
├── data/
│   ├── processed/         # Processed SciFact CSV files
│   └── raw/               # Article archive and SciFact source/split files
├── docs/                  # Architecture and repository audit
├── ingestion/             # Article, chunk, claim, and PDF ingestion
├── ml/deberta_verifier.py # Local passage/claim classification adapter
├── notebooks/             # Four SciFact ML notebooks and notebook README
├── retrieval/             # Embeddings, indexing, retrieval, vector store
├── screenshots/           # UI screenshots, including duplicate captures
├── tests/                 # Automated unit and Streamlit workflow tests
└── tools/                 # Evidence search, classification, PDF claim CLI tools
```

For the expanded tree and review notes, see [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md). For module responsibilities and flow diagrams, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Installation and setup (Windows PowerShell)

Run these commands from the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install platform-compatible PyTorch and Transformers packages if they are not already available. `ml/deberta_verifier.py` uses PyTorch and Transformers, while `ingestion/chunker.py` uses Transformers. Ensure the local project artifacts listed below are present before using the corresponding features.

Create a private local configuration file from the documented template, then edit it in a text editor:

```powershell
Copy-Item .env.example .env
```

Do not commit `.env`. `.gitignore` excludes it. Set these variables in `.env` as needed:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Credential for OpenRouter embeddings and model calls. |
| `OPENROUTER_MODEL` | OpenRouter chat model identifier used for answer generation and claim extraction. |
| `EMBEDDING_MODEL` | Documented embedding model setting. The current embedding implementation uses the source constant `qwen/qwen3-embedding-8b`; this environment variable is not read there. |
| `EMBEDDING_DIMENSION` | Documented dimension setting. The current embedding implementation uses the source constant `768`; this variable is not read there. |
| `ELSEVIER_ARCHIVE_PATH` | Input archive path for corpus-index construction; default `data/raw/articles_json.zip`. |
| `FAISS_INDEX_PATH` | Local index directory. The UI/agent runtime defaults to `artifacts/faiss_qwen_5000`; the index builder CLI defaults to `artifacts/faiss_index`. Set it explicitly to the intended existing index. |
| `ML_MODEL_PATH` | Present in `.env.example`, but the current DeBERTa adapter uses the fixed `artifacts/models/scifact_deberta` path instead. |
| `RETRIEVAL_TOP_K` | Default number of library passages retrieved; default `5`. |
| `RETRIEVAL_ARTICLE_LIMIT` | Number of articles used by the index-builder CLI; default `5000`. |

No API key, checkpoint, index, or dataset download URL is supplied by this repository documentation. Obtain artifacts through the project’s authorized source/distribution and place them at the paths expected by the application. The `.env.example` defaults for `FAISS_INDEX_PATH` and the application runtime default differ; configure the path explicitly to avoid loading a nonexistent directory.

### Required local assets

- **Research Assistant and library search:** a compatible FAISS directory containing `index.faiss` and `chunks.json`. The current main index is `artifacts/faiss_qwen_5000/`; its manifest is `sample_manifest.json`.
- **Claim Verification:** `artifacts/models/scifact_deberta/config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`. The adapter loads these locally and does not download a replacement.
- **Index rebuild:** `data/raw/articles_json.zip`, compatible tokenizer/model dependencies, an OpenRouter key, and sufficient storage for checkpoint shards and the resulting index.
- **ML notebook reproduction:** SciFact files under `data/raw/scifact/` and the processed CSVs under `data/processed/` as referenced by the notebooks.

The current main FAISS directory is approximately 1,027 MiB, and the DeBERTa model weights are approximately 704 MiB. `data/raw/articles_json.zip` is approximately 962 MiB. These measured local sizes are approximate and can vary if artifacts are replaced.

## Launch

```powershell
streamlit run app.py
```

The app opens in a browser. API-backed retrieval/generation requires a valid OpenRouter configuration. Local claim verification additionally requires the checkpoint files and a working PyTorch/Transformers installation.

## Automated tests

Run the full suite from the repository root:

```powershell
python -m pytest
```

Some tests construct a small index in `artifacts/faiss_index_test`; inspect the tests and workspace state before running if preserving that generated test artifact is important. During documentation work, the focused chat-history, workspace-chat, Review My Research, and claim-verification UI tests were run with pytest cache disabled: **15 passed**. The full suite was not run.

## Limitations

- Retrieval quality depends on the available local corpus, its indexing sample, embedding model compatibility, and top-k configuration.
- OpenRouter requests require network access, a configured API key, and a model identifier accepted by that service.
- The local verifier classifies individual retrieved passages. Its maximum softmax score is not calibrated, relevance is handled by a separate gate, and labels do not establish a global truth verdict.
- PDF extraction reads embedded text only; scanned PDFs and OCR are not supported by this path.
- PDF-chat embeddings are session-scoped and temporary, but selected passage text is sent to OpenRouter after consent. Review My Research sends text for claim extraction after the user requests extraction and consents in its workflow.
- The active FAISS index and local checkpoint are distribution-time assets; setup does not download them.
- `requirements.txt` is unpinned and omits direct `torch` and `transformers` imports. Reproduction therefore requires environment-specific dependency resolution.
- The external-research page does not provide a separate external literature-search integration.

## Privacy and responsible use

Uploaded PDFs are extracted locally with PyMuPDF and the temporary upload file is removed after extraction. In Research Assistant, document passages are not embedded or sent for answer generation until the user enables the consent control. After consent, selected text is sent to OpenRouter for embeddings and retrieved excerpts are sent for generation. Review My Research uses OpenRouter for model-assisted extraction after user action and consent. Do not submit confidential or restricted material unless its disclosure to the configured service is authorized. Conversation history and active document state are held in Streamlit session state; this project does not implement persistent account storage.

Use outputs as research assistance, not as a substitute for reading the source papers, expert review, or scientific judgment. Verify quotations, citations, and conclusions against original publications.

## Academic disclaimer

This repository is an academic project and its outputs are experimental. Retrieval coverage, extraction quality, and passage-level model predictions may be incomplete or incorrect. No medical, legal, policy, or other professional advice is provided, and no claim should be treated as established solely because the application assigns a label or returns a generated answer.
