# EVIDENCE-AI / Verity Research: Architecture

## Scope and implementation boundary

This document describes the source currently present in this repository. The Streamlit entry point is `app.py`; the app title is “Verity Research.” The application routes to the Workspace, Research Assistant, Explore Library, Review My Research, Claim Verification, External Research, Settings, and Paper Details page functions. `app/ui/pages/dashboard.py` exists in the tree but is not in the current route map. The current source is authoritative where older reports or notebook notes disagree.

The application has two model service boundaries: OpenRouter is used for text embeddings and configured chat-model generation/extraction; DeBERTa inference is loaded from a local checkpoint. FAISS indexes and the associated JSON passages are local files. The Streamlit UI and local PDF extraction execute in the application process.

## Complete system architecture

```mermaid
flowchart LR
    User[Researcher] --> Streamlit[Streamlit app.py]
    Streamlit --> Pages[app/ui/pages]
    Pages --> UIComponents[app/ui/components and app/styles/theme.py]
    Pages --> Services[app/services]
    Services --> History[Session state: chats and active PDF context]
    Services --> AgentService[app/services/agent.py]
    AgentService --> Runtime[agent/runtime.py]
    Runtime --> Graph[LangGraph workflow]
    Graph --> Retrieval[retrieval/retriever.py]
    Retrieval --> Embeddings[OpenRouter Qwen3 embeddings]
    Embeddings --> FAISS[(Local FAISS index)]
    FAISS --> ChunkJSON[(chunks.json passage metadata)]
    Graph --> Relevance[Local relevance gate]
    Relevance --> DeBERTa[Local SciFact DeBERTa checkpoint]
    Graph --> ChatModel[OpenRouter chat model]
    ChatModel --> Pages
    Pages --> PDFService[app/services/pdf.py]
    PDFService --> PyMuPDF[Local PyMuPDF extraction]
    PyMuPDF --> PageChunks[Page-labelled document chunks]
    PageChunks --> Consent{Explicit consent in document chat}
    Consent -->|Yes| TemporaryFAISS[(Session-scoped FAISS index)]
    TemporaryFAISS --> Embeddings
    TemporaryFAISS --> ChatModel
    Pages --> ClaimExtraction[Review My Research service]
    ClaimExtraction --> ChatModel
    ClaimExtraction --> Validation[Local source-excerpt matching and validation]
    Validation --> Downloads[JSON / CSV download data]
```

The diagram shows logical dependencies, not network calls from every page. For example, standard Claim Verification uses the retrieval service and local verifier directly. Only graph calls made with the explicit verification intent pass through the LangGraph classifier node.

## Module responsibilities

| Module/path | Responsibility |
|---|---|
| `app.py` | Streamlit page setup, shared styling/theme initialization, sidebar navigation, and route dispatch. |
| `app/ui/components/` | Sidebar, shared presentation components, and page-level controls. |
| `app/styles/theme.py` | Theme state and shared CSS/rendering helpers. |
| `app/ui/pages/workspace.py` | Workspace landing view and navigation into the research assistant/tools. |
| `app/ui/pages/research_assistant.py` | Single native `st.chat_input`, conversation history rendering, PDF attachment/consent, and request dispatch. |
| `app/ui/pages/explore_library.py` | Local corpus search and result display. |
| `app/ui/pages/claim_verification.py` | Direct local library retrieval, relevance classification, and passage-level result rendering. |
| `app/ui/pages/review_research.py` | PDF review interaction, consent, candidate results, and downloadable JSON/CSV. |
| `app/ui/pages/settings.py` | Runtime/index/model configuration status display. |
| `app/services/chat_history.py` | Session-state conversation and message behavior shared by chat UI. |
| `app/services/agent.py` | Agent service configuration and ordinary/streaming LangGraph call adapters. |
| `app/services/retrieval.py` | Cached local index/chunk loading and library search service. |
| `app/services/document_chat.py` | Page-aware chunking, transient PDF index, document/library retrieval, evidence prompt, and OpenRouter response generation. |
| `app/services/pdf.py`, `ingestion/pdf_loader.py` | Temporary upload handling and local page-wise PDF text extraction. |
| `app/services/relevance.py`, `app/services/verification.py` | Relevance gate and local model invocation/result grouping for claim-evidence passages. |
| `app/services/claim_extraction.py`, `ingestion/claim_extractor.py` | OpenRouter-assisted page claim candidate extraction, source matching, validation, reconciliation, and JSON/CSV serialization. |
| `agent/state.py`, `agent/prompts.py`, `agent/nodes.py`, `agent/graph.py`, `agent/runtime.py` | Agent state, prompts, retrieval/classify/generate nodes, graph topology, and dependency initialization. |
| `retrieval/embeddings.py` | OpenRouter-compatible Qwen3 embedding client and query/document formatting. |
| `retrieval/retriever.py` | FAISS search result ranking, metadata joining, and source summaries. |
| `retrieval/vector_store.py` | Vector normalization, FAISS index construction, serialization, and index/chunk count checks. |
| `retrieval/index_corpus.py` | Stratified corpus sampling, article chunking, resumable embedding checkpoints, and FAISS index creation. |
| `ml/deberta_verifier.py` | Local-only loading and inference for the SciFact DeBERTa NLI checkpoint. |
| `tools/` | Command-line entry points for evidence search, evidence classification, and PDF claim extraction. |

## Agent and RAG workflow

`agent.runtime.create_agent()` reads `.env` through `python-dotenv`, initializes OpenRouter embedding/chat clients, loads the configured local FAISS index and chunk metadata, reads `RETRIEVAL_TOP_K`, and supplies the default local DeBERTa predictor unless a predictor was injected. `agent.graph.build_graph()` compiles a LangGraph with three nodes:

1. `retrieve`: embed the user query, search the configured FAISS index, and attach matching passage records to state.
2. `classify`: conditionally invoked only when `intent == "claim_verification"` and a prediction function is present. The node applies the relevance gate and sends relevant evidence/claim pairs to the supplied verifier.
3. `generate`: produces a grounded answer from state evidence using the configured OpenRouter chat model; it can emit status and token events when streaming is enabled.

The graph always begins with retrieval and ends after generation. A missing/empty retrieval set is handled in the node/prompt path as an insufficiency, not as evidence that a claim is false. The research assistant's regular research question path uses the graph's retrieval and generation flow. The Claim Verification page separately calls `search_research_library()` and `classify_evidence()`; it does not rely on the graph route.

```mermaid
flowchart TD
    Start([START]) --> Retrieve[Retrieve query-matched passages]
    Retrieve --> Route{Explicit claim_verification intent and predictor supplied?}
    Route -->|No| Generate[Generate evidence-grounded report]
    Route -->|Yes| Classify[Gate relevance and classify eligible passages]
    Classify --> Generate
    Generate --> Output[Report, sources, optional stream events]
    Output --> End([END])
```

### RAG index construction and search

The corpus index builder reads `data/raw/articles_json.zip` without extracting every archive member to disk, samples distinct articles by subject area with a seed, chunks article sections using the tokenizer in `ingestion/chunker.py`, embeds batches, and writes resumable batch pairs (`batch_*.json` and `batch_*.npy`) under a checkpoint directory. Embedding metadata records the provider, model, dimension, and sampled-document hash so an incompatible checkpoint is rejected. The builder saves `index.faiss`, `chunks.json`, and `sample_manifest.json` in its output directory.

The embedding implementation has source constants `qwen/qwen3-embedding-8b` and 768 dimensions. Query strings are prefixed with a Qwen retrieval instruction. `vector_store.py` stores L2-normalized vectors in FAISS `IndexFlatIP`, so inner product is used on normalized vectors. On loading, it verifies that the number of indexed vectors equals the number of chunk records. The application reads this local index; it does not build or modify it for normal library search.

## Claim verification pipeline

The page `app/ui/pages/claim_verification.py` accepts one claim and a selected retrieval count, obtains passages from the local corpus, and calls `app.services.verification.classify_evidence()`. The relevance gate in `app/services/relevance.py` avoids calling the classifier on clearly unrelated passages. Ambiguous passages are displayed as NEI/needs-review without a DeBERTa prediction. Relevant passages are batched through `ml/deberta_verifier.predict_batch()`.

The verifier loads `artifacts/models/scifact_deberta` with `local_files_only=True`; it checks the checkpoint label map (0 CONTRADICT, 1 SUPPORT, 2 NOINFO), uses evidence as premise and claim as hypothesis, truncates at 256 tokens, and runs on CUDA when available or CPU otherwise. NOINFO is exposed as NEI. The confidence shown is the maximum softmax output and is explicitly uncalibrated. UI results preserve passage/source fields and report passage-level groups; they do not aggregate a global truth verdict.

```mermaid
flowchart TD
    Input[Claim text] --> Query[Embed claim and search local FAISS corpus]
    Query --> Retrieved[Retrieved passages with source metadata]
    Retrieved --> Gate[Assess evidence relevance]
    Gate --> Irrelevant[Irrelevant passages excluded]
    Gate --> Ambiguous[Ambiguous passages set to NEI / needs review]
    Gate --> Eligible[Relevant passage texts]
    Eligible --> Model[Local DeBERTa NLI: evidence premise, claim hypothesis]
    Model --> Labels[SUPPORT / CONTRADICT / NOINFO mapped to NEI]
    Irrelevant --> Display[Display passage groups and source metadata]
    Ambiguous --> Display
    Labels --> Display
```

## PDF processing and document chat

The chat composer uses Streamlit's native file-accepting `st.chat_input` and accepts PDF files. `app/services/pdf.py` writes the upload to a named temporary `.pdf`, calls `ingestion.pdf_loader.extract_pdf()`, and removes the temporary path in a `finally` block. PyMuPDF extracts text page-by-page; a document with no text layer raises an error. OCR is not part of this pipeline.

`document_chat.chunk_pages()` preserves the source page number and creates chunks up to 1,100 characters with 180-character overlap by default. Chunks are embedded in batches through the OpenRouter embedding API and indexed in an in-memory FAISS index. The index and embeddings are stored in the active Streamlit conversation/document state. The current UI dispatches document questions with library inclusion disabled, so those turns retrieve from the uploaded document only; a library retrieval helper exists in the service but is not enabled by this page. The current message request uses selected document excerpts and up to six recent chat messages; the full PDF is not included in the answer-generation request. Answer generation is streamed through the OpenAI-compatible OpenRouter chat endpoint and source records retain page metadata.

The UI requires explicit consent before creating embeddings or sending excerpts for answer generation. Removing/replacing the active paper clears the active context/index from conversation state but retains earlier chat turns. This describes application behavior; it is not a guarantee about retention by the external model provider.

```mermaid
flowchart TD
    File[PDF upload] --> Temp[Temporary local PDF file]
    Temp --> Extract[PyMuPDF text extraction per page]
    Extract --> Cleanup[Delete temporary file after extraction]
    Extract --> Split[Page-labelled chunks, max 1,100 chars, 180 overlap]
    Split --> Consent{User consent enabled?}
    Consent -->|No| Local[Keep parsed data in session; do not embed or generate]
    Consent -->|Yes| Embed[OpenRouter document embeddings in batches]
    Embed --> Index[Session-scoped in-memory FAISS]
    Query[Chat question] --> DocSearch[Retrieve document passages]
    Index --> DocSearch
    DocSearch --> Context[Selected document passages and recent turns]
    Context --> LLM[OpenRouter chat completion, streamed]
    LLM --> Result[Answer and source records]
```

### Review My Research

Review My Research is not the document-chat index path. The page extracts the PDF locally, asks for user consent, and calls the OpenRouter-backed `app.services.claim_extraction` service. `ingestion.claim_extractor` processes page text, validates model-produced candidates and page/source excerpts, tracks failed pages and needs-review/rejected candidates, and serializes accepted results for JSON/CSV downloads. Source matching establishes traceability to extracted text; it does not establish scientific correctness.

## Configuration and local assets

`app/services/config.py` and `agent/runtime.py` read dotenv settings. The primary operational values are `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `FAISS_INDEX_PATH`, and `RETRIEVAL_TOP_K`. The builder additionally reads `ELSEVIER_ARCHIVE_PATH` and `RETRIEVAL_ARTICLE_LIMIT`; its batch size is a CLI argument. `.env.example` also documents `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, and `ML_MODEL_PATH`, but the current implementation uses embedding constants and a fixed local DeBERTa directory respectively. The application's default index path is `artifacts/faiss_qwen_5000`; `retrieval/index_corpus.py` defaults its output to `artifacts/faiss_index`, so set `FAISS_INDEX_PATH` deliberately.

Required local assets for this checkout's common workflows:

- Main corpus: `artifacts/faiss_qwen_5000/index.faiss`, `chunks.json`, and `sample_manifest.json`.
- Local classifier: `artifacts/models/scifact_deberta/config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`.
- Corpus rebuild: `data/raw/articles_json.zip` and an authorized OpenRouter key; resumable shards can be kept under `artifacts/checkpoints/`.
- Research/ML reproducibility: SciFact claim/corpus/split files under `data/raw/scifact/`, processed CSVs under `data/processed/`, and the final notebooks in `notebooks/`.

No checkpoint or dataset download link is defined in the source. Current dependencies are described by the unpinned `requirements.txt`; it omits direct imports of PyTorch and Transformers and repeats `openai` and `faiss-cpu`. See the README for the Windows setup and known setup caveats.

## Repository map

The exact current tree and manual artifact audit are maintained in [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md). Source folders are `agent/`, `app/`, `ingestion/`, `ml/`, `retrieval/`, `tests/`, and `tools/`; notebooks and data/artifacts support training, evaluation, and local execution.
