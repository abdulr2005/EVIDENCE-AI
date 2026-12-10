# EVIDENCE AI
### Scientific Research & Evidence Verification Agent

EVIDENCE AI is a research assistant that retrieves scientific evidence for a user-provided claim, evaluates the relationship between the claim and each retrieved evidence passage using a traditional Machine Learning classifier, and produces a grounded explanation with traceable source references.

> **Project status:** Initial scaffold. Core implementation and experiments are in progress.

## Problem

Finding and assessing evidence across scientific literature is time-consuming. A language model alone can produce plausible answers that are not sufficiently grounded in the papers being reviewed.

EVIDENCE AI is designed to make the process more traceable by separating evidence retrieval, evidence classification, and answer generation.

## Proposed workflow

1. The user submits a scientific claim or research question.
2. The retrieval component searches the scientific abstract corpus and returns relevant passages.
3. The ML classifier evaluates each claim–evidence pair as:
   - `SUPPORT`: the evidence supports the claim.
   - `CONTRADICT`: the evidence contradicts the claim.
   - `NEI`: the selected evidence does not provide enough information.
4. The agent checks whether the retrieved evidence is sufficient and consistent.
5. The LLM prepares a concise answer grounded in retrieved evidence, with source identifiers.

The system must distinguish **absence of evidence** from **evidence that a claim is false**. It must not present a model prediction as a definitive scientific conclusion.

## Team responsibilities

| Workstream | Owner | Main responsibilities |
|---|---|---|
| AI Agent & RAG | Project lead | Agent workflow, retrieval orchestration, embeddings, FAISS integration, LLM integration, citations, application/API, and integration |
| Traditional Machine Learning | Teammate | SciFact data preparation, EDA, text preprocessing, TF-IDF features, Logistic Regression and Linear SVM training, evaluation, model export, and prediction interface |

The two workstreams will be developed independently and connected through a stable prediction interface.

## Planned technology

- Python
- scikit-learn (TF-IDF, Logistic Regression, Linear SVM)
- Sentence Transformers (retrieval embeddings)
- FAISS (vector similarity search)
- LangGraph (single-agent orchestration)
- OpenRouter (LLM access)
- Streamlit (interactive demo; planned)

Technology choices may be adjusted based on implementation and evaluation results.

## Dataset

The initial benchmark is **SciFact**, a scientific claim-verification dataset.

- Official repository: https://github.com/allenai/scifact
- Dataset documentation and files: https://github.com/allenai/scifact

The dataset contains scientific claims, research abstracts, and evidence annotations. The ML workstream will document the exact split and label construction used in experiments.

**Important evaluation notes**
- Use the official training and development annotations according to the dataset protocol.
- Do not invent labels for an unlabeled test split.
- Avoid leakage between training and evaluation examples.
- Report class distribution and per-class metrics, not accuracy alone.
- A prediction for one abstract is not a definitive verdict on the entire scientific literature.

## Repository structure

```text
EVIDENCE-AI/
├── agent/                  # LangGraph agent state, graph, nodes, prompts
├── retrieval/              # Embeddings, vector index, retriever
├── tools/                  # Agent-callable tools and ML adapter
├── app/                    # User interface
├── api/                    # Optional API entry point
├── configs/                # Runtime configuration
├── data/
│   ├── raw/                # Local dataset files (not committed)
│   └── processed/           # Local processed data (not committed)
├── artifacts/              # Local model and FAISS artifacts (not committed)
├── notebooks/              # Experiments and analysis
├── tests/                  # Unit and integration tests
├── docs/                   # Architecture and project notes
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Local setup

Python 3.10 or 3.11 is recommended.

1. Clone the repository:

   ```bash
   git clone https://github.com/abdulr2005/EVIDENCE-AI.git
   cd EVIDENCE-AI
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a local environment file:

   **Windows PowerShell**
   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS / Linux**
   ```bash
   cp .env.example .env
   ```

5. Add your own API key to `.env` when LLM integration is implemented. Never commit secrets.

## Model interface contract

The Agent workstream expects the ML workstream to expose a callable interface equivalent to:

```python
def predict(claim: str, evidence: str) -> dict:
    return {
        "label": "SUPPORT",  # SUPPORT | CONTRADICT | NEI
        "confidence": 0.0
    }
```

This is an interface contract only; the returned value above is illustrative, not a measured prediction. The final implementation must document whether confidence is calibrated and how `NEI` is produced.

## Evaluation plan

**ML classification**
- Macro F1-score
- Per-class precision and recall
- Confusion matrix
- Accuracy as a supplementary metric

**Retrieval**
- Recall@K where relevance annotations are available
- Mean Reciprocal Rank (MRR) where appropriate
- Retrieval latency

**End-to-end system**
- Evidence traceability and citation correctness
- Correct abstention when evidence is insufficient
- Qualitative review of grounded answers

No performance claims will be made until experiments have been run and results recorded.

## Security and data policy

- Keep API keys in `.env`; never commit credentials.
- Keep raw datasets, local indexes, model binaries, and generated artifacts outside Git unless there is a clear reason to version a small reproducible artifact.
- Do not upload private or restricted research documents without permission.
- Cite source papers and preserve stable document identifiers.

## Development status

- [x] Public repository created
- [x] Initial project structure and documentation
- [ ] SciFact data exploration and ML baseline
- [ ] Retrieval pipeline and FAISS index
- [ ] Agent workflow and ML tool integration
- [ ] Interactive demo
- [ ] Evaluation and final documentation

## Citation

If you use SciFact, cite the original dataset paper and follow the dataset's license and usage terms. Add the full bibliographic reference to the final report before submission.
