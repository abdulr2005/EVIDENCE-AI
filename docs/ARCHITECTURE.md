# Architecture Overview

User claim -> Retriever (embeddings + FAISS) -> ranked scientific evidence -> ML classifier (SUPPORT / CONTRADICT / NEI) -> Agent evidence aggregation and sufficiency check -> grounded LLM answer with source identifiers.

## Responsibilities
- Retrieval finds candidate abstracts/passages relevant to a claim.
- The ML classifier predicts the relationship between one claim and one evidence passage.
- The agent orchestrates retrieval, classification, sufficiency checks, and response generation.
- The LLM explains supplied evidence; it must not invent scientific support.

## Integration contract
The ML workstream should expose a Python callable accepting `claim` and `evidence`, returning a label and confidence. The Agent workstream wraps this callable as a tool. Agree on the module path and confidence semantics before integration.

## Constraints
- Preserve train/dev/test separation.
- Do not invent unavailable test labels.
- Distinguish NEI from CONTRADICT.
- Preserve document identifiers throughout the pipeline.
- Abstain or qualify the answer when evidence is insufficient.
