# Contributing

1. Create focused branches such as `feature/agent-retrieval` or `feature/ml-baseline`.
2. Keep ML training and agent orchestration in their respective folders.
3. Never commit API keys, raw datasets, model binaries, vector indexes, or local environment files.
4. Add tests and update docs when interfaces change.
5. Use descriptive commits and pull requests for integration.

Ownership: Agent/RAG owns `agent/`, `retrieval/`, `tools/`, and app integration. ML owns notebooks, training/evaluation code, and the exported prediction interface.
