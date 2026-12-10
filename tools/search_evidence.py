"""Agent tool wrapper around the retrieval subsystem."""

from retrieval.retriever import retrieve_evidence


def search_evidence(claim: str, top_k: int = 5):
    """Search the scientific corpus for evidence relevant to a claim."""
    return retrieve_evidence(claim=claim, top_k=top_k)
