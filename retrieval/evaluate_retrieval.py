"""Small, explicit Recall@5 check; relevance labels are document level."""
import json
import os

from retrieval.embeddings import initialize_embedding_client
from retrieval.retriever import search_chunks
from retrieval.vector_store import load_vector_store


# Seeded from the paper used by the existing real integration checks. Add
# independently reviewed query/document pairs as the corpus evaluation grows.
EVALUATION_CASES = [
    {
        "query": "How does PEITC induce apoptosis in human glioblastoma cells?",
        "relevant_doc_ids": {"S0197018615000054"},
    },
]


def evaluate_recall_at_k(client, index, chunks, cases=EVALUATION_CASES, k=5):
    """Return per-query document hit and aggregate Recall@k (no accuracy claim)."""
    rows = []
    for case in cases:
        results = search_chunks(case["query"], client, index, chunks, top_k=k)
        retrieved = {item.get("doc_id") for item in results}
        relevant = set(case["relevant_doc_ids"])
        rows.append({
            "query": case["query"],
            "relevant_doc_ids": sorted(relevant),
            "retrieved_doc_ids": [item.get("doc_id") for item in results],
            "hit": bool(retrieved & relevant),
        })
    recall = sum(row["hit"] for row in rows) / len(rows) if rows else 0.0
    return {"k": k, "queries": len(rows), "recall_at_k": recall, "details": rows}


if __name__ == "__main__":
    from dotenv import load_dotenv
    from ingestion.index_versioning import resolve_active_index_path

    load_dotenv()
    index_dir = resolve_active_index_path(
        os.getenv("FAISS_INDEX_PATH", "artifacts/faiss_index")
    )
    index, stored_chunks = load_vector_store(str(index_dir))
    report = evaluate_recall_at_k(
        initialize_embedding_client(), index, stored_chunks, k=5
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
