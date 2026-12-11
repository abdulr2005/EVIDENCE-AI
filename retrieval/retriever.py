from retrieval.embeddings import generate_embeddings
from retrieval.vector_store import normalize_embeddings


def search_chunks(query, client, index, chunks, top_k=5):
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if index.ntotal == 0:
        return []

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks count do not match.")

    # 1. Generate query embedding
    query_embeddings = generate_embeddings(
        client,
        [query],
        task_type="RETRIEVAL_QUERY",
    )

    # 2. Normalize query embedding
    query_vector = normalize_embeddings(query_embeddings)

    # 3. Check embedding dimensions
    if query_vector.shape[1] != index.d:
        raise ValueError("Query and index dimensions do not match.")

    # 4. Search in FAISS
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, k)

    # 5. Collect matching chunks
    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        result = chunks[int(idx)].copy()
        result["similarity_score"] = float(score)

        results.append(result)

    return results