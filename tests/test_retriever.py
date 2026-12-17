import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.embeddings import initialize_embedding_client
from retrieval.vector_store import load_vector_store
from retrieval.retriever import search_chunks


def main():
    # 1. Load saved vector store
    store_dir = ROOT / "artifacts" / "faiss_index_test"

    index, chunks = load_vector_store(store_dir)

    print("PASS: Vector store loaded")
    print("Stored vectors:", index.ntotal)

    # 2. Initialize Gemini
    client = initialize_embedding_client()

    print("PASS: Gemini client initialized")

    # 3. Ask a research question
    query = "How does PEITC induce apoptosis in human glioblastoma cells?"

    print("\nResearch question:", query)

    # 4. Retrieve relevant chunks
    results = search_chunks(
        query=query,
        client=client,
        index=index,
        chunks=chunks,
        top_k=3,
    )

    # 5. Display results
    print("\nRetrieved results:", len(results))

    for rank, result in enumerate(results, start=1):
        print(f"\n--- Result {rank} ---")
        print("Title:", result.get("title"))
        print("Section:", result.get("section"))
        print("Similarity:", round(result["similarity_score"], 4))
        print("Text:", result["text"][:500])

    if not results:
        raise AssertionError("No results were retrieved.")

    print("\nREAL SEMANTIC SEARCH TEST PASSED!")


if __name__ == "__main__":
    main()