import sys
import json
import tempfile
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.vector_store import (
    normalize_embeddings,
    build_faiss_index,
    save_vector_store,
)


def main():
    # 1. Create sample embeddings
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
    ]

    chunks = [
        {"chunk_id": "chunk_1", "text": "Machine learning research."},
        {"chunk_id": "chunk_2", "text": "Deep learning methods."},
        {"chunk_id": "chunk_3", "text": "Statistical analysis."},
    ]

    # 2. Test normalization
    normalized = normalize_embeddings(embeddings)

    assert normalized.dtype == np.float32
    assert normalized.shape == (3, 3)
    assert np.allclose(
        np.linalg.norm(normalized, axis=1),
        1.0
    )

    print("PASS: Embeddings normalization")

    # 3. Build FAISS index
    index = build_faiss_index(embeddings)

    assert index.ntotal == 3
    assert index.d == 3

    print("PASS: FAISS index creation")

    # 4. Search for similar vectors
    query = normalize_embeddings([[1.0, 0.0, 0.0]])

    scores, indices = index.search(query, k=2)

    assert indices[0][0] == 0

    print("PASS: Similarity search")
    print("Top matching chunk:", chunks[indices[0][0]])
    print("Similarity score:", scores[0][0])

    # 5. Test saving and loading
    with tempfile.TemporaryDirectory() as temp_dir:
        index_path, chunks_path = save_vector_store(
            index,
            chunks,
            temp_dir
        )

        loaded_index = faiss.read_index(str(index_path))

        with open(chunks_path, "r", encoding="utf-8") as file:
            loaded_chunks = json.load(file)

        assert loaded_index.ntotal == 3
        assert len(loaded_chunks) == 3

        print("PASS: Save and reload vector store")

    print("\nALL VECTOR STORE TESTS PASSED!")


if __name__ == "__main__":
    main()