from pathlib import Path
import json

import faiss
import numpy as np


def normalize_embeddings(embeddings):
    vectors = np.asarray(embeddings, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if vectors.shape[0] == 0 or vectors.shape[1] == 0:
        raise ValueError("Embeddings cannot be empty.")

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain invalid values.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Cannot normalize zero vectors.")

    normalized = vectors / norms

    return np.ascontiguousarray(normalized, dtype=np.float32)


def build_faiss_index(embeddings):
    vectors = normalize_embeddings(embeddings)

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    return index


def save_vector_store(index, chunks, output_dir):
    if index.ntotal != len(chunks):
        raise ValueError(
            "Number of vectors must match number of chunks."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    index_path = output_path / "index.faiss"
    chunks_path = output_path / "chunks.json"

    faiss.write_index(index, str(index_path))

    with open(chunks_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    return index_path, chunks_path

def load_vector_store(input_dir):
    input_path = Path(input_dir)

    index_path = input_path / "index.faiss"
    chunks_path = input_path / "chunks.json"

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")

    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError("Index vectors and chunks count do not match.")

    return index, chunks