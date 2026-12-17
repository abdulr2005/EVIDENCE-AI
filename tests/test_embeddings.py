import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.embeddings import (
    initialize_embedding_client,
    generate_embeddings
)

texts = [
    "Deep learning is used in medical image classification.",
    "Machine learning models can predict financial market trends.",
    "Neural networks are used in natural language processing.",
    "Renewable energy systems improve power generation efficiency.",
    "Reinforcement learning trains agents through rewards."
]

client = initialize_embedding_client()

vectors = generate_embeddings(
    client,
    texts,
    task_type="RETRIEVAL_DOCUMENT"
)

print("Input texts:", len(texts))
print("Generated vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]))

assert len(vectors) == len(texts)
assert all(len(vector) == 768 for vector in vectors)

print("\nALL EMBEDDING TESTS PASSED!")