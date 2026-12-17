import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingestion.article_loader import load_article_from_zip
from ingestion.chunker import (
    group_by_section,
    load_tokenizer,
    create_chunks
)
from retrieval.embeddings import (
    initialize_embedding_client,
    generate_embeddings
)

# Load research paper
article = load_article_from_zip(
    ROOT / "data/raw/articles_json.zip",
    "S0197018615000054"
)

# Create chunks
sections = group_by_section(article)
tokenizer = load_tokenizer()

chunks = create_chunks(
    article,
    sections,
    tokenizer,
    chunk_size=200,
    overlap=40
)

# Select only 5 chunks
sample_chunks = chunks[:5]

texts = [chunk["text"] for chunk in sample_chunks]

# Generate embeddings
client = initialize_embedding_client()

vectors = generate_embeddings(
    client,
    texts,
    task_type="RETRIEVAL_DOCUMENT"
)

print("Selected chunks:", len(sample_chunks))
print("Generated embeddings:", len(vectors))
print("Vector dimensions:", len(vectors[0]))

for chunk, vector in zip(sample_chunks, vectors):
    print(
        chunk["chunk_id"],
        "|",
        chunk["section"],
        "|",
        len(vector),
        "dimensions"
    )

assert len(vectors) == 5
assert all(len(v) == 768 for v in vectors)

print("\nREAL CHUNK EMBEDDING TEST PASSED!")