import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingestion.article_loader import load_article_from_zip
from ingestion.chunker import (
    group_by_section,
    load_tokenizer,
    create_chunks,
)

from retrieval.embeddings import (
    initialize_embedding_client,
    generate_embeddings,
)

from retrieval.vector_store import (
    build_faiss_index,
    save_vector_store,
)


def main():
    # 1. Load one real research paper
    archive_path = ROOT / "data" / "raw" / "articles_json.zip"
    doc_id = "S0197018615000054"

    article = load_article_from_zip(archive_path, doc_id)

    print("PASS: Article loaded")
    print("Title:", article["title"])

    # 2. Create chunks
    sections = group_by_section(article)
    tokenizer = load_tokenizer()

    chunks = create_chunks(article, sections, tokenizer)

    selected_chunks = chunks[:5]

    print("PASS: Chunks created")
    print("Selected chunks:", len(selected_chunks))

    # 3. Generate real Gemini embeddings
    client = initialize_embedding_client()

    texts = [chunk["text"] for chunk in selected_chunks]

    embeddings = generate_embeddings(
        client,
        texts,
        task_type="RETRIEVAL_DOCUMENT",
    )

    print("PASS: Gemini embeddings generated")
    print("Embedding count:", len(embeddings))
    print("Embedding dimension:", len(embeddings[0]))

    # 4. Build FAISS index
    index = build_faiss_index(embeddings)

    print("PASS: Real FAISS index created")
    print("Vectors stored:", index.ntotal)

    # 5. Save index and chunks
    output_dir = ROOT / "artifacts" / "faiss_index_test"

    index_path, chunks_path = save_vector_store(
        index,
        selected_chunks,
        output_dir,
    )

    print("PASS: Vector store saved")
    print("Index:", index_path)
    print("Chunks:", chunks_path)

    print("\nREAL FAISS INTEGRATION TEST PASSED!")


if __name__ == "__main__":
    main()