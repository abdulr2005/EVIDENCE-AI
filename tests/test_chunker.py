import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingestion.article_loader import load_article_from_zip
from ingestion.chunker import (
    group_by_section,
    load_tokenizer,
    count_tokens,
    build_section_text,
    create_chunks
)

article = load_article_from_zip(
    ROOT / "data/raw/articles_json.zip",
    "S0197018615000054"
)

sections = group_by_section(article)
tokenizer = load_tokenizer()

print("Tokenizer maximum length:", tokenizer.model_max_length)
print("Backend truncation:", tokenizer.backend_tokenizer.truncation)

print("\nSECTION TOKEN STATISTICS")

for name, units in sections.items():

    text = build_section_text(units)

    print(
        name,
        "| Units:", len(units),
        "| Characters:", len(text),
        "| Tokens:", count_tokens(text, tokenizer)
    )

chunks = create_chunks(
    article,
    sections,
    tokenizer,
    chunk_size=200,
    overlap=40
)

print("\nTOTAL CHUNKS:", len(chunks))

print("\nCHUNKS PER SECTION:")

section_counts = Counter(c["section"] for c in chunks)

for name, count in section_counts.items():
    print(name, ":", count)

print("\nINDIVIDUAL CHUNK SIZES:")

for chunk in chunks:
    print(
        chunk["section"],
        "|",
        chunk["chunk_index"],
        "|",
        chunk["token_count"],
        "tokens"
    )

print("\nMAXIMUM TOKENS:", max(c["token_count"] for c in chunks))