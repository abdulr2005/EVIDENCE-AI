"""Build a resumable FAISS index from a bounded sample of a JSON ZIP archive."""
import json
import os
import random
import time
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from ingestion.article_loader import load_article_from_zip


def _embedding_metadata(sample_doc_ids=None):
    import hashlib

    from retrieval.embeddings import EMBEDDING_DIMENSION, MODEL_NAME

    return {
        "provider": "openrouter",
        "model": MODEL_NAME,
        "dimension": EMBEDDING_DIMENSION,
        "sample_sha256": hashlib.sha256(
            "\n".join(sample_doc_ids or []).encode("utf-8")
        ).hexdigest() if sample_doc_ids is not None else None,
    }


def list_document_ids(archive_path):
    """List article IDs without extracting archive members to disk."""
    with ZipFile(archive_path) as archive:
        return sorted(
            Path(name).stem for name in archive.namelist()
            if name.startswith("json/") and name.endswith(".json")
        )


def stratified_sample(records, sample_size, seed=42):
    """Choose distinct records by round-robin subject area with seeded order."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")

    unique_records = {}
    for record in records:
        doc_id = str(record.get("doc_id", "")).strip()
        title = str(record.get("title", "")).strip()
        if not doc_id or not title or doc_id in unique_records:
            continue
        areas = record.get("subject_areas") or ["Unclassified"]
        areas = sorted({str(area).strip() for area in areas if str(area).strip()})
        unique_records[doc_id] = {
            **record,
            "doc_id": doc_id,
            "title": title,
            "subject_areas": areas or ["Unclassified"],
        }

    if len(unique_records) < sample_size:
        raise ValueError(
            f"Requested {sample_size} articles, but found only {len(unique_records)} valid articles."
        )

    pools = defaultdict(list)
    for record in unique_records.values():
        for area in record["subject_areas"]:
            pools[area].append(record)

    rng = random.Random(seed)
    areas = sorted(pools)
    rng.shuffle(areas)
    for pool in pools.values():
        rng.shuffle(pool)

    positions = dict.fromkeys(pools, 0)
    counts = Counter()
    selected = []
    selected_ids = set()
    while len(selected) < sample_size:
        available_areas = [
            area for area in areas if positions[area] < len(pools[area])
        ]
        if not available_areas:
            break
        area = min(available_areas, key=lambda value: (counts[value], areas.index(value)))
        pool = pools[area]
        while positions[area] < len(pool):
            candidate = pool[positions[area]]
            positions[area] += 1
            if candidate["doc_id"] in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate["doc_id"])
            counts.update(candidate["subject_areas"])
            break

    if len(selected) != sample_size:
        raise ValueError(f"Could select only {len(selected)} of {sample_size} requested articles.")
    return selected


def select_stratified_articles(archive_path, sample_size=5000, seed=42):
    """Read article metadata directly from ZIP members and stratify it."""
    records = []
    with ZipFile(archive_path, "r") as archive:
        for member in sorted(
            name for name in archive.namelist()
            if name.startswith("json/") and name.endswith(".json")
        ):
            with archive.open(member) as file:
                paper = json.load(file)
            metadata = paper.get("metadata") or {}
            title = metadata.get("title")
            if not title:
                continue
            records.append({
                "doc_id": str(paper.get("docId") or Path(member).stem),
                "title": title,
                "publication_year": metadata.get("pub_year"),
                "subject_areas": metadata.get("subjareas") or [],
            })
    return stratified_sample(records, sample_size, seed)


def save_sample_manifest(records, output_dir, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "sample_manifest.json"
    manifest = {
        "seed": seed,
        "article_count": len(records),
        "subject_area_counts": dict(sorted(Counter(
            area for record in records for area in record["subject_areas"]
        ).items())),
        "articles": [
            {
                "doc_id": record["doc_id"],
                "title": record["title"],
                "publication_year": record.get("publication_year"),
                "subject_areas": record["subject_areas"],
            }
            for record in records
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected {len(records)} distinct articles (seed {seed})")
    for area, count in manifest["subject_area_counts"].items():
        print(f"  {area}: {count}")
    print(f"Sample manifest: {manifest_path}")
    return manifest_path


def _save_checkpoint(checkpoint_dir, batch_number, chunks, vectors):
    import numpy as np

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = checkpoint_dir / f"batch_{batch_number:06d}.json"
    vector_path = checkpoint_dir / f"batch_{batch_number:06d}.npy"
    chunk_temp = chunk_path.with_suffix(".json.tmp")
    vector_temp = vector_path.with_suffix(".npy.tmp")
    chunk_temp.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    with vector_temp.open("wb") as file:
        np.save(file, np.asarray(vectors, dtype=np.float32))
    chunk_temp.replace(chunk_path)
    vector_temp.replace(vector_path)


def _load_checkpoint(checkpoint_dir, sample_doc_ids=None):
    import numpy as np

    chunks_by_id = {}
    shards = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = checkpoint_dir / "embedding_metadata.json"
    expected_metadata = _embedding_metadata(sample_doc_ids)
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata != expected_metadata:
            raise ValueError(
                "Checkpoint embeddings were created with a different provider, model, or dimension."
            )
    else:
        if list(checkpoint_dir.glob("batch_*.json")) or list(checkpoint_dir.glob("batch_*.npy")):
            raise ValueError(
                "Checkpoint has no embedding metadata and cannot be safely reused. "
                "Use a fresh checkpoint directory."
            )
        metadata_path.write_text(json.dumps(expected_metadata, indent=2), encoding="utf-8")
    for chunk_path in sorted(checkpoint_dir.glob("batch_*.json")):
        vector_path = chunk_path.with_suffix(".npy")
        if not vector_path.exists():
            continue  # incomplete write; the unfinished batch will be retried
        chunks = json.loads(chunk_path.read_text(encoding="utf-8"))
        vectors = np.load(vector_path, mmap_mode="r")
        if len(chunks) != len(vectors):
            continue
        for chunk in chunks:
            chunks_by_id[chunk["chunk_id"]] = chunk
        shards.append((chunk_path, vector_path))
    return chunks_by_id, shards


def _embed_with_retries(client, texts, attempts=5, sleep=time.sleep):
    from retrieval.embeddings import generate_embeddings

    for attempt in range(attempts):
        try:
            return generate_embeddings(client, texts, task_type="RETRIEVAL_DOCUMENT")
        except Exception:
            if attempt + 1 == attempts:
                raise
            sleep(min(2 ** attempt, 30))


def build_corpus_index(
    archive_path,
    output_dir,
    article_limit=5000,
    batch_size=32,
    client=None,
    tokenizer=None,
    checkpoint_dir=None,
    retry_sleep=time.sleep,
    sample_seed=42,
):
    """Index a reproducible stratified sample, resuming cached embeddings."""
    import faiss
    import numpy as np

    from ingestion.chunker import create_chunks, group_by_section, load_tokenizer
    from retrieval.embeddings import initialize_embedding_client
    from retrieval.vector_store import normalize_embeddings, save_vector_store

    if article_limit <= 0 or batch_size <= 0:
        raise ValueError("article_limit and batch_size must be positive")
    archive_path = Path(archive_path)
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir or output_dir.with_name(output_dir.name + "_checkpoint"))
    selected_articles = select_stratified_articles(archive_path, article_limit, sample_seed)
    save_sample_manifest(selected_articles, output_dir, sample_seed)
    doc_ids = [article["doc_id"] for article in selected_articles]
    client = client or initialize_embedding_client()
    tokenizer = tokenizer or load_tokenizer()
    cached, shards = _load_checkpoint(checkpoint_dir, doc_ids)
    pending_chunks = []
    batch_number = max((int(path.stem.split("_")[-1]) for path, _ in shards), default=-1) + 1

    for doc_id in doc_ids:
        article = load_article_from_zip(archive_path, doc_id)
        article["source"] = {"archive_member": f"json/{doc_id}.json"}
        chunks = create_chunks(article, group_by_section(article), tokenizer)
        pending_chunks.extend(chunk for chunk in chunks if chunk["chunk_id"] not in cached)
        while len(pending_chunks) >= batch_size:
            batch, pending_chunks = pending_chunks[:batch_size], pending_chunks[batch_size:]
            vectors = _embed_with_retries(client, [c["text"] for c in batch], sleep=retry_sleep)
            _save_checkpoint(checkpoint_dir, batch_number, batch, vectors)
            cached.update({c["chunk_id"]: c for c in batch})
            shards.append((checkpoint_dir / f"batch_{batch_number:06d}.json", checkpoint_dir / f"batch_{batch_number:06d}.npy"))
            batch_number += 1
    if pending_chunks:
        vectors = _embed_with_retries(client, [c["text"] for c in pending_chunks], sleep=retry_sleep)
        _save_checkpoint(checkpoint_dir, batch_number, pending_chunks, vectors)
        cached.update({c["chunk_id"]: c for c in pending_chunks})
        shards.append((checkpoint_dir / f"batch_{batch_number:06d}.json", checkpoint_dir / f"batch_{batch_number:06d}.npy"))

    if not shards:
        raise ValueError("No chunks were produced for the selected articles")
    # Add one shard at a time so peak memory is bounded by the batch size.
    first_chunks = json.loads(shards[0][0].read_text(encoding="utf-8"))
    first_vectors = normalize_embeddings(np.load(shards[0][1]))
    index = faiss.IndexFlatIP(first_vectors.shape[1])
    index.add(first_vectors)
    ordered_chunks = list(first_chunks)
    seen = {c["chunk_id"] for c in ordered_chunks}
    for chunk_path, vector_path in shards[1:]:
        shard_chunks = json.loads(chunk_path.read_text(encoding="utf-8"))
        vectors = np.load(vector_path)
        keep = [i for i, chunk in enumerate(shard_chunks) if chunk["chunk_id"] not in seen]
        if keep:
            index.add(normalize_embeddings(vectors[keep]))
            ordered_chunks.extend(shard_chunks[i] for i in keep)
            seen.update(shard_chunks[i]["chunk_id"] for i in keep)
    save_vector_store(index, ordered_chunks, output_dir)
    return index, ordered_chunks


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from a bounded sample of the Elsevier JSON archive."
    )
    parser.add_argument(
        "--archive", default=os.getenv("ELSEVIER_ARCHIVE_PATH", "data/raw/articles_json.zip"),
        help="Path to the Elsevier JSON ZIP archive.",
    )
    parser.add_argument(
        "--output", default=os.getenv("FAISS_INDEX_PATH", "artifacts/faiss_index"),
        help="Directory for the saved FAISS index and chunk metadata.",
    )
    parser.add_argument(
        "--article-limit", type=int,
        default=int(os.getenv("RETRIEVAL_ARTICLE_LIMIT", "5000")),
        help="Number of distinct stratified articles to process (default: 5000).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Number of chunks embedded per batch (default: 32).",
    )
    parser.add_argument(
        "--checkpoint-dir", default=None,
        help="Checkpoint directory (defaults beside the output directory).",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=42,
        help="Fixed random seed for reproducible sample selection (default: 42).",
    )
    args = parser.parse_args(argv)
    build_corpus_index(
        args.archive,
        args.output,
        article_limit=args.article_limit,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
        sample_seed=args.sample_seed,
    )


if __name__ == "__main__":
    main()
