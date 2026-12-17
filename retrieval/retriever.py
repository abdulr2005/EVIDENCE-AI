import math
import re
import unicodedata

from retrieval.embeddings import generate_embeddings
from retrieval.vector_store import normalize_embeddings


DEFAULT_CANDIDATE_MULTIPLIER = 6
MIN_CANDIDATE_POOL = 40
MAX_CANDIDATE_POOL = 150
MIN_RELATIVE_SCORE_FLOOR = 0.70
MAX_SCORE_GAP_FLOOR = 0.22
NEAR_DUPLICATE_JACCARD = 0.75
NEAR_DUPLICATE_CONTAINMENT = 0.90


def _normalize_text_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.sub(r"\W+", " ", normalized).strip()


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text or "")).casefold()))


def _similarity(item: dict) -> float:
    try:
        value = float(item.get("similarity_score", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _is_near_duplicate(left_words: set[str], right_words: set[str]) -> bool:
    if not left_words or not right_words:
        return False
    intersection = len(left_words & right_words)
    if intersection == 0:
        return False
    union = len(left_words | right_words)
    jaccard = intersection / max(union, 1)
    containment = intersection / max(min(len(left_words), len(right_words)), 1)
    return (
        jaccard >= NEAR_DUPLICATE_JACCARD
        or (containment >= NEAR_DUPLICATE_CONTAINMENT
            and max(len(left_words), len(right_words)) >= 12)
    )


def _deduplicate_ranked(candidates: list[dict]) -> list[dict]:
    """Remove duplicate chunk IDs, repeated text, and near-duplicate overlap.

    Candidates must already be ordered best-first so the highest-scoring copy
    of a repeated passage is retained with its original source metadata.
    """
    kept: list[dict] = []
    seen_chunk_ids: set[str] = set()
    seen_text_keys: set[str] = set()
    words_by_doc: dict[str, list[set[str]]] = {}

    for item in candidates:
        chunk_id = item.get("chunk_id")
        if chunk_id not in (None, ""):
            chunk_key = str(chunk_id)
            if chunk_key in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_key)

        text = str(item.get("text") or "")
        text_key = _normalize_text_key(text)
        if text_key:
            if text_key in seen_text_keys:
                continue
            seen_text_keys.add(text_key)

        doc_key = str(item.get("doc_id") or f"__chunk_{chunk_id}")
        words = _word_set(text)
        prior_for_doc = words_by_doc.setdefault(doc_key, [])
        if any(_is_near_duplicate(words, existing) for existing in prior_for_doc):
            continue
        prior_for_doc.append(words)
        kept.append(item)
    return kept


def select_diverse_chunks(
    candidates: list[dict],
    top_k: int,
    *,
    min_relative_score: float = MIN_RELATIVE_SCORE_FLOOR,
    max_score_gap: float = MAX_SCORE_GAP_FLOOR,
) -> list[dict]:
    """Select document-diverse, duplicate-free passages from a candidate pool.

    The input ordering (normally FAISS rank) is preserved as the primary
    relevance order. Candidates far below the top match are not used as
    diversity padding. Each document contributes its best passage before any
    document contributes a second distinct passage, which limits single-paper
    dominance while retaining genuinely distinct same-paper passages when the
    corpus has only one matching source.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not candidates:
        return []

    ranked: list[tuple[int, dict]] = []
    for position, item in enumerate(candidates):
        if not isinstance(item, dict) or not str(item.get("text") or "").strip():
            continue
        ranked.append((position, item))
    ranked.sort(key=lambda pair: (-_similarity(pair[1]), pair[0]))
    ordered = [item for _, item in ranked]
    deduplicated = _deduplicate_ranked(ordered)
    if not deduplicated:
        return []

    top_score = _similarity(deduplicated[0])
    floor = max(top_score - max_score_gap, top_score * min_relative_score)
    eligible = [deduplicated[0]]
    for item in deduplicated[1:]:
        if _similarity(item) >= floor:
            eligible.append(item)

    grouped: dict[str, list[dict]] = {}
    for item in eligible:
        doc_key = str(item.get("doc_id") or item.get("chunk_id") or f"__unknown_{id(item)}")
        grouped.setdefault(doc_key, []).append(item)

    queues = [list(items) for items in grouped.values()]
    selected: list[dict] = []
    while len(selected) < top_k:
        progressed = False
        for queue in queues:
            if not queue:
                continue
            selected.append(queue.pop(0))
            progressed = True
            if len(selected) >= top_k:
                break
        if not progressed:
            break
    selected.sort(key=lambda item: -_similarity(item))
    return selected


def summarize_retrieval_sources(items: list[dict]) -> dict:
    """Summarize passage and distinct-document counts for source-aware UI."""
    passages = [item for item in items or [] if isinstance(item, dict)]
    doc_ids: list[str] = []
    for item in passages:
        key = item.get("doc_id") or item.get("chunk_id")
        if key in (None, ""):
            continue
        key = str(key)
        if key not in doc_ids:
            doc_ids.append(key)
    passage_count = len(passages)
    document_count = len(doc_ids)
    if passage_count == 0:
        message = "No passages were retrieved."
    elif document_count == 1:
        message = (
            "Results come from one indexed document only; multiple passages from "
            "one paper are not independent studies or sources."
        )
    elif document_count > 1:
        message = (
            f"Results come from {document_count} indexed documents "
            f"({passage_count} passages); multiple passages from one paper are not independent studies."
        )
    else:
        message = (
            f"{passage_count} passages were retrieved without document identifiers; "
            "they cannot be counted as independent studies."
        )
    return {
        "passage_count": passage_count,
        "document_count": document_count,
        "single_source": passage_count > 0 and document_count <= 1,
        "message": message,
    }


def search_chunks(
    query,
    client,
    index,
    chunks,
    top_k=5,
    *,
    candidate_pool_size=None,
    min_relative_score=MIN_RELATIVE_SCORE_FLOOR,
    max_score_gap=MAX_SCORE_GAP_FLOOR,
):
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

    # 4. Search a larger read-only candidate pool in FAISS
    if candidate_pool_size is None:
        requested_pool = max(top_k * DEFAULT_CANDIDATE_MULTIPLIER, MIN_CANDIDATE_POOL)
    else:
        requested_pool = max(int(candidate_pool_size), top_k)
    pool_k = min(max(requested_pool, top_k), MAX_CANDIDATE_POOL, index.ntotal)

    scores, indices = index.search(query_vector, pool_k)

    # 5. Collect candidate copies, then deduplicate and diversify by document
    candidates = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        result = chunks[int(idx)].copy()
        result["similarity_score"] = float(score)
        candidates.append(result)

    return select_diverse_chunks(
        candidates,
        top_k,
        min_relative_score=min_relative_score,
        max_score_gap=max_score_gap,
    )