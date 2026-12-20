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
TOPIC_GAP_WITHOUT_MATCH = 0.10
NEAR_DUPLICATE_JACCARD = 0.75
NEAR_DUPLICATE_CONTAINMENT = 0.90

# Query words that carry little topical signal; topic gating never relies on
# them alone. Kept deliberately small and general (not corpus specific).
_TOPIC_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "without", "into", "onto", "over", "under", "between", "among", "through",
    "during", "after", "before", "about", "against", "such", "via", "per",
    "within", "across", "both", "more", "most", "less", "least", "how", "what",
    "which", "when", "where", "why", "does", "do", "did", "is", "are", "was",
    "were", "be", "been", "being", "has", "have", "had", "can", "could", "may",
    "might", "must", "shall", "should", "will", "would", "not", "no", "nor",
    "use", "used", "using", "study", "studies", "paper", "papers", "work",
    "works", "results", "result", "effect", "effects", "role", "evidence",
    "research", "question", "questions", "explain", "compare", "identify",
    "discuss", "describe", "summarize", "review", "analysis", "approach",
    "method", "methods", "methodology",
})


def _topic_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    normalized = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", normalized)
    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    return [
        token
        for token in tokens
        if len(token) >= 3 and token not in _TOPIC_STOPWORDS and not token.isdigit()
    ]


def _topic_profile(query: str) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    tokens = _topic_tokens(query)
    terms = frozenset(tokens)
    bigrams = frozenset(zip(tokens, tokens[1:]))
    return terms, bigrams


def _topic_overlap(
    text: str,
    terms: frozenset[str],
    bigrams: frozenset[tuple[str, str]],
) -> tuple[int, int]:
    tokens = _topic_tokens(text)
    token_set = set(tokens)
    matched_terms = len(token_set & terms)
    matched_bigrams = len(set(zip(tokens, tokens[1:])) & bigrams)
    return matched_terms, matched_bigrams


def _topic_supported(
    text: str,
    terms: frozenset[str],
    bigrams: frozenset[tuple[str, str]],
) -> bool:
    """Whether a passage shares the query's actual topic, not just a term.

    A passage qualifies when it contains a query bigram, or shares at least
    half of the query's content terms (with a floor of two), or shares three
    or more content terms. This prevents unrelated papers from riding in on a
    single overlapping generic word (for example "transformer").
    """
    if not terms and not bigrams:
        return True
    matched_terms, matched_bigrams = _topic_overlap(text, terms, bigrams)
    if bigrams and matched_bigrams >= 1:
        return True
    if matched_terms >= max(2, math.ceil(len(terms) * 0.5)):
        return True
    return matched_terms >= 3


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
    query: str | None = None,
    min_relative_score: float = MIN_RELATIVE_SCORE_FLOOR,
    max_score_gap: float = MAX_SCORE_GAP_FLOOR,
    topic_gap_without_match: float = TOPIC_GAP_WITHOUT_MATCH,
) -> list[dict]:
    """Select document-diverse, duplicate-free passages from a candidate pool.

    The input ordering (normally FAISS rank) is preserved as the primary
    relevance order. Candidates far below the top match are not used as
    diversity padding. Each document contributes its best passage before any
    document contributes a second distinct passage, which limits single-paper
    dominance while retaining genuinely distinct same-paper passages when the
    corpus has only one matching source.

    When ``query`` is supplied, candidates that share none of the query's
    actual topic (no query bigram and too few content terms) are additionally
    required to stay close to the top score. This keeps weakly related papers
    from entering purely through overlapping terminology while still retaining
    the best semantic matches.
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

    if query and len(eligible) > 1:
        terms, bigrams = _topic_profile(query)
        # Gating needs at least two content terms; a single-term query would
        # otherwise exclude every candidate without a (nonexistent) bigram.
        if len(terms) >= 2 or bigrams:
            top_supported = _topic_supported(
                _candidate_topic_text(eligible[0]), terms, bigrams
            )
            if top_supported:
                topical_gap = max(float(topic_gap_without_match), 0.0)
                eligible = [
                    item
                    for position, item in enumerate(eligible)
                    if position == 0
                    or _topic_supported(_candidate_topic_text(item), terms, bigrams)
                    or _similarity(item) >= top_score - topical_gap
                ]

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


def _candidate_topic_text(item: dict) -> str:
    """Title + section + passage text, used only for topic-overlap gating."""
    return " ".join(
        str(part or "")
        for part in (item.get("title"), item.get("section"), item.get("text"))
    )


def group_passages_by_document(items: list[dict]) -> dict[str, list[dict]]:
    """Group evidence passages by their source document.

    The document key prefers ``doc_id`` and falls back to a DOI-based key, so
    multiple passages from one paper are never counted as independent papers.
    """
    groups: dict[str, list[dict]] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        doc_key = str(item.get("doc_id") or "").strip()
        if not doc_key:
            doi = str(item.get("doi") or "").strip()
            if doi:
                doc_key = f"doi:{doi}"
        if not doc_key:
            chunk_key = str(item.get("chunk_id") or "").strip()
            doc_key = f"chunk:{chunk_key}" if chunk_key else ""
        if not doc_key:
            continue
        groups.setdefault(doc_key, []).append(item)
    return groups


def summarize_passage_group(items: list[dict], *, label: str) -> dict:
    """Summarize one evidence group as passage and unique-paper counts.

    ``message`` is phrased so passages are never presented as independent
    scientific studies, for example ``"6 supporting passages from 3 papers"``.
    """
    groups = group_passages_by_document(items)
    passage_count = sum(len(passages) for passages in groups.values())
    paper_count = len(groups)
    if passage_count == 0:
        message = None
    else:
        passage_word = "passage" if passage_count == 1 else "passages"
        paper_word = "paper" if paper_count == 1 else "papers"
        message = (
            f"{passage_count} {label} {passage_word} from {paper_count} {paper_word}"
        )
    return {
        "passage_count": passage_count,
        "paper_count": paper_count,
        "documents": {key: len(value) for key, value in groups.items()},
        "message": message,
    }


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
        query=str(query),
        min_relative_score=min_relative_score,
        max_score_gap=max_score_gap,
    )