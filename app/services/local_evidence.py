"""Local evidence sufficiency assessment for consent-gated external search.

The Research Assistant always searches the local research library first. When
the strongest local passage is below a conservative similarity floor, the
assistant explains that the local library does not contain enough evidence for
a sufficiently supported answer and offers external scholarly search as an
explicit, per-question choice. This module only judges retrieval strength; it
never claims that a topic does not exist in the wider literature.

For multi-part research questions a high top similarity is not enough: a
general paper in the same domain (for example a neonatal EEG paper) can be
semantically close while covering none of the requested dimensions (federated
learning, privacy constraints, personalization, ...). When the question has
enough key terms, this module also measures how many of those terms the
retrieved passages actually cover, and classifies the evidence as insufficient
when important requested dimensions remain unsupported.
"""

from __future__ import annotations

import math
import os
import re

DEFAULT_MIN_LOCAL_SIMILARITY = 0.45
MIN_LOCAL_PASSAGES_WITHOUT_SCORES = 2

# Multi-part questions only get the dimension-coverage check once they carry
# enough distinct key terms; short casual questions keep the similarity-only
# behaviour so a single synonym gap cannot trigger a false consent prompt.
MIN_TERMS_FOR_COVERAGE_GATE = 8
DEFAULT_COVERAGE_THRESHOLD = 0.5

INSUFFICIENT_LOCAL_MESSAGE = (
    "Your local research library does not contain enough relevant evidence to "
    "answer this question reliably. Retrieved local passages were weak or "
    "absent, so an evidence-grounded answer would rely on loosely related "
    "material. This does not mean the research does not exist; it only "
    "reflects the indexed local corpus."
)

# Generic English and research meta-words that carry no topical signal. They are
# excluded so coverage measures the requested *dimensions*, not filler.
_GENERIC_TERMS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which",
        "when", "where", "into", "over", "under", "about", "using", "used",
        "use", "are", "was", "were", "has", "have", "had", "does", "did",
        "how", "why", "can", "could", "would", "should", "may", "might",
        "must", "not", "but", "also", "more", "most", "some", "such", "than",
        "then", "these", "those", "their", "there", "they", "them", "its",
        "been", "being", "each", "other", "only", "very", "latest", "research",
        "advance", "advances", "analyze", "analyse", "approach", "approaches",
        "identify", "experimental", "evidence", "unresolved", "gap", "gaps",
        "study", "studies", "paper", "papers", "method", "methods", "result",
        "results", "show", "shows", "provide", "provides", "propose",
        "proposes", "find", "finds", "finding", "findings", "across", "within",
        "between", "multiple", "limited", "based", "given", "known", "well",
        "many", "much", "new", "novel", "recent", "current", "state", "art",
        "review", "analyzing", "handling",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SUFFIXES = ("ies", "ing", "ers", "er", "es", "s")


def _normalize_term(term: str) -> str:
    """Cheap, deterministic stemming for coverage matching."""
    for suffix in _SUFFIXES:
        if len(term) > len(suffix) + 2 and term.endswith(suffix):
            return term[: -len(suffix)]
    return term


def _key_terms(text: str) -> list[str]:
    """Return de-duplicated, normalized content terms from a question."""
    terms: list[str] = []
    for token in _TOKEN_RE.findall(str(text)):
        for part in token.lower().split("-"):
            if len(part) < 4 or part in _GENERIC_TERMS:
                continue
            normalized = _normalize_term(part)
            if normalized not in terms:
                terms.append(normalized)
    return terms


def _passage_vocabulary(passages) -> set[str]:
    """Return the normalized vocabulary of the retrieved passage text."""
    vocabulary: set[str] = set()
    for item in passages:
        text = str(item.get("text") or "")
        for word in _WORD_RE.findall(text.lower()):
            if len(word) >= 3:
                vocabulary.add(_normalize_term(word))
    return vocabulary


def _dimension_coverage(question: str, passages) -> dict:
    """Measure how many of a question's key terms the passages cover."""
    terms = _key_terms(question)
    if not terms:
        return {"terms": [], "covered": [], "uncovered": [], "coverage": 1.0}
    vocabulary = _passage_vocabulary(passages)
    covered = [term for term in terms if term in vocabulary]
    uncovered = [term for term in terms if term not in vocabulary]
    return {
        "terms": terms,
        "covered": covered,
        "uncovered": uncovered,
        "coverage": len(covered) / len(terms),
    }


def get_min_local_similarity() -> float:
    """Read the similarity floor from the environment with safe bounds."""
    raw = os.getenv("LOCAL_EVIDENCE_MIN_SIMILARITY")
    try:
        value = float(str(raw).strip()) if raw is not None else DEFAULT_MIN_LOCAL_SIMILARITY
    except (TypeError, ValueError):
        value = DEFAULT_MIN_LOCAL_SIMILARITY
    return min(max(value, 0.0), 1.0)


def _passage_scores(items) -> list[float]:
    scores: list[float] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if not str(item.get("text") or "").strip():
            continue
        value = item.get("similarity_score")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            scores.append(numeric)
    return scores


def assess_local_evidence_sufficiency(
    items,
    *,
    min_similarity: float | None = None,
    question: str | None = None,
    coverage_threshold: float | None = None,
    min_terms: int | None = None,
) -> dict:
    """Judge whether retrieved local passages can support an answer.

    Returns a dictionary with ``sufficient``, ``reason``, ``passage_count``,
    ``top_similarity``, ``min_similarity``, and a ready-to-display ``message``.
    When ``question`` is provided, ``coverage``, ``key_terms``, and
    ``uncovered_terms`` are also returned describing requested-dimension
    coverage.
    """
    passages = [
        item
        for item in (items or [])
        if isinstance(item, dict) and str(item.get("text") or "").strip()
    ]
    threshold = (
        get_min_local_similarity() if min_similarity is None else float(min_similarity)
    )
    scores = _passage_scores(passages)
    top = max(scores) if scores else None

    if not passages:
        sufficient = False
        reason = "no_local_passages"
        message = INSUFFICIENT_LOCAL_MESSAGE
    elif top is None:
        sufficient = len(passages) >= MIN_LOCAL_PASSAGES_WITHOUT_SCORES
        reason = "scored_passages_available" if sufficient else "no_similarity_scores"
        message = "" if sufficient else INSUFFICIENT_LOCAL_MESSAGE
    elif top >= threshold:
        sufficient = True
        reason = "strongest_passage_above_floor"
        message = ""
    else:
        sufficient = False
        reason = "strongest_passage_below_floor"
        message = INSUFFICIENT_LOCAL_MESSAGE

    dimension = _dimension_coverage(question, passages) if question else None
    if sufficient and dimension is not None:
        required_terms = (
            MIN_TERMS_FOR_COVERAGE_GATE if min_terms is None else int(min_terms)
        )
        required_coverage = (
            DEFAULT_COVERAGE_THRESHOLD
            if coverage_threshold is None
            else float(coverage_threshold)
        )
        if (
            len(dimension["terms"]) >= required_terms
            and dimension["coverage"] < required_coverage
        ):
            sufficient = False
            reason = "requested_dimensions_uncovered"
            message = INSUFFICIENT_LOCAL_MESSAGE

    result = {
        "sufficient": sufficient,
        "reason": reason,
        "passage_count": len(passages),
        "top_similarity": top,
        "min_similarity": threshold,
        "message": message,
    }
    if dimension is not None:
        result["coverage"] = dimension["coverage"]
        result["key_terms"] = dimension["terms"]
        result["uncovered_terms"] = dimension["uncovered"]
    return result


def insufficient_local_message() -> str:
    """Return the standard explanation shown before the external-search offer."""
    return INSUFFICIENT_LOCAL_MESSAGE


__all__ = [
    "DEFAULT_COVERAGE_THRESHOLD",
    "DEFAULT_MIN_LOCAL_SIMILARITY",
    "INSUFFICIENT_LOCAL_MESSAGE",
    "MIN_TERMS_FOR_COVERAGE_GATE",
    "assess_local_evidence_sufficiency",
    "get_min_local_similarity",
    "insufficient_local_message",
]
