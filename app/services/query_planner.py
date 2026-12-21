"""Deterministic query planning for evidence retrieval.

The planner runs locally and never contacts a provider or model. It normalizes
the user's question, extracts explicit year bounds only when the user states
them, and produces a small bounded set of real search strings derived from the
question text (no invented synonyms, translations, or citations).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from research.providers.registry import (
    DEFAULT_PROVIDERS,
    normalize_provider_names,
)

MAX_QUESTION_CHARS = 800
MAX_QUERY_CHARS = 400
MAX_SEARCH_QUERIES = 3

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_BETWEEN_YEARS_RE = re.compile(
    r"\bbetween\s+(19\d{2}|20\d{2}|2100)\s+and\s+(19\d{2}|20\d{2}|2100)\b",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    r"\b(?:from\s+)?(19\d{2}|20\d{2}|2100)\s*(?:-|–|—|to|through|until)\s*(19\d{2}|20\d{2}|2100)\b",
    re.IGNORECASE,
)
_SINCE_RE = re.compile(
    r"\b(?:since|after|from)\s+(19\d{2}|20\d{2}|2100)\b",
    re.IGNORECASE,
)
_BEFORE_RE = re.compile(
    r"\b(?:before|until|up\s+to|prior\s+to)\s+(19\d{2}|20\d{2}|2100)\b",
    re.IGNORECASE,
)
_YEAR_CLAUSE_RE = re.compile(
    r"\b(?:published\s+|publications?\s+)?(?:between\s+(?:19\d{2}|20\d{2}|2100)\s+and\s+"
    r"(?:19\d{2}|20\d{2}|2100)|(?:from\s+)?(?:19\d{2}|20\d{2}|2100)\s*(?:-|–|—|to|through)\s*"
    r"(?:19\d{2}|20\d{2}|2100)|(?:since|after|before|until|prior\s+to)\s+"
    r"(?:19\d{2}|20\d{2}|2100))\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "between", "by",
        "can", "could", "did", "do", "does", "for", "from", "has", "have",
        "how", "i", "in", "into", "is", "it", "its", "me", "of", "on", "or",
        "please", "show", "tell", "that", "the", "their", "them", "there",
        "these", "they", "this", "those", "to", "was", "we", "were", "what",
        "when", "where", "which", "who", "why", "will", "with", "would",
        "about", "find", "give", "list", "research", "evidence", "studies",
        "study", "paper", "papers", "literature", "review",
    }
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_.+/%]*|[\u0600-\u06FF]+", re.UNICODE)


@dataclass(frozen=True)
class QueryPlan:
    original_question: str
    normalized_query: str
    search_queries: tuple[str, ...]
    key_terms: tuple[str, ...]
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    providers: tuple[str, ...] = DEFAULT_PROVIDERS
    analysis_type: str = "research_question"
    source: str = "deterministic"
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_question": self.original_question,
            "normalized_query": self.normalized_query,
            "search_queries": list(self.search_queries),
            "key_terms": list(self.key_terms),
            "year_from": self.year_from,
            "year_to": self.year_to,
            "providers": list(self.providers),
            "analysis_type": self.analysis_type,
            "source": self.source,
            "notes": list(self.notes),
        }


def _bounded_year(value: str) -> Optional[int]:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return None
    return year if 1500 <= year <= 2100 else None


def detect_year_range(question: str) -> tuple[Optional[int], Optional[int]]:
    """Extract explicit publication-year bounds stated in the question."""
    text = str(question or "")
    match = _BETWEEN_YEARS_RE.search(text) or _RANGE_RE.search(text)
    if match:
        first = _bounded_year(match.group(1))
        second = _bounded_year(match.group(2))
        if first and second:
            start, end = sorted((first, second))
            return start, end
    match = _SINCE_RE.search(text)
    if match:
        year = _bounded_year(match.group(1))
        if year:
            return year, None
    match = _BEFORE_RE.search(text)
    if match:
        year = _bounded_year(match.group(1))
        if year:
            return None, year
    return None, None


def clean_question(value: Any) -> str:
    text = _CONTROL_RE.sub(" ", str(value or ""))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:MAX_QUESTION_CHARS].strip()


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text)]


def _key_terms(normalized_query: str) -> list[str]:
    tokens = _tokenize(normalized_query)
    terms: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        lowered = token.lower()
        if lowered in _STOPWORDS:
            continue
        if len(token) < 2 and not token.isdigit():
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        terms.append(token)
        if len(terms) >= 16:
            break
    return terms


def detect_analysis_type(question: str) -> str:
    lowered = str(question or "").lower()
    if any(
        term in lowered
        for term in (
            "gap", "limitation", "underexplored", "missing evidence",
            "future research", "future work", "open question",
        )
    ):
        return "gap_analysis"
    if any(
        term in lowered
        for term in ("compare", "comparison", "contrast", "differences between")
    ):
        return "literature_comparison"
    if any(
        term in lowered
        for term in ("summarize", "summary", "overview", "main findings")
    ):
        return "paper_summary"
    return "research_question"


def plan_query(
    question: str,
    *,
    history: Optional[Iterable[dict]] = None,
    providers: Optional[Iterable[str]] = None,
    max_queries: int = 2,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> QueryPlan:
    """Build a bounded, deterministic search plan from a research question.

    ``history`` is accepted for callers that pass conversation context but is
    deliberately not mixed into search strings, so prior turns cannot leak
    unrelated terms into external queries.
    """
    del history  # Reserved for future context-aware planning; never injected.
    original = clean_question(question)
    if not original:
        raise ValueError("Research question cannot be empty.")

    bounded_year_from = _bounded_year(str(year_from)) if year_from is not None else None
    bounded_year_to = _bounded_year(str(year_to)) if year_to is not None else None
    if bounded_year_from is None and bounded_year_to is None:
        bounded_year_from, bounded_year_to = detect_year_range(original)

    normalized = _WHITESPACE_RE.sub(
        " ", _YEAR_CLAUSE_RE.sub(" ", original)
    ).strip(" ?!.,;:")
    if not normalized:
        normalized = original
    normalized = normalized[:MAX_QUERY_CHARS].strip() or original[:MAX_QUERY_CHARS]

    key_terms = _key_terms(normalized)
    queries: list[str] = []
    seen_queries: set[str] = set()

    def _add(candidate: str) -> None:
        cleaned = _WHITESPACE_RE.sub(" ", candidate).strip(" ?!.,;:")[:MAX_QUERY_CHARS]
        key = cleaned.lower()
        if cleaned and key not in seen_queries:
            seen_queries.add(key)
            queries.append(cleaned)

    _add(normalized)
    if len(key_terms) >= 2:
        _add(" ".join(key_terms[:10]))
    try:
        bounded_max = max(1, min(int(max_queries), MAX_SEARCH_QUERIES))
    except (TypeError, ValueError):
        bounded_max = 2
    queries = queries[:bounded_max] or [normalized]

    selected_providers = (
        normalize_provider_names(providers)
        if providers is not None
        else list(DEFAULT_PROVIDERS)
    )
    notes: list[str] = []
    if bounded_year_from or bounded_year_to:
        notes.append("Year bounds were detected from the question text.")
    if not selected_providers:
        notes.append("No supported external providers were selected.")

    return QueryPlan(
        original_question=original,
        normalized_query=normalized,
        search_queries=tuple(queries),
        key_terms=tuple(key_terms),
        year_from=bounded_year_from,
        year_to=bounded_year_to,
        providers=tuple(selected_providers),
        analysis_type=detect_analysis_type(original),
        source="deterministic",
        notes=tuple(notes),
    )


def plan_dict(question: str, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper returning the JSON-serializable plan shape."""
    return plan_query(question, **kwargs).to_dict()


__all__ = [
    "QueryPlan",
    "MAX_QUESTION_CHARS",
    "MAX_QUERY_CHARS",
    "MAX_SEARCH_QUERIES",
    "clean_question",
    "detect_analysis_type",
    "detect_year_range",
    "plan_dict",
    "plan_query",
]
