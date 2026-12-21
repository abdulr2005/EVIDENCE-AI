"""Local evidence sufficiency assessment for consent-gated external search.

The Research Assistant always searches the local research library first. This
module produces a three-state sufficiency decision:

- ``SUFFICIENT``: Retrieved local passages adequately cover the question.
- ``PARTIALLY_SUFFICIENT``: Useful direct local evidence exists for part of
  the question (or a requested paper was matched), while some dimensions remain
  uncovered in the retrieved passages. Answer the covered parts locally,
  explicitly note what is uncovered, and offer optional external search.
- ``INSUFFICIENT``: Retrieved local passages are absent, below the similarity
  floor, or only loosely related with too little coverage of the requested
  topic. Explain the local evidence gap and offer consent-gated external search
  without presenting unsupported general knowledge as local research.

This module only judges retrieval strength and term/dimension coverage; it
never claims that a topic does not exist in the wider literature.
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
PARTIAL_COVERAGE_FLOOR = 0.35
STRONG_SIMILARITY_FOR_PARTIAL = 0.65
FULL_COVERAGE_THRESHOLD = 0.75

SUFFICIENCY_SUFFICIENT = "SUFFICIENT"
SUFFICIENCY_PARTIAL = "PARTIALLY_SUFFICIENT"
SUFFICIENCY_INSUFFICIENT = "INSUFFICIENT"

INSUFFICIENT_LOCAL_MESSAGE = (
    "Your local research library does not contain enough relevant evidence to "
    "answer this question reliably. Retrieved local passages were weak or "
    "absent, so an evidence-grounded answer would rely on loosely related "
    "material. This does not mean the research does not exist; it only "
    "reflects the indexed local corpus."
)

PARTIAL_LOCAL_MESSAGE = (
    "Your local research library contains relevant evidence for part of this "
    "question, while some requested details are not covered in the retrieved "
    "passages. The answer below uses only the supported local passages and "
    "flags the uncovered parts. You may optionally search external scholarly "
    "sources to improve coverage."
)

# Generic English and prompt/instruction meta-words that carry no topical
# signal. They are excluded so coverage measures the requested *dimensions*,
# not filler or task framing (e.g. "summarize", "based on retrieved passages").
# Potentially technical nouns (e.g. "key", "query", "value", "scale", "head",
# "product", "attention", "shift", "model") are intentionally kept OUT of this
# set so domain-specific questions retain their real terms.
_GENERIC_TERMS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which",
        "when", "where", "into", "over", "under", "about", "using", "used",
        "use", "uses", "are", "was", "were", "has", "have", "had", "does",
        "did", "how", "why", "can", "could", "would", "should", "may", "might",
        "must", "not", "but", "also", "more", "most", "some", "such", "than",
        "then", "these", "those", "their", "there", "they", "them", "its",
        "been", "being", "each", "other", "only", "very", "latest", "research",
        "advance", "advances", "analyze", "analyse", "analyzing", "analysis",
        "approach", "approaches", "identify", "experimental", "evidence",
        "unresolved", "gap", "gaps", "study", "studies", "paper", "papers",
        "method", "methods", "result", "results", "show", "shows", "shown",
        "provide", "provides", "provided", "propose", "proposes", "proposed",
        "find", "finds", "finding", "findings", "across", "within", "between",
        "multiple", "limited", "based", "base", "given", "known", "well",
        "many", "much", "new", "novel", "recent", "current", "state", "art",
        "review", "handling", "summarize", "summarise", "summary", "summery",
        "explain", "explains", "explained", "describe", "describes", "described",
        "discuss", "discusses", "discussed", "evaluate", "evaluating",
        "evaluation", "compare", "compares", "comparison", "contrast",
        "outline", "overview", "detail", "details", "detailed", "main",
        "major", "minor", "primary", "secondary", "role", "roles", "according",
        "clearly", "explicitly", "implicitly", "specifically", "distinguish",
        "separate", "mention", "mentions", "mentioned", "cover", "covers",
        "covered", "covering", "uncovered", "address", "addresses", "addressed",
        "missing", "available", "supported", "unsupported", "substantiated",
        "include", "includes", "including", "included", "focus", "focused",
        "concise", "structured", "structure", "answer", "answers", "answering",
        "question", "questions", "information", "retrieved", "retrieve",
        "retrieval", "local", "library", "corpus", "passage", "passages",
        "source", "sources", "literature", "document", "documents", "section",
        "sections", "excerpt", "excerpts", "context", "claim", "claims",
        "report", "reports", "reported", "process", "processes", "relationship",
        "relationships", "factor", "factors", "aspect", "aspects", "concept",
        "concepts", "advantage", "advantages", "limitation", "limitations",
        "contribution", "contributions", "contribute", "contributes",
        "objective", "objectives", "purpose", "goal", "goals", "conclusion",
        "conclusions", "abstract", "introduction", "related", "work",
        "existing", "general", "overall", "particular", "certain", "several",
        "various", "different", "important", "significant", "first", "second",
        "third", "final", "next", "last", "just", "like", "make", "makes",
        "made", "help", "helps", "lead", "leads", "tell", "give", "gives",
        "without", "through", "while", "during", "before", "after", "both",
        "either", "neither", "rather", "instead", "still", "even", "ever",
        "never", "always", "often", "sometimes", "usually", "typically",
        "generally", "especially", "mainly", "mostly", "largely", "highly",
        "strongly", "weakly", "partially", "fully", "directly", "indirectly",
        "properly", "accurately", "reliably", "effectively", "efficiently",
        "note", "notes", "write", "written", "need", "needs", "needed",
        "want", "please", "follow", "following", "below", "above", "here",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_QUOTED_TITLE_RE = re.compile(r"['\"\u2018\u2019\u201c\u201d]([^'\"\u2018\u2019\u201c\u201d]{12,180})['\"\u2018\u2019\u201c\u201d]")
_PAPER_SUMMARY_CUE_RE = re.compile(
    r"\b(?:summarize|summarise|summary|overview|main\s+findings|key\s+findings|about\s+the\s+paper)\b",
    re.IGNORECASE,
)


def _normalize_term(term: str) -> str:
    """Deterministic, silent-e-aware stemming for coverage matching.

    Applies symmetric suffix stripping so singular/plural and basic verb
    inflections match consistently (e.g. ``samples``/``sample`` -> ``sampl``,
    ``architectures``/``architecture`` -> ``architectur``,
    ``evaluating``/``evaluate`` -> ``evaluat``), without stripping ``-er`` so
    technical nouns like ``pointer``, ``encoder``, and ``decoder`` stay intact.
    """
    value = str(term or "").lower().strip()
    if len(value) <= 3:
        return value
    if value.endswith("ies") and len(value) > 4:
        return value[:-3] + "y"
    if value.endswith("ing") and len(value) > 5:
        value = value[:-3]
    elif value.endswith("ed") and len(value) > 4:
        value = value[:-2]
    elif value.endswith("es") and len(value) > 4:
        value = value[:-2]
    elif value.endswith("s") and not value.endswith("ss") and len(value) > 3:
        value = value[:-1]
    if value.endswith("e") and len(value) > 4:
        value = value[:-1]
    return value


def _key_term_pairs(text: str) -> list[tuple[str, str]]:
    """Return de-duplicated ``(normalized_stem, display_term)`` pairs."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(str(text)):
        for part in token.lower().split("-"):
            if len(part) < 4 or part in _GENERIC_TERMS:
                continue
            normalized = _normalize_term(part)
            if normalized in _GENERIC_TERMS or len(normalized) < 3:
                continue
            if normalized not in seen:
                seen.add(normalized)
                pairs.append((normalized, part))
    return pairs


def _key_terms(text: str) -> list[str]:
    """Return de-duplicated, normalized content terms from a question."""
    return [norm for norm, _display in _key_term_pairs(text)]


def _normalize_title_text(value: str) -> str:
    return " ".join(_WORD_RE.findall(str(value or "").lower()))


def _extract_quoted_titles(question: str) -> list[str]:
    """Extract plausible quoted paper titles from a question."""
    titles: list[str] = []
    for raw in _QUOTED_TITLE_RE.findall(str(question or "")):
        norm = _normalize_title_text(raw)
        if len(norm.split()) >= 3 and norm not in titles:
            titles.append(norm)
    return titles


def _match_requested_paper(question: str, passages: list[dict]) -> dict:
    """Detect whether retrieved passages come from a specifically requested paper."""
    quoted = _extract_quoted_titles(question)
    is_summary_style = bool(_PAPER_SUMMARY_CUE_RE.search(str(question or "")))
    if not quoted:
        return {
            "paper_title_matched": False,
            "matched_title_spans": [],
            "matched_doc_ids": [],
            "is_summary_style": is_summary_style,
        }

    matched_spans: list[str] = []
    matched_doc_ids: list[str] = []
    for target in quoted:
        target_tokens = set(target.split())
        if not target_tokens:
            continue
        for item in passages:
            title_norm = _normalize_title_text(str(item.get("title") or ""))
            if not title_norm:
                continue
            title_tokens = set(title_norm.split())
            overlap = len(target_tokens & title_tokens) / max(len(target_tokens), 1)
            if target in title_norm or title_norm in target or overlap >= 0.75:
                if target not in matched_spans:
                    matched_spans.append(target)
                doc_id = str(item.get("doc_id") or "").strip()
                if doc_id and doc_id not in matched_doc_ids:
                    matched_doc_ids.append(doc_id)

    return {
        "paper_title_matched": bool(matched_spans),
        "matched_title_spans": matched_spans,
        "matched_doc_ids": matched_doc_ids,
        "is_summary_style": is_summary_style,
    }


def _passage_text_blob(item: dict) -> str:
    """Combine passage text, title, and section metadata for coverage checks."""
    parts = [
        str(item.get("title") or ""),
        str(item.get("section") or ""),
        str(item.get("text") or ""),
    ]
    return " ".join(part for part in parts if part)


def _passage_vocabularies(passages) -> list[set[str]]:
    """Return normalized vocabulary sets aligned 1:1 with ``passages``."""
    vocabularies: list[set[str]] = []
    for item in passages:
        vocab: set[str] = set()
        blob = _passage_text_blob(item).lower()
        for word in _WORD_RE.findall(blob):
            if len(word) >= 3:
                vocab.add(_normalize_term(word))
        vocabularies.append(vocab)
    return vocabularies


def _dimension_coverage(
    question: str,
    passages,
    *,
    exclude_terms: set[str] | None = None,
) -> dict:
    """Measure coverage of a question's content dimensions and map them to S#.

    Matching is performed on symmetric normalized stems, while returned term
    lists and ``dimension_map`` keys preserve the human-readable question terms
    (e.g. ``federated`` instead of ``federat``).
    """
    raw_pairs = _key_term_pairs(question)
    if exclude_terms:
        pairs = [(norm, display) for norm, display in raw_pairs if norm not in exclude_terms]
        # Keep the full term list if removing title terms left nothing.
        if not pairs:
            pairs = raw_pairs
    else:
        pairs = raw_pairs
    if not pairs:
        return {
            "terms": [],
            "covered": [],
            "uncovered": [],
            "coverage": 1.0,
            "dimension_map": {},
        }

    vocabularies = _passage_vocabularies(passages)
    dimension_map: dict[str, list[str]] = {}
    terms: list[str] = []
    covered: list[str] = []
    uncovered: list[str] = []
    for norm, display in pairs:
        terms.append(display)
        supporting_ids = [
            f"S{idx}"
            for idx, vocab in enumerate(vocabularies, start=1)
            if norm in vocab
        ]
        dimension_map[display] = supporting_ids
        if supporting_ids:
            covered.append(display)
        else:
            uncovered.append(display)
    return {
        "terms": terms,
        "covered": covered,
        "uncovered": uncovered,
        "coverage": len(covered) / len(terms),
        "dimension_map": dimension_map,
    }


def _unique_doc_count(passages: list[dict]) -> int:
    """Count distinct papers/documents represented by retrieved passages."""
    seen: set[str] = set()
    for idx, item in enumerate(passages):
        doc_id = str(item.get("doc_id") or "").strip()
        if doc_id:
            seen.add(f"doc:{doc_id}")
        else:
            title = _normalize_title_text(str(item.get("title") or ""))
            seen.add(f"title:{title}" if title else f"idx:{idx}")
    return len(seen)


def audit_citations(text: str, sources: list[dict] | None) -> dict:
    """Audit inline ``[S#]`` citations against the actual supplied source list."""
    source_list = list(sources or [])
    valid_ids = {f"S{idx}" for idx in range(1, len(source_list) + 1)}
    cited = sorted(
        {f"S{num}" for num in re.findall(r"\[S(\d+)\]", str(text or ""))},
        key=lambda sid: int(sid[1:]),
    )
    valid_cited = [sid for sid in cited if sid in valid_ids]
    invalid_cited = [sid for sid in cited if sid not in valid_ids]
    abstract_count = sum(
        1 for item in source_list if str(item.get("availability") or "") == "abstract"
    )
    full_text_count = sum(
        1 for item in source_list if str(item.get("availability") or "") == "full_text"
    )
    return {
        "passage_count": len(source_list),
        "unique_doc_count": _unique_doc_count(source_list),
        "abstract_count": abstract_count,
        "full_text_count": full_text_count,
        "cited_ids": cited,
        "valid_cited_ids": valid_cited,
        "invalid_cited_ids": invalid_cited,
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
    """Produce a three-state sufficiency decision for retrieved local passages.

    States returned in ``status``:
      - ``SUFFICIENT``: direct local evidence covers the question well.
      - ``PARTIALLY_SUFFICIENT``: useful local evidence covers part of the
        question (or matches the requested paper), while some dimensions remain
        uncovered.
      - ``INSUFFICIENT``: local evidence is absent, below the similarity floor,
        or too weakly aligned to answer reliably.

    Preserves all legacy keys (``sufficient``, ``reason``, ``passage_count``,
    ``top_similarity``, ``min_similarity``, ``message``, ``coverage``,
    ``key_terms``, ``uncovered_terms``) and adds ``status``,
    ``partially_sufficient``, ``covered_terms``, ``dimension_map``,
    ``unique_doc_count``, ``paper_title_matched``, and ``matched_paper_doc_ids``.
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
    unique_docs = _unique_doc_count(passages)
    paper_match = (
        _match_requested_paper(question, passages)
        if question and passages
        else {
            "paper_title_matched": False,
            "matched_title_spans": [],
            "matched_doc_ids": [],
            "is_summary_style": False,
        }
    )

    if not passages:
        status = SUFFICIENCY_INSUFFICIENT
        reason = "no_local_passages"
        message = INSUFFICIENT_LOCAL_MESSAGE
    elif top is None:
        if len(passages) >= MIN_LOCAL_PASSAGES_WITHOUT_SCORES:
            status = SUFFICIENCY_SUFFICIENT
            reason = "scored_passages_available"
            message = ""
        else:
            status = SUFFICIENCY_INSUFFICIENT
            reason = "no_similarity_scores"
            message = INSUFFICIENT_LOCAL_MESSAGE
    elif top >= threshold:
        status = SUFFICIENCY_SUFFICIENT
        reason = "strongest_passage_above_floor"
        message = ""
    else:
        status = SUFFICIENCY_INSUFFICIENT
        reason = "strongest_passage_below_floor"
        message = INSUFFICIENT_LOCAL_MESSAGE

    # When a specific quoted paper title matched retrieved local passages,
    # exclude title terms that already matched via paper metadata so summary
    # questions are judged on the remaining focus dimensions instead of being
    # penalized when the title is not repeated in every body passage.
    title_exclude_terms: set[str] | None = None
    if paper_match["paper_title_matched"]:
        excluded: set[str] = set()
        for span in paper_match["matched_title_spans"]:
            excluded.update(_key_terms(span))
        title_exclude_terms = excluded or None

    dimension = (
        _dimension_coverage(
            question,
            passages,
            exclude_terms=title_exclude_terms,
        )
        if question
        else None
    )

    if status == SUFFICIENCY_SUFFICIENT and dimension is not None:
        required_terms = (
            MIN_TERMS_FOR_COVERAGE_GATE if min_terms is None else int(min_terms)
        )
        required_coverage = (
            DEFAULT_COVERAGE_THRESHOLD
            if coverage_threshold is None
            else float(coverage_threshold)
        )
        term_count = len(dimension["terms"])
        covered_count = len(dimension["covered"])
        uncovered_count = len(dimension["uncovered"])
        coverage = dimension["coverage"]

        if paper_match["paper_title_matched"]:
            # Requested paper IS present locally. Do not falsely reject the
            # whole question as INSUFFICIENT when direct passages from that
            # paper were retrieved; downgrade to PARTIALLY_SUFFICIENT only when
            # substantive requested focus details are missing.
            if (
                term_count >= 4
                and uncovered_count >= 2
                and coverage < FULL_COVERAGE_THRESHOLD
            ):
                status = SUFFICIENCY_PARTIAL
                reason = "partial_dimension_coverage"
                message = PARTIAL_LOCAL_MESSAGE
            else:
                status = SUFFICIENCY_SUFFICIENT
                reason = "requested_paper_matched"
                message = ""
        elif term_count >= required_terms:
            if coverage < required_coverage:
                # High-similarity passages that directly cover multiple real
                # dimensions are partially sufficient; weak/tangential passages
                # with low coverage remain INSUFFICIENT.
                if (
                    top is not None
                    and top >= STRONG_SIMILARITY_FOR_PARTIAL
                    and coverage >= PARTIAL_COVERAGE_FLOOR
                    and covered_count >= 3
                ):
                    status = SUFFICIENCY_PARTIAL
                    reason = "partial_dimension_coverage"
                    message = PARTIAL_LOCAL_MESSAGE
                else:
                    status = SUFFICIENCY_INSUFFICIENT
                    reason = "requested_dimensions_uncovered"
                    message = INSUFFICIENT_LOCAL_MESSAGE
            elif coverage < FULL_COVERAGE_THRESHOLD and uncovered_count >= 3:
                status = SUFFICIENCY_PARTIAL
                reason = "partial_dimension_coverage"
                message = PARTIAL_LOCAL_MESSAGE

    sufficient = status == SUFFICIENCY_SUFFICIENT
    partially_sufficient = status == SUFFICIENCY_PARTIAL

    result = {
        "status": status,
        "sufficient": sufficient,
        "partially_sufficient": partially_sufficient,
        "reason": reason,
        "passage_count": len(passages),
        "unique_doc_count": unique_docs,
        "paper_title_matched": bool(paper_match["paper_title_matched"]),
        "matched_paper_doc_ids": list(paper_match["matched_doc_ids"]),
        "top_similarity": top,
        "min_similarity": threshold,
        "message": message,
    }
    if dimension is not None:
        result["coverage"] = dimension["coverage"]
        result["key_terms"] = dimension["terms"]
        result["covered_terms"] = dimension["covered"]
        result["uncovered_terms"] = dimension["uncovered"]
        result["dimension_map"] = dimension["dimension_map"]
    return result


def insufficient_local_message() -> str:
    """Return the standard explanation shown before the external-search offer."""
    return INSUFFICIENT_LOCAL_MESSAGE


def partial_local_message() -> str:
    """Return the standard explanation shown for partial local coverage."""
    return PARTIAL_LOCAL_MESSAGE


__all__ = [
    "DEFAULT_COVERAGE_THRESHOLD",
    "DEFAULT_MIN_LOCAL_SIMILARITY",
    "FULL_COVERAGE_THRESHOLD",
    "INSUFFICIENT_LOCAL_MESSAGE",
    "MIN_TERMS_FOR_COVERAGE_GATE",
    "PARTIAL_COVERAGE_FLOOR",
    "PARTIAL_LOCAL_MESSAGE",
    "STRONG_SIMILARITY_FOR_PARTIAL",
    "SUFFICIENCY_INSUFFICIENT",
    "SUFFICIENCY_PARTIAL",
    "SUFFICIENCY_SUFFICIENT",
    "assess_local_evidence_sufficiency",
    "audit_citations",
    "get_min_local_similarity",
    "insufficient_local_message",
    "partial_local_message",
]
