"""Local evidence sufficiency assessment for consent-gated external search.

The Research Assistant always searches the local research library first. When
the strongest local passage is below a conservative similarity floor, the
assistant explains that the local library does not contain enough evidence for
a sufficiently supported answer and offers external scholarly search as an
explicit, per-question choice. This module only judges retrieval strength; it
never claims that a topic does not exist in the wider literature.
"""

from __future__ import annotations

import math
import os

DEFAULT_MIN_LOCAL_SIMILARITY = 0.45
MIN_LOCAL_PASSAGES_WITHOUT_SCORES = 2

INSUFFICIENT_LOCAL_MESSAGE = (
    "The local research library does not contain enough evidence to provide a "
    "sufficiently supported answer to this question. Retrieved local passages "
    "were weak or absent, so an evidence-grounded answer would rely on loosely "
    "related material. This does not mean the research does not exist; it only "
    "reflects the indexed local corpus."
)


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


def assess_local_evidence_sufficiency(items, *, min_similarity: float | None = None) -> dict:
    """Judge whether retrieved local passages can support an answer.

    Returns a dictionary with ``sufficient``, ``reason``, ``passage_count``,
    ``top_similarity``, ``min_similarity``, and a ready-to-display ``message``.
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

    return {
        "sufficient": sufficient,
        "reason": reason,
        "passage_count": len(passages),
        "top_similarity": top,
        "min_similarity": threshold,
        "message": message,
    }


def insufficient_local_message() -> str:
    """Return the standard explanation shown before the external-search offer."""
    return INSUFFICIENT_LOCAL_MESSAGE


__all__ = [
    "DEFAULT_MIN_LOCAL_SIMILARITY",
    "INSUFFICIENT_LOCAL_MESSAGE",
    "assess_local_evidence_sufficiency",
    "get_min_local_similarity",
    "insufficient_local_message",
]
