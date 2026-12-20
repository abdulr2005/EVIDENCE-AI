"""Tests for the local evidence sufficiency gate used before external consent."""

from app.services.local_evidence import (
    DEFAULT_MIN_LOCAL_SIMILARITY,
    INSUFFICIENT_LOCAL_MESSAGE,
    assess_local_evidence_sufficiency,
    get_min_local_similarity,
)


def passage(text, score=None, doc_id="D1"):
    item = {"doc_id": doc_id, "chunk_id": f"{doc_id}_c", "text": text}
    if score is not None:
        item["similarity_score"] = score
    return item


def test_no_passages_is_insufficient_and_explains_local_only_limit():
    result = assess_local_evidence_sufficiency([])
    assert result["sufficient"] is False
    assert result["reason"] == "no_local_passages"
    assert result["message"] == INSUFFICIENT_LOCAL_MESSAGE


def test_weak_top_passage_is_insufficient():
    result = assess_local_evidence_sufficiency(
        [passage("Weakly related passage.", 0.18), passage("Also weak.", 0.12)]
    )
    assert result["sufficient"] is False
    assert result["reason"] == "strongest_passage_below_floor"
    assert result["top_similarity"] == 0.18


def test_strong_top_passage_is_sufficient():
    result = assess_local_evidence_sufficiency(
        [passage("Strongly related passage.", 0.71), passage("Weaker.", 0.31)]
    )
    assert result["sufficient"] is True
    assert result["top_similarity"] == 0.71
    assert result["message"] == ""


def test_threshold_is_configurable_and_floor_is_inclusive():
    exact = assess_local_evidence_sufficiency(
        [passage("Borderline pass.", DEFAULT_MIN_LOCAL_SIMILARITY)]
    )
    assert exact["sufficient"] is True
    lowered = assess_local_evidence_sufficiency(
        [passage("Borderline pass.", 0.40)], min_similarity=0.40
    )
    assert lowered["sufficient"] is True


def test_missing_scores_fall_back_to_passage_count():
    two = assess_local_evidence_sufficiency(
        [passage("First."), passage("Second.", doc_id="D2")]
    )
    assert two["sufficient"] is True
    assert two["reason"] == "scored_passages_available"
    one = assess_local_evidence_sufficiency([passage("Only one.")])
    assert one["sufficient"] is False
    assert one["reason"] == "no_similarity_scores"


def test_env_override_is_bounded(monkeypatch):
    monkeypatch.setenv("LOCAL_EVIDENCE_MIN_SIMILARITY", "not-a-number")
    assert get_min_local_similarity() == DEFAULT_MIN_LOCAL_SIMILARITY
    monkeypatch.setenv("LOCAL_EVIDENCE_MIN_SIMILARITY", "-5")
    assert get_min_local_similarity() == 0.0
    monkeypatch.setenv("LOCAL_EVIDENCE_MIN_SIMILARITY", "9")
    assert get_min_local_similarity() == 1.0
    monkeypatch.setenv("LOCAL_EVIDENCE_MIN_SIMILARITY", "0.6")
    assert get_min_local_similarity() == 0.6
