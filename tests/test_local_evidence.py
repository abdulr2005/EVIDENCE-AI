"""Tests for the local evidence sufficiency gate used before external consent."""

from app.services.local_evidence import (
    DEFAULT_COVERAGE_THRESHOLD,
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


NEONATAL_QUESTION = (
    "What are the latest research advances in federated continual learning for "
    "neonatal seizure detection using amplitude-integrated EEG across multiple "
    "neonatal intensive care units? Analyze approaches to handling "
    "hospital-specific data distribution shifts, limited labeled samples, "
    "privacy constraints, and model personalization. Identify experimental "
    "evidence and unresolved research gaps."
)


def test_high_similarity_without_dimension_coverage_is_insufficient():
    # A general neonatal EEG passage is semantically close but covers none of
    # the requested federated/continual/privacy/personalization dimensions.
    passages = [
        passage(
            "Automated neonatal seizure detection with amplitude-integrated EEG "
            "in the neonatal intensive care unit. Conventional EEG monitoring is "
            "used for detection of neonatal seizures.",
            0.544,
        ),
        passage(
            "Case definition and guidelines for neonatal encephalopathy data collection.",
            0.509,
            doc_id="D2",
        ),
    ]
    result = assess_local_evidence_sufficiency(passages, question=NEONATAL_QUESTION)
    assert result["sufficient"] is False
    assert result["reason"] == "requested_dimensions_uncovered"
    assert result["message"] == INSUFFICIENT_LOCAL_MESSAGE
    assert result["coverage"] < DEFAULT_COVERAGE_THRESHOLD
    assert "federated" in result["uncovered_terms"]
    assert "personalization" in result["uncovered_terms"]


def test_multi_part_question_with_full_coverage_stays_sufficient():
    question = (
        "How are neonatal seizures detected using amplitude integrated EEG in "
        "neonatal intensive care units?"
    )
    passages = [
        passage(
            "Neonatal seizures are detected using amplitude integrated EEG in "
            "neonatal intensive care units across the region.",
            0.82,
        ),
    ]
    result = assess_local_evidence_sufficiency(passages, question=question)
    assert result["sufficient"] is True
    assert result["reason"] == "strongest_passage_above_floor"
    assert result["coverage"] >= DEFAULT_COVERAGE_THRESHOLD


def test_short_question_is_not_subject_to_coverage_gate():
    # Fewer than MIN_TERMS_FOR_COVERAGE_GATE key terms: similarity decides alone.
    result = assess_local_evidence_sufficiency(
        [passage("A loosely related note about water.", 0.8)],
        question="Water boiling point?",
    )
    assert result["sufficient"] is True
    assert len(result["key_terms"]) < 8


def test_coverage_gate_never_upgrades_insufficient_similarity():
    result = assess_local_evidence_sufficiency(
        [passage("Neonatal seizures detected with amplitude integrated EEG.", 0.2)],
        question=NEONATAL_QUESTION,
    )
    assert result["sufficient"] is False
    assert result["reason"] == "strongest_passage_below_floor"

