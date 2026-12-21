"""Regression tests for source-excerpt matching and claim status classification.

Manual QA showed that excerpts which did not match the extracted page text were
classified as Rejected. An unmatched excerpt is a traceability problem, not
evidence that a claim is false: these tests pin the corrected contract.
"""

import csv
import io
import json
from types import SimpleNamespace

import pytest

from ingestion.claim_extractor import (
    CLAIM_EXTRACTION_PROMPT,
    VALIDATION_NEEDS_REVIEW,
    VALIDATION_REJECTED,
    claims_to_csv,
    claims_to_json,
    extract_claims_from_document,
    match_source_excerpt,
    reconcile_claim_result,
)


def response(content, finish="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish,
                message=SimpleNamespace(content=content),
            )
        ]
    )


class MockLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def claim(text, excerpt, role="main_finding", attribution="authors"):
    return {
        "claim_text": text,
        "source_excerpt": excerpt,
        "claim_role": role,
        "attribution": attribution,
    }


def doc(*pages):
    return {
        "file_name": "study.pdf",
        "page_count": len(pages),
        "pages": [{"page_number": i, "text": page} for i, page in enumerate(pages, 1)],
    }


# ---------------------------------------------------------------------------
# Matching behavior
# ---------------------------------------------------------------------------


def test_exact_match_is_verified_with_method_recorded():
    page = "The intervention reduced risk by 20 percent in the treated group."
    result = match_source_excerpt(page, page)
    assert result["status"] == "matched"
    assert result["method"] == "exact"
    assert result["coverage"] == 1.0


def test_line_breaks_hyphenation_and_unicode_folding_still_match():
    page = (
        "The con-\nsequences of café, “quoted” terms, and en–dash usage "
        "were measured across sites."
    )
    excerpt = 'The consequences of café, "quoted" terms, and en-dash usage were measured across sites.'
    result = match_source_excerpt(excerpt, page)
    assert result["status"] == "matched"


def test_ligature_and_whitespace_artifacts_still_match():
    page = "The e\ufb03cient optimization converged   quickly on all   test instances."
    excerpt = "The efficient optimization converged quickly on all test instances."
    result = match_source_excerpt(excerpt, page)
    assert result["status"] == "matched"


def test_mostly_matching_excerpt_is_matched_but_flagged_as_normalized():
    page = (
        "The proposed estimator attains a convergence rate of order one over n "
        "under standard smoothness assumptions and bounded variance."
    )
    excerpt = (
        "The proposed estimator attains a convergence rate of order one over n "
        "under standard smoothness conditions and bounded variance."
    )
    result = match_source_excerpt(excerpt, page)
    assert result["status"] == "matched"
    assert result["method"] == "normalized"
    assert 0.9 <= result["coverage"] < 1.0


def test_partially_matching_excerpt_is_ambiguous_and_requires_review():
    page = (
        "Deep reinforcement learning agents trained with centralized critics "
        "outperformed independent learners on cooperative navigation tasks."
    )
    excerpt = (
        "Deep reinforcement learning agents trained with centralized critics "
        "reached the highest score on completely different evaluation suites."
    )
    result = match_source_excerpt(excerpt, page)
    assert result["status"] in {"ambiguous", "failed"}
    if result["status"] == "ambiguous":
        assert 0.70 <= result["coverage"] < 0.92
    assert "does not mean the claim is false" in result["reason"]


def test_unrelated_excerpt_fails_with_honest_reason():
    result = match_source_excerpt(
        "Quantum entanglement experiments demonstrate nonlocal correlations.",
        "A study of medieval trade routes across the Mediterranean sea ports.",
    )
    assert result["status"] == "failed"
    assert result["method"] == "none"
    assert "does not mean the claim is false" in result["reason"]


def test_very_short_excerpt_requires_exact_presence():
    page = "The model converged."
    assert match_source_excerpt("model diverged", page)["status"] == "failed"
    assert match_source_excerpt("The model converged.", page)["status"] == "matched"


# ---------------------------------------------------------------------------
# Status classification
# ---------------------------------------------------------------------------


def test_structurally_valid_claim_with_unmatched_excerpt_is_needs_review_not_rejected():
    page_text = (
        "The proposed controller tracks the reference trajectory with bounded "
        "steady-state error in all recorded trials."
    )
    candidate = claim(
        "The controller achieves tracking with bounded steady-state error.",
        "An excerpt that does not exist anywhere in the supplied page text.",
    )
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert result["claims"] == []
    assert result["rejected_candidates"] == []
    assert len(result["needs_review_candidates"]) == 1
    item = result["needs_review_candidates"][0]
    assert item["validation_status"] == VALIDATION_NEEDS_REVIEW
    assert item["source_match_status"] == "failed"
    assert "does not mean the claim is false" in item["reason"]
    assert result["source_match_errors"] == 1
    assert result["needs_review_candidates_count"] == 1


def test_structural_failure_stays_rejected_even_when_excerpt_matches():
    page_text = "The treatment reduced risk for"
    candidate = claim("The treatment reduced risk for", page_text)
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert len(result["rejected_candidates"]) == 1
    assert result["needs_review_candidates"] == []
    rejected = result["rejected_candidates"][0]
    assert rejected["validation_status"] == VALIDATION_REJECTED
    assert rejected["source_match_status"] == "matched"
    assert "incomplete" in rejected["reason"]


def test_structural_failure_is_recorded_even_when_excerpt_also_unmatched():
    candidate = claim("x", "unrelated content about distant galaxies and nebulae")
    result = extract_claims_from_document(
        doc("A meaningful sentence exists on this page."),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert len(result["rejected_candidates"]) == 1
    rejected = result["rejected_candidates"][0]
    # The structural reason is decisive, and the failed match is still recorded.
    assert rejected["validation_status"] == VALIDATION_REJECTED
    assert rejected["source_match_status"] == "failed"
    assert result["source_match_errors"] == 1
    assert result["needs_review_candidates"] == []


def test_accepted_claims_record_match_method_and_never_claim_scientific_truth():
    page_text = "The intervention improved outcomes by twelve percent overall."
    candidate = claim(
        "The intervention improved outcomes by twelve percent.",
        page_text,
    )
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert len(result["claims"]) == 1
    accepted = result["claims"][0]
    assert accepted["source_match_status"] == "verified"
    assert accepted["source_match_method"] == "exact"
    assert "not scientific verification" in result["validation_status_definition"]


# ---------------------------------------------------------------------------
# Category classification: hypotheses and methods
# ---------------------------------------------------------------------------


def test_h1_hypothesis_mislabeled_as_interpretation_is_reclassified():
    page_text = (
        "H1: Centralized training improves coordination among independent "
        "learning agents compared with decentralized baselines."
    )
    candidate = claim(page_text, page_text, role="interpretation")
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    accepted = result["claims"][0]
    assert accepted["claim_role"] == "hypothesis"
    assert "hypothesis" in accepted["category_note"]


def test_hypothesis_marker_wins_even_when_words_look_like_methods():
    page_text = (
        "H2: We predict that reward shaping shortens the time to convergence "
        "for cooperative tasks."
    )
    candidate = claim(page_text, page_text, role="interpretation")
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert result["claims"][0]["claim_role"] == "hypothesis"


def test_experimental_design_fact_mislabeled_as_background_is_reclassified():
    page_text = (
        "We collected telemetry from three industrial robots over a period "
        "of six weeks."
    )
    candidate = claim(page_text, page_text, role="background")
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    accepted = result["claims"][0]
    assert accepted["claim_role"] == "methods"
    assert "methods" in accepted["category_note"]


def test_ambiguous_claim_keeps_model_role_without_forced_category_change():
    page_text = (
        "The observed pattern can be read as evidence of emergent cooperation "
        "in the studied population."
    )
    candidate = claim(page_text, page_text, role="interpretation")
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    accepted = result["claims"][0]
    assert accepted["claim_role"] == "interpretation"
    assert accepted.get("category_note") is None


def test_cited_prior_work_defaults_are_unchanged():
    page_text = (
        "Earlier work demonstrated lower variance under an alternative estimator."
    )
    candidate = claim(page_text, page_text, role="supporting_finding", attribution="cited_prior_work")
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    assert result["claims"][0]["claim_role"] == "background"


def test_prompt_and_roles_cover_hypotheses_and_methods():
    prompt = " ".join(CLAIM_EXTRACTION_PROMPT.casefold().split())
    assert "hypothesis:" in prompt
    assert "methods:" in prompt
    assert "h1/h2/h3 statements" in prompt
    assert (
        "allowed roles: main_finding, supporting_finding, background, hypothesis,"
        in prompt
    )
    assert "methods, interpretation, limitation" in prompt


# ---------------------------------------------------------------------------
# Reconciliation and export
# ---------------------------------------------------------------------------


def test_reconcile_migrates_legacy_source_match_rejections_to_needs_review():
    legacy = {
        "document_name": "legacy.pdf",
        "total_pages": 1,
        "processed_pages": [1],
        "failed_pages": [],
        "claims": [],
        "rejected_candidates": [
            {
                "page_number": 1,
                "claim_index": 1,
                "claim_text": "A structurally valid candidate.",
                "source_excerpt": "An excerpt that was not found.",
                "source_match_status": "failed",
                "reason": "Source excerpt could not be matched to the original extracted page.",
            },
            {
                "page_number": 1,
                "claim_index": 2,
                "claim_text": "An incomplete fragment ending with",
                "source_excerpt": "Some text.",
                "source_match_status": "matched",
                "reason": "Claim ends with an incomplete phrase.",
            },
        ],
    }
    normalized = reconcile_claim_result(legacy)
    assert len(normalized["needs_review_candidates"]) == 1
    assert normalized["needs_review_candidates"][0]["source_match_status"] == "failed"
    assert len(normalized["rejected_candidates"]) == 1
    assert normalized["rejected_candidates"][0]["reason"].startswith("Claim ends")
    assert normalized["source_match_errors"] == 1
    assert normalized["total_candidates"] == 2
    exported = json.loads(claims_to_json(legacy))
    assert exported["needs_review_candidates_count"] == 1
    rows = list(csv.DictReader(io.StringIO(claims_to_csv(legacy))))
    assert rows == []  # CSV exports accepted claims only


def test_csv_header_includes_new_provenance_columns():
    page_text = "The model converged within fifty iterations on this task."
    candidate = claim(page_text, page_text)
    result = extract_claims_from_document(
        doc(page_text),
        llm_client=MockLLM([response(json.dumps([candidate]))]),
        model="mock",
    )
    header = claims_to_csv(result).splitlines()[0]
    assert "source_match_method" in header
    assert "source_match_score" in header
    assert "category_note" in header


@pytest.mark.parametrize(
    "reason",
    [
        "Source excerpt could not be matched to the original extracted page.",
        "Source excerpt only partially matches the extracted page (78% character match).",
    ],
)
def test_reconcile_never_keeps_source_match_failures_as_rejected(reason):
    legacy = {
        "document_name": "legacy.pdf",
        "total_pages": 1,
        "processed_pages": [1],
        "failed_pages": [],
        "claims": [],
        "rejected_candidates": [
            {
                "page_number": 1,
                "claim_index": 1,
                "claim_text": "A structurally valid candidate.",
                "source_excerpt": "An excerpt.",
                "source_match_status": "failed",
                "reason": reason,
            }
        ],
    }
    normalized = reconcile_claim_result(legacy)
    assert normalized["rejected_candidates"] == []
    assert len(normalized["needs_review_candidates"]) == 1
