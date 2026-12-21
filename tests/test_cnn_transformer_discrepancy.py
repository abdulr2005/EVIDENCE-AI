"""Regression tests for the comparative-claim comparator gate and CNN-vs-Transformer cases.

Verifies the fix for the discrepancy reproduced on full corpus chunks of
``S1361841516301839``:
- Comparative claims missing one side of the comparison (e.g. CNN praise without
  any mention of Transformer models) must never produce SUPPORT; they route to
  NEI / needs_review with an explicit comparator-missing reason.
- Two-sided comparative evidence (both lowercase spelled-out and uppercase
  acronym forms) reaches DeBERTa and preserves genuine CONTRADICT and SUPPORT
  verdicts.
- Case, plural forms, and supported acronym aliases behave consistently.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.relevance import assess_comparative_claim, assess_passage_relevance
from app.services.verification import classify_evidence
from ml.deberta_verifier import resolve_model_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_CHUNK_EVAL_PATH = PROJECT_ROOT / "data" / "nli_audit" / "full_chunk_regression_eval.jsonl"
INDEX_CHUNKS_PATH = (
    PROJECT_ROOT / "artifacts" / "index_versions" / "add-cjch-20261220142512" / "chunks.json"
)

FULL_QA_CLAIM_LOWER = (
    "The paper demonstrates that convolutional neural networks outperform "
    "transformer models in medical image segmentation."
)
FULL_QA_CLAIM_UPPER = (
    "CNNs outperform Transformers in medical image segmentation."
)

OFFENDING_CHUNK_IDS = (
    "S1361841516301839_introduction_016",
    "S1361841516301839_discussion_and_conclusion_001",
    "S1361841516301839_discussion_and_conclusion_009",
)


def _load_full_chunk_passages() -> list[dict]:
    if FULL_CHUNK_EVAL_PATH.is_file():
        rows = [
            json.loads(line)
            for line in FULL_CHUNK_EVAL_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return [
            {
                "doc_id": r["doc_id"],
                "chunk_id": r["chunk_id"],
                "text": r["evidence"],
                "label": r["label"],
            }
            for r in rows
        ]
    if not INDEX_CHUNKS_PATH.is_file():
        pytest.skip("Neither full_chunk_regression_eval.jsonl nor active index chunks found.")
    with INDEX_CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = json.load(fh)
    by_id = {c["chunk_id"]: c for c in chunks if c.get("chunk_id") in OFFENDING_CHUNK_IDS}
    return [by_id[cid] for cid in OFFENDING_CHUNK_IDS]


@pytest.mark.parametrize(
    "claim",
    [
        "CNNs outperform Transformers in medical image segmentation.",
        "The paper demonstrates that convolutional neural networks outperform transformer models in medical image segmentation.",
        "CNNs are better than Transformers for brain lesion segmentation.",
        "CNN models are superior to Transformer baselines in MRI segmentation.",
        "Convolutional neural networks achieve higher Dice scores than transformer architectures.",
        "Amplitude-integrated EEG has lower sensitivity than long-term conventional EEG monitoring.",
        "Model A exceeds Model B on clinical benchmarks.",
        "High-dose therapy compared with standard care improves survival.",
        "Method A compared to Method B shows lower error.",
    ],
)
def test_comparative_claim_detector_handles_supported_structures(claim: str):
    check = assess_comparative_claim(claim, "An unrelated paragraph about climate models.")
    assert check["is_comparative"] is True
    assert check["left_term"]
    assert check["right_term"]
    assert check["both_matched"] is False
    assert len(check["missing_terms"]) == 2


def test_lowercase_and_uppercase_comparative_claims_behave_consistently():
    evidence_cnn_only = (
        "Our multi-scale 3D CNN achieves strong Dice scores on brain lesion segmentation."
    )
    evidence_both = (
        "On three medical image segmentation benchmarks, Transformer-based architectures "
        "consistently outperformed CNN baselines in both Dice score and Hausdorff distance."
    )

    c_lower_one = assess_comparative_claim(FULL_QA_CLAIM_LOWER, evidence_cnn_only)
    c_upper_one = assess_comparative_claim(FULL_QA_CLAIM_UPPER, evidence_cnn_only)
    assert c_lower_one["both_matched"] is False
    assert c_upper_one["both_matched"] is False
    assert c_lower_one["missing_terms"] == ["transformer"]
    assert c_upper_one["missing_terms"] == ["transformer"]

    c_lower_both = assess_comparative_claim(FULL_QA_CLAIM_LOWER, evidence_both)
    c_upper_both = assess_comparative_claim(FULL_QA_CLAIM_UPPER, evidence_both)
    assert c_lower_both["both_matched"] is True
    assert c_upper_both["both_matched"] is True
    assert assess_passage_relevance(FULL_QA_CLAIM_LOWER, evidence_both)["relevance_status"] == "relevant"
    assert assess_passage_relevance(FULL_QA_CLAIM_UPPER, evidence_both)["relevance_status"] == "relevant"


def test_original_checkpoint_remains_active():
    assert resolve_model_dir() == PROJECT_ROOT / "artifacts" / "models" / "scifact_deberta"


def test_full_chunks_without_comparator_never_produce_support():
    """Exact three offending S1361841516301839 chunks must route to NEI / needs_review."""
    passages = _load_full_chunk_passages()
    assert len(passages) == 3

    for claim in (FULL_QA_CLAIM_LOWER, FULL_QA_CLAIM_UPPER):
        result = classify_evidence(claim, passages)
        assert result["supporting"] == [], (
            f"Unexpected SUPPORT for claim={claim!r}: "
            f"{[(p['chunk_id'], p.get('confidence')) for p in result['supporting']]}"
        )
        for item in result["items"]:
            if item.get("raw_label") == "SUPPORT":
                assert item["label"] == "NEI"
                assert item["verification_status"] == "needs_review"
                assert item["label_source"] == "comparative_gate"
                assert "missing" in item["gate_reason"].lower()
                assert "transformer" in item["gate_reason"].lower()


def test_two_sided_comparison_no_winner_is_nei():
    evidence = (
        "In this study, we evaluated both CNNs and Transformers on medical image "
        "segmentation benchmarks to compare their architectural properties and "
        "computational requirements."
    )
    result = classify_evidence(
        FULL_QA_CLAIM_LOWER,
        [{"doc_id": "SYN_CMP_NEI", "chunk_id": "c1", "text": evidence}],
    )
    assert result["supporting"] == []
    assert result["contradicting"] == []
    assert len(result["insufficient"]) == 1
    assert result["insufficient"][0]["label"] == "NEI"


def test_transformer_outperforming_cnn_is_contradict_for_both_claim_forms():
    evidence = (
        "In our experiments on three medical image segmentation benchmarks, "
        "Transformer-based architectures consistently outperformed CNN baselines "
        "in both Dice score and Hausdorff distance."
    )
    for claim in (FULL_QA_CLAIM_LOWER, FULL_QA_CLAIM_UPPER):
        result = classify_evidence(
            claim,
            [{"doc_id": "SYN_MEDIMG_01", "chunk_id": "c_con", "text": evidence}],
        )
        assert len(result["contradicting"]) == 1, f"Expected CONTRADICT for {claim!r}, got {result}"
        assert result["contradicting"][0]["label"] == "CONTRADICT"
        assert result["contradicting"][0]["label_source"] == "deberta"


def test_genuine_supporting_comparison_remains_support():
    claim = (
        "Amplitude-integrated EEG has lower sensitivity for detecting neonatal seizures "
        "than long-term conventional EEG monitoring."
    )
    evidence = (
        "Amplitude-integrated EEG has lesser spatial resolution and is less sensitive "
        "for the detection of neonatal seizures compared to long-term monitoring by "
        "conventional EEG."
    )
    result = classify_evidence(
        claim,
        [{"doc_id": "SYN_NEONATAL_01", "chunk_id": "c_sup", "text": evidence}],
    )
    assert len(result["supporting"]) == 1, f"Expected SUPPORT, got {result}"
    assert result["supporting"][0]["label"] == "SUPPORT"
    assert result["supporting"][0]["label_source"] == "deberta"
