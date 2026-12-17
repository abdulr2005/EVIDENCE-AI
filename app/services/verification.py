"""Passage-level claim verification using the local DeBERTa checkpoint."""

import math
from typing import Callable, Optional

from app.services.relevance import assess_evidence_relevance


VALID_LABELS = {"SUPPORT", "CONTRADICT", "NEI"}

INSUFFICIENT_NO_RELEVANT_MESSAGE = (
    "Insufficient evidence: no retrieved passage was judged relevant to this claim, "
    "so the local verifier was not applied. This does not mean the claim is false."
)
INSUFFICIENT_REVIEW_MESSAGE = (
    "Insufficient evidence: the retrieved passages could not be confirmed as relevant "
    "to this claim. Ambiguous passages need manual review and were not sent to the "
    "local verifier. This does not mean the claim is false."
)
INSUFFICIENT_EMPTY_MESSAGE = (
    "Insufficient evidence: no passages were retrieved for this claim, so no "
    "verification was performed. This does not mean the claim is false."
)


def _empty_result(message: str = INSUFFICIENT_EMPTY_MESSAGE) -> dict:
    return {
        "items": [],
        "supporting": [],
        "contradicting": [],
        "insufficient": [],
        "excluded": [],
        "relevance_assessments": [],
        "relevant_count": 0,
        "ambiguous_count": 0,
        "excluded_irrelevant_count": 0,
        "model_evaluated_count": 0,
        "needs_review_count": 0,
        "no_relevant_evidence": True,
        "insufficient_message": message,
    }


def _validated_prediction(prediction) -> tuple[str, float, dict]:
    if not isinstance(prediction, dict):
        raise ValueError("Verifier returned an invalid prediction.")
    label = prediction.get("label")
    confidence = prediction.get("confidence")
    if label not in VALID_LABELS:
        raise ValueError(f"Verifier returned an invalid label: {label}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Verifier confidence must be numeric.")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Verifier confidence must be between 0 and 1.")
    probabilities = prediction.get("probabilities", {})
    if not isinstance(probabilities, dict):
        probabilities = {}
    return label, confidence, probabilities


def classify_evidence(
    claim: str,
    evidence_items: list[dict],
    *,
    predict_batch_fn: Optional[Callable] = None,
) -> dict:
    """Gate passages by relevance, then classify only relevant passages.

    Clearly unrelated passages are excluded before the local DeBERTa model is
    called. Ambiguous passages are marked insufficient evidence / needs review
    without inventing a model label or confidence. Every returned prediction
    keeps its original source metadata.
    """
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim cannot be empty.")
    if not evidence_items:
        return _empty_result()
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("text"), str)
        or not item["text"].strip()
        for item in evidence_items
    ):
        raise ValueError("Every retrieved evidence item must contain passage text.")

    if predict_batch_fn is None:
        from ml.deberta_verifier import predict_batch

        predict_batch_fn = predict_batch

    claim_text = claim.strip()
    assessed = assess_evidence_relevance(claim_text, evidence_items)

    # Reserve all model inference until after relevance gating.
    relevant_indices = [
        index
        for index, item in enumerate(assessed)
        if item["relevance_status"] == "relevant"
    ]
    predictions: dict[int, dict] = {}
    if relevant_indices:
        raw_predictions = predict_batch_fn(
            claim_text, [assessed[index]["text"] for index in relevant_indices]
        )
        if len(raw_predictions) != len(relevant_indices):
            raise ValueError("Prediction count does not match retrieved evidence count.")
        predictions = dict(zip(relevant_indices, raw_predictions))

    groups = {"SUPPORT": [], "CONTRADICT": [], "NEI": []}
    classified: list[dict] = []
    excluded: list[dict] = []
    ambiguous_count = 0

    for index, item in enumerate(assessed):
        relevance_status = item["relevance_status"]
        if relevance_status == "irrelevant":
            excluded.append(
                {
                    **item,
                    "label": None,
                    "confidence": None,
                    "verification_status": "excluded_irrelevant",
                    "excluded_reason": item["relevance_reason"],
                }
            )
            continue
        if relevance_status == "ambiguous":
            ambiguous_count += 1
            result = {
                **item,
                "label": "NEI",
                "confidence": None,
                "probabilities": {},
                "verification_status": "needs_review",
                "label_source": "relevance_gate",
                "needs_review": True,
            }
            classified.append(result)
            groups["NEI"].append(result)
            continue

        label, confidence, probabilities = _validated_prediction(predictions.get(index))
        result = {
            **item,
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "verification_status": "classified",
            "label_source": "deberta",
        }
        classified.append(result)
        groups[label].append(result)

    relevant_count = len(relevant_indices)
    if relevant_count == 0:
        insufficient_message = (
            INSUFFICIENT_REVIEW_MESSAGE if ambiguous_count else INSUFFICIENT_NO_RELEVANT_MESSAGE
        )
    elif not groups["SUPPORT"] and not groups["CONTRADICT"]:
        insufficient_message = (
            "Insufficient evidence: the relevant passages evaluated by the local "
            "verifier did not support or contradict the claim (NEI / needs review). "
            "This does not mean the claim is false."
        )
    else:
        insufficient_message = None

    return {
        "items": classified,
        "supporting": groups["SUPPORT"],
        "contradicting": groups["CONTRADICT"],
        "insufficient": groups["NEI"],
        "excluded": excluded,
        "relevance_assessments": assessed,
        "relevant_count": relevant_count,
        "ambiguous_count": ambiguous_count,
        "excluded_irrelevant_count": len(excluded),
        "model_evaluated_count": relevant_count,
        "needs_review_count": ambiguous_count,
        "no_relevant_evidence": relevant_count == 0,
        "insufficient_message": insufficient_message,
    }
