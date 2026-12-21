"""Passage-level claim verification using the local DeBERTa checkpoint."""

import math
import os
from typing import Callable, Optional

from app.services.relevance import assess_comparative_claim, assess_evidence_relevance


VALID_LABELS = {"SUPPORT", "CONTRADICT", "NEI"}

# Conservative decision gate applied on top of raw NLI softmax outputs.
# Topical overlap and borderline argmax outputs must NOT be emitted as
# SUPPORT/CONTRADICT verdicts. Defaults are intentionally gentle (0.55 min
# score, 0.15 margin over the runner-up class) so clear predictions stay intact
# while coin-flip outputs are routed to NEI / needs_review.
DEFAULT_MIN_ENTAILMENT_CONFIDENCE = 0.55
DEFAULT_MIN_CLASS_MARGIN = 0.15


def get_entailment_thresholds() -> tuple[float, float]:
    """Return ``(min_confidence, min_margin)`` bounded safely to ``[0, 1]``."""
    raw_conf = os.getenv("NLI_MIN_ENTAILMENT_CONFIDENCE")
    raw_margin = os.getenv("NLI_MIN_CLASS_MARGIN")
    try:
        min_conf = float(raw_conf) if raw_conf is not None else DEFAULT_MIN_ENTAILMENT_CONFIDENCE
    except (TypeError, ValueError):
        min_conf = DEFAULT_MIN_ENTAILMENT_CONFIDENCE
    try:
        min_margin = float(raw_margin) if raw_margin is not None else DEFAULT_MIN_CLASS_MARGIN
    except (TypeError, ValueError):
        min_margin = DEFAULT_MIN_CLASS_MARGIN
    return (
        min(max(min_conf, 0.0), 1.0),
        min(max(min_margin, 0.0), 1.0),
    )


def _apply_entailment_gate(
    validated: dict,
    *,
    min_confidence: float | None = None,
    min_margin: float | None = None,
) -> tuple[dict, bool]:
    """Route low-confidence or ambiguous SUPPORT/CONTRADICT outputs to NEI."""
    label = validated["label"]
    if label not in {"SUPPORT", "CONTRADICT"}:
        return validated, False
    cfg_conf, cfg_margin = get_entailment_thresholds()
    thr_conf = cfg_conf if min_confidence is None else float(min_confidence)
    thr_margin = cfg_margin if min_margin is None else float(min_margin)
    confidence = float(validated["confidence"])
    probs = validated.get("probabilities") or {}
    margin = None
    if isinstance(probs, dict) and len(probs) >= 2:
        numeric = sorted(
            (float(v) for v in probs.values() if isinstance(v, (int, float)) and not isinstance(v, bool)),
            reverse=True,
        )
        if len(numeric) >= 2:
            margin = numeric[0] - numeric[1]
    too_low = confidence < thr_conf
    too_close = margin is not None and margin < thr_margin
    if not (too_low or too_close):
        return validated, False
    gated = dict(validated)
    gated["raw_label"] = label
    gated["raw_confidence"] = confidence
    gated["label"] = "NEI"
    gated["needs_review"] = True
    gated["gate_reason"] = (
        f"Uncertain model output (score={confidence:.3f}, threshold={thr_conf:.2f}"
        + (f", margin={margin:.3f}, min_margin={thr_margin:.2f}" if margin is not None else "")
        + "); routed to NEI for manual review."
    )
    return gated, True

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


def _validated_prediction(prediction) -> dict:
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
    validated = {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
    }

    has_calibrated_confidence = "calibrated_confidence" in prediction
    has_calibrated_probabilities = "calibrated_probabilities" in prediction
    if has_calibrated_confidence or has_calibrated_probabilities:
        calibrated_confidence = prediction.get("calibrated_confidence")
        if isinstance(calibrated_confidence, bool) or not isinstance(
            calibrated_confidence, (int, float)
        ):
            raise ValueError("Calibrated confidence must be numeric.")
        calibrated_confidence = float(calibrated_confidence)
        if not math.isfinite(calibrated_confidence) or not 0 <= calibrated_confidence <= 1:
            raise ValueError("Calibrated confidence must be between 0 and 1.")
        calibrated_probabilities = prediction.get("calibrated_probabilities", {})
        if not isinstance(calibrated_probabilities, dict):
            raise ValueError("Calibrated probabilities must be a mapping.")
        cleaned_probabilities: dict[str, float] = {}
        for key, value in calibrated_probabilities.items():
            if key not in VALID_LABELS:
                raise ValueError(
                    f"Calibrated probabilities returned an invalid label: {key}"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Calibrated probabilities must be numeric.")
            numeric = float(value)
            if not math.isfinite(numeric) or not 0 <= numeric <= 1:
                raise ValueError(
                    "Calibrated probabilities must be between 0 and 1."
                )
            cleaned_probabilities[key] = numeric
        calibrated_label = prediction.get("calibrated_label", label)
        if calibrated_label not in VALID_LABELS:
            raise ValueError(
                f"Calibrated label is invalid: {calibrated_label}"
            )
        validated.update(
            {
                "calibrated_label": calibrated_label,
                "calibrated_confidence": calibrated_confidence,
                "calibrated_probabilities": cleaned_probabilities,
            }
        )
        metadata = prediction.get("calibration")
        if isinstance(metadata, dict):
            cleaned_metadata: dict = {}
            method = metadata.get("method")
            if isinstance(method, str) and method:
                cleaned_metadata["method"] = method
            temperature = metadata.get("temperature")
            if (
                not isinstance(temperature, bool)
                and isinstance(temperature, (int, float))
                and math.isfinite(float(temperature))
                and float(temperature) > 0
            ):
                cleaned_metadata["temperature"] = float(temperature)
            schema_version = metadata.get("schema_version")
            if isinstance(schema_version, int) and not isinstance(
                schema_version, bool
            ):
                cleaned_metadata["schema_version"] = schema_version
            if cleaned_metadata:
                validated["calibration"] = cleaned_metadata
    return validated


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

        validated = _validated_prediction(predictions.get(index))
        comparative = item.get("comparative_check") or assess_comparative_claim(
            claim_text, item["text"]
        )
        if (
            validated["label"] == "SUPPORT"
            and comparative.get("is_comparative")
            and not comparative.get("both_matched")
        ):
            gated_pred = dict(validated)
            gated_pred["raw_label"] = validated["label"]
            gated_pred["raw_confidence"] = float(validated["confidence"])
            gated_pred["label"] = "NEI"
            gated_pred["needs_review"] = True
            gated_pred["gate_reason"] = comparative["reason"]
            result = {
                **item,
                **gated_pred,
                "verification_status": "needs_review",
                "label_source": "comparative_gate",
            }
        else:
            gated_pred, was_gated = _apply_entailment_gate(validated)
            result = {
                **item,
                **gated_pred,
                "verification_status": "needs_review" if was_gated else "classified",
                "label_source": "deberta_threshold_gate" if was_gated else "deberta",
            }
        classified.append(result)
        groups[result["label"]].append(result)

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
