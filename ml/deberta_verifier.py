import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from ml.calibration import get_active_calibration


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "scifact_deberta"
)
MODEL_DIR = DEFAULT_MODEL_DIR

MAX_LENGTH = 256


def resolve_model_dir() -> Path:
    """Resolve the active verifier checkpoint, allowing safe env override.

    Keeping ``DEBERTA_MODEL_DIR`` optional enables testing a versioned
    candidate checkpoint and instant rollback to ``artifacts/models/scifact_deberta``
    without overwriting production weights.
    """
    override = (os.getenv("DEBERTA_MODEL_DIR") or "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return MODEL_DIR


@lru_cache(maxsize=1)
def load_verifier():
    model_dir = resolve_model_dir()

    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Model configuration not found: {model_dir}"
        )

    if not (model_dir / "model.safetensors").exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_dir}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    id2label = {
        int(key): value.upper()
        for key, value in model.config.id2label.items()
    }

    expected_labels = {
        0: "CONTRADICT",
        1: "SUPPORT",
        2: "NOINFO",
    }

    if id2label != expected_labels:
        raise ValueError(
            f"Unexpected model label mapping: {id2label}"
        )

    return model, tokenizer, device, id2label


def _validate_inputs(claim, evidences):
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim cannot be empty.")
    if not isinstance(evidences, (list, tuple)):
        raise ValueError("Evidence must be a list of non-empty strings.")
    if any(not isinstance(text, str) or not text.strip() for text in evidences):
        raise ValueError("Evidence cannot be empty.")


def _run_model(claim, evidences):
    model, tokenizer, device, id2label = load_verifier()
    # The model was trained with evidence as premise and claim as hypothesis.
    # Use truncation="only_first" so a long evidence passage never truncates
    # negation, comparison, or qualifier terms in the claim hypothesis.
    inputs = tokenizer(
        [text.strip() for text in evidences],
        [claim.strip()] * len(evidences),
        return_tensors="pt",
        truncation="only_first",
        max_length=MAX_LENGTH,
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    if outputs.logits.shape[0] != len(evidences):
        raise RuntimeError("Verifier prediction count does not match evidence count.")
    return outputs.logits, id2label


def _format_predictions(logits, id2label, calibration=None):
    probabilities = torch.softmax(logits.float(), dim=-1)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(id2label):
        raise RuntimeError("Verifier returned an unexpected logits shape.")

    calibrated_probabilities = None
    if calibration is not None:
        temperature = float(calibration["temperature"])
        calibrated_probabilities = torch.softmax(
            logits.float() / temperature, dim=-1
        )

    predictions = []
    labels = {
        idx: ("NEI" if label == "NOINFO" else label)
        for idx, label in id2label.items()
    }
    for row_index, scores in enumerate(probabilities):
        predicted_id = int(torch.argmax(scores).item())
        probability_map = {
            labels[idx]: round(float(scores[idx].item()), 6)
            for idx in sorted(labels)
        }
        prediction = {
            "label": labels[predicted_id],
            "confidence": float(scores[predicted_id].item()),
            "probabilities": probability_map,
        }
        if calibrated_probabilities is not None:
            calibrated_scores = calibrated_probabilities[row_index]
            calibrated_id = int(torch.argmax(calibrated_scores).item())
            prediction.update(
                {
                    "calibrated_label": labels[calibrated_id],
                    "calibrated_confidence": float(
                        calibrated_scores[calibrated_id].item()
                    ),
                    "calibrated_probabilities": {
                        labels[idx]: round(
                            float(calibrated_scores[idx].item()), 6
                        )
                        for idx in sorted(labels)
                    },
                    "calibration": {
                        "method": str(calibration.get("method")),
                        "temperature": float(calibration["temperature"]),
                        "schema_version": calibration.get("schema_version"),
                    },
                }
            )
        predictions.append(prediction)
    return predictions


def predict_batch(claim: str, evidences: list[str]) -> list[dict]:
    """Classify evidence passages against one claim in a single model call.

    ``confidence`` is the model's maximum softmax score. It is not a calibrated
    probability or a guarantee that a scientific claim is true. When calibration
    is explicitly enabled and a validated artifact exists, additive
    ``calibrated_label`` / ``calibrated_confidence`` /
    ``calibrated_probabilities`` / ``calibration`` fields are included while the
    raw ``label`` / ``confidence`` / ``probabilities`` fields remain unchanged.
    """
    _validate_inputs(claim, evidences)
    if not evidences:
        return []

    logits, id2label = _run_model(claim, evidences)
    calibration = get_active_calibration()
    return _format_predictions(logits, id2label, calibration=calibration)


def score_logits(claim: str, evidences: list[str]) -> tuple[list[list[float]], list[str]]:
    """Return raw logits and label order for calibration fitting tooling.

    No calibration is applied here; raw logits are returned in sorted model
    label-index order (0 CONTRADICT, 1 SUPPORT, 2 NOINFO -> NEI).
    """
    _validate_inputs(claim, evidences)
    if not evidences:
        return [], []
    logits, id2label = _run_model(claim, evidences)
    labels = {
        idx: ("NEI" if label == "NOINFO" else str(label).upper())
        for idx, label in id2label.items()
    }
    label_order = [labels[idx] for idx in sorted(labels)]
    return logits.float().cpu().tolist(), label_order


def predict_fn(claim: str, evidence: str) -> dict:
    """
    Classify a scientific claim against one evidence passage.

    Premise: Evidence
    Hypothesis: Claim

    Returns:
        label: SUPPORT / CONTRADICT / NEI
        confidence: Maximum softmax score
        probabilities: Scores for all three classes
    """

    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Evidence cannot be empty.")
    return predict_batch(claim, [evidence])[0]
