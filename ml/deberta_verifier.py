from functools import lru_cache
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "scifact_deberta"
)

MAX_LENGTH = 256


@lru_cache(maxsize=1)
def load_verifier():

    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"Model configuration not found: {MODEL_DIR}"
        )

    if not (MODEL_DIR / "model.safetensors").exists():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_DIR}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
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


def _format_predictions(logits, id2label):
    probabilities = torch.softmax(logits.float(), dim=-1)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(id2label):
        raise RuntimeError("Verifier returned an unexpected logits shape.")

    predictions = []
    labels = {
        idx: ("NEI" if label == "NOINFO" else label)
        for idx, label in id2label.items()
    }
    for scores in probabilities:
        predicted_id = int(torch.argmax(scores).item())
        probability_map = {
            labels[idx]: round(float(scores[idx].item()), 6)
            for idx in sorted(labels)
        }
        predictions.append({
            "label": labels[predicted_id],
            "confidence": float(scores[predicted_id].item()),
            "probabilities": probability_map,
        })
    return predictions


def predict_batch(claim: str, evidences: list[str]) -> list[dict]:
    """Classify evidence passages against one claim in a single model call.

    `confidence` is the model's maximum softmax score. It is not a calibrated
    probability or a guarantee that a scientific claim is true.
    """
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim cannot be empty.")
    if not isinstance(evidences, (list, tuple)):
        raise ValueError("Evidence must be a list of non-empty strings.")
    if not evidences:
        return []
    if any(not isinstance(text, str) or not text.strip() for text in evidences):
        raise ValueError("Evidence cannot be empty.")

    model, tokenizer, device, id2label = load_verifier()
    # The model was trained with evidence as premise and claim as hypothesis.
    inputs = tokenizer(
        [text.strip() for text in evidences],
        [claim.strip()] * len(evidences),
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    if outputs.logits.shape[0] != len(evidences):
        raise RuntimeError("Verifier prediction count does not match evidence count.")
    return _format_predictions(outputs.logits, id2label)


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
