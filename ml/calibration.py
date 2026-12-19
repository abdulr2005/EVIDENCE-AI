"""Temperature-scaling calibration utilities for the local DeBERTa verifier.

Raw model scores are always preserved. Calibrated fields are attached only
when calibration is explicitly enabled and a validated calibration artifact is
present. The repository ships no calibration artifact: the local SciFact
training procedure combined train+dev claims, so no untouched labeled
calibration split exists for the current checkpoint (see
``docs/CALIBRATION_REPORT.md``).
"""

from __future__ import annotations

import json
import math
import os
import secrets
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
METHOD_TEMPERATURE_SCALING = "temperature_scaling"
DEFAULT_ARTIFACT_PATH = "artifacts/calibration/deberta_temperature.json"

# Order matches the local checkpoint id2label: 0 CONTRADICT, 1 SUPPORT, 2 NOINFO.
LABEL_ORDER = ("CONTRADICT", "SUPPORT", "NEI")
VALID_LABELS = frozenset(LABEL_ORDER)
NOINFO_ALIASES = {"NOINFO": "NEI"}

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0


def _load_dotenv_safely() -> None:
    """Load project dotenv values without overriding process environment."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    except Exception:
        pass


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def is_calibration_enabled() -> bool:
    """Return whether calibrated output is enabled (default: false)."""
    _load_dotenv_safely()
    return _env_flag("CALIBRATION_ENABLED", False)


def resolve_artifact_path(path: str | Path | None = None) -> Path:
    """Resolve the calibration artifact path.

    Relative paths are interpreted relative to the project root.
    """
    _load_dotenv_safely()
    raw = path if path is not None else os.getenv("CALIBRATION_ARTIFACT_PATH")
    raw = str(raw or DEFAULT_ARTIFACT_PATH).strip() or DEFAULT_ARTIFACT_PATH
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def normalize_label(value: Any) -> str:
    """Normalize model/dataset labels to SUPPORT, CONTRADICT, or NEI."""
    if not isinstance(value, str):
        raise ValueError("Label must be a string.")
    label = value.strip().upper()
    label = NOINFO_ALIASES.get(label, label)
    if label not in VALID_LABELS:
        raise ValueError(f"Unknown label: {value!r}")
    return label


def validate_calibration_artifact(payload: Any) -> dict[str, Any]:
    """Validate a calibration artifact and return a normalized copy.

    Raises ``ValueError`` when required fields are missing or invalid. A valid
    artifact must record temperature scaling, a finite positive temperature in
    the supported range, the expected label order, and held-out provenance.
    """
    if not isinstance(payload, dict):
        raise ValueError("Calibration artifact must be a JSON object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported calibration schema version: {payload.get('schema_version')!r}"
        )
    method = payload.get("method")
    if method != METHOD_TEMPERATURE_SCALING:
        raise ValueError(f"Unsupported calibration method: {method!r}")

    temperature = payload.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("Calibration temperature must be numeric.")
    temperature = float(temperature)
    if not math.isfinite(temperature):
        raise ValueError("Calibration temperature must be finite.")
    if not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE:
        raise ValueError(
            f"Calibration temperature must be between {MIN_TEMPERATURE} and "
            f"{MAX_TEMPERATURE}."
        )

    label_order = payload.get("label_order")
    if not isinstance(label_order, (list, tuple)):
        raise ValueError("Calibration artifact must specify label_order.")
    normalized_labels = [normalize_label(item) for item in label_order]
    if tuple(normalized_labels) != LABEL_ORDER:
        raise ValueError(
            "Calibration label_order must match the local model label mapping "
            f"{list(LABEL_ORDER)}."
        )

    fit = payload.get("fit")
    if not isinstance(fit, dict):
        raise ValueError(
            "Calibration artifact must include fit provenance from held-out data."
        )
    if fit.get("heldout_confirmed") is not True:
        raise ValueError(
            "Calibration artifact is not marked as fit on a confirmed held-out dataset."
        )

    normalized = dict(payload)
    normalized["schema_version"] = SCHEMA_VERSION
    normalized["method"] = METHOD_TEMPERATURE_SCALING
    normalized["temperature"] = temperature
    normalized["label_order"] = list(LABEL_ORDER)
    return normalized


def load_calibration_artifact(
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load and validate a calibration artifact; return None on any failure."""
    artifact_path = resolve_artifact_path(path)
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    try:
        return validate_calibration_artifact(payload)
    except ValueError:
        return None


def write_calibration_artifact(
    artifact: Mapping[str, Any],
    path: str | Path | None = None,
) -> Path:
    """Validate and atomically write a calibration artifact."""
    normalized = validate_calibration_artifact(dict(artifact))
    target = resolve_artifact_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_name(
        f"{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    )
    try:
        temp_path.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temp_path, target)
    except Exception:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
        raise
    return target


def calibration_status(path: str | Path | None = None) -> dict[str, Any]:
    """Report calibration configuration state without inventing availability."""
    artifact_path = resolve_artifact_path(path)
    enabled = is_calibration_enabled()
    exists = artifact_path.is_file()
    status: dict[str, Any] = {
        "enabled": enabled,
        "artifact_path": str(artifact_path),
        "artifact_exists": exists,
        "available": False,
        "reason": "disabled_by_config",
        "method": None,
        "temperature": None,
        "label_order": None,
        "heldout_confirmed": False,
        "error": None,
    }
    if not enabled:
        if not exists:
            status["reason"] = "disabled_by_config_no_artifact"
        return status
    if not exists:
        status["reason"] = "artifact_missing"
        status["error"] = "Calibration artifact was not found."
        return status
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        status["reason"] = "artifact_unreadable"
        status["error"] = f"Calibration artifact could not be read: {exc}"
        return status
    try:
        artifact = validate_calibration_artifact(payload)
    except ValueError as exc:
        status["reason"] = "artifact_invalid"
        status["error"] = str(exc)
        return status
    status.update(
        {
            "available": True,
            "reason": "active",
            "method": artifact["method"],
            "temperature": artifact["temperature"],
            "label_order": artifact["label_order"],
            "heldout_confirmed": True,
        }
    )
    return status


def get_calibration_status(path: str | Path | None = None) -> dict[str, Any]:
    """Alias for :func:`calibration_status` for service/UI callers."""
    return calibration_status(path)


def get_active_calibration(
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the validated artifact only when calibration is active."""
    status = calibration_status(path)
    if not status.get("available"):
        return None
    return load_calibration_artifact(path)


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("Softmax requires at least one value.")
    numbers: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Logits must be numeric.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Logits must be finite.")
        numbers.append(number)
    maximum = max(numbers)
    exponentials = [math.exp(number - maximum) for number in numbers]
    total = sum(exponentials)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("Softmax normalization failed.")
    return [value / total for value in exponentials]


def temperature_scale_probabilities(
    probabilities: Mapping[str, float],
    temperature: float,
    *,
    label_order: Sequence[str] = LABEL_ORDER,
) -> dict[str, float]:
    """Apply temperature scaling to an existing probability distribution.

    This is equivalent to scaling the source logits by ``1 / temperature``;
    it is used when only probabilities (not logits) are available. Values are
    never clamped to zero and no probability is fabricated.
    """
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite positive number.")
    ordered_labels = [normalize_label(label) for label in label_order]
    log_scores: list[float] = []
    for label in ordered_labels:
        if label not in probabilities:
            raise ValueError(f"Missing probability for label: {label}")
        value = probabilities[label]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Probability for {label} must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(
                f"Probability for {label} must be finite and greater than zero."
            )
        log_scores.append(math.log(numeric))
    scaled = _softmax([score / temperature for score in log_scores])
    return {
        label: round(value, 6)
        for label, value in zip(ordered_labels, scaled)
    }


def calibrate_logits(
    logits: Sequence[float],
    temperature: float,
) -> list[float]:
    """Apply temperature scaling to one logits vector, returning probabilities."""
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be a finite positive number.")
    return _softmax([float(value) / temperature for value in logits])


def negative_log_likelihood(
    probability_rows: Sequence[Sequence[float]],
    label_indices: Sequence[int],
) -> float:
    """Compute mean negative log-likelihood for aligned probability rows."""
    if len(probability_rows) != len(label_indices):
        raise ValueError("Probability rows and labels must have the same length.")
    if not probability_rows:
        raise ValueError("At least one probability row is required.")
    total = 0.0
    for row, label_index in zip(probability_rows, label_indices):
        if not isinstance(label_index, int) or isinstance(label_index, bool):
            raise ValueError("Label indices must be integers.")
        if not 0 <= label_index < len(row):
            raise ValueError("Label index is outside the probability row.")
        probability = max(float(row[label_index]), 1e-12)
        total -= math.log(probability)
    return total / len(probability_rows)


def accuracy_score(
    probability_rows: Sequence[Sequence[float]],
    label_indices: Sequence[int],
) -> float:
    """Compute argmax accuracy for aligned probability rows."""
    if len(probability_rows) != len(label_indices):
        raise ValueError("Probability rows and labels must have the same length.")
    if not probability_rows:
        raise ValueError("At least one probability row is required.")
    correct = 0
    for row, label_index in zip(probability_rows, label_indices):
        predicted = max(range(len(row)), key=lambda index: row[index])
        if predicted == label_index:
            correct += 1
    return correct / len(probability_rows)


def brier_score(
    probability_rows: Sequence[Sequence[float]],
    label_indices: Sequence[int],
) -> float:
    """Compute multiclass Brier score (mean squared error over all classes)."""
    if len(probability_rows) != len(label_indices):
        raise ValueError("Probability rows and labels must have the same length.")
    if not probability_rows:
        raise ValueError("At least one probability row is required.")
    total = 0.0
    for row, label_index in zip(probability_rows, label_indices):
        width = len(row)
        if not 0 <= label_index < width:
            raise ValueError("Label index is outside the probability row.")
        for index, probability in enumerate(row):
            target = 1.0 if index == label_index else 0.0
            total += (float(probability) - target) ** 2
    return total / len(probability_rows)


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> float:
    """Compute top-label expected calibration error with equal-width bins."""
    if len(confidences) != len(correct):
        raise ValueError("Confidences and correctness flags must align.")
    if not confidences:
        raise ValueError("At least one confidence value is required.")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for confidence, is_correct in zip(confidences, correct):
        value = float(confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("Confidences must be finite and between 0 and 1.")
        index = min(int(value * n_bins), n_bins - 1)
        bins[index].append((value, bool(is_correct)))
    total = len(confidences)
    error = 0.0
    for bucket in bins:
        if not bucket:
            continue
        average_confidence = sum(value for value, _ in bucket) / len(bucket)
        average_accuracy = sum(1 for _, flag in bucket if flag) / len(bucket)
        error += (len(bucket) / total) * abs(average_confidence - average_accuracy)
    return error


def summarize_probability_metrics(
    probability_rows: Sequence[Sequence[float]],
    label_indices: Sequence[int],
) -> dict[str, float]:
    """Return NLL, Brier, accuracy, and top-label ECE for probability rows."""
    if len(probability_rows) != len(label_indices):
        raise ValueError("Probability rows and labels must have the same length.")
    if not probability_rows:
        raise ValueError("At least one probability row is required.")
    confidences: list[float] = []
    correct: list[bool] = []
    for row, label_index in zip(probability_rows, label_indices):
        predicted = max(range(len(row)), key=lambda index: row[index])
        confidences.append(float(row[predicted]))
        correct.append(predicted == label_index)
    return {
        "n_samples": len(probability_rows),
        "negative_log_likelihood": negative_log_likelihood(
            probability_rows, label_indices
        ),
        "brier_score": brier_score(probability_rows, label_indices),
        "accuracy": accuracy_score(probability_rows, label_indices),
        "expected_calibration_error": expected_calibration_error(
            confidences, correct
        ),
    }


def fit_temperature_scaling(
    logits_rows: Sequence[Sequence[float]],
    labels: Sequence[str | int],
    *,
    label_order: Sequence[str] = LABEL_ORDER,
    grid_size: int = 800,
) -> dict[str, Any]:
    """Fit a single temperature by minimizing NLL on held-out logits.

    This function performs no inference and writes no files; callers decide
    whether the supplied dataset is a properly held-out calibration split.
    """
    normalized_order = [normalize_label(label) for label in label_order]
    label_to_index = {label: index for index, label in enumerate(normalized_order)}
    indices: list[int] = []
    for label in labels:
        if isinstance(label, str):
            normalized = normalize_label(label)
            if normalized not in label_to_index:
                raise ValueError(f"Label {normalized} is not in label_order.")
            indices.append(label_to_index[normalized])
        elif isinstance(label, int) and not isinstance(label, bool):
            if not 0 <= label < len(normalized_order):
                raise ValueError("Label index is outside label_order.")
            indices.append(label)
        else:
            raise ValueError("Labels must be strings or integer indices.")
    if not logits_rows:
        raise ValueError("At least one logit row is required.")
    if len(logits_rows) != len(indices):
        raise ValueError("Logit rows and labels must have the same length.")
    width = len(normalized_order)
    cleaned_rows: list[list[float]] = []
    for row in logits_rows:
        if len(row) != width:
            raise ValueError("Each logit row must match the label order length.")
        cleaned_rows.append([float(value) for value in row])

    def nll_at(temperature: float) -> float:
        scaled_rows = [
            _softmax([float(value) / temperature for value in row])
            for row in cleaned_rows
        ]
        return negative_log_likelihood(scaled_rows, indices)

    if grid_size < 5:
        raise ValueError("grid_size must be at least 5.")
    log_min = math.log(MIN_TEMPERATURE)
    log_max = math.log(MAX_TEMPERATURE)
    best_temperature = 1.0
    best_nll = nll_at(1.0)
    temperatures: list[float] = []
    for step in range(grid_size):
        fraction = step / (grid_size - 1)
        temperatures.append(math.exp(log_min + (log_max - log_min) * fraction))
    for temperature in temperatures:
        value = nll_at(temperature)
        if value < best_nll:
            best_nll = value
            best_temperature = temperature

    # Local golden-section refinement around the best grid point.
    position = min(
        range(len(temperatures)),
        key=lambda index: abs(math.log(temperatures[index]) - math.log(best_temperature)),
    )
    left_log = math.log(temperatures[max(position - 1, 0)])
    right_log = math.log(temperatures[min(position + 1, len(temperatures) - 1)])
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):
        if abs(right_log - left_log) < 1e-9:
            break
        first = right_log - golden * (right_log - left_log)
        second = left_log + golden * (right_log - left_log)
        if nll_at(math.exp(first)) < nll_at(math.exp(second)):
            right_log = second
        else:
            left_log = first
    refined = math.exp((left_log + right_log) / 2.0)
    refined_nll = nll_at(refined)
    if refined_nll < best_nll:
        best_temperature = refined
        best_nll = refined_nll

    raw_rows = [_softmax([float(value) for value in row]) for row in cleaned_rows]
    scaled_rows = [
        _softmax([float(value) / best_temperature for value in row])
        for row in cleaned_rows
    ]
    before = summarize_probability_metrics(raw_rows, indices)
    after = summarize_probability_metrics(scaled_rows, indices)
    counts = {label: 0 for label in normalized_order}
    for index in indices:
        counts[normalized_order[index]] += 1
    return {
        "temperature": float(best_temperature),
        "label_order": normalized_order,
        "n_samples": len(cleaned_rows),
        "label_counts": counts,
        "metrics_before": before,
        "metrics_after": after,
    }


def build_calibration_artifact(
    fit_result: Mapping[str, Any],
    *,
    dataset_name: str,
    dataset_sha256: str,
    claim_count: int,
    training_overlap_checked: bool,
    training_overlap: Mapping[str, Any] | None = None,
    created_utc: str,
) -> dict[str, Any]:
    """Build a calibration artifact payload with explicit held-out provenance."""
    if fit_result.get("label_order") != list(LABEL_ORDER):
        raise ValueError("Calibration fit label order does not match the model.")
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "method": METHOD_TEMPERATURE_SCALING,
        "temperature": float(fit_result["temperature"]),
        "label_order": list(LABEL_ORDER),
        "fit": {
            "dataset": str(dataset_name),
            "dataset_sha256": str(dataset_sha256),
            "heldout_confirmed": True,
            "training_overlap_checked": bool(training_overlap_checked),
            "training_overlap": dict(training_overlap or {}),
            "claim_count": int(claim_count),
            "n_samples": int(fit_result["n_samples"]),
            "label_counts": dict(fit_result.get("label_counts") or {}),
            "metrics_before": dict(fit_result.get("metrics_before") or {}),
            "metrics_after": dict(fit_result.get("metrics_after") or {}),
            "fit_objective": "negative_log_likelihood",
            "created_utc": str(created_utc),
        },
    }
    return validate_calibration_artifact(artifact)


__all__ = [
    "PROJECT_ROOT",
    "SCHEMA_VERSION",
    "METHOD_TEMPERATURE_SCALING",
    "DEFAULT_ARTIFACT_PATH",
    "LABEL_ORDER",
    "VALID_LABELS",
    "MIN_TEMPERATURE",
    "MAX_TEMPERATURE",
    "is_calibration_enabled",
    "resolve_artifact_path",
    "normalize_label",
    "validate_calibration_artifact",
    "load_calibration_artifact",
    "write_calibration_artifact",
    "calibration_status",
    "get_calibration_status",
    "get_active_calibration",
    "temperature_scale_probabilities",
    "calibrate_logits",
    "negative_log_likelihood",
    "accuracy_score",
    "brier_score",
    "expected_calibration_error",
    "summarize_probability_metrics",
    "fit_temperature_scaling",
    "build_calibration_artifact",
]
