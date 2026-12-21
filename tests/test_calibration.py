"""Tests for Phase 5: DeBERTa temperature-scaling calibration support."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.services.verification import classify_evidence
from ml import calibration, deberta_verifier as verifier, fit_calibration


ID2LABEL = {0: "CONTRADICT", 1: "SUPPORT", 2: "NOINFO"}


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {"input_ids": torch.ones((len(args[0]), 4), dtype=torch.long)}


class FakeModel:
    def __init__(self, logits):
        self.logits = logits
        self.config = SimpleNamespace(
            id2label={str(key): value for key, value in ID2LABEL.items()}
        )

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, **_inputs):
        return SimpleNamespace(logits=self.logits)


def _make_artifact(temperature: float = 1.5) -> dict:
    return calibration.build_calibration_artifact(
        {
            "temperature": temperature,
            "label_order": list(calibration.LABEL_ORDER),
            "n_samples": 60,
            "label_counts": {"CONTRADICT": 20, "SUPPORT": 20, "NEI": 20},
            "metrics_before": {"negative_log_likelihood": 0.8},
            "metrics_after": {"negative_log_likelihood": 0.5},
        },
        dataset_name="heldout.jsonl",
        dataset_sha256="a" * 64,
        claim_count=20,
        training_overlap_checked=True,
        training_overlap={"claim_id_overlap": 0, "claim_text_overlap": 0},
        created_utc="2026-01-01T00:00:00Z",
    )


def _write_valid_artifact(tmp_path: Path, temperature: float = 1.5) -> Path:
    path = tmp_path / "deberta_temperature.json"
    calibration.write_calibration_artifact(
        _make_artifact(temperature), path
    )
    return path


def _patch_fake_model(monkeypatch, logits):
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        verifier,
        "load_verifier",
        lambda: (FakeModel(logits), tokenizer, torch.device("cpu"), ID2LABEL),
    )
    return tokenizer


def test_calibration_disabled_by_default_even_when_artifact_exists(
    tmp_path, monkeypatch
):
    artifact_path = _write_valid_artifact(tmp_path)
    monkeypatch.delenv("CALIBRATION_ENABLED", raising=False)
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(artifact_path))

    status = calibration.get_calibration_status()
    assert status["enabled"] is False
    assert status["artifact_exists"] is True
    assert status["available"] is False
    assert status["reason"] == "disabled_by_config"
    assert calibration.get_active_calibration() is None

    logits = torch.tensor([[0.1, 3.0, 0.2]])
    _patch_fake_model(monkeypatch, logits)
    results = verifier.predict_batch("The claim", ["Evidence one"])
    assert set(results[0]) == {"label", "confidence", "probabilities"}
    assert results[0]["label"] == "SUPPORT"
    assert results[0]["confidence"] > 0.8
    assert "calibrated_confidence" not in results[0]
    assert "calibration" not in results[0]


def test_enabled_artifact_adds_calibrated_fields_and_keeps_raw_scores(
    tmp_path, monkeypatch
):
    artifact_path = _write_valid_artifact(tmp_path, temperature=2.0)
    monkeypatch.setenv("CALIBRATION_ENABLED", "true")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(artifact_path))

    logits = torch.tensor([[0.1, 3.0, 0.2], [0.1, 0.2, 4.0]])
    _patch_fake_model(monkeypatch, logits)
    results = verifier.predict_batch(
        "The claim", ["Evidence one", "Evidence two"]
    )
    assert [item["label"] for item in results] == ["SUPPORT", "NEI"]

    raw_probs = torch.softmax(logits.float(), dim=-1)
    calibrated_probs = torch.softmax(logits.float() / 2.0, dim=-1)
    label_names = {0: "CONTRADICT", 1: "SUPPORT", 2: "NEI"}
    for row_index, result in enumerate(results):
        raw_predicted = int(torch.argmax(raw_probs[row_index]).item())
        calibrated_predicted = int(torch.argmax(calibrated_probs[row_index]).item())
        assert result["confidence"] == pytest.approx(
            float(raw_probs[row_index][raw_predicted].item())
        )
        assert result["probabilities"]["SUPPORT"] == round(
            float(raw_probs[row_index][1].item()), 6
        )
        assert result["calibrated_label"] == label_names[calibrated_predicted]
        assert result["calibrated_confidence"] == pytest.approx(
            float(calibrated_probs[row_index][calibrated_predicted].item())
        )
        assert result["calibrated_probabilities"] == {
            label_names[index]: round(
                float(calibrated_probs[row_index][index].item()), 6
            )
            for index in range(3)
        }
        assert math.isclose(
            sum(result["calibrated_probabilities"].values()), 1.0, abs_tol=1e-5
        )
        assert result["calibration"] == {
            "method": "temperature_scaling",
            "temperature": 2.0,
            "schema_version": 1,
        }
        # Raw probability map is preserved unmodified.
        assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
        assert result["confidence"] != pytest.approx(
            result["calibrated_confidence"]
        )

    status = calibration.get_calibration_status()
    assert status["available"] is True
    assert status["reason"] == "active"
    assert status["temperature"] == 2.0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda payload: payload.update({"schema_version": 99}),
        lambda payload: payload.update({"method": "platt"}),
        lambda payload: payload.update({"temperature": 0}),
        lambda payload: payload.update({"temperature": -2.0}),
        lambda payload: payload.update({"temperature": float("inf")}),
        lambda payload: payload.update({"temperature": True}),
        lambda payload: payload.update({"label_order": ["SUPPORT", "CONTRADICT", "NEI"]}),
        lambda payload: payload.pop("fit"),
        lambda payload: payload["fit"].update({"heldout_confirmed": False}),
    ],
)
def test_invalid_artifacts_are_rejected_and_never_activate(
    tmp_path, monkeypatch, mutator
):
    payload = _make_artifact()
    mutator(payload)
    with pytest.raises(ValueError):
        calibration.validate_calibration_artifact(payload)
    with pytest.raises(ValueError):
        calibration.write_calibration_artifact(payload, tmp_path / "bad.json")

    bad_path = tmp_path / "manual.json"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")
    assert calibration.load_calibration_artifact(bad_path) is None
    monkeypatch.setenv("CALIBRATION_ENABLED", "true")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(bad_path))
    status = calibration.get_calibration_status()
    assert status["available"] is False
    assert status["reason"] == "artifact_invalid"
    assert status["error"]
    assert calibration.get_active_calibration() is None


def test_missing_and_corrupt_artifact_statuses(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    monkeypatch.setenv("CALIBRATION_ENABLED", "true")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(missing))
    status = calibration.get_calibration_status()
    assert status["available"] is False
    assert status["reason"] == "artifact_missing"

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(corrupt))
    status = calibration.get_calibration_status()
    assert status["available"] is False
    assert status["reason"] == "artifact_unreadable"

    # Disabled and missing reports both facts.
    monkeypatch.setenv("CALIBRATION_ENABLED", "false")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(missing))
    status = calibration.get_calibration_status()
    assert status["enabled"] is False
    assert status["available"] is False
    assert status["reason"] == "disabled_by_config_no_artifact"

    # Existing raw predictions still work when a requested artifact is invalid.
    monkeypatch.setenv("CALIBRATION_ENABLED", "true")
    monkeypatch.setenv("CALIBRATION_ARTIFACT_PATH", str(corrupt))
    _patch_fake_model(monkeypatch, torch.tensor([[0.1, 3.0, 0.2]]))
    results = verifier.predict_batch("The claim", ["Evidence"])
    assert set(results[0]) == {"label", "confidence", "probabilities"}


def test_artifact_roundtrip_and_temperature_math_and_metrics(tmp_path):
    path = _write_valid_artifact(tmp_path, temperature=1.25)
    loaded = calibration.load_calibration_artifact(path)
    assert loaded is not None
    assert loaded["temperature"] == 1.25
    assert loaded["label_order"] == list(calibration.LABEL_ORDER)
    assert loaded["fit"]["heldout_confirmed"] is True

    raw = calibration.calibrate_logits([1.0, 2.0, 3.0], 1.0)
    scaled = calibration.calibrate_logits([1.0, 2.0, 3.0], 2.0)
    assert math.isclose(sum(raw), 1.0, rel_tol=1e-12)
    assert math.isclose(sum(scaled), 1.0, rel_tol=1e-12)
    assert scaled[2] < raw[2]  # larger temperature softens the distribution

    probabilities = {"CONTRADICT": 0.1, "SUPPORT": 0.7, "NEI": 0.2}
    scaled_map = calibration.temperature_scale_probabilities(
        probabilities, 2.0
    )
    expected = calibration.calibrate_logits(
        [math.log(probabilities[label]) for label in calibration.LABEL_ORDER],
        2.0,
    )
    assert scaled_map == {
        label: round(value, 6)
        for label, value in zip(calibration.LABEL_ORDER, expected)
    }
    with pytest.raises(ValueError):
        calibration.temperature_scale_probabilities({"SUPPORT": 1.0}, 2.0)
    with pytest.raises(ValueError):
        calibration.temperature_scale_probabilities(probabilities, 0)

    assert calibration.expected_calibration_error(
        [0.9, 0.9, 0.5, 0.5], [True, True, False, False]
    ) == pytest.approx(0.30)
    rows = [[0.2, 0.7, 0.1], [0.1, 0.8, 0.1]]
    labels = [1, 1]
    metrics = calibration.summarize_probability_metrics(rows, labels)
    assert metrics["n_samples"] == 2
    assert metrics["accuracy"] == 1.0
    assert metrics["negative_log_likelihood"] > 0
    assert metrics["brier_score"] > 0
    assert 0 <= metrics["expected_calibration_error"] <= 1
    with pytest.raises(ValueError):
        calibration.negative_log_likelihood([], [])
    with pytest.raises(ValueError):
        calibration.expected_calibration_error([1.5], [True])
    with pytest.raises(ValueError):
        calibration.fit_temperature_scaling([], [])


def test_fit_temperature_scaling_reduces_nll_on_overconfident_examples():
    logits = [[0.1, 5.0, 0.0] for _ in range(4)]
    labels = ["SUPPORT", "SUPPORT", "CONTRADICT", "CONTRADICT"]
    result = calibration.fit_temperature_scaling(logits, labels)
    assert calibration.MIN_TEMPERATURE <= result["temperature"] <= calibration.MAX_TEMPERATURE
    assert result["temperature"] > 1.0
    assert result["label_order"] == list(calibration.LABEL_ORDER)
    assert result["n_samples"] == 4
    assert result["label_counts"] == {"CONTRADICT": 2, "SUPPORT": 2, "NEI": 0}
    assert (
        result["metrics_after"]["negative_log_likelihood"]
        < result["metrics_before"]["negative_log_likelihood"]
    )
    assert result["metrics_after"]["accuracy"] == result["metrics_before"]["accuracy"]

    with pytest.raises(ValueError):
        calibration.fit_temperature_scaling([[1.0, 2.0]], ["SUPPORT"])
    with pytest.raises(ValueError):
        calibration.fit_temperature_scaling([[1.0, 2.0]], ["bogus"])
    with pytest.raises(ValueError):
        calibration.fit_temperature_scaling([[1.0, 2.0, 3.0]], ["BOGUS"])
    with pytest.raises(ValueError):
        calibration.fit_temperature_scaling([[1.0, 2.0, 3.0]], ["SUPPORT", "NEI"])


def test_fit_from_examples_writes_artifact_and_refuses_overlap(
    tmp_path, monkeypatch
):
    dataset_path = tmp_path / "heldout.csv"
    rows = [
        {
            "claim_id": "c1",
            "claim": "Claim one",
            "evidence": "Evidence one",
            "label": "SUPPORT",
        },
        {
            "claim_id": "c1",
            "claim": "Claim one",
            "evidence": "Evidence two",
            "label": "CONTRADICT",
        },
        {
            "claim_id": "c2",
            "claim": "Claim two",
            "evidence": "Evidence three",
            "label": "NEI",
        },
    ]
    with dataset_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    examples = fit_calibration.load_labeled_examples(dataset_path)
    assert len(examples) == 3

    calls = []
    logits_by_claim = {
        "claim one": [[0.1, 5.0, 0.0], [0.1, 5.0, 0.0]],
        "claim two": [[0.1, 5.0, 0.0]],
    }

    def fake_scorer(claim, evidences):
        calls.append((claim, list(evidences)))
        return logits_by_claim[claim.lower()], list(calibration.LABEL_ORDER)

    output_path = tmp_path / "calibration.json"
    result = fit_calibration.fit_calibration_from_examples(
        examples,
        dataset_path=dataset_path,
        scorer=fake_scorer,
        output_path=output_path,
        dry_run=False,
        created_utc="2026-01-02T00:00:00Z",
    )
    assert calls == [
        ("Claim one", ["Evidence one", "Evidence two"]),
        ("Claim two", ["Evidence three"]),
    ]
    assert output_path.is_file()
    assert result["output_path"] == str(output_path)
    artifact = calibration.load_calibration_artifact(output_path)
    expected_digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    assert artifact["fit"]["dataset"] == "heldout.csv"
    assert artifact["fit"]["dataset_sha256"] == expected_digest
    assert artifact["fit"]["heldout_confirmed"] is True
    assert artifact["fit"]["claim_count"] == 2
    assert artifact["fit"]["n_samples"] == 3
    assert artifact["fit"]["training_overlap_checked"] is False
    assert artifact["fit"]["created_utc"] == "2026-01-02T00:00:00Z"
    assert artifact["fit"]["metrics_before"]["n_samples"] == 3

    # Dry run does not write.
    dry_output = tmp_path / "dry.json"
    dry = fit_calibration.fit_calibration_from_examples(
        examples,
        scorer=fake_scorer,
        output_path=dry_output,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["output_path"] is None
    assert not dry_output.exists()

    # Claim overlap with training data is refused.
    training_path = tmp_path / "train.csv"
    with training_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["claim_id", "claim"])
        writer.writeheader()
        writer.writerow({"claim_id": "c1", "claim": "Claim one"})
    training_keys = fit_calibration.load_training_claim_keys(training_path)
    overlap_output = tmp_path / "overlap.json"
    with pytest.raises(ValueError, match="overlap"):
        fit_calibration.fit_calibration_from_examples(
            examples,
            scorer=fake_scorer,
            training_keys=training_keys,
            output_path=overlap_output,
        )
    assert not overlap_output.exists()

    # Scorer contract violations are rejected.
    with pytest.raises(ValueError, match="label order"):
        fit_calibration.fit_calibration_from_examples(
            examples,
            scorer=lambda claim, evidences: (
                [[0.1, 0.2, 0.3]] * len(evidences),
                ["SUPPORT", "CONTRADICT", "NEI"],
            ),
            dry_run=True,
        )
    with pytest.raises(ValueError, match="mismatched"):
        fit_calibration.fit_calibration_from_examples(
            examples,
            scorer=lambda claim, evidences: ([[0.1, 0.2, 0.3]], list(calibration.LABEL_ORDER)),
            dry_run=True,
        )


def test_cli_guardrails_dataset_validation_and_diagnose(
    tmp_path, monkeypatch, capsys
):
    dataset = tmp_path / "heldout.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "claim_id": "h1",
                        "claim": "Held out claim",
                        "evidence": "Held out passage",
                        "label": "SUPPORT",
                    }
                ),
                json.dumps(
                    {
                        "claim_id": "h2",
                        "claim": "Second held out claim",
                        "evidence": "Second passage",
                        "label": "NEI",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "artifact.json"

    # Without confirmation, fitting is refused before model loading.
    monkeypatch.setattr(
        fit_calibration,
        "_default_scorer",
        lambda *args: pytest.fail("scorer must not be called"),
    )
    code = fit_calibration.main(
        ["fit", "--dataset", str(dataset), "--output", str(output)]
    )
    assert code == 2
    assert "--confirm-held-out" in capsys.readouterr().err
    assert not output.exists()

    def fake_scorer(claim, evidences):
        return [[0.2, 4.0, 0.1]] * len(evidences), list(calibration.LABEL_ORDER)

    monkeypatch.setattr(fit_calibration, "_default_scorer", fake_scorer)
    code = fit_calibration.main(
        [
            "fit",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--dry-run",
            "--json",
            "--confirm-held-out",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["output_path"] is None
    assert payload["temperature"] > 0
    assert payload["fit"]["heldout_confirmed"] is True
    assert not output.exists()

    # Overlap with supplied training data is refused.
    training = tmp_path / "training.jsonl"
    training.write_text(
        json.dumps({"claim_id": "h1", "claim": "Held out claim"}),
        encoding="utf-8",
    )
    code = fit_calibration.main(
        [
            "fit",
            "--dataset",
            str(dataset),
            "--training-data",
            str(training),
            "--output",
            str(output),
            "--confirm-held-out",
        ]
    )
    assert code == 2
    assert "overlap" in capsys.readouterr().err
    assert not output.exists()

    # Invalid dataset rows fail cleanly.
    invalid = tmp_path / "bad.csv"
    invalid.write_text(
        "claim,evidence,label\nOnly claim,,SUPPORT\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="evidence"):
        fit_calibration.load_labeled_examples(invalid)
    missing_label = tmp_path / "bad_label.csv"
    missing_label.write_text(
        "claim,evidence,label\nClaim,Evidence,BOGUS\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown label"):
        fit_calibration.load_labeled_examples(missing_label)

    # Diagnostic report on a synthetic project root.
    project = tmp_path / "project"
    processed = project / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "train_processed.csv").write_text(
        "claim_id,claim,label\n1,Shared claim,SUPPORT\n2,Train only,NEI\n",
        encoding="utf-8",
    )
    (processed / "dev_processed.csv").write_text(
        "claim_id,claim,label\n3,Shared claim,CONTRADICT\n",
        encoding="utf-8",
    )
    (processed / "test_claims_processed.csv").write_text(
        "claim_id,claim\n4,Test claim\n", encoding="utf-8"
    )
    report = fit_calibration.build_diagnostic_report(project)
    assert report["processed_datasets"]["train_processed.csv"]["rows"] == 2
    assert report["processed_datasets"]["dev_processed.csv"]["unique_claim_ids"] == 1
    assert report["processed_datasets"]["test_claims_processed.csv"]["labeled_rows"] == 0
    assert report["overlap_audit"]["dev_train_claim_text_overlap"] == 1
    assert report["properly_heldout_dataset_available"] is False
    assert report["calibration_metrics"] is None
    assert report["reason"]

    code = fit_calibration.main(
        ["diagnose", "--json", "--project-root", str(project)]
    )
    assert code == 0
    output_report = json.loads(capsys.readouterr().out)
    assert output_report["properly_heldout_dataset_available"] is False


def test_verification_service_preserves_raw_and_passes_calibrated_fields():
    claim = "Excessive GLP2 promotes the growth of osteosarcoma cells."
    evidence = "Excessive GLP2 promotes osteosarcoma cell growth and proliferation."

    def predict_batch_with_calibration(claim_text, evidence_texts):
        assert claim_text == claim
        return [
            {
                "label": "SUPPORT",
                "confidence": 0.93,
                "probabilities": {
                    "SUPPORT": 0.93,
                    "CONTRADICT": 0.02,
                    "NEI": 0.05,
                },
                "calibrated_label": "SUPPORT",
                "calibrated_confidence": 0.81,
                "calibrated_probabilities": {
                    "SUPPORT": 0.81,
                    "CONTRADICT": 0.04,
                    "NEI": 0.15,
                },
                "calibration": {
                    "method": "temperature_scaling",
                    "temperature": 1.5,
                    "schema_version": 1,
                },
            }
        ]

    result = classify_evidence(
        claim,
        [{"doc_id": "D1", "chunk_id": "c1", "text": evidence}],
        predict_batch_fn=predict_batch_with_calibration,
    )
    item = result["items"][0]
    assert item["label"] == "SUPPORT"
    assert item["confidence"] == 0.93
    assert item["probabilities"]["SUPPORT"] == 0.93
    assert item["calibrated_confidence"] == 0.81
    assert item["calibrated_label"] == "SUPPORT"
    assert item["calibrated_probabilities"]["NEI"] == 0.15
    assert item["calibration"] == {
        "method": "temperature_scaling",
        "temperature": 1.5,
        "schema_version": 1,
    }
    assert result["supporting"][0]["calibrated_confidence"] == 0.81

    def predict_batch_without_calibration(claim_text, evidence_texts):
        return [
            {
                "label": "SUPPORT",
                "confidence": 0.93,
                "probabilities": {"SUPPORT": 0.93},
            }
        ]

    plain = classify_evidence(
        claim,
        [{"doc_id": "D1", "chunk_id": "c1", "text": evidence}],
        predict_batch_fn=predict_batch_without_calibration,
    )
    assert "calibrated_confidence" not in plain["items"][0]
    assert "calibrated_probabilities" not in plain["items"][0]
    assert "calibration" not in plain["items"][0]

    def predict_batch_bad_calibration(claim_text, evidence_texts):
        return [
            {
                "label": "SUPPORT",
                "confidence": 0.93,
                "calibrated_confidence": 1.5,
                "calibrated_probabilities": {"SUPPORT": 1.0},
            }
        ]

    with pytest.raises(ValueError, match="Calibrated confidence"):
        classify_evidence(
            claim,
            [{"doc_id": "D1", "chunk_id": "c1", "text": evidence}],
            predict_batch_fn=predict_batch_bad_calibration,
        )

    def predict_batch_bad_probability_label(claim_text, evidence_texts):
        return [
            {
                "label": "SUPPORT",
                "confidence": 0.93,
                "calibrated_confidence": 0.8,
                "calibrated_probabilities": {"NOINFO": 0.8},
            }
        ]

    with pytest.raises(ValueError, match="invalid label"):
        classify_evidence(
            claim,
            [{"doc_id": "D1", "chunk_id": "c1", "text": evidence}],
            predict_batch_fn=predict_batch_bad_probability_label,
        )


def test_claim_verification_ui_displays_raw_and_calibrated_confidence():
    from streamlit.testing.v1 import AppTest

    script = r'''
import streamlit as st
import app.ui.pages.claim_verification as page

page.render_topbar = lambda *args: None
page.render_breadcrumb = lambda *args: None
page.render_page_header = lambda *args: None
page.render_divider = lambda *args: None
page.render_section_header = lambda *args: None
page.get_calibration_status = lambda: {
    "enabled": True,
    "available": True,
    "reason": "active",
    "temperature": 1.5,
    "method": "temperature_scaling",
}
page.search_research_library = lambda claim, top_k: [
    {"doc_id": "D1", "chunk_id": "c1", "title": "Paper", "section": "Results", "text": "Support excerpt."}
]
page.classify_evidence = lambda claim, items: {
    "items": [{
        **items[0],
        "label": "SUPPORT",
        "confidence": 0.93,
        "probabilities": {"SUPPORT": 0.93},
        "calibrated_confidence": 0.81,
        "calibrated_probabilities": {"SUPPORT": 0.81},
        "calibration": {"method": "temperature_scaling", "temperature": 1.5},
    }],
    "supporting": [{
        **items[0],
        "label": "SUPPORT",
        "confidence": 0.93,
        "probabilities": {"SUPPORT": 0.93},
        "calibrated_confidence": 0.81,
        "calibrated_probabilities": {"SUPPORT": 0.81},
        "calibration": {"method": "temperature_scaling", "temperature": 1.5},
    }],
    "contradicting": [],
    "insufficient": [],
    "relevant_count": 1,
    "ambiguous_count": 0,
    "excluded": [],
}
page.render_claim_verification()
'''
    app = AppTest.from_string(script, default_timeout=20).run()
    app.text_area[0].set_value("A supported claim.").run()
    next(button for button in app.button if button.key == "claim_search_btn").click().run()
    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    captions = "\n".join(item.value for item in app.caption)
    assert "Raw softmax 93.0%" in rendered
    assert "Calibrated confidence 81.0%" in rendered
    assert "temperature scaling T=1.50" in rendered
    assert "not relevance or certainty" in rendered
    assert "Calibration active: temperature scaling" in captions

    unavailable_script = script.replace(
        '"available": True,\n    "reason": "active",\n    "temperature": 1.5,\n    "method": "temperature_scaling",',
        '"available": False,\n    "reason": "artifact_missing",\n    "temperature": None,\n    "method": None,',
    )
    unavailable = AppTest.from_string(
        unavailable_script, default_timeout=20
    ).run()
    assert not unavailable.exception
    unavailable_captions = "\n".join(
        item.value for item in unavailable.caption
    )
    assert "Calibration was requested but is unavailable" in unavailable_captions
    assert "artifact_missing" in unavailable_captions
