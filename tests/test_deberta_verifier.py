from types import SimpleNamespace

import pytest
import torch

from ml import deberta_verifier as verifier


ID2LABEL = {0: "CONTRADICT", 1: "SUPPORT", 2: "NOINFO"}


class FakeModel:
    def __init__(self, logits=None):
        self.config = SimpleNamespace(id2label={str(k): v for k, v in ID2LABEL.items()})
        self.logits = logits if logits is not None else torch.tensor([[0.1, 3.0, 0.2]])
        self.to_calls = []
        self.eval_calls = 0

    def to(self, device):
        self.to_calls.append(device)
        return self

    def eval(self):
        self.eval_calls += 1
        return self

    def __call__(self, **_inputs):
        return SimpleNamespace(logits=self.logits)


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {"input_ids": torch.ones((len(args[0]), 4), dtype=torch.long)}


def test_local_checkpoint_loads_once_and_never_uses_hub(tmp_path, monkeypatch):
    model_dir = tmp_path / "scifact_deberta"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"local-test-weights")
    tokenizer = FakeTokenizer()
    model = FakeModel()
    calls = {"tokenizer": 0, "model": 0}

    def load_tokenizer(path, **kwargs):
        calls["tokenizer"] += 1
        assert path == str(model_dir)
        assert kwargs["local_files_only"] is True
        return tokenizer

    def load_model(path, **kwargs):
        calls["model"] += 1
        assert path == str(model_dir)
        assert kwargs["local_files_only"] is True
        return model

    monkeypatch.setattr(verifier, "MODEL_DIR", model_dir)
    monkeypatch.setattr(verifier, "AutoTokenizer", SimpleNamespace(from_pretrained=load_tokenizer))
    monkeypatch.setattr(
        verifier,
        "AutoModelForSequenceClassification",
        SimpleNamespace(from_pretrained=load_model),
    )
    verifier.load_verifier.cache_clear()
    try:
        first = verifier.load_verifier()
        second = verifier.load_verifier()
        assert first is second
        assert calls == {"tokenizer": 1, "model": 1}
        assert model.eval_calls == 1
    finally:
        verifier.load_verifier.cache_clear()


def test_batch_prediction_uses_evidence_as_premise_and_maps_noinfo(monkeypatch):
    tokenizer = FakeTokenizer()
    logits = torch.tensor([
        [0.1, 3.0, 0.2],
        [0.1, 0.2, 4.0],
    ])
    monkeypatch.setattr(
        verifier,
        "load_verifier",
        lambda: (FakeModel(logits), tokenizer, torch.device("cpu"), ID2LABEL),
    )

    results = verifier.predict_batch("The claim", ["Evidence one", "Evidence two"])

    args, kwargs = tokenizer.calls[0]
    assert args == (["Evidence one", "Evidence two"], ["The claim", "The claim"])
    assert kwargs["max_length"] == 256
    assert kwargs["truncation"] == "only_first"
    assert kwargs["padding"] is True
    assert [result["label"] for result in results] == ["SUPPORT", "NEI"]
    assert set(results[1]["probabilities"]) == {"SUPPORT", "CONTRADICT", "NEI"}
    assert results[0]["confidence"] > 0.8


@pytest.mark.parametrize(
    ("claim", "evidences", "message"),
    [
        ("", ["Evidence"], "Claim"),
        ("Claim", ["  "], "Evidence"),
        ("Claim", "Evidence", "Evidence must be a list"),
    ],
)
def test_invalid_inputs_fail_before_loading_model(monkeypatch, claim, evidences, message):
    monkeypatch.setattr(verifier, "load_verifier", lambda: pytest.fail("model should not load"))
    with pytest.raises(ValueError, match=message):
        verifier.predict_batch(claim, evidences)


def test_predict_fn_preserves_single_passage_contract(monkeypatch):
    expected = {"label": "CONTRADICT", "confidence": 0.91, "probabilities": {}}
    monkeypatch.setattr(verifier, "predict_batch", lambda claim, texts: [expected])
    assert verifier.predict_fn("Claim", "Evidence") == expected

