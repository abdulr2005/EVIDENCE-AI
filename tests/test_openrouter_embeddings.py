from types import SimpleNamespace
import sys

import pytest

from retrieval import embeddings
from retrieval.index_corpus import _load_checkpoint


class FakeClient:
    def __init__(self, response=None):
        self.response = response
        self.calls = []
        self.embeddings = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def response_for(vectors):
    return SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=vector)
        for i, vector in enumerate(vectors)
    ])


def test_client_initialization_uses_openrouter(monkeypatch):
    captured = {}
    monkeypatch.setattr(embeddings, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(OpenAI=lambda **kwargs: captured.update(kwargs) or "client"),
    )

    assert embeddings.initialize_embedding_client() == "client"
    assert captured == {
        "api_key": "test-key",
        "base_url": "https://openrouter.ai/api/v1",
    }


def test_document_embedding_request_and_dimensions():
    vectors = [[float(i)] * 768 for i in (1, 2)]
    client = FakeClient(response_for(vectors))

    result = embeddings.generate_embeddings(client, ["first chunk", "second chunk"])

    assert result == vectors
    assert client.calls == [{
        "model": "qwen/qwen3-embedding-8b",
        "input": ["first chunk", "second chunk"],
        "dimensions": 768,
    }]


def test_query_embedding_uses_qwen_instruction_format():
    client = FakeClient(response_for([[1.0] * 768]))
    query = "What evidence reports the outcome?"

    embeddings.generate_embeddings(client, [query], task_type="RETRIEVAL_QUERY")

    assert client.calls[0]["input"] == [
        "Instruct: Given a research question, retrieve relevant passages from academic papers that answer the question.\n"
        f"Query: {query}"
    ]


def test_response_order_uses_original_indices():
    vectors = [[1.0] * 768, [2.0] * 768]
    response = SimpleNamespace(data=[
        SimpleNamespace(index=1, embedding=vectors[1]),
        SimpleNamespace(index=0, embedding=vectors[0]),
    ])

    assert embeddings.generate_embeddings(FakeClient(response), ["one", "two"]) == vectors


def test_missing_api_key_raises_without_client_creation(monkeypatch):
    monkeypatch.setattr(embeddings, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OpenRouter API key"):
        embeddings.initialize_embedding_client()


def test_invalid_response_dimension_raises():
    client = FakeClient(response_for([[0.0] * 767]))

    with pytest.raises(RuntimeError, match="dimensions"):
        embeddings.generate_embeddings(client, "chunk")


def test_embedding_count_mismatch_raises():
    client = FakeClient(response_for([[0.0] * 768]))

    with pytest.raises(RuntimeError, match="count"):
        embeddings.generate_embeddings(client, ["first", "second"])


def test_non_finite_vector_raises():
    bad = [1.0] * 768
    bad[0] = float("nan")
    client = FakeClient(response_for([bad]))

    with pytest.raises(RuntimeError, match="non-finite"):
        embeddings.generate_embeddings(client, "chunk")


def test_checkpoint_records_embedding_provider_model_and_dimension(tmp_path):
    _, shards = _load_checkpoint(tmp_path / "checkpoints")

    assert shards == []
    metadata = (tmp_path / "checkpoints" / "embedding_metadata.json").read_text()
    assert '"provider": "openrouter"' in metadata
    assert '"model": "qwen/qwen3-embedding-8b"' in metadata
    assert '"dimension": 768' in metadata


def test_untagged_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "old-checkpoints"
    checkpoint.mkdir()
    (checkpoint / "batch_000000.json").write_text("[]")

    with pytest.raises(ValueError, match="no embedding metadata"):
        _load_checkpoint(checkpoint)
