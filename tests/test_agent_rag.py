from types import SimpleNamespace

from agent import nodes
from agent.graph import build_graph


class FakeLLM:
    def __init__(self, content="Grounded summary [DOC-1]."):
        self.calls = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


def _graph(*, monkeypatch, hits, predict_fn=None, llm=None):
    monkeypatch.setattr(nodes, "search_chunks", lambda **_kwargs: hits)
    return build_graph(
        embedding_client=object(),
        index=object(),
        chunks=hits,
        predict_fn=predict_fn,
        llm_client=llm or FakeLLM(),
        model="test-model",
    )


def test_research_graph_retrieves_summarizes_and_attributes_sources(monkeypatch):
    hits = [{
        "doc_id": "DOC-1",
        "chunk_id": "DOC-1_results_001",
        "title": "Paper on treatment response",
        "section": "Results",
        "page_number": 4,
        "text": "The intervention improved the measured outcome.",
    }]
    llm = FakeLLM()
    graph = _graph(monkeypatch=monkeypatch, hits=hits, llm=llm)

    result = graph.invoke({"research_question": "What did the paper find?"})

    assert result["final_report"] == "Grounded summary [DOC-1]."
    assert result["sources"][0]["doc_id"] == "DOC-1"
    assert result["sources"][0]["chunk_id"] == "DOC-1_results_001"
    assert result["sources"][0]["page_number"] == 4
    assert "Classification: not run" in llm.calls[0]["messages"][1]["content"]


def test_verifier_is_called_only_for_explicit_verification_intent(monkeypatch):
    hits = [{
        "doc_id": "DOC-1",
        "title": "Paper",
        "text": "A20 knockdown accelerated tumor growth in the murine xenograft model.",
    }]
    calls = []

    def predict(claim, evidence):
        calls.append((claim, evidence))
        return {"label": "SUPPORT", "confidence": 0.8}

    graph = _graph(monkeypatch=monkeypatch, hits=hits, predict_fn=predict)
    graph.invoke({
        "research_question": "Does this support the claim?",
        "claim": "A20 knockdown accelerates tumor growth in mice.",
        "intent": "research",
    })
    assert calls == []
    graph.invoke({
        "research_question": "Does this support the claim?",
        "claim": "A20 knockdown accelerates tumor growth in mice.",
        "intent": "claim_verification",
    })
    assert calls == [(
        "A20 knockdown accelerates tumor growth in mice.",
        "A20 knockdown accelerated tumor growth in the murine xenograft model.",
    )]


def test_empty_retrieval_abstains_without_calling_llm(monkeypatch):
    llm = FakeLLM()
    graph = _graph(monkeypatch=monkeypatch, hits=[], llm=llm)

    result = graph.invoke({"research_question": "Question?"})

    assert "could not retrieve relevant evidence" in result["final_report"]
    assert result["sources"] == []
    assert llm.calls == []


def test_retrieval_failure_is_reported_without_answer_generation(monkeypatch):
    llm = FakeLLM()

    def fail(**_kwargs):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(nodes, "search_chunks", fail)
    graph = build_graph(
        embedding_client=object(), index=object(), chunks=[], llm_client=llm,
        model="test-model",
    )
    result = graph.invoke({"research_question": "Question?"})

    assert "index unavailable" in result["final_report"]
    assert llm.calls == []


def test_claim_verification_without_ml_adapter_does_not_fabricate_labels(monkeypatch):
    hits = [{"doc_id": "DOC-1", "title": "Paper", "text": "Evidence."}]
    llm = FakeLLM()
    graph = _graph(monkeypatch=monkeypatch, hits=hits, llm=llm)

    graph.invoke({"research_question": "Claim?", "claim": "Claim", "intent": "claim_verification"})

    assert "Classification: not run" in llm.calls[0]["messages"][1]["content"]


def test_runtime_connects_local_single_and_batch_verifier_adapters(monkeypatch, tmp_path):
    from agent import runtime
    from ml import deberta_verifier

    single = lambda claim, evidence: {"label": "NEI", "confidence": 0.5}
    batch = lambda claim, evidence: [single(claim, item) for item in evidence]
    monkeypatch.setattr(deberta_verifier, "predict_fn", single)
    monkeypatch.setattr(deberta_verifier, "predict_batch", batch)
    monkeypatch.setattr(runtime, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(runtime, "initialize_embedding_client", lambda: object())
    monkeypatch.setattr(runtime, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(runtime, "load_vector_store", lambda _path: (object(), []))
    captured = {}
    monkeypatch.setattr(runtime, "build_graph", lambda **kwargs: captured.update(kwargs) or "graph")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")
    monkeypatch.setenv("FAISS_INDEX_PATH", str(tmp_path / "index"))

    assert runtime.create_agent() == "graph"
    assert captured["predict_fn"] is single
    assert captured["predict_batch_fn"] is batch

