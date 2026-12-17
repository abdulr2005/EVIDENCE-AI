from app.services.relevance import assess_passage_relevance, extract_entities
from app.services.verification import classify_evidence


A20_CLAIM = "siRNA knockdown of A20 accelerates tumor progression in an in vivo murine xenograft model."
A20_RELEVANT = (
    "siRNA knockdown of A20 in mice accelerated tumor progression in an in vivo "
    "murine xenograft model."
)
A20_PARTIAL = "A20 plays a role in B cell survival and lupus."
GLP2_CLAIM = "Excessive GLP2 promotes the growth of osteosarcoma cells."
GLP2_RELEVANT = "Excessive GLP2 promotes osteosarcoma cell growth and proliferation."
GLP2_UNRELATED = (
    "The autoantigen microarray measured anti-apoptotic proteins in lupus B cells."
)


def test_classification_batches_all_relevant_passages_and_preserves_source_metadata():
    hits = [
        {
            "doc_id": "D1", "chunk_id": "c1", "title": "Paper 1", "section": "Results",
            "text": GLP2_RELEVANT, "similarity_score": 0.81,
        },
        {
            "doc_id": "D2", "chunk_id": "c2", "title": "Paper 2", "section": "Discussion",
            "text": "GLP2 treatment did not promote growth of osteosarcoma cells.",
            "similarity_score": 0.79,
        },
        {
            "doc_id": "D2", "chunk_id": "c3", "title": "Paper 2", "section": "Abstract",
            "text": "GLP2 is discussed in relation to osteosarcoma cells in this paper.",
            "similarity_score": 0.72,
        },
    ]
    calls = []

    def predict_batch(claim, evidence):
        calls.append((claim, evidence))
        return [
            {"label": "SUPPORT", "confidence": 0.91, "probabilities": {"SUPPORT": 0.91}},
            {"label": "CONTRADICT", "confidence": 0.82, "probabilities": {"CONTRADICT": 0.82}},
            {"label": "NEI", "confidence": 0.75, "probabilities": {"NEI": 0.75}},
        ]

    result = classify_evidence(GLP2_CLAIM, hits, predict_batch_fn=predict_batch)

    assert calls == [(GLP2_CLAIM, [item["text"] for item in hits])]
    assert [item["label"] for item in result["items"]] == ["SUPPORT", "CONTRADICT", "NEI"]
    assert [item["relevance_status"] for item in result["items"]] == ["relevant"] * 3
    assert result["supporting"][0]["chunk_id"] == "c1"
    assert result["contradicting"][0]["doc_id"] == "D2"
    assert result["insufficient"][0]["section"] == "Abstract"
    assert result["model_evaluated_count"] == 3
    assert result["no_relevant_evidence"] is False


def test_entity_extraction_is_general_and_not_paper_specific():
    entities = extract_entities("siRNA knockdown of A20 and GLP2 in TP53 mutant cells")
    assert {"sirna", "a20", "glp2", "tp53"}.issubset(entities)


def test_a20_claim_excludes_unrelated_glp2_passage_before_deberta():
    calls = []

    def predict_batch(*args):
        calls.append(args)
        raise AssertionError("unrelated passages must not reach DeBERTa")

    result = classify_evidence(
        A20_CLAIM,
        [{"doc_id": "G1", "chunk_id": "g1", "title": "GLP2 paper", "text": GLP2_RELEVANT}],
        predict_batch_fn=predict_batch,
    )

    assert calls == []
    assert result["items"] == []
    assert result["supporting"] == []
    assert result["contradicting"] == []
    assert result["insufficient"] == []
    assert result["excluded"][0]["chunk_id"] == "g1"
    assert result["excluded"][0]["relevance_status"] == "irrelevant"
    assert result["excluded_irrelevant_count"] == 1
    assert result["no_relevant_evidence"] is True
    assert "Insufficient evidence" in result["insufficient_message"]


def test_a20_claim_with_relevant_a20_passage_is_classified():
    calls = []

    def predict_batch(claim, evidence):
        calls.append((claim, evidence))
        return [{"label": "SUPPORT", "confidence": 0.88, "probabilities": {"SUPPORT": 0.88}}]

    result = classify_evidence(
        A20_CLAIM,
        [{"doc_id": "A1", "chunk_id": "a1", "title": "A20 paper", "text": A20_RELEVANT}],
        predict_batch_fn=predict_batch,
    )

    assert calls == [(A20_CLAIM, [A20_RELEVANT])]
    assert [item["label"] for item in result["items"]] == ["SUPPORT"]
    assert result["items"][0]["doc_id"] == "A1"
    assert result["items"][0]["relevance_status"] == "relevant"


def test_glp2_claim_with_relevant_glp2_passage_is_classified():
    def predict_batch(claim, evidence):
        assert claim == GLP2_CLAIM
        assert evidence == [GLP2_RELEVANT]
        return [{"label": "SUPPORT", "confidence": 0.9, "probabilities": {"SUPPORT": 0.9}}]

    result = classify_evidence(
        GLP2_CLAIM,
        [{"doc_id": "G1", "chunk_id": "g1", "title": "GLP2 paper", "text": GLP2_RELEVANT}],
        predict_batch_fn=predict_batch,
    )

    assert result["supporting"][0]["doc_id"] == "G1"
    assert result["no_relevant_evidence"] is False


def test_same_broad_topic_different_biological_entities_is_excluded():
    claim = "TP53 knockdown reduces breast cancer cell proliferation."
    passage = "KRAS knockdown reduces lung cancer cell proliferation in patient samples."
    assessment = assess_passage_relevance(claim, passage, similarity_score=0.9)
    assert assessment["relevance_status"] == "irrelevant"
    assert "different named entities" in assessment["relevance_reason"]

    calls = []
    result = classify_evidence(
        claim,
        [{"doc_id": "K1", "chunk_id": "k1", "text": passage, "similarity_score": 0.9}],
        predict_batch_fn=lambda *args: calls.append(args) or [],
    )
    assert calls == []
    assert result["items"] == []
    assert result["excluded_irrelevant_count"] == 1


def test_ambiguous_a20_passage_is_marked_needs_review_without_model_confidence():
    calls = []

    def predict_batch(*args):
        calls.append(args)
        raise AssertionError("ambiguous passages must not be sent to DeBERTa")

    result = classify_evidence(
        A20_CLAIM,
        [{"doc_id": "A1", "chunk_id": "a1", "title": "A20 paper", "text": A20_PARTIAL}],
        predict_batch_fn=predict_batch,
    )

    assert calls == []
    assert result["model_evaluated_count"] == 0
    assert result["ambiguous_count"] == 1
    assert result["needs_review_count"] == 1
    assert result["no_relevant_evidence"] is True
    gated = result["insufficient"][0]
    assert gated["label"] == "NEI"
    assert gated["verification_status"] == "needs_review"
    assert gated["label_source"] == "relevance_gate"
    assert gated["needs_review"] is True
    assert gated["confidence"] is None
    assert result["supporting"] == []
    assert result["contradicting"] == []
    assert "Insufficient evidence" in result["insufficient_message"]


def test_mixed_relevant_and_irrelevant_only_classifies_relevant_passages():
    hits = [
        {"doc_id": "A1", "chunk_id": "a1", "title": "A20 paper", "text": A20_RELEVANT},
        {"doc_id": "G1", "chunk_id": "g1", "title": "GLP2 paper", "text": GLP2_RELEVANT},
    ]
    calls = []

    def predict_batch(claim, evidence):
        calls.append((claim, evidence))
        assert evidence == [A20_RELEVANT]
        return [{"label": "NEI", "confidence": 0.6, "probabilities": {"NEI": 0.6}}]

    result = classify_evidence(A20_CLAIM, hits, predict_batch_fn=predict_batch)

    assert calls == [(A20_CLAIM, [A20_RELEVANT])]
    assert len(result["items"]) == 1
    assert result["items"][0]["doc_id"] == "A1"
    assert result["excluded"][0]["doc_id"] == "G1"
    assert result["excluded"][0]["label"] is None
    assert result["supporting"] == []
    assert result["contradicting"] == []
    assert result["excluded_irrelevant_count"] == 1


def test_no_relevant_passages_returns_explicit_insufficient_evidence_without_calling_model():
    def unexpected(*_args):
        raise AssertionError("must abstain before model inference")

    result = classify_evidence(GLP2_CLAIM, [], predict_batch_fn=unexpected)
    assert result["items"] == []
    assert result["no_relevant_evidence"] is True
    assert result["insufficient_message"]
    assert "Insufficient evidence" in result["insufficient_message"]
    assert result["model_evaluated_count"] == 0
    assert result["excluded"] == []
    assert result["relevance_assessments"] == []


def test_invalid_verifier_response_is_rejected():
    hit = [{"doc_id": "D1", "text": GLP2_RELEVANT}]
    try:
        classify_evidence(
            GLP2_CLAIM,
            hit,
            predict_batch_fn=lambda *_args: [{"label": "NOINFO", "confidence": 0.8}],
        )
    except ValueError as exc:
        assert "invalid label" in str(exc)
    else:
        raise AssertionError("unknown model labels must fail instead of being displayed")
