"""Regression tests for retrieval relevance: overlapping terminology alone
must not admit weakly related sources when stronger topical matches exist.

Motivating case from manual QA: a question about Transformer self-attention
retrieved a Spatial Transformer source that only shared the generic word
"transformer".
"""

from retrieval.retriever import (
    select_diverse_chunks,
    summarize_passage_group,
    summarize_retrieval_sources,
)


def candidate(chunk_id, doc_id, text, score, title="", section="Results"):
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "title": title,
        "section": section,
        "text": text,
        "similarity_score": score,
    }


def test_spatial_transformer_is_not_admitted_for_self_attention_question():
    query = "How does transformer self-attention work?"
    candidates = [
        candidate(
            "c1",
            "D1",
            "The transformer self-attention mechanism computes pairwise attention "
            "weights over sequence positions.",
            0.82,
            title="Attention is all you need",
        ),
        candidate(
            "c2",
            "D2",
            "Spatial transformer networks warp feature maps with differentiable "
            "grid sampling for image classification.",
            0.67,  # within the old 0.22 score gap, but topically unrelated
            title="Spatial transformer networks",
        ),
        candidate(
            "c3",
            "D1",
            "Multi-head self-attention projects queries and keys into subspaces.",
            0.72,
            title="Attention is all you need",
        ),
    ]
    selected = select_diverse_chunks(candidates, 3, query=query)
    ids = [item["chunk_id"] for item in selected]
    assert "c1" in ids
    assert "c3" in ids  # genuinely on-topic second passage survives
    assert "c2" not in ids


def test_close_semantic_match_without_lexical_overlap_is_retained():
    query = "self-attention in transformer architectures"
    candidates = [
        candidate("c1", "D1", "Attention layers compute token interactions.", 0.81),
        # No literal query terms, but nearly identical score: the best semantic
        # match is not thrown away just for phrasing differences.
        candidate("c2", "D2", "Query-key-value projections mix context.", 0.78),
    ]
    selected = select_diverse_chunks(candidates, 2, query=query)
    assert [item["chunk_id"] for item in selected] == ["c1", "c2"]


def test_query_gating_never_drops_the_top_match():
    query = "graph neural networks for molecular property prediction"
    candidates = [
        candidate("c1", "D1", "A semantically close but lexically different study.", 0.9),
        candidate("c2", "D2", "Molecular graph neural network prediction benchmarks.", 0.5),
    ]
    selected = select_diverse_chunks(candidates, 2, query=query)
    assert selected[0]["chunk_id"] == "c1"


def test_without_query_the_existing_threshold_behavior_is_unchanged():
    candidates = [
        candidate("c1", "D1", "Top passage text.", 0.9),
        candidate("c2", "D2", "Within old floor.", 0.7),
    ]
    assert len(select_diverse_chunks(candidates, 2)) == 2
    far = [
        candidate("c1", "D1", "Top passage text.", 0.9),
        candidate("c2", "D2", "Far below floor.", 0.5),
    ]
    assert [item["chunk_id"] for item in select_diverse_chunks(far, 2)] == ["c1"]


def test_single_term_query_does_not_over_filter():
    query = "photosynthesis"
    candidates = [
        candidate("c1", "D1", "Photosynthesis in plants.", 0.9),
        # Above the pre-existing relative floor; single-term queries must not
        # apply additional topic gating on top of it.
        candidate("c2", "D2", "Another photosynthesis passage.", 0.70),
    ]
    selected = select_diverse_chunks(candidates, 2, query=query)
    assert {item["chunk_id"] for item in selected} == {"c1", "c2"}


def test_group_summaries_phrase_passages_versus_papers():
    passages = [
        candidate("c1", "D1", "one", 0.9),
        candidate("c2", "D1", "two", 0.9),
        candidate("c3", "D2", "three", 0.9),
        candidate("c4", "D2", "four", 0.9),
        candidate("c5", "D2", "five", 0.9),
        candidate("c6", "D3", "six", 0.9),
    ]
    summary = summarize_passage_group(passages, label="supporting")
    assert summary["passage_count"] == 6
    assert summary["paper_count"] == 3
    assert summary["message"] == "6 supporting passages from 3 papers"

    single = summarize_passage_group(passages[:2], label="insufficient-evidence")
    assert single["message"] == "2 insufficient-evidence passages from 1 paper"

    empty = summarize_passage_group([], label="supporting")
    assert empty["message"] is None
    assert empty["passage_count"] == 0


def test_grouping_prefers_doc_id_then_doi():
    with_doi = candidate("c1", "", "text", 0.5)
    with_doi["doc_id"] = ""
    with_doi["doi"] = "10.1000/x"
    with_doc = candidate("c2", "D9", "text", 0.5)
    summary = summarize_passage_group([with_doi, with_doc], label="supporting")
    assert summary["paper_count"] == 2
    assert set(summary["documents"]) == {"doi:10.1000/x", "D9"}


def test_source_summary_still_reports_single_document_transparency():
    items = [candidate("c1", "D1", "one", 0.9), candidate("c2", "D1", "two", 0.9)]
    message = summarize_retrieval_sources(items)["message"]
    assert "not independent studies" in message
