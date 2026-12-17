import zipfile
import json

import pytest
pytest.importorskip("faiss")

from retrieval import index_corpus
from ingestion import chunker
from retrieval import embeddings


class DummyTokenizer:
    is_fast = True


def test_corpus_index_batches_and_resumes(tmp_path, monkeypatch):
    archive = tmp_path / "articles.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for doc_id in ("A1", "A2"):
            zf.writestr(
                f"json/{doc_id}.json",
                json.dumps({"docId": doc_id, "metadata": {"title": doc_id}}),
            )

    monkeypatch.setattr(index_corpus, "load_article_from_zip", lambda _p, did: {
        "doc_id": did, "title": did, "body_text": [], "abstract": "text"
    })
    monkeypatch.setattr(chunker, "group_by_section", lambda article: {})
    monkeypatch.setattr(chunker, "create_chunks", lambda article, *_args: [{
        "chunk_id": article["doc_id"] + "_chunk", "doc_id": article["doc_id"],
        "title": article["title"], "text": article["doc_id"]
    }])
    calls = []

    def fake_embeddings(_client, texts, task_type):
        calls.append(list(texts))
        return [[1.0, 0.0] if text == "A1" else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(embeddings, "generate_embeddings", fake_embeddings)
    out = tmp_path / "store"
    checkpoint = tmp_path / "checkpoint"
    index, chunks = index_corpus.build_corpus_index(
        archive, out, article_limit=2, batch_size=1, client=object(),
        tokenizer=DummyTokenizer(), checkpoint_dir=checkpoint,
        retry_sleep=lambda _delay: None,
    )
    assert index.ntotal == 2
    assert {chunk["doc_id"] for chunk in chunks} == {"A1", "A2"}
    assert len(calls) == 2
    index_corpus.build_corpus_index(
        archive, out, article_limit=2, batch_size=1, client=object(),
        tokenizer=DummyTokenizer(), checkpoint_dir=checkpoint,
        retry_sleep=lambda _delay: None,
    )
    assert len(calls) == 2
    assert (out / "index.faiss").exists()
