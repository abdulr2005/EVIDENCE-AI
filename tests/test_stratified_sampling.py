from collections import Counter

import pytest

from retrieval.index_corpus import (
    _load_checkpoint,
    save_sample_manifest,
    stratified_sample,
)


def sample_records():
    records = []
    for area in ("BIOC", "COMP", "MEDI", "SOCI"):
        for number in range(30):
            records.append({
                "doc_id": f"{area}-{number}",
                "title": f"Paper {area}-{number}",
                "publication_year": 2020,
                "subject_areas": [area],
            })
    records.extend([
        {"doc_id": f"MULTI-{i}", "title": f"Multi paper {i}",
         "publication_year": 2021, "subject_areas": ["BIOC", "MEDI"]}
        for i in range(12)
    ])
    return records


def test_stratified_selection_is_deterministic():
    records = sample_records()

    first = stratified_sample(records, 50, seed=27)
    second = stratified_sample(records, 50, seed=27)

    assert [item["doc_id"] for item in first] == [item["doc_id"] for item in second]


def test_stratified_selection_distributes_across_subject_areas():
    selected = stratified_sample(sample_records(), 60, seed=42)
    distribution = Counter(
        area for record in selected for area in record["subject_areas"]
    )

    assert set(distribution) == {"BIOC", "COMP", "MEDI", "SOCI"}
    assert max(distribution.values()) - min(distribution.values()) <= 2


def test_multiarea_articles_are_selected_only_once():
    selected = stratified_sample(sample_records(), 60, seed=42)
    doc_ids = [record["doc_id"] for record in selected]

    assert len(doc_ids) == len(set(doc_ids)) == 60


def test_manifest_contains_required_article_metadata(tmp_path):
    selected = stratified_sample(sample_records(), 3, seed=42)

    manifest_path = save_sample_manifest(selected, tmp_path, seed=42)
    import json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["article_count"] == 3
    assert manifest["seed"] == 42
    assert set(manifest["articles"][0]) == {
        "doc_id", "title", "publication_year", "subject_areas"
    }


def test_checkpoint_rejects_different_sample(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    _load_checkpoint(checkpoint, ["A", "B"])

    with pytest.raises(ValueError, match="different provider, model, or dimension"):
        _load_checkpoint(checkpoint, ["A", "C"])
