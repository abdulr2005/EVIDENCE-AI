import json
import zipfile

from ingestion.article_loader import load_article_from_zip, normalize_references


def test_normalize_references_preserves_valid_entry_fields():
    refs = normalize_references({"bb0001": {"title": "A paper", "year": 2020}})

    assert refs == [{"ref_id": "bb0001", "title": "A paper", "year": 2020}]


def test_normalize_references_preserves_id_for_null_entry():
    refs = normalize_references({"bb0002": None})

    assert refs == [{"ref_id": "bb0002"}]


def test_load_article_keeps_valid_and_null_references(tmp_path):
    archive_path = tmp_path / "articles.zip"
    article_data = {
        "docId": "DOC1",
        "metadata": {"title": "Example"},
        "bib_entries": {
            "bb0001": {"title": "A paper", "year": 2020},
            "bb0002": None,
        },
    }
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("json/DOC1.json", json.dumps(article_data))

    article = load_article_from_zip(archive_path, "DOC1")

    assert article["references"] == [
        {"ref_id": "bb0001", "title": "A paper", "year": 2020},
        {"ref_id": "bb0002"},
    ]
