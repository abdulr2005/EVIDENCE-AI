import json
from collections.abc import Mapping
from pathlib import Path
from zipfile import ZipFile


def normalize_body_text(body_items):

    units = []

    for item in body_items:

        sentence = item.get("sentence", "").strip()

        if not sentence:
            continue

        parents = item.get("parents", [])

        parent_titles = [
            parent.get("title")
            for parent in parents
            if parent.get("title")
        ]

        section = (
            parent_titles[-1]
            if parent_titles
            else item.get("title", "Uncategorized")
        )

        unit = {
            "sentence": sentence,
            "section": section,
            "section_title": item.get("title"),
            "parent_sections": parent_titles,
            "start_offset": item.get("startOffset"),
            "end_offset": item.get("endOffset"),
            "reference_offsets": item.get("refoffsets", {})
        }

        units.append(unit)

    return units


def normalize_references(bib_entries):

    references = []

    if not isinstance(bib_entries, Mapping):
        return references

    for ref_id, reference in bib_entries.items():

        item = {"ref_id": ref_id}
        if isinstance(reference, Mapping):
            item.update(reference)
            item["ref_id"] = ref_id

        references.append(item)

    return references


def load_article_from_zip(archive_path, doc_id):

    archive_path = Path(archive_path)

    if not archive_path.exists():
        raise FileNotFoundError("Dataset archive not found.")

    article_path = f"json/{doc_id}.json"

    with ZipFile(archive_path, "r") as archive:

        try:
            with archive.open(article_path) as file:
                paper = json.load(file)

        except KeyError:
            raise FileNotFoundError(
                f"Article not found: {doc_id}"
            )

    metadata = paper.get("metadata", {})

    abstract = paper.get("abstract", "")

    if isinstance(abstract, list):
        abstract = " ".join(
            item.get("sentence", "")
            if isinstance(item, dict)
            else str(item)
            for item in abstract
        )

    article = {
        "doc_id": str(paper.get("docId", doc_id)),
        "title": metadata.get("title", ""),
        "publication_year": metadata.get("pub_year"),
        "authors": metadata.get("authors", []),
        "subject_areas": metadata.get("subjareas", []),
        "asjc_codes": metadata.get("asjc", []),
        "keywords": metadata.get("keywords", []),
        "doi": metadata.get("doi"),
        "abstract": abstract,
        "body_text": normalize_body_text(
            paper.get("body_text", [])
        ),
        "references": normalize_references(
            paper.get("bib_entries", {})
        )
    }

    return article
