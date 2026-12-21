"""Deterministic fusion and de-duplication of local and external sources.

Local library chunks are never merged with each other (separate passages are
separate evidence). External records are de-duplicated across providers and
against local records by DOI, provider identifiers, or normalized title.
When an external record matches a local record, the local record remains the
primary source and may gain missing bibliographic metadata. External full text
is never fabricated: external availability is capped at ``abstract``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u0600-\u06FF]+")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def normalize_doi_key(value: Any) -> Optional[str]:
    if not value:
        return None
    text = _DOI_PREFIX_RE.sub("", str(value).strip()).lower()
    text = text.strip().strip(".")
    return text or None


def normalize_title_key(value: Any) -> Optional[str]:
    if not value:
        return None
    text = _WHITESPACE_RE.sub(" ", str(value)).strip().lower()
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) < 12:
        return None
    return text


def _provider_ids(source: dict) -> dict[str, str]:
    ids = source.get("provider_ids")
    if not isinstance(ids, dict):
        return {}
    return {
        str(key).strip().lower(): str(value).strip()
        for key, value in ids.items()
        if str(key).strip() and str(value).strip()
    }


def source_identity_keys(source: dict) -> list[str]:
    """Return ordered de-duplication keys for a source record."""
    keys: list[str] = []
    doi_key = normalize_doi_key(source.get("doi"))
    if doi_key:
        keys.append(f"doi:{doi_key}")
    for name, value in sorted(_provider_ids(source).items()):
        keys.append(f"pid:{name}:{value.lower()}")
    title_key = normalize_title_key(source.get("title"))
    if title_key:
        keys.append(f"title:{title_key}")
    doc_id = str(source.get("doc_id") or "").strip().lower()
    if doc_id:
        keys.append(f"doc:{doc_id}")
    return keys


def _availability_rank(value: Any) -> int:
    return {"metadata_only": 0, "abstract": 1, "full_text": 2}.get(str(value or ""), 0)


def _external_availability(value: Any) -> str:
    # External providers never deliver verified full text through these adapters.
    rank = _availability_rank(value)
    return "abstract" if rank >= 1 else "metadata_only"


def _merge_provider_lists(first: Any, second: Any) -> list[str]:
    merged: list[str] = []
    for value in (first, second):
        if isinstance(value, str):
            values: Iterable[Any] = [value]
        elif isinstance(value, (list, tuple)):
            values = value
        else:
            values = []
        for item in values:
            text = str(item or "").strip()
            if text and text not in merged:
                merged.append(text)
    return merged


def _enrich_local_from_external(local: dict, external: dict) -> dict:
    enriched = dict(local)
    if not enriched.get("authors") and external.get("authors"):
        enriched["authors"] = list(external["authors"])
    if not enriched.get("venue") and external.get("venue"):
        enriched["venue"] = external["venue"]
    if not (enriched.get("publication_year") or enriched.get("year")):
        year = external.get("publication_year") or external.get("year")
        if year:
            enriched["publication_year"] = year
            enriched["year"] = year
    if not enriched.get("url") and external.get("url"):
        enriched["url"] = external["url"]
    existing_providers = _merge_provider_lists(
        enriched.get("providers"),
        [enriched.get("provider")] if enriched.get("provider") else [],
    )
    merged_providers = _merge_provider_lists(
        existing_providers,
        _merge_provider_lists(
            external.get("provider"),
            external.get("providers"),
        ),
    )
    enriched["providers"] = merged_providers
    merged_ids = dict(_provider_ids(enriched))
    merged_ids.update(_provider_ids(external))
    if merged_ids:
        enriched["provider_ids"] = merged_ids
    return enriched


def _fuse_external_group(group: list[dict]) -> dict:
    primary = dict(group[0])
    providers = _merge_provider_lists(primary.get("provider"), primary.get("providers"))
    provider_ids = dict(_provider_ids(primary))
    for other in group[1:]:
        providers = _merge_provider_lists(providers, _merge_provider_lists(other.get("provider"), other.get("providers")))
        provider_ids.update(_provider_ids(other))
        for field in ("title", "abstract", "excerpt", "venue", "url", "doi"):
            if not primary.get(field) and other.get(field):
                primary[field] = other[field]
        if not primary.get("authors") and other.get("authors"):
            primary["authors"] = list(other["authors"])
        if not (primary.get("year") or primary.get("publication_year")):
            year = other.get("year") or other.get("publication_year")
            if year:
                primary["year"] = year
                primary["publication_year"] = year
        if _availability_rank(other.get("availability")) > _availability_rank(primary.get("availability")):
            primary["availability"] = _external_availability(other.get("availability"))
    primary["availability"] = _external_availability(primary.get("availability"))
    primary["providers"] = providers
    primary["provider_ids"] = provider_ids
    if primary.get("origin") not in {"local_library", "uploaded_document", "external_provider"}:
        primary["origin"] = "external_provider"
    if primary.get("origin") == "external_provider":
        primary["source_origin"] = "external_provider"
    return primary


def fuse_sources(
    local_sources: Iterable[dict],
    external_sources: Iterable[dict],
    *,
    max_external: Optional[int] = None,
) -> list[dict]:
    """Fuse local evidence with de-duplicated external metadata records."""
    local_list = [dict(item) for item in (local_sources or []) if isinstance(item, dict)]
    external_list = [dict(item) for item in (external_sources or []) if isinstance(item, dict)]

    # Local records are preserved one-for-one. External metadata may enrich
    # missing bibliographic fields on a matching local record, never replace it.
    result: list[dict] = [dict(item) for item in local_list]
    local_enrichment: dict[int, dict] = {}
    external_groups: list[dict] = []
    external_group_keys: list[set[str]] = []

    for item in external_list:
        keys = source_identity_keys(item)
        # Find a local record matching any identifier.
        local_match = None
        for index, local in enumerate(result):
            local_item_keys = set(source_identity_keys(local))
            if keys and local_item_keys.intersection(keys):
                local_match = index
                break
        if local_match is not None:
            local_enrichment[local_match] = _enrich_local_from_external(
                local_enrichment.get(local_match, result[local_match]), item
            )
            continue
        # Find an external group matching any identifier.
        group_match = None
        for index, group_keys in enumerate(external_group_keys):
            if keys and group_keys.intersection(keys):
                group_match = index
                break
        if group_match is not None:
            external_groups[group_match].append(item)
            external_group_keys[group_match].update(keys)
        else:
            external_groups.append([item])
            external_group_keys.append(set(keys))

    for index, replacement in local_enrichment.items():
        result[index] = replacement

    fused_external = [_fuse_external_group(group) for group in external_groups]
    if max_external is not None:
        fused_external = fused_external[: max(0, int(max_external))]
    return result + fused_external


def external_sources_only(external_sources: Iterable[dict], *, max_results: Optional[int] = None) -> list[dict]:
    """De-duplicate external records across providers/queries."""
    return [item for item in fuse_sources([], external_sources, max_external=max_results) if item.get("origin") == "external_provider"]


__all__ = [
    "external_sources_only",
    "fuse_sources",
    "normalize_doi_key",
    "normalize_title_key",
    "rank_external_sources",
    "source_identity_keys",
]


def rank_external_sources(
    sources: list[dict], question: str
) -> list[dict]:
    """Rank external records by relevance to the question.

    Scoring combines keyword overlap between the question and the record's
    title/abstract/venue with an availability boost (full text > abstract >
    metadata-only) and a recency boost for recent publication years.
    Records are not filtered out -- only reordered -- so no provider result
    is silently dropped.
    """
    if not sources:
        return []
    query_terms = {
        term
        for term in re.findall(r"[a-z0-9\u0600-\u06FF]{3,}", str(question).lower())
        if len(term) >= 3
    }
    if not query_terms:
        return list(sources)

    availability_boost = {
        "full_text": 3.0,
        "abstract": 2.0,
        "metadata_only": 1.0,
    }

    def _score(item: dict) -> float:
        title = str(item.get("title") or "")
        text = str(item.get("excerpt") or item.get("abstract") or item.get("text") or "")
        venue = str(item.get("venue") or "")
        blob = " ".join([title, text, venue]).lower()
        blob_terms = set(re.findall(r"[a-z0-9\u0600-\u06FF]{3,}", blob))
        overlap = len(query_terms & blob_terms)
        overlap_score = overlap / max(len(query_terms), 1)
        availability = str(item.get("availability") or "metadata_only")
        avail_score = availability_boost.get(availability, 1.0) / 3.0
        year = item.get("publication_year") or item.get("year")
        try:
            year_int = int(year)
        except (TypeError, ValueError):
            year_int = 0
        recency_score = min(max((year_int - 2000) / 30.0, 0.0), 1.0) * 0.5
        return overlap_score * 2.0 + avail_score + recency_score

    return sorted(sources, key=_score, reverse=True)

