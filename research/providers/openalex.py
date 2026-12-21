"""OpenAlex works adapter (metadata and abstracts only)."""

from __future__ import annotations

import re
from typing import Any, Optional

from research.providers.base import (
    MAX_ABSTRACT_CHARS,
    ScholarlyProvider,
    build_external_source,
    clean_text,
    normalize_doi,
    safe_http_url,
)

_OPENALEX_ID_RE = re.compile(r"([A-Za-z]\d+)\s*$")
_PMID_URL_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", re.IGNORECASE)
_PMCID_URL_RE = re.compile(r"(PMC\d+)", re.IGNORECASE)
_SELECT_FIELDS = (
    "id,ids,doi,title,display_name,publication_year,authorships,"
    "primary_location,abstract_inverted_index,type"
)


def _strip_id(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    text = clean_text(value, max_chars=240)
    match = _OPENALEX_ID_RE.search(text)
    if match:
        return match.group(1)
    return text.rsplit("/", 1)[-1] or None


def reconstruct_abstract(inverted_index: Any) -> str:
    """Rebuild plain abstract text from OpenAlex's inverted index."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, (list, tuple)):
            continue
        cleaned_word = clean_text(word, max_chars=120)
        if not cleaned_word:
            continue
        for position in positions:
            try:
                index = int(position)
            except (TypeError, ValueError):
                continue
            if 0 <= index <= 10000:
                positioned.append((index, cleaned_word))
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    text = " ".join(word for _, word in positioned)
    text = clean_text(text, max_chars=MAX_ABSTRACT_CHARS)
    return text


class OpenAlexProvider(ScholarlyProvider):
    name = "openalex"
    display_name = "OpenAlex"
    base_url = "https://api.openalex.org/works"

    def build_params(
        self,
        query: str,
        *,
        limit: int,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> dict:
        params: dict[str, Any] = {
            "search": query,
            "per-page": limit,
            "select": _SELECT_FIELDS,
        }
        filters: list[str] = []
        if year_from:
            filters.append(f"from_publication_date:{year_from}-01-01")
        if year_to:
            filters.append(f"to_publication_date:{year_to}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        if self.config.mailto:
            params["mailto"] = self.config.mailto
        return params

    def parse_response(self, payload: Any, *, query: str, limit: int) -> list[dict]:
        if not isinstance(payload, dict):
            return []
        results = payload.get("results")
        if not isinstance(results, list):
            return []
        sources: list[dict] = []
        for rank, work in enumerate(results[:limit]):
            if not isinstance(work, dict):
                continue
            ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
            provider_ids: dict[str, str] = {}
            openalex_id = _strip_id(work.get("id") or ids.get("openalex"))
            if openalex_id:
                provider_ids["openalex"] = openalex_id
            doi = normalize_doi(work.get("doi") or ids.get("doi"))
            if doi:
                provider_ids["doi"] = doi
            pmid_match = _PMID_URL_RE.search(str(ids.get("pmid") or ""))
            if pmid_match:
                provider_ids["pmid"] = pmid_match.group(1)
            pmcid_match = _PMCID_URL_RE.search(str(ids.get("pmcid") or ""))
            if pmcid_match:
                provider_ids["pmcid"] = pmcid_match.group(1).upper()

            authors = []
            for authorship in work.get("authorships") or []:
                if not isinstance(authorship, dict):
                    continue
                author = authorship.get("author")
                if isinstance(author, dict) and author.get("display_name"):
                    authors.append(author["display_name"])

            venue = None
            url = None
            primary_location = work.get("primary_location")
            if isinstance(primary_location, dict):
                source = primary_location.get("source")
                if isinstance(source, dict):
                    venue = source.get("display_name")
                url = safe_http_url(
                    primary_location.get("landing_page_url")
                    or primary_location.get("pdf_url")
                )

            title = work.get("title") or work.get("display_name")
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            sources.append(
                build_external_source(
                    provider=self.name,
                    title=title,
                    authors=authors,
                    year=work.get("publication_year"),
                    venue=venue,
                    doi=doi,
                    url=url,
                    abstract=abstract,
                    provider_ids=provider_ids,
                    primary_id=openalex_id or doi,
                    source_type=work.get("type"),
                    provider_rank=rank,
                )
            )
        return sources


__all__ = ["OpenAlexProvider", "reconstruct_abstract"]
