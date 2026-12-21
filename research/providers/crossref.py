"""Crossref works adapter (metadata and abstracts only)."""

from __future__ import annotations

from typing import Any, Optional

from research.providers.base import (
    ScholarlyProvider,
    build_external_source,
    clean_text,
    normalize_doi,
    parse_year,
    safe_http_url,
)


def _first_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        for item in value:
            text = clean_text(item)
            if text:
                return text
        return ""
    return clean_text(value)


def _year_from_crossref(item: dict) -> Optional[int]:
    for field in ("issued", "published-print", "published-online", "published", "created"):
        value = item.get(field)
        if not isinstance(value, dict):
            continue
        date_parts = value.get("date-parts")
        if isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list):
            if date_parts[0]:
                year = parse_year(date_parts[0][0])
                if year:
                    return year
    return None


def _author_names(item: dict) -> list[str]:
    names: list[str] = []
    for author in item.get("author") or []:
        if not isinstance(author, dict):
            continue
        given = clean_text(author.get("given"), max_chars=120)
        family = clean_text(author.get("family"), max_chars=120)
        name = " ".join(part for part in (given, family) if part)
        if not name:
            name = clean_text(author.get("name"), max_chars=200)
        if name:
            names.append(name)
    return names


class CrossrefProvider(ScholarlyProvider):
    name = "crossref"
    display_name = "Crossref"
    base_url = "https://api.crossref.org/works"

    def build_params(
        self,
        query: str,
        *,
        limit: int,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> dict:
        params: dict[str, Any] = {
            "query.bibliographic": query,
            "rows": limit,
            "select": "DOI,title,author,issued,published-print,published-online,"
            "container-title,URL,abstract,type",
        }
        filters: list[str] = []
        if year_from:
            filters.append(f"from-pub-date:{year_from}-01-01")
        if year_to:
            filters.append(f"until-pub-date:{year_to}-12-31")
        if filters:
            params["filter"] = ",".join(filters)
        if self.config.mailto:
            params["mailto"] = self.config.mailto
        return params

    def parse_response(self, payload: Any, *, query: str, limit: int) -> list[dict]:
        if not isinstance(payload, dict):
            return []
        message = payload.get("message")
        if not isinstance(message, dict):
            return []
        items = message.get("items")
        if not isinstance(items, list):
            return []
        sources: list[dict] = []
        for rank, item in enumerate(items[:limit]):
            if not isinstance(item, dict):
                continue
            doi = normalize_doi(item.get("DOI"))
            provider_ids = {"doi": doi} if doi else {}
            title = _first_text(item.get("title"))
            abstract = item.get("abstract")
            if isinstance(abstract, list):
                abstract = " ".join(str(part) for part in abstract)
            sources.append(
                build_external_source(
                    provider=self.name,
                    title=title,
                    authors=_author_names(item),
                    year=_year_from_crossref(item),
                    venue=_first_text(item.get("container-title")),
                    doi=doi,
                    url=safe_http_url(item.get("URL")),
                    abstract=abstract,
                    provider_ids=provider_ids,
                    primary_id=doi,
                    source_type=item.get("type"),
                    provider_rank=rank,
                )
            )
        return sources


__all__ = ["CrossrefProvider"]
