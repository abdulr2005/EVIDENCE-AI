"""Europe PMC literature adapter (metadata and abstracts only)."""

from __future__ import annotations

from typing import Any, Optional
from urllib.parse import quote

from research.providers.base import (
    ScholarlyProvider,
    build_external_source,
    clean_text,
    normalize_doi,
    safe_http_url,
)


def _pub_type(value: Any) -> Optional[str]:
    if not isinstance(value, dict):
        return None
    types = value.get("pubType")
    if isinstance(types, list):
        for item in types:
            text = clean_text(item, max_chars=80)
            if text:
                return text
    if isinstance(types, str):
        return clean_text(types, max_chars=80) or None
    return None


class EuropePmcProvider(ScholarlyProvider):
    name = "europepmc"
    display_name = "Europe PMC"
    base_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def build_params(
        self,
        query: str,
        *,
        limit: int,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> dict:
        clauses = [f"({query})"]
        if year_from and year_to:
            clauses.append(f"PUB_YEAR:[{year_from} TO {year_to}]")
        elif year_from:
            clauses.append(f"PUB_YEAR:[{year_from} TO 2100]")
        elif year_to:
            clauses.append(f"PUB_YEAR:[1500 TO {year_to}]")
        params: dict[str, Any] = {
            "query": " AND ".join(clauses),
            "format": "json",
            "pageSize": limit,
            "resultType": "core",
        }
        if self.config.mailto:
            params["email"] = self.config.mailto
        return params

    def parse_response(self, payload: Any, *, query: str, limit: int) -> list[dict]:
        if not isinstance(payload, dict):
            return []
        result_list = payload.get("resultList")
        if not isinstance(result_list, dict):
            return []
        results = result_list.get("result")
        if not isinstance(results, list):
            return []
        sources: list[dict] = []
        for rank, item in enumerate(results[:limit]):
            if not isinstance(item, dict):
                continue
            provider_ids: dict[str, str] = {}
            source_db = clean_text(item.get("source"), max_chars=20) or "MED"
            record_id = clean_text(item.get("id"), max_chars=80)
            if record_id:
                provider_ids["europepmc"] = record_id
            pmid = clean_text(item.get("pmid"), max_chars=40)
            if pmid:
                provider_ids["pmid"] = pmid
            pmcid = clean_text(item.get("pmcid"), max_chars=40)
            if pmcid:
                provider_ids["pmcid"] = pmcid
            doi = normalize_doi(item.get("doi"))
            if doi:
                provider_ids["doi"] = doi

            url = None
            if record_id:
                url = safe_http_url(
                    f"https://europepmc.org/article/{quote(source_db, safe='')}/{quote(record_id, safe='')}"
                )
            authors = []
            author_string = clean_text(item.get("authorString"), max_chars=2000)
            if author_string:
                authors = [part.strip() for part in author_string.split(",") if part.strip()]

            journal = clean_text(item.get("journalTitle"), max_chars=300)
            if not journal:
                book_details = item.get("bookOrReportDetails")
                if isinstance(book_details, dict):
                    journal = clean_text(book_details.get("publisher"), max_chars=300)

            sources.append(
                build_external_source(
                    provider=self.name,
                    title=item.get("title"),
                    authors=authors,
                    year=item.get("pubYear"),
                    venue=journal,
                    doi=doi,
                    url=url,
                    abstract=item.get("abstractText"),
                    provider_ids=provider_ids,
                    primary_id=f"{source_db}:{record_id}" if record_id else doi,
                    source_type=_pub_type(item.get("pubTypeList")),
                    provider_rank=rank,
                )
            )
        return sources


__all__ = ["EuropePmcProvider"]
