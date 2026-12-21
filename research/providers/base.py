"""Shared scholarly-provider primitives.

Providers retrieve bibliographic metadata and abstracts only. They never fetch
publisher PDFs or attempt to bypass paywalls. All requests use bounded timeouts
and retries, a small TTL cache, and a polite User-Agent/mailto when configured.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import requests


DEFAULT_USER_AGENT = "EVIDENCE-AI/2.0"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_SECONDS = 0.5
DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_LIMIT = 10
MAX_QUERY_CHARS = 1500
MAX_ABSTRACT_CHARS = 4000
MAX_TITLE_CHARS = 600
MAX_AUTHORS = 40

_TAG_RE = re.compile(r"<[^>]+>")
_JATS_TITLE_RE = re.compile(
    r"<\s*(?:jats:)?title\b[^>]*>.*?<\s*/\s*(?:jats:)?title\s*>",
    re.IGNORECASE | re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_HTTP_URL_RE = re.compile(r"^https?://[^\s<>\"']+$", re.IGNORECASE)
_IDENTIFIER_BAD_RE = re.compile(r"[^A-Za-z0-9._:/()\-]+")


class ProviderError(RuntimeError):
    """Base error raised when an external provider request fails."""


class ProviderRequestError(ProviderError):
    """Transport or HTTP error while contacting a provider."""


class ProviderParseError(ProviderError):
    """Provider returned an unexpected or unparseable payload."""


@dataclass
class ProviderConfig:
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS
    cache_ttl: int = DEFAULT_CACHE_TTL_SECONDS
    mailto: Optional[str] = None
    user_agent: str = DEFAULT_USER_AGENT

    def __post_init__(self) -> None:
        try:
            self.timeout = float(self.timeout)
        except (TypeError, ValueError):
            self.timeout = DEFAULT_TIMEOUT_SECONDS
        self.timeout = min(max(self.timeout, 1.0), 30.0)
        try:
            self.max_retries = int(self.max_retries)
        except (TypeError, ValueError):
            self.max_retries = DEFAULT_MAX_RETRIES
        self.max_retries = min(max(self.max_retries, 0), 5)
        try:
            self.backoff_seconds = float(self.backoff_seconds)
        except (TypeError, ValueError):
            self.backoff_seconds = DEFAULT_BACKOFF_SECONDS
        self.backoff_seconds = min(max(self.backoff_seconds, 0.0), 5.0)
        try:
            self.cache_ttl = int(self.cache_ttl)
        except (TypeError, ValueError):
            self.cache_ttl = DEFAULT_CACHE_TTL_SECONDS
        self.cache_ttl = min(max(self.cache_ttl, 0), 86400)
        self.mailto = validate_mailto(self.mailto)
        self.user_agent = str(self.user_agent or DEFAULT_USER_AGENT).strip()[:160] or DEFAULT_USER_AGENT

    def headers(self) -> dict[str, str]:
        agent = self.user_agent
        if self.mailto:
            agent = f"{agent} (mailto:{self.mailto})"
        return {"User-Agent": agent, "Accept": "application/json"}


@dataclass
class ProviderResponse:
    provider: str
    query: str
    sources: list[dict] = field(default_factory=list)
    cached: bool = False
    raw_count: int = 0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_mailto(value: Optional[str]) -> Optional[str]:
    """Return a conservative contact email string if configured, else None."""
    if not value:
        return None
    candidate = str(value).strip()
    if not candidate or len(candidate) > 254:
        return None
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", candidate):
        return None
    return candidate


def clean_text(value: Any, *, max_chars: Optional[int] = None) -> str:
    """Strip markup, decode entities, and collapse whitespace in untrusted text."""
    if value is None:
        return ""
    text = str(value)
    text = _JATS_TITLE_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _CONTROL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if max_chars and len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def normalize_doi(value: Any) -> Optional[str]:
    """Strip resolver/prefix noise from a DOI without inventing one."""
    if value is None:
        return None
    text = clean_text(value, max_chars=300)
    text = _DOI_PREFIX_RE.sub("", text).strip()
    if not text or any(ch.isspace() for ch in text) or len(text) > 300:
        return None
    return text


def safe_http_url(value: Any) -> Optional[str]:
    """Return only http/https URLs suitable for links."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or len(text) > 2000:
        return None
    if not _HTTP_URL_RE.match(text):
        return None
    return text


def clean_identifier(value: Any, *, max_chars: int = 160) -> Optional[str]:
    if value is None:
        return None
    text = clean_text(value, max_chars=max_chars * 2)
    text = _IDENTIFIER_BAD_RE.sub("_", text).strip("_")
    if not text:
        return None
    return text[:max_chars]


def clean_authors(authors: Any) -> list[str]:
    if not authors:
        return []
    values: list[str] = []
    if isinstance(authors, str):
        candidates = [part.strip() for part in authors.split(",")]
    elif isinstance(authors, (list, tuple)):
        candidates = list(authors)
    else:
        return []
    seen: set[str] = set()
    for candidate in candidates:
        name = clean_text(candidate, max_chars=200)
        if not name or name in seen:
            continue
        seen.add(name)
        values.append(name)
        if len(values) >= MAX_AUTHORS:
            break
    return values


def parse_year(value: Any) -> Optional[int]:
    if value in (None, ""):
        return None
    try:
        year = int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None
    return year if 1500 <= year <= 2100 else None


def build_external_source(
    *,
    provider: str,
    title: Any,
    authors: Any = None,
    year: Any = None,
    venue: Any = None,
    doi: Any = None,
    url: Any = None,
    abstract: Any = None,
    provider_ids: Optional[dict] = None,
    primary_id: Any = None,
    source_type: Any = None,
    provider_rank: int = 0,
    retrieved_at: Optional[str] = None,
) -> dict:
    """Build a normalized external scholarly record from real provider fields."""
    cleaned_title = clean_text(title, max_chars=MAX_TITLE_CHARS) or "Untitled"
    cleaned_doi = normalize_doi(doi)
    cleaned_abstract = clean_text(abstract, max_chars=MAX_ABSTRACT_CHARS)
    cleaned_url = safe_http_url(url)
    if not cleaned_url and cleaned_doi:
        cleaned_url = safe_http_url(f"https://doi.org/{cleaned_doi}")

    ids: dict[str, str] = {}
    if isinstance(provider_ids, dict):
        for key, value in provider_ids.items():
            key_clean = clean_identifier(key, max_chars=40)
            value_clean = clean_identifier(value, max_chars=200)
            if key_clean and value_clean and key_clean not in ids:
                ids[key_clean] = value_clean

    primary = clean_identifier(primary_id, max_chars=180)
    if not primary:
        digest = hashlib.sha1(
            f"{cleaned_doi or ''}|{cleaned_title}".encode("utf-8", errors="ignore")
        ).hexdigest()[:12]
        primary = f"record-{digest}"
    doc_id = clean_identifier(f"{provider}:{primary}", max_chars=200) or f"{provider}:record"
    availability = "abstract" if cleaned_abstract else "metadata_only"
    excerpt = cleaned_abstract if availability == "abstract" else ""
    parsed_year = parse_year(year)
    return {
        "title": cleaned_title,
        "authors": clean_authors(authors),
        "year": parsed_year,
        "publication_year": parsed_year,
        "venue": clean_text(venue, max_chars=300) or None,
        "doi": cleaned_doi,
        "url": cleaned_url,
        "origin": "external_provider",
        "availability": availability,
        "excerpt": excerpt,
        "text": excerpt,
        "abstract": excerpt,
        "doc_id": doc_id,
        "section": "External abstract" if availability == "abstract" else "External metadata",
        "page": None,
        "page_number": None,
        "chunk_id": f"{doc_id}:abstract" if availability == "abstract" else None,
        "provider": provider,
        "providers": [provider],
        "provider_ids": ids,
        "retrieved_at": retrieved_at or utc_now(),
        "similarity_score": None,
        "label": None,
        "source_type": clean_text(source_type, max_chars=80) or None,
        "provider_rank": int(provider_rank or 0),
        "uploaded": False,
        "source_origin": "external_provider",
    }


class _TTLCache:
    def __init__(
        self,
        *,
        max_entries: int = 512,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._entries: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._clock = clock

    def get(self, key: str) -> Optional[str]:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if expires_at <= now:
                self._entries.pop(key, None)
                return None
            return payload

    def set(self, key: str, payload: str, ttl: int) -> None:
        if ttl <= 0:
            return
        expires_at = self._clock() + ttl
        with self._lock:
            if len(self._entries) >= self._max_entries and key not in self._entries:
                # Evict the nearest-expiring entry; the cache is intentionally small.
                oldest_key = min(self._entries, key=lambda item: self._entries[item][0])
                self._entries.pop(oldest_key, None)
            self._entries[key] = (expires_at, payload)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_PROVIDER_CACHE = _TTLCache()


def clear_provider_cache() -> None:
    _PROVIDER_CACHE.clear()


class ScholarlyProvider:
    """Base class for JSON metadata providers."""

    name = "provider"
    base_url = ""

    def __init__(
        self,
        config: Optional[ProviderConfig] = None,
        *,
        session: Any = None,
        cache: Optional[_TTLCache] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.config = config or ProviderConfig()
        self.session = session or requests.Session()
        self.cache = cache if cache is not None else _PROVIDER_CACHE
        self._sleep = sleep or time.sleep

    # -- subclass hooks -------------------------------------------------
    def build_params(
        self,
        query: str,
        *,
        limit: int,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> dict:
        raise NotImplementedError

    def parse_response(self, payload: Any, *, query: str, limit: int) -> list[dict]:
        raise NotImplementedError

    # -- request/cache layer -------------------------------------------
    def _cache_key(self, url: str, params: dict) -> str:
        serialized_params = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
        return f"{self.name}|{url}|{serialized_params}"

    def _retry_delay(self, response: Any, attempt: int) -> float:
        retry_after = None
        headers = getattr(response, "headers", None)
        if headers:
            try:
                retry_after = float(headers.get("Retry-After"))
            except (TypeError, ValueError, AttributeError):
                retry_after = None
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, 5.0)
        return min(self.config.backoff_seconds * (2 ** attempt), 5.0)

    def _request_json(self, url: str, params: dict) -> Any:
        headers = self.config.headers()
        attempts = max(self.config.max_retries, 0) + 1
        last_error: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.config.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    self._sleep(min(self.config.backoff_seconds * (2 ** attempt), 5.0))
                    continue
                raise ProviderRequestError(
                    f"{self.name} request failed: {type(exc).__name__}"
                ) from exc

            status = int(getattr(response, "status_code", 0) or 0)
            if status == 200:
                try:
                    payload = response.json()
                except Exception as exc:  # invalid JSON or mock failure
                    raise ProviderParseError(
                        f"{self.name} returned invalid JSON"
                    ) from exc
                if not isinstance(payload, (dict, list)):
                    raise ProviderParseError(
                        f"{self.name} returned an unexpected JSON payload"
                    )
                return payload
            if status in {429, 500, 502, 503, 504} and attempt + 1 < attempts:
                self._sleep(self._retry_delay(response, attempt))
                continue
            raise ProviderRequestError(f"{self.name} returned HTTP {status}")
        raise ProviderRequestError(
            f"{self.name} request failed: {type(last_error).__name__ if last_error else 'unknown error'}"
        )

    def search(
        self,
        query: str,
        *,
        limit: int = DEFAULT_MAX_RESULTS,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        use_cache: bool = True,
    ) -> ProviderResponse:
        cleaned_query = _WHITESPACE_RE.sub(" ", str(query or "")).strip()[:MAX_QUERY_CHARS]
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        try:
            bounded_limit = min(max(int(limit), 1), MAX_RESULTS_LIMIT)
        except (TypeError, ValueError):
            bounded_limit = DEFAULT_MAX_RESULTS
        params = self.build_params(
            cleaned_query,
            limit=bounded_limit,
            year_from=parse_year(year_from) if year_from is not None else None,
            year_to=parse_year(year_to) if year_to is not None else None,
        )
        cache_key = self._cache_key(self.base_url, params)
        if use_cache and self.config.cache_ttl > 0 and self.cache is not None:
            cached_payload = self.cache.get(cache_key)
            if cached_payload is not None:
                try:
                    cached_sources = json.loads(cached_payload)
                except Exception:
                    cached_sources = None
                if isinstance(cached_sources, list):
                    return ProviderResponse(
                        provider=self.name,
                        query=cleaned_query,
                        sources=cached_sources[:bounded_limit],
                        cached=True,
                        raw_count=len(cached_sources),
                    )

        payload = self._request_json(self.base_url, params)
        sources = self.parse_response(payload, query=cleaned_query, limit=bounded_limit)
        if not isinstance(sources, list):
            raise ProviderParseError(f"{self.name} parser returned an unexpected result")
        bounded_sources = [source for source in sources if isinstance(source, dict)][:bounded_limit]
        if use_cache and self.config.cache_ttl > 0 and self.cache is not None:
            try:
                serialized = json.dumps(bounded_sources, ensure_ascii=False, default=str)
                self.cache.set(cache_key, serialized, self.config.cache_ttl)
            except Exception:
                pass
        return ProviderResponse(
            provider=self.name,
            query=cleaned_query,
            sources=bounded_sources,
            cached=False,
            raw_count=len(bounded_sources),
        )


__all__ = [
    "DEFAULT_USER_AGENT",
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_MAX_RESULTS",
    "MAX_RESULTS_LIMIT",
    "MAX_QUERY_CHARS",
    "ProviderConfig",
    "ProviderError",
    "ProviderRequestError",
    "ProviderParseError",
    "ProviderResponse",
    "ScholarlyProvider",
    "build_external_source",
    "clean_text",
    "clean_authors",
    "clean_identifier",
    "clear_provider_cache",
    "normalize_doi",
    "parse_year",
    "safe_http_url",
    "utc_now",
    "validate_mailto",
]
