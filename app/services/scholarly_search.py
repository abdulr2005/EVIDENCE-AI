"""Consent-gated external scholarly metadata search.

External providers are disabled by default (``EXTERNAL_SEARCH_ENABLED=false``)
and are only contacted when a caller explicitly invokes this service (for
example after the user enables external scope or submits the External Research
form). Requests are bounded by timeout, retry count, result limits, and a small
TTL cache. Provider failures degrade to an error list; they never crash local
retrieval.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional

from app.services.config import load_runtime_config
from app.services.evidence_fusion import external_sources_only
from app.services.query_planner import QueryPlan, plan_query
from research.providers.base import (
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_RESULTS,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_RESULTS_LIMIT,
    ProviderConfig,
    ScholarlyProvider,
    clear_provider_cache,
)
from research.providers.registry import (
    DEFAULT_PROVIDERS,
    PROVIDER_DISPLAY_NAMES,
    build_providers,
    normalize_provider_names,
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(str(os.getenv(name, "")).strip())
    except (TypeError, ValueError):
        value = default
    return min(max(value, minimum), maximum)


def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        value = float(str(os.getenv(name, "")).strip())
    except (TypeError, ValueError):
        value = default
    return min(max(value, minimum), maximum)


@dataclass(frozen=True)
class ExternalSearchSettings:
    enabled: bool = False
    providers: tuple[str, ...] = DEFAULT_PROVIDERS
    max_results: int = DEFAULT_MAX_RESULTS
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    cache_ttl: int = DEFAULT_CACHE_TTL_SECONDS
    mailto: Optional[str] = None

    def provider_config(self) -> ProviderConfig:
        return ProviderConfig(
            timeout=self.timeout,
            max_retries=self.max_retries,
            cache_ttl=self.cache_ttl,
            mailto=self.mailto,
        )

    def provider_labels(self) -> list[str]:
        return [
            PROVIDER_DISPLAY_NAMES.get(name, name)
            for name in self.providers
        ]


def load_external_search_settings() -> ExternalSearchSettings:
    """Read external search flags/limits from the runtime environment."""
    load_runtime_config()
    raw_providers = os.getenv("EXTERNAL_SEARCH_PROVIDERS", "")
    providers = normalize_provider_names(raw_providers)
    if not providers:
        providers = list(DEFAULT_PROVIDERS)
    mailto = (os.getenv("EXTERNAL_SEARCH_MAILTO") or "").strip() or None
    return ExternalSearchSettings(
        enabled=_env_bool("EXTERNAL_SEARCH_ENABLED", False),
        providers=tuple(providers),
        max_results=_env_int(
            "EXTERNAL_SEARCH_MAX_RESULTS",
            DEFAULT_MAX_RESULTS,
            minimum=1,
            maximum=MAX_RESULTS_LIMIT,
        ),
        timeout=_env_float(
            "EXTERNAL_SEARCH_TIMEOUT_SECONDS",
            DEFAULT_TIMEOUT_SECONDS,
            minimum=1.0,
            maximum=30.0,
        ),
        max_retries=_env_int(
            "EXTERNAL_SEARCH_MAX_RETRIES",
            DEFAULT_MAX_RETRIES,
            minimum=0,
            maximum=5,
        ),
        cache_ttl=_env_int(
            "EXTERNAL_SEARCH_CACHE_TTL_SECONDS",
            DEFAULT_CACHE_TTL_SECONDS,
            minimum=0,
            maximum=86400,
        ),
        mailto=mailto,
    )


def _resolve_plan(
    question_or_plan: Any,
    *,
    providers: Optional[Any] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    max_queries: int = 2,
) -> QueryPlan:
    if isinstance(question_or_plan, QueryPlan):
        if providers is None:
            return question_or_plan
        return plan_query(
            question_or_plan.original_question,
            providers=providers,
            max_queries=max_queries,
            year_from=year_from if year_from is not None else question_or_plan.year_from,
            year_to=year_to if year_to is not None else question_or_plan.year_to,
        )
    if isinstance(question_or_plan, dict):
        original = (
            question_or_plan.get("original_question")
            or question_or_plan.get("normalized_query")
            or question_or_plan.get("research_question")
            or ""
        )
        raw_queries = question_or_plan.get("search_queries") or []
        if not raw_queries and original:
            return plan_query(
                str(original),
                providers=providers,
                max_queries=max_queries,
                year_from=year_from if year_from is not None else question_or_plan.get("year_from"),
                year_to=year_to if year_to is not None else question_or_plan.get("year_to"),
            )
        cleaned_queries: list[str] = []
        for candidate in raw_queries:
            text = " ".join(str(candidate or "").split())
            if text and text not in cleaned_queries:
                cleaned_queries.append(text)
        plan = plan_query(
            str(original or (cleaned_queries[0] if cleaned_queries else "")),
            providers=providers if providers is not None else question_or_plan.get("providers"),
            max_queries=max(max_queries, len(cleaned_queries) or 1),
            year_from=year_from if year_from is not None else question_or_plan.get("year_from"),
            year_to=year_to if year_to is not None else question_or_plan.get("year_to"),
        )
        merged_queries = tuple(cleaned_queries or list(plan.search_queries))
        return QueryPlan(
            original_question=plan.original_question,
            normalized_query=plan.normalized_query,
            search_queries=merged_queries[: max(1, max_queries)],
            key_terms=plan.key_terms,
            year_from=plan.year_from,
            year_to=plan.year_to,
            providers=plan.providers,
            analysis_type=plan.analysis_type,
            source=str(question_or_plan.get("source") or plan.source),
            notes=plan.notes,
        )
    return plan_query(
        str(question_or_plan or ""),
        providers=providers,
        max_queries=max_queries,
        year_from=year_from,
        year_to=year_to,
    )


def search_external_sources(
    question_or_plan: Any,
    *,
    providers: Optional[Any] = None,
    settings: Optional[ExternalSearchSettings] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    provider_instances: Optional[dict[str, ScholarlyProvider]] = None,
    max_queries: int = 2,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Search configured providers for one query plan.

    Returns a dictionary with ``enabled``, ``sources``, ``errors``,
    ``providers``, ``queries``, and ``cached`` keys. It never raises for a
    single provider failure; unexpected programming errors are also contained
    per provider so the local workflow can continue.
    """
    resolved_settings = settings or load_external_search_settings()
    if not resolved_settings.enabled and not provider_instances:
        return {
            "enabled": False,
            "sources": [],
            "errors": [],
            "providers": [
                PROVIDER_DISPLAY_NAMES.get(name, name)
                for name in resolved_settings.providers
            ],
            "queries": [],
            "cached": False,
        }

    try:
        plan = _resolve_plan(
            question_or_plan,
            providers=providers,
            year_from=year_from,
            year_to=year_to,
            max_queries=max_queries,
        )
    except ValueError as exc:
        return {
            "enabled": True,
            "sources": [],
            "errors": [str(exc)],
            "providers": [],
            "queries": [],
            "cached": False,
        }

    try:
        selected_names = normalize_provider_names(
            providers if providers is not None else plan.providers or resolved_settings.providers
        )
    except Exception:
        selected_names = list(resolved_settings.providers)
    if not selected_names:
        selected_names = list(resolved_settings.providers)
    plan_providers = tuple(selected_names)

    if provider_instances is not None:
        instances = [
            provider_instances[name]
            for name in selected_names
            if name in provider_instances
        ]
    else:
        try:
            instances = build_providers(
                plan_providers,
                config=resolved_settings.provider_config(),
            )
        except Exception as exc:
            return {
                "enabled": True,
                "sources": [],
                "errors": [f"Provider configuration failed: {exc}"],
                "providers": [PROVIDER_DISPLAY_NAMES.get(name, name) for name in plan_providers],
                "queries": list(plan.search_queries),
                "cached": False,
            }

    collected: list[dict] = []
    errors: list[str] = []
    cached_flags: list[bool] = []

    def _search_provider(provider: ScholarlyProvider) -> tuple[str, list[dict], list[str], list[bool]]:
        """Search one provider across all plan queries (queries stay sequential per provider)."""
        provider_label = PROVIDER_DISPLAY_NAMES.get(provider.name, provider.name)
        seen_for_provider: set[str] = set()
        provider_collected: list[dict] = []
        provider_errors: list[str] = []
        provider_cached: list[bool] = []
        for query in plan.search_queries:
            try:
                response = provider.search(
                    query,
                    limit=resolved_settings.max_results,
                    year_from=plan.year_from,
                    year_to=plan.year_to,
                    use_cache=use_cache,
                )
            except Exception as exc:
                provider_errors.append(f"{provider_label}: {exc}")
                continue
            provider_cached.append(bool(response.cached))
            for source in response.sources:
                if not isinstance(source, dict):
                    continue
                identity = (
                    str(source.get("doc_id") or "")
                    or str(source.get("doi") or "")
                    or str(source.get("title") or "")
                ).lower()
                if identity and identity in seen_for_provider:
                    continue
                if identity:
                    seen_for_provider.add(identity)
                normalized = dict(source)
                normalized.setdefault("origin", "external_provider")
                normalized.setdefault(
                    "availability",
                    "abstract" if normalized.get("excerpt") or normalized.get("text") else "metadata_only",
                )
                provider_collected.append(normalized)
        return provider_label, provider_collected, provider_errors, provider_cached

    # Providers are contacted concurrently so a slow provider does not stall the
    # others. Queries within a provider stay sequential to preserve order and to
    # be polite to each provider's rate limits. Per-provider timeouts and retries
    # from ProviderConfig are honored by each provider.search call.
    provider_results: list[tuple[str, list[dict], list[str], list[bool]]] = []
    if instances:
        max_workers = min(len(instances), 8)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_search_provider, provider) for provider in instances]
            for future in futures:
                provider_results.append(future.result())

    for _provider_label, provider_collected, provider_errors, provider_cached in provider_results:
        errors.extend(provider_errors)
        cached_flags.extend(provider_cached)
        collected.extend(provider_collected)

    fused = external_sources_only(collected)
    return {
        "enabled": True,
        "sources": fused,
        "errors": errors,
        "providers": [
            PROVIDER_DISPLAY_NAMES.get(name, name)
            for name in plan_providers
        ],
        "queries": list(plan.search_queries),
        "cached": bool(cached_flags) and all(cached_flags),
        "settings": resolved_settings,
    }


def build_external_search_callable(
    settings: Optional[ExternalSearchSettings] = None,
) -> Callable[[str, Optional[dict]], dict[str, Any]]:
    """Return a callable for the optional agent external-search node."""
    captured_settings = settings or load_external_search_settings()

    def _search(question: str, plan: Optional[dict] = None) -> dict[str, Any]:
        return search_external_sources(
            plan or question,
            providers=captured_settings.providers,
            settings=captured_settings,
        )

    return _search


def external_search_status() -> dict[str, Any]:
    """Return non-secret external search configuration for the UI."""
    settings = load_external_search_settings()
    return {
        "enabled": settings.enabled,
        "providers": list(settings.providers),
        "provider_labels": settings.provider_labels(),
        "max_results": settings.max_results,
        "timeout": settings.timeout,
        "cache_ttl": settings.cache_ttl,
    }


__all__ = [
    "ExternalSearchSettings",
    "build_external_search_callable",
    "clear_provider_cache",
    "external_search_status",
    "load_external_search_settings",
    "search_external_sources",
]
