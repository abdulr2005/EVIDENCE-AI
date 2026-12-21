"""Registry of supported scholarly metadata providers."""

from __future__ import annotations

from typing import Any, Optional

from research.providers.base import ProviderConfig, ScholarlyProvider
from research.providers.crossref import CrossrefProvider
from research.providers.europepmc import EuropePmcProvider
from research.providers.openalex import OpenAlexProvider

PROVIDER_CLASSES: dict[str, type[ScholarlyProvider]] = {
    OpenAlexProvider.name: OpenAlexProvider,
    CrossrefProvider.name: CrossrefProvider,
    EuropePmcProvider.name: EuropePmcProvider,
}

PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    OpenAlexProvider.name: OpenAlexProvider.display_name,
    CrossrefProvider.name: CrossrefProvider.display_name,
    EuropePmcProvider.name: EuropePmcProvider.display_name,
}

DEFAULT_PROVIDERS = tuple(PROVIDER_CLASSES.keys())


def normalize_provider_names(names: Any) -> list[str]:
    """Return supported provider names in stable order, without duplicates."""
    if isinstance(names, str):
        candidates = [part.strip() for part in names.split(",") if part.strip()]
    elif isinstance(names, (list, tuple, set)):
        candidates = [str(part).strip() for part in names if str(part).strip()]
    else:
        candidates = []
    ordered: list[str] = []
    lowered = {name.lower(): name for name in PROVIDER_CLASSES}
    for candidate in candidates:
        canonical = lowered.get(candidate.lower())
        if canonical and canonical not in ordered:
            ordered.append(canonical)
    return ordered


def build_provider(
    name: str,
    *,
    config: Optional[ProviderConfig] = None,
    session: Any = None,
    cache: Any = None,
    sleep: Any = None,
) -> ScholarlyProvider:
    provider_cls = PROVIDER_CLASSES.get(str(name or "").strip().lower())
    if provider_cls is None:
        raise ValueError(f"Unknown scholarly provider: {name}")
    return provider_cls(
        config=config,
        session=session,
        cache=cache,
        sleep=sleep,
    )


def build_providers(
    names: Any = None,
    *,
    config: Optional[ProviderConfig] = None,
    **kwargs: Any,
) -> list[ScholarlyProvider]:
    selected = normalize_provider_names(names) if names is not None else list(DEFAULT_PROVIDERS)
    return [
        build_provider(name, config=config, **kwargs)
        for name in selected
    ]


__all__ = [
    "DEFAULT_PROVIDERS",
    "PROVIDER_CLASSES",
    "PROVIDER_DISPLAY_NAMES",
    "build_provider",
    "build_providers",
    "normalize_provider_names",
]
