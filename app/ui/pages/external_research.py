"""External Research — consent-gated scholarly metadata search."""

from __future__ import annotations

import html

import streamlit as st

from app.services.response_schema import assign_source_ids
from app.services.scholarly_search import (
    load_external_search_settings,
    search_external_sources,
)
from app.styles.theme import (
    render_breadcrumb,
    render_divider,
    render_notice,
    render_page_header,
    render_section_header,
    render_topbar,
)
from app.ui.components.response_renderer import source_card_html
from research.providers.registry import PROVIDER_DISPLAY_NAMES, normalize_provider_names


def _render_disabled_state(settings) -> None:
    provider_labels = settings.provider_labels()
    render_notice(
        "<strong>External search is disabled.</strong> No external provider is queried "
        "by default and nothing is sent anywhere until you explicitly enable it. Set "
        "<code>EXTERNAL_SEARCH_ENABLED=true</code> in the runtime environment to make "
        "the consent-gated search form available.",
        "warning",
    )
    render_divider()
    render_section_header("Configuration status")
    rows = [
        ("External search", "Disabled (default)"),
        (
            "Configured providers",
            ", ".join(provider_labels) if provider_labels else "None configured",
        ),
        ("Max results per query", str(settings.max_results)),
        ("Request timeout", f"{settings.timeout:g}s"),
        ("Cache TTL", f"{settings.cache_ttl}s"),
        ("Contact e-mail", "Configured" if settings.mailto else "Not configured"),
    ]
    st.markdown(
        '<div class="meta-panel"><div class="meta-panel-title">Runtime settings</div>'
        + "".join(
            f'<div class="meta-row"><span class="meta-key">{html.escape(name)}</span>'
            f'<span class="meta-value">{html.escape(value)}</span></div>'
            for name, value in rows
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    render_section_header("Available when enabled")
    capabilities = [
        ("OpenAlex", "Bibliographic metadata and abstracts where supplied by OpenAlex."),
        ("Crossref", "DOI registration metadata and abstracts where supplied by Crossref."),
        ("Europe PMC", "Life-science metadata and abstracts from Europe PMC."),
        ("Consent routing", "Every external query requires an explicit per-search confirmation."),
        ("No paywall bypass", "Providers return metadata/abstracts only; no publisher PDFs are downloaded."),
        ("Clear provenance", "External records are labeled as external and never mixed into the local corpus."),
    ]
    st.markdown(
        '<div class="meta-panel"><div class="meta-panel-title">Providers</div>'
        + "".join(
            f'<div class="meta-row"><span class="meta-key">{html.escape(name)}</span>'
            f'<span class="meta-value">{html.escape(description)}</span></div>'
            for name, description in capabilities
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    if provider_labels:
        st.caption("Configured providers: " + ", ".join(provider_labels))


def _render_results(result: dict) -> None:
    errors = result.get("errors") or []
    sources = result.get("sources") or []
    providers = result.get("providers") or []
    if errors:
        render_notice(
            "<strong>Some providers did not respond.</strong> "
            + "<br>".join(html.escape(str(error)) for error in errors),
            "warning",
        )
    if not sources:
        render_notice(
            "No external records were returned for this query. This does not mean "
            "no research exists; it only reflects what the selected providers returned.",
            "info",
        )
        return
    st.caption(
        f"{len(sources)} record{'s' if len(sources) != 1 else ''} returned by "
        + (", ".join(providers) if providers else "external providers")
        + " · metadata and abstracts only"
        + (" · served from cache" if result.get("cached") else "")
    )
    records = assign_source_ids(sources)
    for record in records:
        st.markdown(source_card_html(record), unsafe_allow_html=True)


def render_external_research():
    """Render consent-gated external scholarly search."""
    try:
        settings = load_external_search_settings()
    except Exception as exc:
        render_topbar("External Research", "Unavailable")
        render_breadcrumb([("Research Workspace", False), ("External Research", True)])
        render_page_header(
            "External Research",
            "External scholarly metadata search is unavailable in this environment.",
        )
        render_notice(
            "<strong>Configuration error.</strong> " + html.escape(str(exc)),
            "danger",
        )
        return

    if not settings.enabled:
        render_topbar("External Research", "Disabled")
        render_breadcrumb([("Research Workspace", False), ("External Research", True)])
        render_page_header(
            "External Research",
            "Search open scholarly metadata providers (OpenAlex, Crossref, Europe PMC) "
            "with explicit consent. Disabled by default.",
        )
        _render_disabled_state(settings)
        return

    render_topbar("External Research", "Metadata search")
    render_breadcrumb([("Research Workspace", False), ("External Research", True)])
    render_page_header(
        "External Research",
        "Query selected external metadata providers. Results contain bibliographic "
        "metadata and abstracts only; no publisher PDFs are fetched.",
    )
    render_notice(
        "External search is opt-in. Your question is sent only to the providers you "
        "select after you confirm below. Returned records are never presented as "
        "local full text or claim-verified evidence.",
        "info",
    )

    label_by_provider = {
        name: PROVIDER_DISPLAY_NAMES.get(name, name) for name in settings.providers
    }
    provider_options = list(settings.providers)
    selected_labels = st.multiselect(
        "Providers",
        options=[label_by_provider[name] for name in provider_options],
        default=[label_by_provider[name] for name in provider_options],
        key="external_provider_select",
    )
    selected_providers = [
        name for name in provider_options
        if label_by_provider[name] in selected_labels
    ]
    query = st.text_input(
        "Research question or keywords",
        key="external_query_input",
        placeholder="e.g. climate change and health outcomes",
    )
    consent = st.checkbox(
        "I understand this question will be sent to the selected external providers.",
        key="external_consent",
    )

    if st.button(
        "Search external metadata",
        key="external_search_button",
        disabled=not consent or not query.strip() or not selected_providers,
        use_container_width=True,
    ):
        normalized = normalize_provider_names(selected_providers)
        if not consent:
            st.warning("Confirm consent before sending an external query.")
        elif not normalized:
            st.warning("Select at least one supported provider.")
        else:
            with st.spinner("Querying external scholarly metadata providers..."):
                result = search_external_sources(
                    query,
                    providers=normalized,
                    settings=settings,
                )
            st.session_state["external_search_results"] = result
            st.session_state["external_search_results_query"] = query.strip()

    result = st.session_state.get("external_search_results")
    if isinstance(result, dict):
        render_divider()
        render_section_header("Results")
        previous_query = st.session_state.get("external_search_results_query")
        if previous_query:
            st.caption("Query: " + html.escape(str(previous_query)))
        _render_results(result)

    st.caption(
        "The Research Assistant searches the local research library first and offers "
        "an inline external-search choice for the current question when local evidence "
        "is insufficient. A previous approval never authorizes a later question."
    )


if __name__ == "__main__":
    render_external_research()
