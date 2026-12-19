"""Tests for Phase 2: query planning, scholarly providers, search, fusion, agent wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

from agent import nodes
from agent.graph import build_graph
from app.services.evidence_fusion import fuse_sources, normalize_doi_key, normalize_title_key
from app.services.query_planner import (
    QueryPlan,
    detect_year_range,
    plan_query,
)
from app.services.response_schema import normalize_source_record
from app.services.scholarly_search import (
    ExternalSearchSettings,
    load_external_search_settings,
    search_external_sources,
)
from research.providers.base import (
    ProviderConfig,
    ProviderParseError,
    ProviderRequestError,
    ProviderResponse,
    build_external_source,
    clean_text,
    clear_provider_cache,
    normalize_doi,
    safe_http_url,
)
from research.providers.crossref import CrossrefProvider
from research.providers.europepmc import EuropePmcProvider
from research.providers.openalex import OpenAlexProvider, reconstruct_abstract
from research.providers.registry import (
    build_provider,
    build_providers,
    normalize_provider_names,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def json(self):
        return self._payload


class InvalidJSONResponse(FakeResponse):
    def json(self):
        raise ValueError("not valid json")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(
            {"url": url, "params": params, "headers": headers, "timeout": timeout}
        )
        if not self.responses:
            raise AssertionError("Unexpected extra HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_provider_cache()
    yield
    clear_provider_cache()


OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W123",
            "ids": {
                "openalex": "https://openalex.org/W123",
                "doi": "https://doi.org/10.5555/ABC",
                "pmid": "https://pubmed.ncbi.nlm.nih.gov/12345",
                "pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC999",
            },
            "doi": "https://doi.org/10.5555/ABC",
            "title": "Climate <b>study</b>",
            "display_name": "Climate study",
            "publication_year": 2024,
            "authorships": [
                {"author": {"display_name": "Ada Lovelace"}},
                {"author": {"display_name": "Alan Turing"}},
            ],
            "primary_location": {
                "landing_page_url": "https://example.org/paper",
                "source": {"display_name": "Journal X"},
            },
            "abstract_inverted_index": {
                "Climate": [0],
                "affects": [1],
                "health": [2],
            },
            "type": "article",
        }
    ]
}

CROSSREF_PAYLOAD = {
    "status": "ok",
    "message": {
        "items": [
            {
                "DOI": "10.1000/XYZ",
                "title": ["A <i>title</i>"],
                "author": [
                    {"given": "Ada", "family": "Lovelace"},
                    {"name": "Consortium"},
                ],
                "issued": {"date-parts": [[2023, 5, 1]]},
                "container-title": ["Journal Y"],
                "URL": "https://doi.org/10.1000/XYZ",
                "abstract": (
                    "<jats:p>Abstract <jats:title>ignored</jats:title> text.</jats:p>"
                ),
                "type": "journal-article",
            }
        ]
    },
}

EUROPEPMC_PAYLOAD = {
    "resultList": {
        "result": [
            {
                "id": "12345",
                "source": "MED",
                "pmid": "12345",
                "pmcid": "PMC777",
                "doi": "10.1000/epmc",
                "title": "EPMC paper",
                "authorString": "Smith A, Jones B,",
                "journalTitle": "Journal Z",
                "pubYear": "2022",
                "abstractText": "Abstract text.",
                "isOpenAccess": "Y",
                "pubTypeList": {"pubType": ["Research Article"]},
            }
        ]
    }
}


def test_openalex_provider_normalizes_records_and_abstract():
    session = FakeSession([FakeResponse(200, OPENALEX_PAYLOAD)])
    provider = OpenAlexProvider(
        config=ProviderConfig(mailto="research@example.org", max_retries=0),
        session=session,
        sleep=lambda _seconds: None,
    )

    response = provider.search("climate health", limit=3)

    assert response.cached is False
    assert len(response.sources) == 1
    source = response.sources[0]
    assert source["provider"] == "openalex"
    assert source["origin"] == "external_provider"
    assert source["availability"] == "abstract"
    assert source["title"] == "Climate study"
    assert source["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert source["venue"] == "Journal X"
    assert source["doi"] == "10.5555/ABC"
    assert source["year"] == 2024
    assert source["publication_year"] == 2024
    assert source["url"] == "https://example.org/paper"
    assert source["excerpt"] == "Climate affects health"
    assert source["provider_ids"]["openalex"] == "W123"
    assert source["provider_ids"]["pmid"] == "12345"
    assert source["provider_ids"]["pmcid"] == "PMC999"
    params = session.calls[0]["params"]
    assert params["search"] == "climate health"
    assert params["per-page"] == 3
    assert params["mailto"] == "research@example.org"
    assert session.calls[0]["timeout"] == 10.0
    assert "mailto:research@example.org" in session.calls[0]["headers"]["User-Agent"]


def test_openalex_year_filter_and_abstract_reconstruction_edge_cases():
    provider = OpenAlexProvider(
        config=ProviderConfig(max_retries=0),
        session=FakeSession([FakeResponse(200, {"results": []})]),
        sleep=lambda _seconds: None,
    )
    provider.search("query", limit=2, year_from=2019, year_to=2023)
    call_params = provider.session.calls[0]["params"]
    assert call_params["filter"] == (
        "from_publication_date:2019-01-01,to_publication_date:2023-12-31"
    )
    assert reconstruct_abstract(None) == ""
    assert reconstruct_abstract({"word": "bad"}) == ""
    assert reconstruct_abstract({"b": [2], "a": [0], "skip": [-1, "x", 100000]}) == "a b"


def test_provider_retries_bounded_and_caches_responses():
    retry_session = FakeSession(
        [
            FakeResponse(429, {"error": "slow down"}, headers={"Retry-After": "0"}),
            FakeResponse(200, OPENALEX_PAYLOAD),
        ]
    )
    sleeps = []
    provider = OpenAlexProvider(
        config=ProviderConfig(max_retries=2, cache_ttl=3600),
        session=retry_session,
        sleep=sleeps.append,
    )

    first = provider.search("climate health", limit=1)
    second = provider.search("climate health", limit=1)

    assert first.cached is False
    assert second.cached is True
    assert len(retry_session.calls) == 2
    assert len(sleeps) == 1

    failing_session = FakeSession(
        [
            FakeResponse(500, {}),
            FakeResponse(503, {}),
        ]
    )
    failing = OpenAlexProvider(
        config=ProviderConfig(max_retries=1, backoff_seconds=0.01),
        session=failing_session,
        sleep=lambda _seconds: None,
    )
    with pytest.raises(ProviderRequestError):
        failing.search("another query", limit=1)
    assert len(failing_session.calls) == 2

    invalid_json = FakeSession([InvalidJSONResponse(200, {})])
    provider_invalid = OpenAlexProvider(
        config=ProviderConfig(max_retries=0),
        session=invalid_json,
    )
    with pytest.raises(ProviderParseError):
        provider_invalid.search("third query", limit=1)


def test_crossref_provider_parses_and_sanitizes_fields():
    session = FakeSession([FakeResponse(200, CROSSREF_PAYLOAD)])
    provider = CrossrefProvider(
        config=ProviderConfig(mailto="contact@example.org", max_retries=0),
        session=session,
        sleep=lambda _seconds: None,
    )

    response = provider.search("title query", limit=4, year_from=2020, year_to=2024)

    source = response.sources[0]
    assert source["provider"] == "crossref"
    assert source["title"] == "A title"
    assert source["authors"] == ["Ada Lovelace", "Consortium"]
    assert source["year"] == 2023
    assert source["venue"] == "Journal Y"
    assert source["doi"] == "10.1000/XYZ"
    assert source["url"] == "https://doi.org/10.1000/XYZ"
    assert source["excerpt"] == "Abstract text."
    assert source["provider_ids"] == {"doi": "10.1000/XYZ"}
    assert source["source_type"] == "journal-article"
    params = session.calls[0]["params"]
    assert params["query.bibliographic"] == "title query"
    assert params["rows"] == 4
    assert params["filter"] == "from-pub-date:2020-01-01,until-pub-date:2024-12-31"

    malformed = CrossrefProvider(
        config=ProviderConfig(max_retries=0),
        session=FakeSession([FakeResponse(200, {"message": {"items": "bad"}})]),
    )
    assert malformed.search("q", limit=1).sources == []


def test_europepmc_provider_parses_and_builds_safe_urls():
    session = FakeSession([FakeResponse(200, EUROPEPMC_PAYLOAD)])
    provider = EuropePmcProvider(
        config=ProviderConfig(max_retries=0),
        session=session,
        sleep=lambda _seconds: None,
    )

    response = provider.search("climate health", limit=2, year_from=2020, year_to=2024)

    source = response.sources[0]
    assert source["provider"] == "europepmc"
    assert source["title"] == "EPMC paper"
    assert source["authors"] == ["Smith A", "Jones B"]
    assert source["venue"] == "Journal Z"
    assert source["year"] == 2022
    assert source["doi"] == "10.1000/epmc"
    assert source["url"] == "https://europepmc.org/article/MED/12345"
    assert source["excerpt"] == "Abstract text."
    assert source["provider_ids"]["europepmc"] == "12345"
    assert source["provider_ids"]["pmcid"] == "PMC777"
    assert source["source_type"] == "Research Article"
    query = session.calls[0]["params"]["query"]
    assert "PUB_YEAR:[2020 TO 2024]" in query

    malformed = EuropePmcProvider(
        config=ProviderConfig(max_retries=0),
        session=FakeSession([FakeResponse(200, {"resultList": "bad"})]),
    )
    assert malformed.search("q", limit=1).sources == []


def test_shared_sanitizers_and_registry():
    assert clean_text("<script>alert(1)</script> Hello\u0000 world") == "alert(1) Hello world"
    assert normalize_doi("https://doi.org/10.1000/AbC") == "10.1000/AbC"
    assert normalize_doi("not a doi at all") is None
    assert safe_http_url("javascript:alert(1)") is None
    assert safe_http_url("data:text/html,x") is None
    assert safe_http_url("https://example.org/ok") == "https://example.org/ok"

    config = ProviderConfig(timeout="bad", max_retries=99, backoff_seconds=-1, cache_ttl="x")
    assert config.timeout == 10.0
    assert config.max_retries == 5
    assert config.backoff_seconds == 0.0
    assert config.cache_ttl == 3600
    assert ProviderConfig(mailto="not-an-email").mailto is None
    assert ProviderConfig(mailto="user@example.org").mailto == "user@example.org"

    assert normalize_provider_names("OpenAlex, crossref, unknown, openalex") == [
        "openalex",
        "crossref",
    ]
    assert normalize_provider_names([]) == []
    builders = build_providers(["openalex", "crossref", "europepmc"])
    assert [provider.name for provider in builders] == ["openalex", "crossref", "europepmc"]
    assert isinstance(build_provider("europepmc"), EuropePmcProvider)
    with pytest.raises(ValueError):
        build_provider("unknown-provider")

    source = build_external_source(
        provider="openalex",
        title="<script>x</script> Real title",
        authors="Ada Lovelace, Alan Turing",
        year="2024",
        doi="https://doi.org/10.1/ABC",
        url="javascript:alert(1)",
        abstract=None,
    )
    assert source["title"] == "x Real title"
    assert source["origin"] == "external_provider"
    assert source["availability"] == "metadata_only"
    assert source["url"] == "https://doi.org/10.1/ABC"
    assert source["authors"] == ["Ada Lovelace", "Alan Turing"]
    # response schema accepts external records with safe metadata only
    record = normalize_source_record(source, "S1")
    assert record.origin == "external_provider"
    assert record.availability == "metadata_only"
    assert record.doi == "10.1/ABC"


def test_query_planner_extracts_year_bounds_and_bounded_queries():
    plan = plan_query(
        "What are the health effects of climate change since 2020?",
        providers=["OpenAlex", "crossref"],
    )
    assert plan.original_question.startswith("What are the health effects")
    assert plan.year_from == 2020
    assert plan.year_to is None
    assert plan.providers == ("openalex", "crossref")
    assert 1 <= len(plan.search_queries) <= 2
    assert "since 2020" not in plan.search_queries[0].lower()
    assert "climate" in plan.search_queries[0].lower()
    assert all(len(query) <= 400 for query in plan.search_queries)
    assert "climate" in plan.key_terms
    assert plan.source == "deterministic"
    assert plan.to_dict()["search_queries"] == list(plan.search_queries)

    assert detect_year_range("studies between 2018 and 2021") == (2018, 2021)
    assert detect_year_range("papers from 2019 to 2023") == (2019, 2023)
    assert detect_year_range("work before 2015") == (None, 2015)
    assert detect_year_range("no year here") == (None, None)

    single = plan_query("summarize evidence", max_queries=1)
    assert len(single.search_queries) == 1
    assert single.analysis_type == "paper_summary"

    comparison = plan_query("compare two studies of treatment response")
    assert comparison.analysis_type == "literature_comparison"

    gap = plan_query("What limitations and future research gaps exist?")
    assert gap.analysis_type == "gap_analysis"

    arabic = plan_query("ما هو تأثير العلاج على النتائج؟")
    assert "تأثير" in arabic.search_queries[0]
    assert arabic.original_question == "ما هو تأثير العلاج على النتائج؟"

    with pytest.raises(ValueError):
        plan_query("   ")


def test_external_search_is_disabled_by_default_and_parses_env(monkeypatch):
    for name in (
        "EXTERNAL_SEARCH_ENABLED",
        "EXTERNAL_SEARCH_PROVIDERS",
        "EXTERNAL_SEARCH_MAX_RESULTS",
        "EXTERNAL_SEARCH_TIMEOUT_SECONDS",
        "EXTERNAL_SEARCH_MAX_RETRIES",
        "EXTERNAL_SEARCH_CACHE_TTL_SECONDS",
        "EXTERNAL_SEARCH_MAILTO",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = load_external_search_settings()
    assert settings.enabled is False
    assert settings.providers == ("openalex", "crossref", "europepmc")
    result = search_external_sources("climate health", settings=settings)
    assert result["enabled"] is False
    assert result["sources"] == []
    assert result["errors"] == []

    monkeypatch.setenv("EXTERNAL_SEARCH_ENABLED", "true")
    monkeypatch.setenv("EXTERNAL_SEARCH_PROVIDERS", "OpenAlex, europepmc, bogus")
    monkeypatch.setenv("EXTERNAL_SEARCH_MAX_RESULTS", "999")
    monkeypatch.setenv("EXTERNAL_SEARCH_TIMEOUT_SECONDS", "0.1")
    monkeypatch.setenv("EXTERNAL_SEARCH_MAX_RETRIES", "-3")
    monkeypatch.setenv("EXTERNAL_SEARCH_CACHE_TTL_SECONDS", "120")
    monkeypatch.setenv("EXTERNAL_SEARCH_MAILTO", "user@example.org")
    configured = load_external_search_settings()
    assert configured.enabled is True
    assert configured.providers == ("openalex", "europepmc")
    assert configured.max_results == 10
    assert configured.timeout == 1.0
    assert configured.max_retries == 0
    assert configured.cache_ttl == 120
    assert configured.mailto == "user@example.org"


class StubProvider:
    def __init__(self, name, sources_by_query=None, *, error=None, cached=False):
        self.name = name
        self.sources_by_query = sources_by_query or {}
        self.error = error
        self.cached = cached
        self.calls = []

    def search(self, query, *, limit=5, year_from=None, year_to=None, use_cache=True):
        self.calls.append(
            {"query": query, "limit": limit, "year_from": year_from, "year_to": year_to}
        )
        if self.error:
            raise self.error
        sources = self.sources_by_query.get(query, [])
        return ProviderResponse(
            provider=self.name,
            query=query,
            sources=sources[:limit],
            cached=self.cached,
            raw_count=len(sources),
        )


def _external_source(**overrides):
    params = dict(
        provider="openalex",
        title="Shared paper",
        authors=["Ada Lovelace"],
        year=2024,
        venue="Journal X",
        doi="10.1000/Shared",
        url="https://example.org/shared",
        abstract="An abstract.",
        primary_id="W1",
    )
    params.update(overrides)
    return build_external_source(**params)


def test_search_service_fuses_dedupes_and_isolates_provider_errors():
    openalex_source = _external_source()
    crossref_source = _external_source(
        provider="crossref",
        provider_ids={"doi": "10.1000/Shared"},
        url="https://doi.org/10.1000/Shared",
    )
    openalex = StubProvider("openalex", {"climate health": [openalex_source]})
    crossref = StubProvider("crossref", {"climate health": [crossref_source]})
    failing = StubProvider("europepmc", error=RuntimeError("provider down"))
    settings = ExternalSearchSettings(
        enabled=True,
        providers=("openalex", "crossref", "europepmc"),
        max_results=3,
    )

    result = search_external_sources(
        "climate health",
        providers=["openalex", "crossref", "europepmc"],
        settings=settings,
        provider_instances={
            "openalex": openalex,
            "crossref": crossref,
            "europepmc": failing,
        },
    )

    assert result["enabled"] is True
    assert len(result["sources"]) == 1
    fused = result["sources"][0]
    assert fused["doi"] == "10.1000/Shared"
    assert sorted(fused["providers"]) == ["crossref", "openalex"]
    assert result["errors"] == ["Europe PMC: provider down"]
    assert result["providers"] == ["OpenAlex", "Crossref", "Europe PMC"]
    assert all(call["limit"] == 3 for call in openalex.calls)
    assert openalex.calls[0]["query"] == result["queries"][0]

    # A structured disallowed plan still produces a safe error result.
    empty_plan = search_external_sources(
        {"original_question": "", "search_queries": []},
        settings=settings,
        provider_instances={"openalex": openalex},
        providers=["openalex"],
    )
    assert empty_plan["sources"] == []
    assert empty_plan["errors"]


def test_search_service_uses_plan_queries_and_team_limits():
    plan = plan_query(
        "What are the effects of climate change on health since 2020?",
        max_queries=2,
    ).to_dict()
    assert len(plan["search_queries"]) == 2
    openalex = StubProvider(
        "openalex",
        {
            plan["search_queries"][0]: [_external_source()],
            plan["search_queries"][-1]: [
                _external_source(doi="10.1000/other", primary_id="W2", title="Other paper")
            ],
        },
    )
    settings = ExternalSearchSettings(enabled=True, providers=("openalex",), max_results=2)
    result = search_external_sources(
        plan,
        providers=["openalex"],
        settings=settings,
        provider_instances={"openalex": openalex},
    )
    assert [call["query"] for call in openalex.calls] == list(plan["search_queries"])
    assert all(call["year_from"] == 2020 for call in openalex.calls)
    assert len(result["sources"]) == 2


def test_fusion_preserves_local_chunks_and_enriches_metadata_only():
    local_one = {
        "doc_id": "DOC-1",
        "chunk_id": "DOC-1_1",
        "title": "Shared paper",
        "doi": "10.1000/Shared",
        "text": "first local passage",
        "origin": "local_library",
        "availability": "full_text",
        "source_type": "body_text",
    }
    local_two = {
        "doc_id": "DOC-1",
        "chunk_id": "DOC-1_2",
        "title": "Shared paper",
        "doi": "10.1000/Shared",
        "text": "second local passage",
        "origin": "local_library",
        "availability": "full_text",
        "source_type": "body_text",
    }
    external_match = _external_source(
        abstract="",
        authors=["External Author"],
        venue="External Journal",
        year=2021,
    )

    fused = fuse_sources([local_one, local_two], [external_match])

    assert [item["chunk_id"] for item in fused if item["origin"] == "local_library"] == [
        "DOC-1_1",
        "DOC-1_2",
    ]
    assert len([item for item in fused if item["origin"] == "external_provider"]) == 0
    first = fused[0]
    assert first["availability"] == "full_text"
    assert first["venue"] == "External Journal"
    assert "openalex" in first["providers"]

    external_a = _external_source(abstract="")
    external_b = _external_source(
        provider="crossref",
        abstract="Deep abstract text",
        provider_ids={"doi": "10.1000/shared"},
    )
    fused_external = fuse_sources([], [external_a, external_b])
    assert len(fused_external) == 1
    assert fused_external[0]["availability"] == "abstract"
    assert sorted(fused_external[0]["providers"]) == ["crossref", "openalex"]
    assert fused_external[0]["excerpt"] == "Deep abstract text"

    assert normalize_doi_key("https://doi.org/10.1/ABC ") == "10.1/abc"
    assert normalize_title_key("A long enough study title!") == "a long enough study title"


class FakeLLM:
    def __init__(self, content="Grounded summary."):
        self.calls = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


LOCAL_HIT = {
    "doc_id": "DOC-1",
    "chunk_id": "DOC-1_results_001",
    "title": "Local paper",
    "section": "Results",
    "page_number": 4,
    "text": "The intervention improved the measured outcome.",
    "source_type": "body_text",
}


def _graph_with_features(*, monkeypatch, llm, plan_fn=None, external_fn=None, hits=None, predict_fn=None):
    monkeypatch.setattr(nodes, "search_chunks", lambda **_kwargs: list(hits if hits is not None else [LOCAL_HIT]))
    return build_graph(
        embedding_client=object(),
        index=object(),
        chunks=list(hits or []),
        predict_fn=predict_fn,
        llm_client=llm,
        model="test-model",
        plan_query_fn=plan_fn,
        external_search_fn=external_fn,
    )


def test_graph_runs_planner_and_opt_in_external_search(monkeypatch):
    llm = FakeLLM()
    external_calls = []

    def fake_external(question, plan=None):
        external_calls.append((question, plan))
        source = _external_source(
            title="External abstract paper",
            doi="10.1000/ext",
            url="https://example.org/ext",
            abstract="External abstract finding.",
            primary_id="W9",
        )
        return {"enabled": True, "sources": [source], "errors": []}

    graph = _graph_with_features(
        monkeypatch=monkeypatch,
        llm=llm,
        plan_fn=plan_query,
        external_fn=fake_external,
    )
    result = graph.invoke(
        {
            "research_question": "What are the climate and health findings since 2020?",
            "use_external_search": True,
        }
    )

    assert result["search_queries"]
    assert result["query_plan"]["year_from"] == 2020
    assert external_calls and external_calls[0][1] == result["query_plan"]
    prompt = llm.calls[0]["messages"][1]["content"]
    assert "Source type: external scholarly metadata/abstract" in prompt
    assert "External abstract finding." in prompt
    assert "never present them as full-text" in prompt
    origins = [source["origin"] for source in result["sources"]]
    assert origins == ["local_library", "external_provider"]
    assert result["sources"][1]["availability"] == "abstract"
    assert result["sources"][1]["provider"] == "openalex"
    assert result["sources"][1]["url"] == "https://example.org/ext"


def test_graph_skips_external_search_without_explicit_opt_in_and_recovers_from_failure(monkeypatch):
    llm = FakeLLM()
    external_calls = []

    def fake_external(question, plan=None):
        external_calls.append(question)
        return {"enabled": True, "sources": [_external_source()], "errors": []}

    graph = _graph_with_features(
        monkeypatch=monkeypatch,
        llm=llm,
        plan_fn=plan_query,
        external_fn=fake_external,
    )
    result = graph.invoke({"research_question": "What does the local paper report?"})
    assert external_calls == []
    assert "Source type: external scholarly metadata/abstract" not in llm.calls[0]["messages"][1]["content"]
    assert [source["doc_id"] for source in result["sources"]] == ["DOC-1"]

    def failing_external(question, plan=None):
        raise RuntimeError("network unavailable")

    failing_graph = _graph_with_features(
        monkeypatch=monkeypatch,
        llm=FakeLLM(),
        plan_fn=plan_query,
        external_fn=failing_external,
    )
    failed = failing_graph.invoke(
        {
            "research_question": "What does the local paper report?",
            "use_external_search": True,
        }
    )
    assert failed["external_evidence"] == []
    assert failed["external_errors"] == ["External search failed: network unavailable"]
    assert [source["doc_id"] for source in failed["sources"]] == ["DOC-1"]
    assert "Grounded summary." in failed["final_report"]


def test_graph_fuses_duplicate_external_record_into_local_source(monkeypatch):
    llm = FakeLLM()
    local_hit = {
        **LOCAL_HIT,
        "title": "Local paper on intervention outcomes",
    }
    duplicate_external = _external_source(
        title="Local paper on intervention outcomes",
        doi="10.1000/local",
        venue="Enriched Venue",
    )

    def fake_external(question, plan=None):
        return {"enabled": True, "sources": [duplicate_external], "errors": []}

    graph = _graph_with_features(
        monkeypatch=monkeypatch,
        llm=llm,
        plan_fn=plan_query,
        external_fn=fake_external,
        hits=[local_hit],
    )
    result = graph.invoke(
        {
            "research_question": "What did the local paper find?",
            "use_external_search": True,
        }
    )
    assert len(result["sources"]) == 1
    assert result["sources"][0]["origin"] == "local_library"
    assert result["sources"][0]["chunk_id"] == "DOC-1_results_001"
    assert result["sources"][0]["venue"] == "Enriched Venue"
    assert "Source type: external scholarly metadata/abstract" not in llm.calls[0]["messages"][1]["content"]


def test_claim_verification_keeps_external_records_out_of_classified_context(monkeypatch):
    llm = FakeLLM()
    predictions = []

    def predict(claim, evidence):
        predictions.append(evidence)
        return {"label": "SUPPORT", "confidence": 0.8}

    def fake_external(question, plan=None):
        return {
            "enabled": True,
            "sources": [
                _external_source(
                    title="External should not be classed",
                    abstract="External abstract.",
                )
            ],
            "errors": [],
        }

    graph = _graph_with_features(
        monkeypatch=monkeypatch,
        llm=llm,
        plan_fn=plan_query,
        external_fn=fake_external,
        predict_fn=predict,
    )
    result = graph.invoke(
        {
            "research_question": "Does the claim hold?",
            "claim": "The intervention improved the measured outcome.",
            "intent": "claim_verification",
            "use_external_search": True,
        }
    )

    assert predictions == [LOCAL_HIT["text"]]
    prompt = llm.calls[0]["messages"][1]["content"]
    assert "External should not be classed" not in prompt
    assert "Source type: external scholarly metadata/abstract" not in prompt
    assert [source["doc_id"] for source in result["sources"]] == ["DOC-1"]


def test_graph_without_optional_callables_keeps_original_path(monkeypatch):
    llm = FakeLLM()
    graph = _graph_with_features(monkeypatch=monkeypatch, llm=llm)
    result = graph.invoke(
        {
            "research_question": "What did the paper find?",
            "use_external_search": True,
        }
    )
    assert result["final_report"] == "Grounded summary."
    assert "external_evidence" not in result
    assert "query_plan" not in result
    assert [source["doc_id"] for source in result["sources"]] == ["DOC-1"]


def test_runtime_wires_optional_features_by_flag(monkeypatch, tmp_path):
    from agent import runtime
    from ml import deberta_verifier

    monkeypatch.setattr(deberta_verifier, "predict_fn", lambda c, e: {"label": "NEI", "confidence": 0.5})
    monkeypatch.setattr(
        deberta_verifier,
        "predict_batch",
        lambda c, items: [{"label": "NEI", "confidence": 0.5} for _ in items],
    )
    monkeypatch.setattr(runtime, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(runtime, "initialize_embedding_client", lambda: object())
    monkeypatch.setattr(runtime, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(runtime, "load_vector_store", lambda _path: (object(), []))
    captured = {}
    monkeypatch.setattr(
        runtime,
        "build_graph",
        lambda **kwargs: captured.update(kwargs) or "graph",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")
    monkeypatch.setenv("FAISS_INDEX_PATH", str(tmp_path / "index"))
    monkeypatch.setenv("QUERY_PLANNING_ENABLED", "true")
    monkeypatch.setenv("EXTERNAL_SEARCH_ENABLED", "false")

    assert runtime.create_agent() == "graph"
    assert callable(captured["plan_query_fn"])
    assert captured["external_search_fn"] is None

    captured.clear()
    monkeypatch.setenv("EXTERNAL_SEARCH_ENABLED", "true")
    assert runtime.create_agent() == "graph"
    assert callable(captured["external_search_fn"])

    captured.clear()
    monkeypatch.setenv("QUERY_PLANNING_ENABLED", "false")
    monkeypatch.setenv("EXTERNAL_SEARCH_ENABLED", "false")
    assert runtime.create_agent() == "graph"
    assert captured["plan_query_fn"] is None
    assert captured["external_search_fn"] is None


def test_source_record_labels_external_sources_safely():
    from app.services.document_chat import source_record

    record = source_record(
        {
            "title": "External paper",
            "origin": "external_provider",
            "provider": "OpenAlex",
            "availability": "abstract",
            "doi": "10.1000/ext",
            "url": "https://example.org/ext",
            "publication_year": 2025,
            "authors": ["Ada Lovelace"],
            "text": "Abstract text.",
            "provider_ids": {"openalex": "W1"},
            "retrieved_at": "2026-01-01T00:00:00+00:00",
        },
        uploaded=False,
    )
    assert record["label"].startswith("External source · OpenAlex · External paper")
    assert record["origin"] == "external_provider"
    assert record["availability"] == "abstract"
    assert record["page_number"] is None
    assert record["provider"] == "OpenAlex"

    metadata_only = source_record(
        {
            "title": "No abstract",
            "origin": "external_provider",
            "provider": "Crossref",
            "availability": "full_text",
            "text": "",
        },
        uploaded=False,
    )
    assert metadata_only["availability"] == "metadata_only"
