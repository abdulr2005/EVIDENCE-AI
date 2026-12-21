from typing import Literal , TypedDict


EvidenceLabel = Literal["SUPPORT", "CONTRADICT", "NEI"]

class EvidenceItem(TypedDict, total=False):
    chunk_id: str
    doc_id: str
    title: str
    doi: str
    publication_year: int
    subject_areas: list[str]
    authors: list[str]
    venue: str
    url: str
    origin: str
    availability: str
    provider: str
    providers: list[str]
    provider_ids: dict
    retrieved_at: str
    source_type: str
    section: str
    page_number: int
    text: str
    excerpt: str
    similarity_score: float
    label: EvidenceLabel
    confidence: float | None
    probabilities: dict
    relevance_status: str
    relevance_score: float
    relevance_reason: str
    shared_entities: list[str]
    conflicting_entities: list[str]
    verification_status: str
    label_source: str
    needs_review: bool


class AgentState(TypedDict, total=False):
    research_question: str
    claim: str
    intent: str
    analysis_type: str
    conversation_history: list[dict]
    stream_generation: bool
    request_id: str

    search_queries: list[str]
    query_plan: dict
    use_external_search: bool
    structured_output: bool

    retrieved_evidence: list[EvidenceItem]
    external_evidence: list[EvidenceItem]
    external_sources: list[dict]
    external_errors: list[str]
    classified_evidence: list[EvidenceItem]
    excluded_evidence: list[EvidenceItem]

    supporting_evidence: list[EvidenceItem]
    contradicting_evidence: list[EvidenceItem]
    insufficient_evidence: list[EvidenceItem]

    sufficient_evidence: bool
    sufficiency_status: str
    uncovered_terms: list[str]

    final_report: str
    sources: list[EvidenceItem]

    errors: list[str]
