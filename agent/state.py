from typing import Literal , TypedDict


EvidenceLabel = Literal["SUPPORT", "CONTRADICT", "NEI"]

class EvidenceItem(TypedDict, total=False):
    chunk_id: str
    doc_id: str
    title: str
    doi: str
    publication_year: int
    subject_areas: list[str]
    section: str
    page_number: int
    text: str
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

    retrieved_evidence: list[EvidenceItem]
    classified_evidence: list[EvidenceItem]
    excluded_evidence: list[EvidenceItem]

    supporting_evidence: list[EvidenceItem]
    contradicting_evidence: list[EvidenceItem]
    insufficient_evidence: list[EvidenceItem]

    sufficient_evidence: bool

    final_report: str
    sources: list[EvidenceItem]

    errors: list[str]
