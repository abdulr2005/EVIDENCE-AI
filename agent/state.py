"""Shared state schema for the EVIDENCE AI agent."""

from typing import Any, TypedDict


class EvidenceItem(TypedDict, total=False):
    doc_id: str
    title: str
    text: str
    score: float
    label: str
    confidence: float


class AgentState(TypedDict, total=False):
    claim: str
    retrieved_evidence: list[EvidenceItem]
    classified_evidence: list[EvidenceItem]
    sufficient_evidence: bool
    answer: str
    citations: list[str]
    error: str | None
