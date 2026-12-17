"""OpenRouter-backed claim extraction service used by the review page."""

import os

from openai import OpenAI

from app.services.config import load_runtime_config
from ingestion.claim_extractor import extract_claims_from_document


def get_claim_extraction_runtime():
    """Build the configured OpenRouter client on explicit user request."""
    load_runtime_config()
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL")
    if not api_key:
        raise RuntimeError("OpenRouter is not configured. Add OPENROUTER_API_KEY to the local environment.")
    if not model:
        raise RuntimeError("Claim extraction model is not configured. Set OPENROUTER_MODEL.")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1"), model


def extract_document_claims(document, *, progress_callback=None, page_numbers=None, existing_result=None):
    client, model = get_claim_extraction_runtime()
    return extract_claims_from_document(
        document,
        llm_client=client,
        model=model,
        progress_callback=progress_callback,
        page_numbers=page_numbers,
        existing_result=existing_result,
    )
