import os
import time

from agent.state import AgentState
from retrieval.retriever import search_chunks


def trace_event(event: str, **fields):
    """Lazy wrapper to avoid importing ``app.services`` during agent startup."""
    try:
        from app.services.research_trace import trace_event as _trace

        return _trace(event, **fields)
    except Exception:
        return None


def _stream_writer():
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:
        return None


def _emit_stream_event(event: dict) -> None:
    writer = _stream_writer()
    if writer is None:
        return
    try:
        writer(event)
    except Exception:
        return


def retrieve_node(
    state: AgentState,
    *,
    client,
    index,
    chunks,
    top_k: int = 5,
) -> dict:
    question = state.get("research_question") or state.get("claim")
    if not question:
        return {"retrieved_evidence": [], "errors": ["Research question is missing."]}
    _emit_stream_event(
        {
            "type": "status",
            "stage": "retrieve",
            "message": "Retrieving passages from the local research library...",
        }
    )
    try:
        evidence = search_chunks(
            query=question,
            client=client,
            index=index,
            chunks=chunks,
            top_k=top_k,
        )
    except Exception as exc:
        _emit_stream_event(
            {
                "type": "status",
                "stage": "retrieve",
                "message": f"Evidence retrieval failed: {exc}",
                "level": "error",
            }
        )
        return {"retrieved_evidence": [], "errors": [f"Evidence retrieval failed: {exc}"]}
    _emit_stream_event(
        {
            "type": "status",
            "stage": "retrieve",
            "message": f"Retrieved {len(evidence)} passages from the local research library.",
        }
    )
    return {"retrieved_evidence": evidence}


def plan_node(state: AgentState, *, plan_fn) -> dict:
    """Build a bounded search plan from the research question."""
    question = state.get("research_question") or state.get("claim")
    if not question:
        return {"query_plan": {}, "search_queries": []}
    _emit_stream_event(
        {
            "type": "status",
            "stage": "plan",
            "message": "Planning search queries for local and external retrieval...",
        }
    )
    try:
        try:
            raw_plan = plan_fn(question, history=state.get("conversation_history") or [])
        except TypeError:
            raw_plan = plan_fn(question)
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"Query planning failed: {exc}")
        _emit_stream_event(
            {
                "type": "status",
                "stage": "plan",
                "message": "Query planning failed; using the original question.",
                "level": "warning",
            }
        )
        return {
            "query_plan": {},
            "search_queries": [str(question)],
            "errors": errors,
        }

    if hasattr(raw_plan, "to_dict"):
        try:
            plan_dict = dict(raw_plan.to_dict())
        except Exception:
            plan_dict = None
    elif isinstance(raw_plan, dict):
        plan_dict = dict(raw_plan)
    else:
        plan_dict = None
    if plan_dict is None:
        plan_dict = {}
    raw_queries = plan_dict.get("search_queries")
    queries: list[str] = []
    if isinstance(raw_queries, (list, tuple)):
        for candidate in raw_queries:
            text = " ".join(str(candidate or "").split())
            if text and text not in queries:
                queries.append(text)
            if len(queries) >= 3:
                break
    if not queries:
        normalized = " ".join(str(plan_dict.get("normalized_query") or "").split())
        queries = [normalized or str(question)]
        plan_dict["search_queries"] = list(queries)
    _emit_stream_event(
        {
            "type": "status",
            "stage": "plan",
            "message": f"Prepared {len(queries)} search "
            + ("query." if len(queries) == 1 else "queries."),
        }
    )
    return {"query_plan": plan_dict, "search_queries": queries}


def external_source_to_evidence(source: dict) -> dict:
    year = source.get("publication_year") or source.get("year")
    text = source.get("excerpt") or source.get("text") or source.get("abstract") or ""
    provider = source.get("provider") or "external"
    providers = source.get("providers")
    if not isinstance(providers, list) or not providers:
        providers = [provider]
    availability = source.get("availability")
    if availability not in {"metadata_only", "abstract", "full_text"}:
        availability = "abstract" if text else "metadata_only"
    elif availability == "full_text":
        # External adapters return metadata/abstracts only, never verified PDFs.
        availability = "abstract" if text else "metadata_only"
    return {
        "doc_id": source.get("doc_id"),
        "chunk_id": source.get("chunk_id"),
        "title": source.get("title") or "Untitled",
        "authors": source.get("authors") or [],
        "venue": source.get("venue"),
        "journal": source.get("venue"),
        "doi": source.get("doi"),
        "publication_year": year,
        "url": source.get("url"),
        "section": source.get("section")
        or ("External abstract" if text else "External metadata"),
        "page_number": None,
        "text": str(text or ""),
        "excerpt": str(text or ""),
        "similarity_score": None,
        "label": None,
        "origin": "external_provider",
        "availability": availability,
        "provider": provider,
        "providers": providers,
        "provider_ids": source.get("provider_ids") or {},
        "retrieved_at": source.get("retrieved_at"),
        "source_type": source.get("source_type"),
    }


# Backwards-compatible private alias for existing callers/tests.
_external_source_to_evidence = external_source_to_evidence


def external_retrieve_node(state: AgentState, *, search_fn) -> dict:
    """Run optional external scholarly search with safe fallback on errors."""
    empty = {
        "external_evidence": [],
        "external_sources": [],
        "external_errors": [],
    }
    request_id = state.get("request_id")
    question = state.get("research_question") or state.get("claim")
    if not question:
        empty["external_errors"] = ["Research question is missing."]
        return empty
    if not state.get("use_external_search"):
        return empty

    _emit_stream_event(
        {
            "type": "status",
            "stage": "external_search",
            "message": "Searching external scholarly metadata providers...",
        }
    )
    trace_event(
        "external_providers_invoked",
        request_id=request_id,
        question_length=len(str(question)),
    )
    try:
        plan = state.get("query_plan") or None
        try:
            result = search_fn(question, plan=plan)
        except TypeError:
            result = search_fn(question)
    except Exception as exc:
        trace_event(
            "external_providers_failed",
            request_id=request_id,
            error_type=type(exc).__name__,
        )
        _emit_stream_event(
            {
                "type": "status",
                "stage": "external_search",
                "message": "External scholarly search was unavailable; continuing with local evidence.",
                "level": "warning",
            }
        )
        empty["external_errors"] = [f"External search failed: {exc}"]
        return empty

    if not isinstance(result, dict):
        empty["external_errors"] = ["External search returned an unexpected result."]
        return empty
    if result.get("enabled") is False:
        _emit_stream_event(
            {
                "type": "status",
                "stage": "external_search",
                "message": "External scholarly search is disabled; continuing with local evidence.",
                "level": "warning",
            }
        )
        return empty

    sources = [item for item in (result.get("sources") or []) if isinstance(item, dict)]
    errors = [
        str(item)
        for item in (result.get("errors") or [])
        if str(item or "").strip()
    ]
    evidence = [external_source_to_evidence(item) for item in sources]
    trace_event(
        "external_providers_completed",
        request_id=request_id,
        source_count=len(evidence),
        error_count=len(errors),
        providers=list(result.get("providers") or [])[:10],
    )
    if errors:
        _emit_stream_event(
            {
                "type": "status",
                "stage": "external_search",
                "message": (
                    "Some external providers were unavailable"
                    + (f" ({len(errors)} issue{'s' if len(errors) != 1 else ''})" if len(errors) > 1 else "")
                    + "; continuing with available evidence."
                ),
                "level": "warning",
            }
        )
    if evidence:
        _emit_stream_event(
            {
                "type": "status",
                "stage": "external_search",
                "message": (
                    f"Retrieved {len(evidence)} external metadata/abstract "
                    f"record{'s' if len(evidence) != 1 else ''}."
                ),
            }
        )
        # Emit the retrieved external records as a custom event so the UI can
        # surface them immediately, independent of whether answer synthesis
        # later succeeds or fails. Provider searches must never be hidden by a
        # generation failure.
        _emit_stream_event(
            {
                "type": "external_sources",
                "stage": "external_search",
                "message": f"{len(evidence)} external record(s) retrieved.",
                "sources": evidence,
            }
        )
    else:
        _emit_stream_event(
            {
                "type": "status",
                "stage": "external_search",
                "message": "No external records matched; continuing with local evidence.",
            }
        )
    return {
        "external_evidence": evidence,
        "external_sources": sources,
        "external_errors": errors,
    }


def _validated_prediction(prediction) -> tuple[str, float]:
    if not isinstance(prediction, dict):
        raise ValueError("ML verifier must return a mapping.")
    label = prediction.get("label")
    if "confidence" not in prediction:
        raise ValueError("ML verifier response must include confidence.")
    confidence = float(prediction["confidence"])
    if label not in {"SUPPORT", "CONTRADICT", "NEI"}:
        raise ValueError(f"Invalid classification label: {label}")
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")
    return label, confidence


def classify_node(state: AgentState, *, predict_fn=None, predict_batch_fn=None) -> dict:
    """Gate retrieved passages by relevance, then adapt the ML callable contract."""
    from app.services.relevance import assess_evidence_relevance

    claim = state.get("claim") or state.get("research_question")
    if not claim or not claim.strip():
        raise ValueError("Claim is missing.")

    evidence_items = state.get("retrieved_evidence", [])
    if not evidence_items:
        return {
            "classified_evidence": [],
            "excluded_evidence": [],
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "insufficient_evidence": [],
        }

    _emit_stream_event(
        {
            "type": "status",
            "stage": "classify",
            "message": "Checking passage relevance before local classification...",
        }
    )
    assessed = assess_evidence_relevance(claim.strip(), evidence_items)
    relevant = [item for item in assessed if item["relevance_status"] == "relevant"]
    excluded = [
        {
            **item,
            "verification_status": "excluded_irrelevant",
            "excluded_reason": item["relevance_reason"],
        }
        for item in assessed
        if item["relevance_status"] == "irrelevant"
    ]

    predictions = []
    if relevant:
        if predict_batch_fn is not None:
            predictions = predict_batch_fn(claim, [item["text"] for item in relevant])
        elif predict_fn is not None:
            predictions = [predict_fn(claim, item["text"]) for item in relevant]
        else:
            raise ValueError("No ML verifier adapter is configured.")
        if len(predictions) != len(relevant):
            raise ValueError("ML verifier prediction count does not match evidence count.")

    classified = []
    supporting = []
    contradicting = []
    insufficient = []
    prediction_iter = iter(predictions)
    for item in assessed:
        status = item["relevance_status"]
        if status == "irrelevant":
            continue
        if status == "ambiguous":
            gated = {
                **item,
                "label": "NEI",
                "confidence": None,
                "probabilities": {},
                "verification_status": "needs_review",
                "label_source": "relevance_gate",
                "needs_review": True,
            }
            classified.append(gated)
            insufficient.append(gated)
            continue
        label, confidence = _validated_prediction(next(prediction_iter))
        classified_item = {
            **item,
            "label": label,
            "confidence": confidence,
            "verification_status": "classified",
            "label_source": "deberta",
        }
        classified.append(classified_item)
        {"SUPPORT": supporting, "CONTRADICT": contradicting, "NEI": insufficient}[label].append(
            classified_item
        )

    _emit_stream_event(
        {
            "type": "status",
            "stage": "classify",
            "message": (
                f"Relevance gate: {len(relevant)} relevant, {len(excluded)} excluded, "
                f"{sum(1 for item in classified if item.get('label_source') == 'relevance_gate')} "
                "needs review passages."
            ),
        }
    )
    return {
        "classified_evidence": classified,
        "excluded_evidence": excluded,
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "insufficient_evidence": insufficient,
    }


def _insufficient_claim_verification_report(state: AgentState) -> str:
    excluded_count = len(state.get("excluded_evidence") or [])
    review_count = sum(
        1
        for item in (state.get("classified_evidence") or [])
        if item.get("verification_status") == "needs_review"
    )
    if review_count and not excluded_count:
        return (
            "Insufficient evidence: the retrieved passages could not be confirmed as "
            "relevant to this claim and were marked for manual review. The local "
            "verifier was not applied, which does not mean the claim is false."
        )
    return (
        "Insufficient evidence: no retrieved passage was judged relevant to this claim, "
        "so the local verifier was not applied. This does not mean the claim is false."
    )


def _collect_sources(evidence_items: list[dict]) -> list[dict]:
    sources = []
    seen_chunks = set()
    for item in evidence_items:
        origin = item.get("origin") or "local_library"
        if origin not in {"local_library", "uploaded_document", "external_provider"}:
            origin = "local_library"
        key = item.get("chunk_id") or (item.get("doc_id"), item.get("section"), item.get("text"))
        if key in seen_chunks:
            continue
        seen_chunks.add(key)
        availability = item.get("availability")
        if availability not in {"metadata_only", "abstract", "full_text"}:
            if origin == "external_provider":
                availability = (
                    "abstract"
                    if (item.get("text") or item.get("excerpt"))
                    else "metadata_only"
                )
            else:
                availability = (
                    "abstract" if item.get("source_type") == "abstract" else "full_text"
                )
        year = item.get("publication_year") or item.get("year")
        excerpt = item.get("text") or item.get("excerpt") or item.get("abstract") or ""
        if origin == "external_provider" and availability == "full_text":
            availability = "abstract" if excerpt.strip() else "metadata_only"
        record = {
            "doc_id": item.get("doc_id"),
            "title": item.get("title", ""),
            "authors": item.get("authors") or [],
            "venue": item.get("venue") or item.get("journal"),
            "doi": item.get("doi"),
            "year": year,
            "publication_year": year,
            "section": item.get("section"),
            "chunk_id": item.get("chunk_id"),
            "page_number": item.get("page_number"),
            "excerpt": excerpt,
            "source_type": item.get("source_type"),
            "origin": origin,
            "availability": availability,
            "url": item.get("url"),
            "provider": item.get("provider"),
            "providers": item.get("providers") or (
                [item.get("provider")] if item.get("provider") else []
            ),
            "provider_ids": item.get("provider_ids") or {},
            "retrieved_at": item.get("retrieved_at"),
            "label": item.get("label"),
            "confidence": item.get("confidence"),
            "verification_status": item.get("verification_status"),
            "relevance_status": item.get("relevance_status"),
        }
        sources.append(record)
    return sources


def _delta_text(chunk) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) if message is not None else None
    else:
        content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


_STRUCTURED_JSON_INSTRUCTION = (
    "\n\nOutput format: respond with a single JSON object and nothing else, shaped as "
    '{"schema_version": "1.0", "language": "en|ar|mixed", "blocks": [...], "sources": []}. '
    "Allowed block types: summary {text}; heading {level, text}; paragraph {text}; "
    "list {ordered, items}; table {columns, rows}; code {language, code}; math {latex}; "
    "callout {tone: note|info|warning|success, text}. "
    "Do not wrap the JSON in prose or code fences. If you cannot produce valid JSON, "
    "answer in plain Markdown instead."
)


def _generation_max_tokens() -> int:
    """Bounded completion budget so reasoning models still emit visible content."""
    import os

    try:
        value = int(os.getenv("GENERATION_MAX_TOKENS", "4000"))
    except (TypeError, ValueError):
        value = 4000
    return min(max(value, 64), 8000)


def _generation_temperature() -> float:
    import os

    try:
        value = float(os.getenv("GENERATION_TEMPERATURE", "0.2"))
    except (TypeError, ValueError):
        value = 0.2
    return min(max(value, 0.0), 2.0)


def _generation_timeout() -> float:
    """Per OpenRouter call timeout (seconds). Bounds a stalled/empty stream."""
    import os

    try:
        value = float(os.getenv("GENERATION_TIMEOUT_SECONDS", "60"))
    except (TypeError, ValueError):
        value = 60.0
    return min(max(value, 10.0), 600.0)


def _request_timeout() -> float:
    """Overall wall-clock budget for one generation request (seconds)."""
    import os

    try:
        value = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))
    except (TypeError, ValueError):
        value = 120.0
    return min(max(value, 10.0), 600.0)


def _completion_is_empty(response: object) -> bool:
    """True when a completion carries no visible content (reasoning-only)."""
    try:
        choices = getattr(response, "choices", None)
        if not choices:
            return True
        content = getattr(choices[0].message, "content", None)
        return not str(content or "").strip()
    except Exception:
        return True


def generate_node(state: AgentState, *, llm_client, model: str) -> dict:
    from agent.prompts import SYSTEM_PROMPT

    question = state.get("research_question") or state.get("claim")
    if not question:
        return {"final_report": "Please provide a research question.", "sources": []}

    classified_present = "classified_evidence" in state
    if classified_present:
        classified_items = list(state.get("classified_evidence") or [])
        evidence_items = [
            item
            for item in classified_items
            if item.get("verification_status") != "needs_review"
        ]
        if state.get("intent") == "claim_verification" and not evidence_items:
            return {
                "final_report": _insufficient_claim_verification_report(state),
                "sources": [],
            }
    else:
        evidence_items = list(state.get("retrieved_evidence") or [])

    external_items = [
        item for item in (state.get("external_evidence") or []) if isinstance(item, dict)
    ]
    # Verified claim classification is local-only: external metadata/abstracts
    # are never mixed into classified verification evidence.
    if state.get("intent") == "claim_verification" and classified_present:
        external_items = []

    if not evidence_items and not external_items:
        errors = state.get("errors", [])
        detail = f" Retrieval detail: {errors[-1]}" if errors else ""
        return {
            "final_report": (
                "I could not retrieve relevant evidence from the local research corpus. "
                "No evidence-grounded answer can be provided." + detail
            ),
            "sources": [],
        }

    if external_items:
        from app.services.evidence_fusion import fuse_sources

        context_items = fuse_sources(evidence_items, external_items)
    else:
        context_items = evidence_items

    # Build the same deduplicated, ordered source list that the answer will
    # cite, so prompt labels [S1]..[Sn] map 1:1 to the displayed source cards.
    source_records = _collect_sources(context_items)

    evidence_context = []
    has_external = False
    for index, item in enumerate(source_records, start=1):
        source_label = f"S{index}"
        if item.get("origin") == "external_provider":
            has_external = True
            metadata_lines = []
            authors = item.get("authors") or []
            if authors:
                metadata_lines.append(
                    "Authors: " + ", ".join(str(author) for author in authors[:12])
                )
            year = item.get("publication_year") or item.get("year")
            if year:
                metadata_lines.append(f"Year: {year}")
            if item.get("venue"):
                metadata_lines.append(f"Venue: {item.get('venue')}")
            if item.get("doi"):
                metadata_lines.append(f"DOI: {item.get('doi')}")
            provider = item.get("provider") or "external provider"
            external_excerpt = (
                item.get("excerpt")
                or "(metadata only; no abstract supplied)"
            )
            evidence_context.append(
                f"Source {source_label} — Source type: external scholarly metadata/abstract "
                "(not in local corpus; not claim-verified)\n"
                f"Document ID: {item.get('doc_id', 'not available')}\n"
                f"Title: {item.get('title', 'not available')}\n"
                f"Provider: {provider}\n"
                + ("\n".join(metadata_lines) + "\n" if metadata_lines else "")
                + f"Section: {item.get('section', 'not available')}\n"
                "Page: not available\n"
                f"Chunk ID: {item.get('chunk_id', 'not available')}\n"
                f"Classification: {item.get('label') or 'not run'}\n"
                f"Evidence excerpt:\n{external_excerpt}"
            )
            continue
        review_note = (
            " (needs manual review; relevance unclear)"
            if item.get("verification_status") == "needs_review"
            else ""
        )
        evidence_context.append(
            f"Source {source_label}\n"
            f"Document ID: {item.get('doc_id', 'not available')}\n"
            f"Availability: {item.get('availability') or 'full_text'}\n"
            f"Title: {item.get('title', 'not available')}\n"
            f"Section: {item.get('section', 'not available')}\n"
            f"Page: {item.get('page_number') or 'not available'}\n"
            f"Chunk ID: {item.get('chunk_id', 'not available')}\n"
            f"Classification: {item.get('label') or 'not run'}{review_note}\n"
            f"Evidence excerpt:\n{item.get('excerpt', '')}"
        )

    from app.services.local_evidence import audit_citations

    source_summary = audit_citations("", source_records)
    user_prompt = (
        f"Research question:\n{question}\n\n"
        f"Requested analysis type: {state.get('analysis_type', 'research_question')}\n"
        f"Retrieved evidence accounting: {source_summary['passage_count']} passage(s) "
        f"from {source_summary['unique_doc_count']} unique document(s) "
        f"({source_summary['full_text_count']} full-text, "
        f"{source_summary['abstract_count']} abstract-only).\n\n"
        "Retrieved evidence:\n"
        + "\n\n---\n\n".join(evidence_context)
        + "\n\nWrite a concise structured research summary using only these passages. "
        "Start with a 1-3 sentence summary paragraph, then organize the detail with "
        "short Markdown headings (##). Use a Markdown table only for real comparisons "
        "or numeric data, fenced code blocks for code, and LaTeX between $$ for "
        "equations. Cite sources inline using their labels, e.g. [S1], [S2], and "
        "never invent labels that are not listed above. Only attach a citation [S#] "
        "when that exact passage explicitly supports the statement. Do NOT use "
        "general pretrained model knowledge to fill gaps or present unsupported "
        "claims as findings established by local sources. Distinguish source facts "
        "from your synthesis. Discuss disagreement or limitations only when supported. "
        "Describe gaps only as gaps in this retrieved corpus, never as globally "
        "established. Do not invent page numbers or references. Treat multiple "
        "passages from one document as within-paper evidence, not independent "
        "replications."
    )
    sufficiency_status = str(state.get("sufficiency_status") or "").strip().upper()
    uncovered_terms = [
        str(term).strip()
        for term in (state.get("uncovered_terms") or [])
        if str(term).strip()
    ]
    if sufficiency_status == "INSUFFICIENT" and not has_external:
        missing_line = (
            f" Missing or weakly covered terms detected: {', '.join(uncovered_terms[:15])}."
            if uncovered_terms
            else ""
        )
        user_prompt += (
            "\n\nLOCAL EVIDENCE STATUS: INSUFFICIENT (external search declined). "
            "The retrieved local passages do NOT adequately support this question."
            f"{missing_line} Strictly follow these rules: "
            "(1) Explicitly state that the retrieved local passages do not establish "
            "the requested claims or technical details. "
            "(2) Do NOT supplement with general background or pretrained textbook "
            "knowledge, and do NOT cite a loosely related passage as proof of a claim "
            "it does not contain. "
            "(3) Briefly describe only what the retrieved passages actually discuss "
            "and clearly list which requested parts remain unsupported in the local corpus."
        )
    elif sufficiency_status == "PARTIALLY_SUFFICIENT" and not has_external:
        missing_line = (
            f" Uncovered or weakly covered terms detected: {', '.join(uncovered_terms[:15])}."
            if uncovered_terms
            else ""
        )
        user_prompt += (
            "\n\nLOCAL EVIDENCE STATUS: PARTIALLY_SUFFICIENT. "
            "The retrieved local passages directly support part of this question, "
            "while other requested dimensions are missing or weakly covered."
            f"{missing_line} Answer all supported dimensions using ONLY the supplied "
            "passages with inline [S#] citations, then include a short section titled "
            "'## Not covered in retrieved local passages' listing the uncovered parts. "
            "Do NOT invent or fill missing details from general model knowledge."
        )
    if state.get("structured_output"):
        user_prompt += _STRUCTURED_JSON_INSTRUCTION
    if has_external:
        user_prompt += (
            " External records are metadata or abstracts supplied by external "
            "scholarly indices. Label them as external sources, never present "
            "them as full-text or claim-verified evidence, and never invent "
            "methods, results, page numbers, or identifiers missing from a record."
        )
    analysis_guidance = {
        "paper_summary": (
            " Summarize the reported objectives, methods, findings, and limitations "
            "only where those details appear in the passages."
        ),
        "literature_comparison": (
            " Compare papers by objective, method, finding, and stated limitation "
            "where the retrieved sources provide those details. Attribute each point "
            "to its document ID and explain supported conflicts."
        ),
        "gap_analysis": (
            " Separate author-stated limitations from potential gaps inferred from "
            "these retrieved passages. State that the indexed corpus cannot establish "
            "whether a gap exists across all literature."
        ),
    }
    user_prompt += analysis_guidance.get(state.get("analysis_type"), "")
    history = state.get("conversation_history", [])[-6:]
    if history:
        prior_turns = []
        for turn in history:
            role = turn.get("role")
            content = str(turn.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                prior_turns.append(f"{role.title()}: {content[:3000]}")
        if prior_turns:
            user_prompt += (
                "\n\nConversation context (context only; cite only current retrieved evidence):\n"
                + "\n".join(prior_turns)
            )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    _emit_stream_event(
        {
            "type": "status",
            "stage": "generate",
            "message": f"Generating answer with {model}...",
        }
    )

    from app.services.generation_errors import (
        complete_with_bounded_retries,
        format_generation_error,
        reasoning_control_body,
        stream_text_with_bounded_retries,
    )

    request_id = state.get("request_id")
    reasoning_body = reasoning_control_body()
    max_tokens = _generation_max_tokens()
    temperature = _generation_temperature()
    timeout = _generation_timeout()
    deadline = time.monotonic() + _request_timeout()
    trace_event(
        "generation_invoked",
        request_id=request_id,
        model=model,
        stream=bool(state.get("stream_generation")),
        max_tokens=max_tokens,
        local_evidence_count=len(evidence_items),
        external_evidence_count=len(external_items),
        reasoning_disabled="reasoning" in reasoning_body,
    )
    report = ""
    if state.get("stream_generation"):
        writer = _stream_writer()
        chunks: list[str] = []

        def _on_retry(exc, delay, attempt):
            _emit_stream_event(
                {
                    "type": "status",
                    "stage": "generate",
                    "message": (
                        "Transient generation error; retrying in "
                        f"{delay:.0f}s (retry {attempt})."
                    ),
                }
            )

        try:
            for text in stream_text_with_bounded_retries(
                lambda: llm_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    timeout=timeout,
                    extra_body=reasoning_body,
                ),
                _delta_text,
                on_retry=_on_retry,
                retry_on_empty=True,
                deadline=deadline,
            ):
                chunks.append(text)
                if writer is not None:
                    writer({"type": "token", "text": text})
            report = "".join(chunks)
        except TimeoutError:
            partial = "".join(chunks).strip()
            message = "The answer generation took too long and was stopped. Please retry with a shorter question or switch OPENROUTER_MODEL to the free router."
            _emit_stream_event(
                {"type": "error", "stage": "generate", "message": message}
            )
            trace_event(
                "generation_failed",
                request_id=request_id,
                reason="timeout",
                partial_chars=len(partial),
            )
            return {
                "final_report": (partial + "\n\n_(Generation was interrupted: timeout)_").strip()
                if partial
                else message,
                "sources": source_records if partial else [],
            }
        except Exception as exc:
            message = format_generation_error(exc, model=model)
            partial = "".join(chunks).strip()
            if partial:
                _emit_stream_event(
                    {
                        "type": "status",
                        "stage": "generate",
                        "message": message,
                        "level": "warning",
                    }
                )
                trace_event(
                    "generation_failed",
                    request_id=request_id,
                    reason="exception_with_partial",
                    error_type=type(exc).__name__,
                    partial_chars=len(partial),
                )
                return {
                    "final_report": partial
                    + f"\n\n_(Generation was interrupted: {message})_",
                    "sources": source_records,
                }
            _emit_stream_event(
                {"type": "error", "stage": "generate", "message": message}
            )
            trace_event(
                "generation_failed",
                request_id=request_id,
                reason="exception",
                error_type=type(exc).__name__,
            )
            return {"final_report": message, "sources": []}
    else:
        try:
            response = complete_with_bounded_retries(
                lambda: llm_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    extra_body=reasoning_body,
                ),
                retry_on_empty=True,
                is_empty=_completion_is_empty,
                deadline=deadline,
            )
            choices = getattr(response, "choices", None) or []
            report = choices[0].message.content if choices else ""
        except TimeoutError:
            message = "The answer generation took too long and was stopped. Please retry with a shorter question or switch OPENROUTER_MODEL to the free router."
            _emit_stream_event(
                {"type": "error", "stage": "generate", "message": message}
            )
            trace_event(
                "generation_failed",
                request_id=request_id,
                reason="timeout",
            )
            return {"final_report": message, "sources": []}
        except Exception as exc:
            message = format_generation_error(exc, model=model)
            _emit_stream_event(
                {"type": "error", "stage": "generate", "message": message}
            )
            trace_event(
                "generation_failed",
                request_id=request_id,
                reason="exception",
                error_type=type(exc).__name__,
            )
            return {"final_report": message, "sources": []}

    if not report or not report.strip():
        message = (
            "The model returned an empty answer. The selected model may have spent "
            "its token budget on internal reasoning; retry, raise GENERATION_MAX_TOKENS, "
            "or switch OPENROUTER_MODEL (for example to the free router 'openrouter/free')."
        )
        _emit_stream_event(
            {"type": "error", "stage": "generate", "message": message}
        )
        trace_event(
            "generation_failed",
            request_id=request_id,
            reason="empty_answer",
        )
        return {"final_report": message, "sources": []}

    if state.get("intent") == "claim_verification" and not state.get("classified_evidence"):
        report = (
            "The ML claim-verification component is not connected, so this is a "
            "source-based summary and not a claim-verification result.\n\n" + report
        )

    citation_audit = audit_citations(report.strip(), source_records)
    trace_event(
        "generation_succeeded",
        request_id=request_id,
        report_chars=len(report.strip()),
        source_count=len(source_records),
        unique_doc_count=citation_audit["unique_doc_count"],
        cited_ids=citation_audit["cited_ids"],
        invalid_cited_ids=citation_audit["invalid_cited_ids"],
    )
    return {
        "final_report": report.strip(),
        "sources": source_records,
    }
