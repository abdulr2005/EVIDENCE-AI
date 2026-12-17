import csv
import io
import json
from types import SimpleNamespace

import pytest

from ingestion.claim_extractor import (
    claims_to_csv,
    claims_to_json,
    build_claim_extraction_prompt,
    extract_claims_from_document,
    extract_claims_from_page,
    normalize_source_text,
)


def response(content, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=finish,
        message=SimpleNamespace(content=content),
    )])


class MockLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def claim(text, excerpt, role="main_finding", attribution="authors"):
    return {"claim_text": text, "source_excerpt": excerpt, "claim_role": role, "attribution": attribution}


def doc(*pages):
    return {"file_name": "study.pdf", "page_count": len(pages), "pages": [
        {"page_number": i, "text": page} for i, page in enumerate(pages, 1)
    ]}


def test_valid_claim_extraction_and_page_number():
    source = "The treatment reduced risk by 20 percent."
    llm = MockLLM([response(json.dumps([claim("Treatment reduced risk by 20 percent.", source)]))])
    result = extract_claims_from_page(source, 4, llm_client=llm, model="mock")
    assert result[0]["source_page"] == 4
    assert result[0]["claim_id"] == "P004_C001"
    assert result[0]["source_match_status"] == "verified"


def test_multiple_pages_empty_page_and_partial_failure():
    llm = MockLLM([
        response(json.dumps([claim("Finding A was clearly observed.", "Finding A was observed.")])),
        response("not json"), response("still not json"), response("truncated"),
    ])
    # First response is page 1, page 2 is skipped, page 3 fails after bounded retries.
    result = extract_claims_from_document(doc("Finding A was observed.", "  ", "Finding C was observed."), llm_client=llm, model="mock")
    assert result["processed_pages"] == [1]
    assert result["failed_pages"][0]["page_number"] == 3
    assert result["claims"][0]["source_page"] == 1


def test_empty_response_gets_one_controlled_retry():
    llm = MockLLM([response(""), response("[]")])
    result = extract_claims_from_document(doc("A sufficiently long research finding exists here."), llm_client=llm, model="mock")
    assert result["failed_pages"] == []
    assert result["claims"] == []
    assert llm.calls == 2


def test_truncated_response_gets_one_retry_and_never_succeeds_silently():
    llm = MockLLM([response('[{"claim_text":', "length"), response('[{"claim_text":', "length")])
    result = extract_claims_from_document(doc("A sufficiently long research finding exists here."), llm_client=llm, model="mock")
    assert result["failed_pages"][0]["page_number"] == 1
    assert "incomplete" in result["failed_pages"][0]["reason"]
    assert result["processed_pages"] == []
    assert llm.calls == 2


def test_invalid_math_escape_is_retried_and_escaped_math_is_accepted():
    source = r"The formula \alpha is used in the derivation."
    malformed = r'[{"claim_text":"The formula \alpha is used in the derivation.","source_excerpt":"The formula \\alpha is used in the derivation.","claim_role":"supporting_finding","attribution":"authors"}]'
    correct = response(json.dumps([claim(source, source, role="supporting_finding")]))
    llm = MockLLM([response(malformed), correct])
    result = extract_claims_from_document(doc(source), llm_client=llm, model="mock")
    assert result["failed_pages"] == []
    assert result["source_matched_claims"] == 1
    assert llm.calls == 2


def test_json_response_must_not_be_wrapped_in_markdown_fence():
    fenced = response("```json\n[]\n```")
    result = extract_claims_from_document(doc("A sufficiently long research finding exists here."), llm_client=MockLLM([fenced, fenced]), model="mock")
    assert result["failed_pages"]


@pytest.mark.parametrize("invalid_json", [
    "[NaN]",
    '[{"claim_text":"one","claim_text":"two"}]',
])
def test_nonstandard_constants_and_duplicate_json_keys_are_retried(invalid_json):
    llm = MockLLM([response(invalid_json), response("[]")])
    result = extract_claims_from_document(
        doc("A sufficiently long research finding exists here."), llm_client=llm, model="mock"
    )
    assert result["failed_pages"] == []
    assert result["claims"] == []
    assert llm.calls == 2


@pytest.mark.parametrize("text", [
    "The treatment reduced risk [condition implied by context].",
    "The treatment reduced risk [conditions hold].",
    "The treatment reduced risk [inserted explanation].",
    "The treatment reduced risk for",
    "Because treatment reduced risk for patients.",
])
def test_placeholder_and_incomplete_claims_are_rejected(text):
    source = "The supplied source sentence supports this claim."
    llm = MockLLM([response(json.dumps([claim(text, source)]))])
    result = extract_claims_from_document(doc(source), llm_client=llm, model="mock")
    assert result["claims"] == []
    assert result["rejected_candidates"]


def test_regression_rejects_incomplete_law_equation_and_dp_sentences_with_matching_sources():
    candidates = [
        claim(
            "The probability follows according to the law.",
            "The probability follows according to the law.",
        ),
        claim(
            "The algorithm updates its state while concurrently performing DP.",
            "The algorithm updates its state while concurrently performing DP.",
        ),
        claim(
            "The normalized quantity is given by.",
            "The normalized quantity is given by.",
        ),
    ]
    page_text = " ".join(item["source_excerpt"] for item in candidates)
    result = extract_claims_from_document(
        doc("", page_text),
        llm_client=MockLLM([response(json.dumps(candidates))]),
        model="mock",
    )
    assert result["claims"] == []
    assert len(result["rejected_candidates"]) == 3
    assert all(item["page_number"] == 2 for item in result["rejected_candidates"])
    assert all(item["source_match_status"] == "matched" for item in result["rejected_candidates"])
    assert all("complete" in item["reason"] or "fragment" in item["reason"] for item in result["rejected_candidates"])


def test_p002_c008_math_with_corrupted_symbols_is_rejected_even_when_excerpt_matches():
    claim_text = "The state transition satisfies x � y = 0."
    source = "The state transition satisfies x � y = 0."
    result = extract_claims_from_document(
        doc("", source),
        llm_client=MockLLM([response(json.dumps([claim(claim_text, source)]))]),
        model="mock",
    )
    rejected = result["rejected_candidates"][0]
    assert result["claims"] == []
    assert rejected["page_number"] == 2
    assert rejected["source_match_status"] == "matched"
    assert "corrupted or unreadable notation" in rejected["reason"]


def test_broken_mathematical_operator_is_rejected_but_decimal_equation_is_accepted():
    broken = "The estimated value satisfies x =."
    valid = "The estimated value x = 0.05 is positive for this sample."
    llm = MockLLM([
        response(json.dumps([claim(broken, broken)])),
        response(json.dumps([claim(valid, valid)])),
    ])
    result = extract_claims_from_document(doc(broken, valid), llm_client=llm, model="mock")
    assert result["rejected_candidates"][0]["page_number"] == 1
    assert any(
        phrase in result["rejected_candidates"][0]["reason"]
        for phrase in ("broken mathematical operator", "required equation")
    )
    assert result["claims"][0]["source_page"] == 2


def test_unbalanced_mathematical_delimiter_is_rejected_despite_source_match():
    text = r"The transition obeys \(x + 1."
    result = extract_claims_from_document(
        doc(text),
        llm_client=MockLLM([response(json.dumps([claim(text, text)]))]),
        model="mock",
    )
    assert result["claims"] == []
    assert result["rejected_candidates"][0]["source_match_status"] == "matched"
    assert "unbalanced mathematical" in result["rejected_candidates"][0]["reason"]


def test_p001_c004_and_c005_same_contribution_are_not_two_main_findings():
    claims = [
        claim("We collect observations from three separate study locations.", "We collect observations from three separate study locations.", role="background"),
        claim("The paper uses a two-stage estimation procedure for analysis.", "The paper uses a two-stage estimation procedure for analysis.", role="background"),
        claim("The evaluation reports results for all participant groups.", "The evaluation reports results for all participant groups.", role="supporting_finding"),
        claim(
            "The main contribution of this paper is that the estimator converges at a rate of 1/n.",
            "The main contribution of this paper is that the estimator converges at a rate of 1/n.",
        ),
        claim(
            "This paper demonstrates that the estimator converges at a rate of 1/n.",
            "This paper demonstrates that the estimator converges at a rate of 1/n.",
        ),
    ]
    page = " ".join(item["source_excerpt"] for item in claims)
    result = extract_claims_from_document(doc(page), llm_client=MockLLM([response(json.dumps(claims))]), model="mock")
    assert [item["claim_id"] for item in result["claims"] if item["claim_role"] == "main_finding"] == ["P001_C004"]
    duplicate = next(item for item in result["rejected_candidates"] if item.get("claim_id") == "P001_C005")
    assert duplicate["duplicate_of"] == "P001_C004"


def test_role_prompt_encodes_claim_role_distinctions():
    prompt = " ".join(build_claim_extraction_prompt("A page with enough scientific text.", 1).casefold().split())
    assert "definitions, problem setup, notation" in prompt
    assert "directly support a main finding" in prompt
    assert "intermediate proof steps" in prompt
    assert "technical properties" in prompt
    assert "primary original contribution" in prompt
    assert "cited prior work as background by default" in prompt
    assert "restates the same central result" in prompt


def test_cited_prior_work_defaults_to_background_unless_it_supports_current_finding():
    prior_background = claim(
        "Prior researchers reported lower variance in related experiments.",
        "Prior researchers reported lower variance in related experiments.",
        role="supporting_finding",
        attribution="cited_prior_work",
    )
    linked_support = claim(
        "Prior researchers reported lower variance, which supports our stability finding.",
        "Prior researchers reported lower variance, which supports our stability finding.",
        role="supporting_finding",
        attribution="cited_prior_work",
    )
    result = extract_claims_from_document(
        doc(prior_background["source_excerpt"] + " " + linked_support["source_excerpt"]),
        llm_client=MockLLM([response(json.dumps([prior_background, linked_support]))]),
        model="mock",
    )
    assert [item["claim_role"] for item in result["claims"]] == ["background", "supporting_finding"]


@pytest.mark.parametrize("bad", [
    claim("x", "a", role="other"),
    claim("x", "a", attribution="unknown"),
    {"claim_text": "x", "source_excerpt": "a", "claim_role": "background"},
    claim("x", "not on this page"),
])
def test_invalid_claim_fields_and_unverifiable_excerpt_are_recorded(bad):
    llm = MockLLM([response(json.dumps([bad]))])
    result = extract_claims_from_document(doc("A meaningful source sentence is present."), llm_client=llm, model="mock")
    assert result["claims"] == []
    assert result["rejected_candidates"][0]["page_number"] == 1
    if bad.get("source_excerpt") == "not on this page":
        assert result["source_match_errors"] == 1


def test_source_validation_normalizes_hyphenation_whitespace_unicode_and_soft_hyphen():
    page = "The con-\nsequences of cafe\u0301 and soft\u00adhyphen were measured."
    excerpt = "The consequences of café and softhyphen were measured."
    assert normalize_source_text(page) == normalize_source_text(excerpt)
    llm = MockLLM([response(json.dumps([claim("The consequences were measured carefully.", excerpt)]))])
    result = extract_claims_from_document(doc(page), llm_client=llm, model="mock")
    assert result["source_matched_claims"] == 1


def test_exact_duplicates_are_removed_across_pages():
    text = "The intervention improved outcomes by 12%."
    payload = json.dumps([claim("The intervention improved outcomes by 12%.", text)])
    result = extract_claims_from_document(doc(text, text), llm_client=MockLLM([response(payload), response(payload)]), model="mock")
    assert result["total_claims"] == 1
    assert result["claims"][0]["source_page"] == 1


def test_near_duplicate_claims_keep_original_stable_id_and_page():
    first = "The treatment substantially reduced mortality among adult participants during follow up."
    second = "The treatment substantially reduced mortality among adult participants during follow-up."
    llm = MockLLM([
        response(json.dumps([claim(first, first)])),
        response(json.dumps([claim(second, second)])),
    ])
    result = extract_claims_from_document(doc(first, second), llm_client=llm, model="mock")
    assert result["total_claims"] == 1
    assert result["claims"][0]["claim_id"] == "P001_C001"
    assert result["claims"][0]["source_page"] == 1


def test_dedup_does_not_merge_different_conditions_or_conclusions():
    early = "The treatment reduced mortality among adult participants when treatment began early."
    late = "The treatment reduced mortality among adult participants when treatment began late."
    llm = MockLLM([
        response(json.dumps([claim(early, early)])),
        response(json.dumps([claim(late, late)])),
    ])
    result = extract_claims_from_document(doc(early, late), llm_client=llm, model="mock")
    assert result["total_claims"] == 2


def test_json_csv_export_round_trip():
    text = "The intervention improved outcomes by 12%."
    result = extract_claims_from_document(
        doc(text), llm_client=MockLLM([response(json.dumps([claim(text, text)]))]), model="mock"
    )
    exported = json.loads(claims_to_json(result))
    assert exported["claims"][0]["claim_text"] == text
    assert exported["total_candidates"] == 1
    assert exported["accepted_claims"] == 1
    assert exported["source_matched_claims"] == 1
    assert "does not mean the claim is scientifically verified" in exported["source_matched_claims_definition"]
    assert exported["rejected_candidates_count"] == 0
    assert exported["rejected_candidate_count"] == 0
    rows = list(csv.DictReader(io.StringIO(claims_to_csv(result))))
    assert rows[0]["source_page"] == "1"
    assert rows[0]["source_match_status"] == "verified"


def test_result_accounting_counts_invalid_and_deduplicated_candidates_consistently():
    text = "The intervention improved outcomes by 12%."
    invalid = claim("The treatment reduced risk for", "excerpt absent from this page.")
    llm = MockLLM([
        response(json.dumps([claim(text, text), invalid])),
        response(json.dumps([claim(text, text)])),
    ])
    result = extract_claims_from_document(doc(text, text), llm_client=llm, model="mock")
    assert result["accepted_claims"] == len(result["claims"]) == 1
    assert result["rejected_candidates_count"] == len(result["rejected_candidates"]) == 2
    assert result["total_candidates"] == result["accepted_claims"] + result["rejected_candidates_count"] == 3
    assert result["source_matched_claims"] == 1
    assert result["source_match_errors"] == 1
    exported = json.loads(claims_to_json(result))
    assert exported["total_candidates"] == exported["accepted_claims"] + exported["rejected_candidates_count"]


def test_real_corrupted_mathematical_claim_is_rejected_despite_matching_excerpt():
    corrupted = r"The theory of DP assures us that there is at least one optimal stationary policy T\* which is such that V\*(x) is as well as an agent can do from state x."
    result = extract_claims_from_document(
        doc(corrupted),
        llm_client=MockLLM([response(json.dumps([claim(corrupted, corrupted)]))]),
        model="mock",
    )

    assert result["claims"] == []
    assert result["accepted_claims"] == 0
    assert len(result["rejected_candidates"]) == 1
    rejected = result["rejected_candidates"][0]
    assert rejected["claim_text"] == corrupted
    assert rejected["source_match_status"] == "matched"
    assert "grammatically corrupted mathematical statement" in rejected["reason"]


def test_retry_failed_pages_retains_successful_pages():
    first = MockLLM([RuntimeError("temporary request error"), response("[]")])
    original = extract_claims_from_document(doc("Page one has a meaningful result.", "Page two has a meaningful result."), llm_client=first, model="mock", retries=0)
    assert original["processed_pages"] == [2]
    retry = MockLLM([response(json.dumps([claim("The result appeared clearly on page one.", "Page one has a meaningful result.")]))])
    merged = extract_claims_from_document(
        doc("Page one has a meaningful result.", "Page two has a meaningful result."),
        llm_client=retry, model="mock", page_numbers={1}, existing_result=original,
    )
    assert merged["failed_pages"] == []
    assert merged["processed_pages"] == [1, 2]
    assert merged["claims"][0]["source_page"] == 1
