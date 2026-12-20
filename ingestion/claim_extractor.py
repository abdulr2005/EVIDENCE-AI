"""Page-aware scientific claim extraction and source validation."""

import csv
from difflib import SequenceMatcher
import io
import json
import re
import unicodedata
from typing import Callable


CLAIM_EXTRACTION_PROMPT = """
You are a scientific claim extraction assistant. Extract meaningful, complete,
verifiable claims from this research-paper page. Apply these roles carefully:
- main_finding: the paper's primary original contribution or central conclusion.
- supporting_finding: meaningful results or evidence that directly support a
  main finding.
- background: definitions, problem setup, notation, mathematical preliminaries,
  and cited prior work. These are not findings merely because they are technical
  or use equations. Do not classify this paper's own experimental or
  methodological descriptions as background.
- hypothesis: a testable hypothesis, research question, or prediction that the
  authors explicitly state (for example H1/H2/H3 statements, "we hypothesize",
  "we predict"). These are not findings.
- methods: how this study was conducted: experimental design, procedure, data
  collection, participants or samples, instruments, materials, datasets, and
  analysis setup described by the authors. These are design facts, not
  background definitions and not findings.
- interpretation: an interpretation explicitly stated by the authors.
- limitation: a limitation explicitly stated by the authors.
Do not promote intermediate proof steps or technical properties to main
findings. Do not overstate conclusions or attribute cited prior work to these
authors. Split compound assertions into atomic claims. Preserve scientific
terminology and numerical values. Exclude headings, generic filler, and
fragments that cannot stand independently. Do not add explanatory placeholders
such as [conditions hold]. If mathematical notation is corrupted or symbols are
unclear in the supplied text, do not guess or reconstruct it; omit that claim.
Do not report a contribution description as a separate main finding when it
restates the same central result already stated on the page. Multiple main
findings must state distinct central results.
Treat claims attributed to cited prior work as background by default. Use
supporting_finding for cited work only when the text explicitly connects it as
evidence supporting a finding of this paper.

Every source_excerpt must be copied faithfully from the supplied page text.
Return ONLY a strictly valid JSON array with objects containing claim_text,
source_excerpt, claim_role, and attribution. Escape quotes and backslashes
correctly inside JSON strings; JSON strings must double a LaTeX backslash.
Allowed roles: main_finding, supporting_finding, background, hypothesis,
methods, interpretation, limitation. Allowed attribution: authors,
cited_prior_work, unclear. Do not assign SUPPORT, CONTRADICT, or NEI. Return []
if no meaningful claims exist.
""".strip()

VALID_ROLES = {
    "main_finding",
    "supporting_finding",
    "background",
    "hypothesis",
    "methods",
    "interpretation",
    "limitation",
}
VALID_ATTRIBUTIONS = {"authors", "cited_prior_work", "unclear"}
VALIDATION_ACCEPTED = "Accepted"
VALIDATION_REJECTED = "Rejected"
VALIDATION_NEEDS_REVIEW = "Needs Review"
VALIDATION_STATUSES = (VALIDATION_ACCEPTED, VALIDATION_REJECTED, VALIDATION_NEEDS_REVIEW)
RETRIES = 1


class ClaimResponseError(ValueError):
    """The model response was empty, incomplete, or not a JSON array."""


def _strict_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r}")


_PUNCTUATION_FOLD = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\ufeff": "",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
    }
)


def normalize_source_text(text: str) -> str:
    """Normalize PDF and model text while joining line-break hyphenation.

    Normalization folds unicode punctuation (quotes, dashes, ellipsis),
    removes soft/zero-width characters, joins hyphenation across line breaks,
    and collapses whitespace so the same sentence extracted with different
    line/page artifacts compares equal.
    """
    text = unicodedata.normalize("NFKC", text or "").replace("\u00ad", "")
    text = text.translate(_PUNCTUATION_FOLD)
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)", "", text)
    return " ".join(text.split()).casefold()


MATCH_ACCEPT_COVERAGE = 0.92
MATCH_AMBIGUOUS_COVERAGE = 0.70
MATCH_MIN_EXCERPT_CHARS = 16
MATCH_MIN_EXCERPT_WORDS = 4


def _matching_coverage(needle: str, haystack: str) -> float:
    """Fraction of the excerpt's characters found in the page text in order."""
    if not needle:
        return 0.0
    matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
    matched = sum(size for _, _, size in matcher.get_matching_blocks())
    return matched / len(needle)


def match_source_excerpt(source_excerpt: str, page_text: str) -> dict:
    """Match one extracted excerpt against the page it claims to come from.

    Returns a dictionary with ``status`` (``matched``, ``ambiguous``,
    ``failed``), ``method`` (``exact``, ``normalized``, ``none``), ``coverage``
    (character-level match fraction), and ``reason`` when a human should
    review. A failed or ambiguous match is a traceability problem in the
    extraction pipeline; it is never treated as evidence that a claim is
    scientifically false.
    """
    excerpt = normalize_source_text(source_excerpt)
    page = normalize_source_text(page_text)
    if not excerpt:
        return {
            "status": "failed",
            "method": "empty",
            "coverage": 0.0,
            "reason": "Source excerpt is empty and cannot be verified against the page.",
        }
    words = re.findall(r"[\w]+", excerpt, flags=re.UNICODE)
    if len(excerpt) < MATCH_MIN_EXCERPT_CHARS or len(words) < MATCH_MIN_EXCERPT_WORDS:
        if excerpt and excerpt in page:
            return {"status": "matched", "method": "exact", "coverage": 1.0, "reason": None}
        return {
            "status": "failed",
            "method": "none",
            "coverage": 0.0,
            "reason": (
                "Source excerpt is too short for reliable verification against the "
                "extracted page text."
            ),
        }
    if excerpt in page:
        return {"status": "matched", "method": "exact", "coverage": 1.0, "reason": None}
    coverage = _matching_coverage(excerpt, page)
    if coverage >= MATCH_ACCEPT_COVERAGE:
        return {
            "status": "matched",
            "method": "normalized",
            "coverage": coverage,
            "reason": None,
        }
    if coverage >= MATCH_AMBIGUOUS_COVERAGE:
        return {
            "status": "ambiguous",
            "method": "normalized",
            "coverage": coverage,
            "reason": (
                f"Source excerpt only partially matches the extracted page "
                f"({coverage:.0%} character match). PDF extraction or text "
                "normalization may prevent reliable verification; manual review is "
                "needed. An unmatched excerpt does not mean the claim is false."
            ),
        }
    return {
        "status": "failed",
        "method": "none",
        "coverage": coverage,
        "reason": (
            f"Source excerpt could not be matched to the extracted page "
            f"({coverage:.0%} character match). Page-level attribution cannot be "
            "established from the available extraction; manual review is needed. An "
            "unmatched excerpt does not mean the claim is false."
        ),
    }


_HYPOTHESIS_MARKER_RE = re.compile(
    r"(?:^\s*\(?h[1-9]\d*\)?[\s.:\-)\u2013])"
    r"|\b(?:we|the authors)\s+(?:hypothesize|hypothesise|hypothesized|hypothesised|posit|predict)\b"
    r"|\bit\s+is\s+(?:hypothesized|hypothesised|predicted)\s+that\b"
    r"|\bhypothesis\s+[1-9]\d*\b"
    r"|\bwe\s+expect\b",
    re.IGNORECASE,
)
_METHODS_MARKER_RE = re.compile(
    r"\b(?:we|the authors|this (?:paper|study|work|article))\s+"
    r"(?:conducted|perform(?:ed)?|implement(?:ed)?|ran|carried out|design(?:ed)?|"
    r"recruit(?:ed)?|collect(?:ed|s)?|administer(?:ed)?|measur(?:ed|e)|test(?:ed)?|"
    r"train(?:ed)?|simulat(?:ed|e)|us(?:ed|e)|utiliz(?:ed|e)|utilis(?:ed|e)|"
    r"appl(?:ied|y)|evaluat(?:ed|e))\b"
    r"|\b(?:participants|subjects|respondents|samples|datasets?)\s+(?:were|was|are|is)\b"
    r"|\bexperimental (?:design|setup|procedure|conditions?|protocol)\b"
    r"|\b(?:study|experiment|trial|survey)\s+(?:design|protocol|procedure)\b"
    r"|\bdata\s+(?:collection|analysis|were collected|was collected)\b"
    r"|\b(?:test|training|validation|evaluation)\s+set\b",
    re.IGNORECASE,
)
_ROLE_MARKER_CORRECTABLE = {"main_finding", "supporting_finding", "background", "interpretation"}


def _apply_role_correction(claim: dict) -> tuple[str, str | None]:
    """Narrowly reclassify explicit hypotheses and study-design facts.

    Only unambiguous markers move a category, and only for author-attributed
    claims. Ambiguous text keeps its model-assigned role rather than being
    forced into a category.
    """
    role = claim["claim_role"]
    attribution = claim["attribution"]
    text = claim["claim_text"]
    if attribution != "authors":
        return role, None
    if role != "hypothesis" and role in _ROLE_MARKER_CORRECTABLE and _HYPOTHESIS_MARKER_RE.search(text):
        return (
            "hypothesis",
            "Reclassified as a hypothesis: the claim text states a hypothesis explicitly.",
        )
    if role == "background" and _METHODS_MARKER_RE.search(text):
        return (
            "methods",
            "Reclassified as methods/study design: the claim text describes how the study was conducted.",
        )
    return role, None


def build_claim_extraction_prompt(page_text: str, page_number: int | None = None) -> str:
    if not isinstance(page_text, str) or not page_text.strip():
        raise ValueError("Page text cannot be empty.")
    page_label = f"PAGE NUMBER: {page_number}\n" if page_number is not None else ""
    return f"{CLAIM_EXTRACTION_PROMPT}\n\n{page_label}PAGE TEXT:\n{page_text}"


def _parse_response(response) -> list:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ClaimResponseError("LLM returned no response choices.")
    choice = choices[0]
    if getattr(choice, "finish_reason", None) != "stop":
        raise ClaimResponseError(
            f"Claim extraction response was incomplete (finish reason: {getattr(choice, 'finish_reason', None)})."
        )
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ClaimResponseError("LLM returned an empty response.")
    raw = content.strip()
    try:
        claims = json.loads(
            raw,
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        detail = f"{exc.msg} at line {exc.lineno}, column {exc.colno}"
        if "escape" in exc.msg.casefold():
            detail += " (invalid JSON escape; mathematical backslashes must be escaped)"
        raise ClaimResponseError(f"LLM returned malformed or truncated JSON: {detail}.") from exc
    except ValueError as exc:
        raise ClaimResponseError(f"LLM returned invalid strict JSON: {exc}.") from exc
    if not isinstance(claims, list):
        raise ClaimResponseError("Expected a JSON array of claims.")
    return claims


def _call_page(page_text: str, page_number: int, *, llm_client, model: str, retries: int) -> list:
    retries = min(max(int(retries), 0), 1)
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": build_claim_extraction_prompt(page_text, page_number)}],
                temperature=0.1,
                max_tokens=4000,
                extra_body={"reasoning_effort": "none"},
            )
            return _parse_response(response)
        except ClaimResponseError as exc:
            last_error = exc
        except Exception as exc:
            last_error = RuntimeError(f"OpenRouter request failed: {exc}")
        if attempt == retries:
            raise last_error
    raise last_error


_PLACEHOLDER_RE = re.compile(
    r"\[(?:\s*(?:condition(?:s)? implied by context|condition(?:s)? hold|"
    r"insert(?:ed)? explanation|insert(?:ed)? text|placeholder|unknown|"
    r"to be completed|fill in[^]]*)\s*)\]|\[\.\.\.\]|<\s*insert[^>]*>",
    re.IGNORECASE,
)
_DANGLING_ENDINGS = {
    "a", "an", "and", "as", "at", "because", "by", "for", "from", "if",
    "in", "into", "is", "of", "on", "or", "that", "the", "their", "to",
    "under", "which", "with", "when", "where", "while",
}
_FRAGMENT_STARTS = re.compile(
    r"^(?:because|although|whereas|including|such as|for example|as shown by|"
    r"resulting in|which|that)\b",
    re.IGNORECASE,
)
_INCOMPLETE_MATH_ENDING = re.compile(
    r"(?:\baccording to (?:the )?(?:law|equation|formula|expression|identity)"
    r"|\bwhile\s+(?:concurrently\s+)?performing\s+[A-Z][A-Z0-9-]*"
    r"|\b(?:is|are|was|were)\s+(?:given by|equal to|defined as|defined by|"
    r"determined by|computed by|proportional to)"
    r"|(?:=|≤|≥|<|>|\b(?:equals?|plus|minus|times)))[\s.!?:;]*$",
    re.IGNORECASE,
)
# Catch malformed mathematical prose where OCR or a damaged formula leaves a
# sentence syntactically complete but semantically unparseable. Keep this
# narrow: it targets the broken copula construction seen in real PDF output.
_CORRUPTED_MATH_SENTENCE = re.compile(
    r"\b(?:is|are|was|were)\s+as\s+well\s+as\s+(?:an?|the)\b.{0,100}\bcan do\b",
    re.IGNORECASE,
)
_OCR_WORD_SUBSTITUTION_RE = re.compile(r"\b[a-z]{2,}\d+[a-z]{2,}\b")
_UNRESOLVED_MATH_PLACEHOLDER_RE = re.compile(
    r"(?:[=+\-*/<>≤≥]\s*\?)|(?:\?\s*[=+\-*/<>≤≥])"
)
_MISSING_VARIABLE_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9_]*\s*\(\s*\)"
    r"|\b(?:depends?|functions?)\s+(?:of|on)\s+(?:and|or|but|then)\b"
    r"|\b(?:for|with respect to|in terms of)\s+(?:and|or)\s+(?:[A-Za-z]\b|[.;,])",
    re.IGNORECASE,
)
_PRIOR_WORK_SUPPORT_LINK = re.compile(
    r"(?:\b(?:supports?|corroborates?|confirms?|validates?|is consistent with)\b"
    r".{0,100}\b(?:our|this paper|the present (?:paper|study)|current study)\b"
    r"|\b(?:our|this paper|the present (?:paper|study)|current study)\b"
    r".{0,100}\b(?:supports?|is consistent with|corroborates?|confirms?)\b)",
    re.IGNORECASE,
)
_MATH_CORRUPTION_RE = re.compile(
    r"(?:\ufffd|[\u25a0-\u25a3\u25af\u25ad]|\?{2,}|"
    r"\u00c3[\u0080-\u00bf]|\u00c2[\u0080-\u00bf]|"
    r"\u00e2[\u0080-\u00bf]{2}|[\ue000-\uf8ff])"
)
_MATH_CONTEXT_RE = re.compile(
    r"(?:\\[A-Za-z]+|[$=<>^_{}+\-*/]|[\u2264\u2265\u2260\u00b1\u00d7\u00f7\u2211\u222b\u221a])"
)
_BROKEN_MATH_OPERATOR_RE = re.compile(
    r"(?:=|[\u2264\u2265\u2260]|<|>|\\(?:leq|geq|cdot|times|frac|sum|prod|sqrt))\s*(?:[!?;:]|,(?!\d)|\.(?!\d))"
    r"|(?:[!?;:]|,(?!\d)|\.(?!\d))\s*(?:=|[\u2264\u2265\u2260]|<|>|\\(?:leq|geq|cdot|times|frac|sum|prod|sqrt))"
)
_CONTRIBUTION_FRAMING = re.compile(
    r"^\s*(?:(?:the|our|this paper['’]?s?)\s+)?(?:main\s+|central\s+|key\s+)?"
    r"(?:contribution|finding|result)\s+(?:of this paper\s+)?(?:is|was|consists of)\s+(?:that\s+|to\s+)?"
    r"|^\s*(?:this paper|we|the authors)\s+(?:show|shows|demonstrate|demonstrates|"
    r"establish|establishes|prove|proves|present|presents|propose|proposes|introduce|introduces)\s+(?:that\s+)?",
    re.IGNORECASE,
)
_CONTRIBUTION_META_WORDS = {
    "the", "a", "an", "our", "this", "paper", "authors", "main", "central",
    "key", "contribution", "finding", "result", "show", "shows", "demonstrate",
    "demonstrates", "establish", "establishes", "prove", "proves", "present",
    "presents", "propose", "proposes", "introduce", "introduces", "that", "is",
    "was", "to", "of",
}


def _has_unbalanced_delimiters(text: str) -> bool:
    if any(
        text.count(opening) != text.count(closing)
        for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]"))
    ):
        return True
    stack = []
    matching = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if char not in "()[]{}":
            continue
        backslashes = 0
        cursor = index - 1
        while cursor >= 0 and text[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2:
            continue
        if char in "([{":
            stack.append(char)
        elif not stack or stack.pop() != matching[char]:
            return True
    return bool(stack)


def _quality_issue(claim_text: str, source_excerpt: str) -> str | None:
    combined = f"{claim_text}\n{source_excerpt}"
    if _PLACEHOLDER_RE.search(combined):
        return "Claim or source excerpt contains an explanatory placeholder."
    if _MATH_CORRUPTION_RE.search(combined):
        return "Claim or source excerpt contains severely corrupted or unreadable notation."
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", combined):
        return "Claim or source excerpt contains corrupted control characters."
    words = re.findall(r"[\w]+(?:['’][\w]+)?", claim_text.strip(), flags=re.UNICODE)
    if len(words) < 4 or _FRAGMENT_STARTS.search(claim_text.strip()):
        return "Claim is too short or begins as a dependent fragment."
    if words[-1].casefold() in _DANGLING_ENDINGS:
        return "Claim ends with an incomplete phrase."
    if _CORRUPTED_MATH_SENTENCE.search(claim_text):
        return "Claim contains a grammatically corrupted mathematical statement; meaning is unclear."
    if claim_text.strip()[-1:] not in ".!?”’\")]}%":
        return "Claim is not a complete standalone sentence."
    if _has_unbalanced_delimiters(claim_text):
        return "Claim contains an unbalanced mathematical delimiter or bracket; meaning is unclear."
    if _INCOMPLETE_MATH_ENDING.search(claim_text.strip()):
        return "Claim ends before a required equation, condition, or clause is complete."
    if _MATH_CONTEXT_RE.search(combined):
        for text in (claim_text, source_excerpt):
            if _has_unbalanced_delimiters(text):
                return "Claim or source excerpt contains unbalanced mathematical notation."
        if _BROKEN_MATH_OPERATOR_RE.search(combined):
            return "Claim or source excerpt contains a broken mathematical operator or expression."
    return None


def _needs_review_issue(claim_text: str, source_excerpt: str) -> str | None:
    """Flag plausible but uncertain OCR/math anomalies for manual review.

    These checks run only after hard validation failures have been rejected.
    Nothing is repaired, guessed, or accepted automatically.
    """
    combined = f"{claim_text}\n{source_excerpt}"
    if _OCR_WORD_SUBSTITUTION_RE.search(combined):
        return (
            "Claim or source excerpt contains a possible OCR character substitution "
            "(digit inside a word); meaning may be altered and requires manual review."
        )
    if _MATH_CONTEXT_RE.search(combined) and _UNRESOLVED_MATH_PLACEHOLDER_RE.search(combined):
        return (
            "Claim or source excerpt contains an unresolved mathematical placeholder; "
            "meaning may be altered and requires manual review."
        )
    if _MATH_CONTEXT_RE.search(combined) and _MISSING_VARIABLE_RE.search(combined):
        return (
            "Mathematical expression may be missing a required equation variable or "
            "argument; meaning cannot be confirmed without manual review."
        )
    return None


def _candidate_record(
    *,
    page_number: int,
    claim_index: int,
    claim_text: str,
    source_excerpt: str,
    source_match_status: str,
    reason: str,
    validation_status: str,
    claim_role=None,
    attribution=None,
    source_match_score=None,
    source_match_method=None,
) -> dict:
    return {
        "page_number": page_number,
        "claim_index": claim_index,
        "claim_text": claim_text,
        "source_excerpt": source_excerpt,
        "source_match_status": source_match_status,
        "source_match_score": source_match_score,
        "source_match_method": source_match_method,
        "claim_role": claim_role,
        "attribution": attribution,
        "validation_status": validation_status,
        "reason": reason,
    }


def _validate_claim_items(items: list, page_text: str, page_number: int):
    """Classify every candidate into one validation outcome.

    Order of judgment:
    1. Structural/validity checks run first. Clearly incomplete, placeholder,
       or unreadable candidates are Rejected.
    2. Source matching then verifies page-level traceability. Matched excerpts
       are accepted (with the category corrections applied); ambiguous or
       failed source matches become Needs Review, never Rejected, because an
       unmatched excerpt is an extraction-traceability problem rather than
       evidence that the claim is false.
    """
    accepted, rejected, needs_review = [], [], []
    for i, raw_claim in enumerate(items, start=1):
        reason = None
        source_match = {"status": "not_checked", "method": None, "coverage": None}
        claim = dict(raw_claim) if isinstance(raw_claim, dict) else raw_claim
        claim_text = claim.get("claim_text", "") if isinstance(claim, dict) else ""
        source_excerpt = claim.get("source_excerpt", "") if isinstance(claim, dict) else ""
        raw_role = claim.get("claim_role") if isinstance(claim, dict) else None
        raw_attribution = claim.get("attribution") if isinstance(claim, dict) else None
        if not isinstance(claim, dict):
            reason = "Claim item is not a JSON object."
        else:
            required = ("claim_text", "source_excerpt", "claim_role", "attribution")
            missing = [field for field in required if field not in claim]
            if missing:
                reason = f"Missing required fields: {', '.join(missing)}."
            elif any(not isinstance(claim[field], str) or not claim[field].strip() for field in required):
                reason = "One or more required fields are empty or not strings."
            elif claim["claim_role"] not in VALID_ROLES:
                reason = f"Invalid claim role: {claim['claim_role']!r}."
            elif claim["attribution"] not in VALID_ATTRIBUTIONS:
                reason = f"Invalid attribution: {claim['attribution']!r}."
            else:
                source_match = match_source_excerpt(source_excerpt, page_text)
                reason = _quality_issue(claim_text, source_excerpt)
                if not reason and claim["attribution"] == "cited_prior_work":
                    if claim["claim_role"] == "main_finding":
                        claim["claim_role"] = "background"
                    elif claim["claim_role"] == "supporting_finding" and not _PRIOR_WORK_SUPPORT_LINK.search(
                        f"{claim_text} {source_excerpt}"
                    ):
                        claim["claim_role"] = "background"
        if reason:
            rejected.append(
                _candidate_record(
                    page_number=page_number,
                    claim_index=i,
                    claim_text=claim_text,
                    source_excerpt=source_excerpt,
                    source_match_status=source_match["status"],
                    reason=reason,
                    validation_status=VALIDATION_REJECTED,
                    claim_role=raw_role,
                    attribution=raw_attribution,
                    source_match_score=source_match.get("coverage"),
                    source_match_method=source_match.get("method"),
                )
            )
            continue

        corrected_role, role_note = _apply_role_correction(claim)
        claim["claim_role"] = corrected_role

        if source_match["status"] != "matched":
            needs_review.append(
                _candidate_record(
                    page_number=page_number,
                    claim_index=i,
                    claim_text=claim_text,
                    source_excerpt=source_excerpt,
                    source_match_status=source_match["status"],
                    reason=source_match.get("reason")
                    or "Source matching is ambiguous or unsuccessful; manual review is needed.",
                    validation_status=VALIDATION_NEEDS_REVIEW,
                    claim_role=claim["claim_role"],
                    attribution=claim["attribution"],
                    source_match_score=source_match.get("coverage"),
                    source_match_method=source_match.get("method"),
                )
            )
            continue

        review_reason = _needs_review_issue(claim_text, source_excerpt)
        if review_reason:
            needs_review.append(
                _candidate_record(
                    page_number=page_number,
                    claim_index=i,
                    claim_text=claim_text,
                    source_excerpt=source_excerpt,
                    source_match_status=source_match["status"],
                    reason=review_reason,
                    validation_status=VALIDATION_NEEDS_REVIEW,
                    claim_role=claim["claim_role"],
                    attribution=claim["attribution"],
                    source_match_score=source_match.get("coverage"),
                    source_match_method=source_match.get("method"),
                )
            )
            continue
        accepted.append({
            "claim_id": f"P{page_number:03d}_C{i:03d}",
            "claim_text": claim_text.strip(),
            "source_excerpt": source_excerpt.strip(),
            "source_page": page_number,
            "claim_role": claim["claim_role"],
            "attribution": claim["attribution"],
            "source_match_status": "verified",
            "source_match_method": source_match.get("method"),
            "source_match_score": source_match.get("coverage"),
            "category_note": role_note,
            "validation_status": VALIDATION_ACCEPTED,
        })
    return accepted, rejected, needs_review


def extract_claims_from_page(page_text: str, page_number: int, *, llm_client, model: str) -> list:
    """Compatibility helper that extracts and returns verified claims for one page."""
    if not isinstance(page_number, int) or page_number <= 0:
        raise ValueError("Page number must be positive.")
    items = _call_page(page_text, page_number, llm_client=llm_client, model=model, retries=RETRIES)
    return _validate_claim_items(items, page_text, page_number)[0]


def _condition_signature(text: str) -> tuple[str, ...]:
    pattern = r"\b(?:if|when|unless|provided that|assuming that|subject to|under the condition that)\b([^,;.!?]*)"
    return tuple(normalize_source_text(match.group(0)) for match in re.finditer(pattern, text, flags=re.IGNORECASE))


def _claim_tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w]+", normalize_source_text(text), flags=re.UNICODE))


def _same_central_result_description(left: dict, right: dict) -> bool:
    if left.get("claim_role") != "main_finding" or right.get("claim_role") != "main_finding":
        return False
    left_text, right_text = left["claim_text"], right["claim_text"]
    if not (_CONTRIBUTION_FRAMING.search(left_text) or _CONTRIBUTION_FRAMING.search(right_text)):
        return False
    canonical = []
    for text in (left_text, right_text):
        text = _CONTRIBUTION_FRAMING.sub("", text, count=1)
        text = re.sub(r"\b(?:in|of) (?:this|our) paper\b", "", text, flags=re.IGNORECASE)
        tokens = _claim_tokens(text) - _CONTRIBUTION_META_WORDS
        canonical.append(tokens)
    left_tokens, right_tokens = canonical
    if len(left_tokens & right_tokens) < 4:
        return False
    if (left_tokens ^ right_tokens) - {"method", "approach", "result", "finding"}:
        return False
    jaccard = len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)
    return jaccard >= 0.8


def _same_proposition(left: dict, right: dict) -> bool:
    if left["attribution"] != right["attribution"]:
        return False
    a, b = normalize_source_text(left["claim_text"]), normalize_source_text(right["claim_text"])
    if a == b:
        return True
    if _condition_signature(left["claim_text"]) != _condition_signature(right["claim_text"]):
        return False
    numbers_a = re.findall(r"[-+]?\d+(?:\.\d+)?(?:%|[eE][-+]?\d+)?", a)
    numbers_b = re.findall(r"[-+]?\d+(?:\.\d+)?(?:%|[eE][-+]?\d+)?", b)
    if numbers_a != numbers_b:
        return False
    polarity_words = {"not", "no", "never", "without", "cannot", "neither", "nor", "failed"}
    if (_claim_tokens(a) & polarity_words) != (_claim_tokens(b) & polarity_words):
        return False
    if _same_central_result_description(left, right):
        return True
    token_a, token_b = _claim_tokens(a), _claim_tokens(b)
    harmless_variants = {
        "a", "an", "the", "our", "their", "this", "these", "those", "was",
        "were", "is", "are", "has", "have", "had", "among", "during", "using",
    }
    if (token_a ^ token_b) - harmless_variants:
        return False
    if min(len(token_a), len(token_b)) < 6:
        return False
    jaccard = len(token_a & token_b) / max(len(token_a | token_b), 1)
    return SequenceMatcher(None, a, b).ratio() >= 0.94 and jaccard >= 0.88


def _deduplicate(claims: list) -> tuple[list, list]:
    result, duplicates = [], []
    for claim in claims:
        duplicate_of = next((existing for existing in result if _same_proposition(existing, claim)), None)
        if duplicate_of is None:
            result.append(claim)
        else:
            candidate_index = re.search(r"_C(\d+)$", claim.get("claim_id", ""))
            duplicates.append({
                "page_number": claim["source_page"],
                "claim_index": int(candidate_index.group(1)) if candidate_index else None,
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "source_excerpt": claim["source_excerpt"],
                "source_page": claim["source_page"],
                "claim_role": claim.get("claim_role"),
                "attribution": claim.get("attribution"),
                "source_match_status": "matched",
                "validation_status": VALIDATION_REJECTED,
                "reason": f"Duplicate proposition; retained as {duplicate_of['claim_id']}.",
                "duplicate_of": duplicate_of["claim_id"],
            })
    return result, duplicates


def reconcile_claim_result(result: dict) -> dict:
    """Return a normalized copy using one canonical validation outcome per item.

    Accepted means the claim was structurally valid and its source excerpt
    matched the extracted page; it is not a scientific truth verdict.
    Rejected and Needs Review items are never included in accepted claims.
    """
    source = dict(result or {})
    claims = [dict(item) for item in (source.get("claims") or []) if isinstance(item, dict)]
    raw_rejected = [
        dict(item)
        for item in (source.get("rejected_candidates", source.get("validation_errors", [])) or [])
        if isinstance(item, dict)
    ]
    needs_review = [
        dict(item)
        for item in (source.get("needs_review_candidates") or [])
        if isinstance(item, dict)
    ]
    rejected = []
    for item in raw_rejected:
        marker = str(item.get("validation_status") or "").strip().casefold().replace("_", " ")
        reason = str(item.get("reason") or "")
        source_match_failure = bool(
            re.match(
                r"\s*source excerpt (?:could not be matched|only partially matches)",
                reason,
                re.IGNORECASE,
            )
        )
        if marker == "needs review" or (
            source_match_failure and item.get("source_match_status") in {"failed", "ambiguous"}
        ):
            if source_match_failure and item.get("source_match_status") not in {"failed", "ambiguous"}:
                item["source_match_status"] = "failed"
            needs_review.append(item)
        else:
            rejected.append(item)

    for claim in claims:
        claim["validation_status"] = VALIDATION_ACCEPTED
        claim.setdefault("source_match_status", "not_checked")
    for item in rejected:
        item["validation_status"] = VALIDATION_REJECTED
        item.setdefault("source_match_status", "not_checked")
    for item in needs_review:
        item["validation_status"] = VALIDATION_NEEDS_REVIEW
        item.setdefault("source_match_status", "not_checked")

    accepted_count = len(claims)
    rejected_count = len(rejected)
    needs_review_count = len(needs_review)
    source["claims"] = claims
    source["rejected_candidates"] = rejected
    source["validation_errors"] = rejected  # compatibility alias
    source["needs_review_candidates"] = needs_review
    source["accepted_claims"] = accepted_count
    source["total_claims"] = accepted_count  # compatibility alias
    source["rejected_candidates_count"] = rejected_count
    source["rejected_candidate_count"] = rejected_count  # compatibility alias
    source["needs_review_candidates_count"] = needs_review_count
    source["needs_review_count"] = needs_review_count  # compatibility alias
    source["total_candidates"] = accepted_count + rejected_count + needs_review_count
    source["validation_status_counts"] = {
        VALIDATION_ACCEPTED: accepted_count,
        VALIDATION_REJECTED: rejected_count,
        VALIDATION_NEEDS_REVIEW: needs_review_count,
    }
    source["validation_status_definition"] = (
        "Accepted = the candidate passed structural/OCR checks and its source excerpt matched "
        "the extracted page (traceability only, not scientific verification); Rejected = the "
        "candidate clearly failed structural rules (fragment, unusably short text, invalid "
        "structure, placeholder, corrupted notation) or duplicate/prior-work policy; Needs "
        "Review = source matching was ambiguous or unsuccessful, or PDF extraction/normalization "
        "prevents reliable verification, so the item requires human review. An unmatched excerpt "
        "is never treated as evidence that a claim is false."
    )
    source["source_matched_claims"] = sum(
        claim.get("source_match_status", claim.get("validation_status")) == "verified"
        for claim in claims
    )
    source["source_matched_claims_definition"] = (
        "Accepted claims whose source_match_status is 'verified' because the excerpt matched "
        "the extracted page; this does not mean the claim is scientifically verified."
    )
    source["source_match_errors"] = sum(
        item.get("source_match_status") == "failed"
        for item in rejected + needs_review
    )
    source["source_match_ambiguous"] = sum(
        item.get("source_match_status") == "ambiguous"
        for item in rejected + needs_review
    )
    source["needs_review_definition"] = (
        "Needs Review items require human review: source matching was ambiguous or "
        "unsuccessful, or extraction artifacts prevent reliable page-level verification. "
        "They are not accepted claims and not rejected as false."
    )
    return source


_update_result_accounting = reconcile_claim_result


def extract_claims_from_document(
    document: dict,
    *,
    llm_client,
    model: str,
    progress_callback: Callable[[int, int, int], None] | None = None,
    page_numbers: set[int] | None = None,
    existing_result: dict | None = None,
    retries: int = RETRIES,
) -> dict:
    """Extract claims across a PDF extraction result, retaining partial failures."""
    if not isinstance(document, dict) or not isinstance(document.get("pages"), list):
        raise ValueError("Document must contain a pages list.")
    pages = document["pages"]
    page_count = int(document.get("page_count", len(pages)))
    result = existing_result or {
        "document_name": document.get("file_name", "document.pdf"),
        "total_pages": page_count,
        "processed_pages": [],
        "failed_pages": [],
        "rejected_candidates": [],
        "needs_review_candidates": [],
        "validation_errors": [],
        "total_claims": 0,
        "total_candidates": 0,
        "accepted_claims": 0,
        "rejected_candidates_count": 0,
        "rejected_candidate_count": 0,
        "needs_review_candidates_count": 0,
        "needs_review_count": 0,
        "source_matched_claims": 0,
        "source_match_errors": 0,
        "claims": [],
    }
    result.setdefault("rejected_candidates", result.get("validation_errors", []))
    result.setdefault("validation_errors", result["rejected_candidates"])
    result.setdefault("needs_review_candidates", [])
    result.setdefault("failed_pages", [])
    result.setdefault("processed_pages", [])
    result.setdefault("claims", [])
    targets = [p for p in pages if page_numbers is None or p.get("page_number") in page_numbers]
    # Retrying starts from the previous partial result and updates selected page data.
    if page_numbers is not None:
        result["failed_pages"] = [f for f in result["failed_pages"] if f["page_number"] not in page_numbers]
        result["processed_pages"] = [p for p in result["processed_pages"] if p not in page_numbers]
        result["rejected_candidates"] = [e for e in result["rejected_candidates"] if e["page_number"] not in page_numbers]
        result["needs_review_candidates"] = [e for e in result["needs_review_candidates"] if e["page_number"] not in page_numbers]
        result["claims"] = [c for c in result["claims"] if c["source_page"] not in page_numbers]
    for index, page in enumerate(targets, start=1):
        number = int(page.get("page_number", index))
        text = page.get("text") or ""
        if not text.strip() or not re.search(r"[A-Za-z\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff]", text):
            if progress_callback:
                progress_callback(index, len(targets), number)
            continue
        try:
            items = _call_page(text, number, llm_client=llm_client, model=model, retries=retries)
            claims, rejected, needs_review = _validate_claim_items(items, text, number)
            result["claims"].extend(claims)
            result["rejected_candidates"].extend(rejected)
            result["needs_review_candidates"].extend(needs_review)
            if number not in result["processed_pages"]:
                result["processed_pages"].append(number)
        except Exception as exc:
            result["failed_pages"].append({"page_number": number, "reason": str(exc)})
        if progress_callback:
            progress_callback(index, len(targets), number)
    result["claims"], duplicate_candidates = _deduplicate(result["claims"])
    result["rejected_candidates"].extend(duplicate_candidates)
    result["processed_pages"] = sorted(set(result["processed_pages"]))
    result["failed_pages"] = sorted(result["failed_pages"], key=lambda x: x["page_number"])
    return reconcile_claim_result(result)


def claims_to_json(result: dict) -> str:
    return json.dumps(reconcile_claim_result(result), ensure_ascii=False, indent=2)


CSV_FIELDS = [
    "claim_id",
    "claim_text",
    "source_excerpt",
    "source_page",
    "claim_role",
    "attribution",
    "source_match_status",
    "source_match_method",
    "source_match_score",
    "validation_status",
    "reason",
    "duplicate_of",
    "claim_index",
    "category_note",
]


def _csv_record(item: dict) -> dict:
    return {
        "claim_id": item.get("claim_id") or "",
        "claim_text": item.get("claim_text") or "",
        "source_excerpt": item.get("source_excerpt") or "",
        "source_page": item.get("source_page", item.get("page_number", "")),
        "claim_role": item.get("claim_role") or "",
        "attribution": item.get("attribution") or "",
        "source_match_status": item.get("source_match_status") or "not_checked",
        "source_match_method": item.get("source_match_method") or "",
        "source_match_score": item.get("source_match_score", ""),
        "validation_status": item.get("validation_status") or "",
        "reason": item.get("reason") or "",
        "duplicate_of": item.get("duplicate_of") or "",
        "claim_index": item.get("claim_index", ""),
        "category_note": item.get("category_note") or "",
    }


def claims_to_csv(result: dict) -> str:
    normalized = reconcile_claim_result(result)
    rows = [_csv_record(item) for item in normalized.get("claims", [])]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
