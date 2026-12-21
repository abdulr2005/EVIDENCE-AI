"""Entity-aware relevance validation for claim verification.

This stage decides whether a retrieved passage is sufficiently related to a
claim to be sent to the local DeBERTa NLI classifier. It is deliberately
conservative and transparent: it uses named-entity overlap/conflicts plus
scientific term overlap and the retrieval similarity score (when supplied).
Its output is a relevance judgment, not a scientific truth verdict and not a
calibrated probability. Clearly unrelated passages are excluded; passages that
cannot be judged confidently are marked ambiguous for review instead of being
turned into SUPPORT/CONTRADICT predictions.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable


RELEVANCE_STATUSES = ("relevant", "ambiguous", "irrelevant")

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "which", "who", "whom", "whose", "where", "when", "while",
    "as", "is", "are", "was", "were", "be", "been", "being", "has", "have",
    "had", "do", "does", "did", "can", "could", "may", "might", "must", "shall",
    "should", "will", "would", "not", "no", "nor", "also", "into", "onto",
    "over", "under", "between", "among", "through", "during", "after", "before",
    "above", "below", "about", "against", "such", "using", "used", "use",
    "shows", "show", "showed", "shown", "suggests", "suggest", "suggested",
    "observed", "observe", "observes", "reports", "report", "reported", "found",
    "find", "finds", "results", "result", "study", "studies", "paper", "papers",
    "authors", "author", "data", "analysis", "effect", "effects", "role",
    "roles", "via", "per", "within", "across", "both", "more", "most", "less",
    "least", "figure", "fig", "figures", "table", "tables", "supplementary",
    "approximately", "significantly", "respectively", "however", "therefore",
    "thus", "claim", "claims", "in", "on", "at", "to", "for", "from", "by",
    "with", "without", "of", "it", "its", "their", "there", "here", "we",
    "our", "they", "them", "he", "she", "his", "her", "you", "your",
})

# These acronyms name methods/readouts rather than the biological subject of a
# claim. They still participate in term overlap, but a mismatch between two
# method acronyms alone must not override a subject-entity conflict check.
_METHOD_ENTITY_TERMS = frozenset({
    "sirna", "shrna", "mrna", "mirna", "lncrna", "rrna", "trna", "dna", "rna",
    "pcr", "qpcr", "rtqpcr", "rtpcr", "rnaseq", "scrna-seq", "scrna", "crispr",
    "cas9", "elisa", "ihc", "chip", "atac", "western", "sds-page", "sanger",
    "rnai", "shrna", "grna", "qpcr", "hplc", "nmr", "mri", "ct", "pet",
})

_GENERIC_ENTITY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "if",
    "in", "is", "it", "no", "not", "of", "on", "or", "so", "the", "to", "us",
    "usa", "uk", "eu", "fda", "who", "ci", "sd", "se", "id", "fig", "figure",
    "table", "eq", "equation", "section", "supp", "appendix",
})

_HYPHEN_BETWEEN_WORDS = re.compile(r"(?<=[A-Za-z0-9])\s*[-\u2010-\u2015\u2212]\s*(?=[A-Za-z0-9])")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CASE_ENTITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_FIGURE_PREFIX_RE = re.compile(r"^(?:fig|figure|table|eq|equation|section|supp|appendix)\d+$", re.IGNORECASE)


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or ""))


def _compact_hyphens(text: str) -> str:
    return _HYPHEN_BETWEEN_WORDS.sub("", text)


def _stem(token: str) -> str:
    token = token.casefold()
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith(("ing", "ed")) and len(token) > 4:
        suffix = "ing" if token.endswith("ing") else "ed"
        base = token[: -len(suffix)]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        token = base
    elif token.endswith("es") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        token = token[:-1]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def _content_tokens(text: str) -> set[str]:
    normalized = _compact_hyphens(_normalize_unicode(text)).casefold()
    tokens = set()
    for raw in _WORD_RE.findall(normalized):
        if len(raw) <= 1 or raw.isdigit():
            continue
        if raw in _STOPWORDS:
            continue
        stemmed = _stem(raw)
        if len(stemmed) <= 1 or stemmed in _STOPWORDS or stemmed.isdigit():
            continue
        tokens.add(stemmed)
    return tokens


def _normalize_entity(token: str) -> str:
    cleaned = token.casefold().replace("-", "")
    # Normalize pluralized uppercase acronyms (e.g. "CNNs" -> "cnn", "RNNs" -> "rnn").
    if len(token) >= 3 and token.endswith("s") and token[:-1].isupper():
        return cleaned[:-1]
    return cleaned


def extract_entities(text: str) -> set[str]:
    """Extract gene/protein-like and acronym named-entity candidates.

    General pattern-based detection avoids organism- or paper-specific lists:
    tokens mixing letters and digits (A20, GLP2, TP53), uppercase acronyms
    (TNFAIP3, KRAS), and mixed-case abbreviations (siRNA, cFos) are treated as
    entity candidates after common English/acronym stopwords are removed.
    """
    normalized = _compact_hyphens(_normalize_unicode(text))
    entities: set[str] = set()
    for match in _CASE_ENTITY_RE.finditer(normalized):
        raw = match.group(0)
        if len(raw) <= 1:
            continue
        lowered = raw.casefold()
        if lowered in _GENERIC_ENTITY_STOPWORDS or _FIGURE_PREFIX_RE.match(raw):
            continue
        has_digit = any(ch.isdigit() for ch in raw) and any(ch.isalpha() for ch in raw)
        all_upper = len(raw) >= 2 and raw.isalpha() and raw.isupper()
        internal_case = bool(re.search(r"[a-z][A-Z]", raw))
        prefixed_case = bool(re.match(r"^[a-z]{1,3}[A-Z]{2,}", raw))
        named_prefix = bool(re.match(r"^[A-Z]{2,}[a-z]", raw))
        if not (has_digit or all_upper or internal_case or prefixed_case or named_prefix):
            continue
        entity = _normalize_entity(raw)
        if entity and entity not in _GENERIC_ENTITY_STOPWORDS:
            entities.add(entity)
    return entities


def _subject_entities(entities: set[str]) -> set[str]:
    subject = {entity for entity in entities if entity not in _METHOD_ENTITY_TERMS}
    return subject or set(entities)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _semantic_hint(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


_COMPARATIVE_FRAMING_RE = re.compile(
    r"^(?:(?:the|this)\s+)?(?:paper|study|article|work|authors?|results?|experiments?|analysis|findings?|research|report|evidence)\s+"
    r"(?:also\s+)?(?:demonstrates?|shows?|finds?|found|suggests?|indicates?|proves?|reports?|concludes?|argues?|claims?|confirms?|reveals?)\s+"
    r"(?:that\s+)?",
    re.IGNORECASE,
)

_COMPARATIVE_PATTERNS = (
    # "A outperforms B", "A exceed(s) B"
    re.compile(
        r"^(?P<left>.+?)\s+(?:consistently\s+|significantly\s+|substantially\s+|generally\s+|always\s+|often\s+)?"
        r"(?P<verb>outperforms?|outperformed|outperforming|exceeds?|exceeded|exceeding)\s+(?P<right>.+?)(?:[.!?;]|$)",
        re.IGNORECASE,
    ),
    # "A is/are/has/achieved better/higher/lower/worse ... than B"
    re.compile(
        r"^(?P<left>.+?)\s+(?:is|are|was|were|has|have|had|achieves?|achieved|shows?|showed|yields?|yielded|offers?|offered|provides?|provided)?\s*"
        r"(?:consistently\s+|significantly\s+|substantially\s+|generally\s+|always\s+|often\s+|slightly\s+|modestly\s+)?"
        r"(?P<verb>(?:better|worse|higher|lower|greater|less|more|fewer)(?:\s+[\w-]+){0,6}\s+than)\s+(?P<right>.+?)(?:[.!?;]|$)",
        re.IGNORECASE,
    ),
    # "A is superior/inferior to B"
    re.compile(
        r"^(?P<left>.+?)\s+(?:is|are|was|were|appears?\s+to\s+be|proves?\s+to\s+be)?\s*"
        r"(?:consistently\s+|significantly\s+|substantially\s+)?"
        r"(?P<verb>(?:superior|inferior)\s+to)\s+(?P<right>.+?)(?:[.!?;]|$)",
        re.IGNORECASE,
    ),
    # "A compared with/to B"
    re.compile(
        r"^(?P<left>.+?)\s+(?P<verb>compared\s+(?:with|to))\s+(?P<right>.+?)(?:[.!?;]|$)",
        re.IGNORECASE,
    ),
)

_TRAILING_CONTEXT_RE = re.compile(
    r"\s+(?:in|on|for|at|during|across|under|with|when|using|regarding|among|within|over|by|from)\s+.+$",
    re.IGNORECASE,
)

_GENERIC_CONCEPT_QUALIFIERS = frozenset({
    "model", "models", "architecture", "architectures", "baseline", "baselines",
    "method", "methods", "approach", "approaches", "system", "systems",
    "algorithm", "algorithms", "framework", "frameworks", "variant", "variants",
    "based", "style", "type", "types",
})

# Common scientific/ML acronym alias groups (normalized lowercase, singular).
_CONCEPT_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("cnn", "convolutional neural network", "convnet"),
    ("rnn", "recurrent neural network"),
    ("lstm", "long short term memory"),
    ("aeeg", "amplitude integrated eeg"),
    ("eeg", "electroencephalogram", "electroencephalography"),
    ("crf", "conditional random field"),
    ("mrf", "markov random field"),
    ("mri", "magnetic resonance imaging"),
    ("ct", "computed tomography"),
    ("transformer", "vision transformer", "vit"),
)


def _normalize_phrase(text: str) -> str:
    cleaned = _normalize_unicode(text).casefold()
    cleaned = re.sub(r"[-_\u2010-\u2015\u2212]+", " ", cleaned)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return " ".join(cleaned.split())


def _singularize_word(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4 and word[:-2].endswith(("sh", "ch", "x", "z", "s")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _normalize_concept_phrase(raw: str) -> str:
    """Trim framing/trailing context and generic model nouns, normalizing case & plurals."""
    phrase = _TRAILING_CONTEXT_RE.sub("", str(raw or "").strip()).strip(" ,.;:")
    words = _normalize_phrase(phrase).split()
    while words and words[0] in {"a", "an", "the", "both"}:
        words.pop(0)
    # Strip trailing generic architecture qualifiers only when another token remains.
    while len(words) > 1 and words[-1] in _GENERIC_CONCEPT_QUALIFIERS:
        words.pop()
    normalized = " ".join(_singularize_word(w) for w in words if w)
    return normalized


def _expand_concept_aliases(concept: str) -> set[str]:
    """Return normalized concept phrase plus any known scientific acronym/name aliases."""
    aliases = {concept} if concept else set()
    for group in _CONCEPT_ALIAS_GROUPS:
        if concept in group:
            aliases.update(group)
    return aliases


def _phrase_matches_text(concept: str, text_norm: str, text_words_singular: set[str]) -> bool:
    """Check whether a normalized concept (or one of its aliases) appears in text."""
    if not concept:
        return False
    aliases = _expand_concept_aliases(concept)
    text_singular_phrase = " ".join(_singularize_word(w) for w in text_norm.split())
    for alias in aliases:
        if not alias:
            continue
        alias_words = alias.split()
        if len(alias_words) == 1:
            if alias in text_words_singular:
                return True
            # Also match hyphenated/compound variants like "transformer-based".
            if re.search(rf"\b{re.escape(alias)}\b", text_singular_phrase):
                return True
        else:
            if re.search(rf"\b{re.escape(alias)}\b", text_singular_phrase):
                return True
    # Fallback for multi-word concepts not matched verbatim (e.g.
    # "long-term conventional eeg monitoring" vs "long-term monitoring by conventional eeg"):
    # require all distinguishing content words of the concept to appear in the passage.
    concept_words = [
        w for w in concept.split()
        if w not in _STOPWORDS and w not in _GENERIC_CONCEPT_QUALIFIERS and len(w) > 1
    ]
    if len(concept_words) >= 2:
        # Exclude single-letter/identifier conflicts naturally by requiring all words.
        return all(w in text_words_singular for w in concept_words)
    return False


def assess_comparative_claim(claim: str, passage: str) -> dict:
    """Detect comparative claims and check whether the passage addresses both sides.

    Keeps comparative-coverage checking separate from topical relevance and
    named-entity extraction so lowercase spelled-out concepts (e.g.
    "convolutional neural networks" vs "transformer models") and acronym aliases
    ("CNNs" vs "Transformers") behave consistently.
    """
    claim_text = _normalize_unicode(claim).strip()
    stripped = _COMPARATIVE_FRAMING_RE.sub("", claim_text).strip()
    # Strip trailing clauses after commas like ", though ..." when locating comparison terms.
    core = re.split(r",\s*(?:though|although|however|while|whereas|but)\b", stripped, maxsplit=1)[0].strip()

    left_term = ""
    right_term = ""
    comparator = ""
    for pattern in _COMPARATIVE_PATTERNS:
        match = pattern.match(core)
        if not match:
            continue
        cand_left = _normalize_concept_phrase(match.group("left"))
        cand_right = _normalize_concept_phrase(match.group("right"))
        if cand_left and cand_right and cand_left != cand_right:
            left_term = cand_left
            right_term = cand_right
            comparator = " ".join(match.group("verb").lower().split())
            break

    if not left_term or not right_term:
        return {
            "is_comparative": False,
            "comparator": None,
            "left_term": None,
            "right_term": None,
            "left_matched": False,
            "right_matched": False,
            "missing_terms": [],
            "both_matched": False,
            "reason": "",
        }

    passage_norm = _normalize_phrase(passage)
    passage_words_singular = {_singularize_word(w) for w in passage_norm.split() if w}
    left_matched = _phrase_matches_text(left_term, passage_norm, passage_words_singular)
    right_matched = _phrase_matches_text(right_term, passage_norm, passage_words_singular)
    missing: list[str] = []
    if not left_matched:
        missing.append(left_term)
    if not right_matched:
        missing.append(right_term)
    both_matched = left_matched and right_matched
    reason = ""
    if not both_matched:
        missing_str = ", ".join(missing)
        reason = (
            f"Comparative claim ({left_term} {comparator} {right_term}) is missing "
            f"comparator coverage in the passage: missing {missing_str}."
        )
    return {
        "is_comparative": True,
        "comparator": comparator,
        "left_term": left_term,
        "right_term": right_term,
        "left_matched": left_matched,
        "right_matched": right_matched,
        "missing_terms": missing,
        "both_matched": both_matched,
        "reason": reason,
    }


def assess_passage_relevance(
    claim: str,
    passage: str,
    *,
    similarity_score: float | None = None,
) -> dict:
    """Judge whether one passage is relevant enough for NLI classification."""
    claim_text = str(claim or "").strip()
    passage_text = str(passage or "").strip()
    if not claim_text:
        raise ValueError("Claim cannot be empty.")
    if not passage_text:
        raise ValueError("Passage cannot be empty.")

    claim_tokens = _content_tokens(claim_text)
    passage_tokens = _content_tokens(passage_text)
    claim_entities = extract_entities(claim_text)
    passage_entities = extract_entities(passage_text)
    claim_subjects = _subject_entities(claim_entities)
    passage_subjects = _subject_entities(passage_entities)

    shared_tokens = claim_tokens & passage_tokens
    overlap_count = len(shared_tokens)
    coverage = overlap_count / max(len(claim_tokens), 1)
    shared_entities = claim_entities & passage_entities
    shared_subjects = claim_subjects & passage_subjects
    semantic = _semantic_hint(similarity_score)

    entity_conflict = bool(
        claim_subjects and passage_subjects and not shared_subjects
    )

    status = "irrelevant"
    reason = ""
    if entity_conflict:
        claim_label = ", ".join(sorted(claim_subjects))
        passage_label = ", ".join(sorted(passage_subjects))
        reason = (
            f"Passage discusses different named entities ({passage_label}) "
            f"than the claim ({claim_label}); shared topic words alone are not "
            "evidence about the claimed entity."
        )
    elif shared_subjects:
        if overlap_count >= 3 or coverage >= 0.30:
            status = "relevant"
            reason = (
                "Shared named entity and scientific context terms align with the claim."
            )
        elif semantic is not None and semantic >= 0.80 and overlap_count >= 2:
            status = "relevant"
            reason = (
                "Shared named entity with high retrieval similarity and partial "
                "scientific context overlap."
            )
        else:
            status = "ambiguous"
            reason = (
                "Passage mentions the same named entity but has too little shared "
                "scientific context to judge relevance confidently."
            )
    elif claim_subjects and not passage_subjects:
        if overlap_count >= 3 and coverage >= 0.50:
            status = "ambiguous"
            reason = (
                "Claim's named entity is absent from the passage; topic words overlap "
                "but the passage may be about a different subject."
            )
        elif semantic is not None and semantic >= 0.82 and overlap_count >= 2:
            status = "ambiguous"
            reason = (
                "Claim's named entity is absent; high retrieval similarity alone is "
                "not enough to establish relevance."
            )
        else:
            status = "irrelevant"
            reason = (
                "Passage does not mention the claim's named entity and shares too "
                "little scientific context."
            )
    else:
        if overlap_count >= 3 and coverage >= 0.45:
            status = "relevant"
            reason = "Scientific subject terms overlap substantially with the claim."
        elif semantic is not None and semantic >= 0.82 and overlap_count >= 2:
            status = "relevant"
            reason = (
                "Scientific subject terms overlap and retrieval similarity supports relevance."
            )
        elif (
            overlap_count >= 2
            or coverage >= 0.25
            or (semantic is not None and semantic >= 0.65 and overlap_count >= 1)
            or (semantic is not None and semantic >= 0.80)
        ):
            status = "ambiguous"
            reason = (
                "Evidence for relevance is partial or ambiguous; manual review is needed."
            )
        else:
            status = "irrelevant"
            reason = "Passage shares too little scientific subject matter with the claim."

    comparative = assess_comparative_claim(claim_text, passage_text)
    if (
        not entity_conflict
        and status != "relevant"
        and comparative["is_comparative"]
        and comparative["both_matched"]
    ):
        status = "relevant"
        reason = (
            "Passage addresses both sides of the comparative claim "
            f"({comparative['left_term']} vs. {comparative['right_term']})."
        )

    semantic_signal = 0.0 if semantic is None else _clamp((semantic - 0.4) / 0.5)
    topic_signal = _clamp(coverage / 0.5)
    entity_signal = 1.0 if shared_subjects else 0.0
    heuristic_score = round(
        _clamp(0.50 * topic_signal + 0.35 * entity_signal + 0.15 * semantic_signal),
        3,
    )

    return {
        "relevance_status": status,
        "relevance_score": heuristic_score,
        "relevance_reason": reason,
        "shared_entities": sorted(shared_entities),
        "conflicting_entities": (
            sorted(passage_subjects - claim_subjects) if entity_conflict else []
        ),
        "comparative_check": comparative,
    }


def assess_evidence_relevance(
    claim: str,
    evidence_items: Iterable[dict],
) -> list[dict]:
    """Attach a relevance judgment to each retrieved passage copy."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim cannot be empty.")
    assessed: list[dict] = []
    for item in evidence_items or []:
        if not isinstance(item, dict):
            raise ValueError("Evidence items must be mappings.")
        passage = item.get("text")
        if not isinstance(passage, str) or not passage.strip():
            raise ValueError("Every retrieved evidence item must contain passage text.")
        assessment = assess_passage_relevance(
            claim.strip(),
            passage,
            similarity_score=item.get("similarity_score"),
        )
        assessed.append({**item, **assessment})
    return assessed
