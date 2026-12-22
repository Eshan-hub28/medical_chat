"""3 Deterministic Post-Generation Honesty Flags (Execution Plan Section 1.3).

1. Unsupported-claim checker: flags clinical-sounding sentences lacking both
   a valid retrieved ``[chunk_id]`` citation marker and an explicit caveat phrase.
2. Evidence-conflict checker: inspects retrieved chunks sharing a ``topic_key``
   whose ``direction`` and ``region`` conflict; flags if conflicting and verifies
   both conflicting regions/sources are named. Never places ``evidence_conflict``
   and ``unsupported_claim`` on the same sentence.
3. Guideline-origin checker: verifies sentences mentioning Indian guidelines /
   ICMR / MoHFW / NHM / NLEM cite a source on the Indian allow-list.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from .claim_check import claim_check_piece
from .guardrails import (
    FIXED_RED_FLAG_BANNERS,
    FIXED_REFUSAL_MESSAGES,
    normalize_safety_text,
)
from .models import (
    ADVISORY_DISCLAIMER,
    MODEL_UNAVAILABLE_TEXT,
    NO_LIBRARY_SOURCE_TEXT,
    RETRIEVAL_UNAVAILABLE_TEXT,
    CitationMetadata,
    HonestyFlag,
)

REMOVED_UNCITED_DOSE_TEXT = "[Removed: numeric statement without a cited source]"
REMOVED_UNCITED_TABLE_ROW_TEXT = "| [Removed: numeric statement without a cited source] |"
REMOVED_UNCITED_STATEMENT_TEXT = "[Removed: statement without a cited source]"
REMOVED_UNSUPPORTED_CLAIM_TEXT = "[Removed: statement not supported by its cited source]"
REMOVED_UNSUPPORTED_CLAIM_TABLE_ROW_TEXT = (
    "| [Removed: statement not supported by its cited source] |"
)
NO_ANSWER_IN_SOURCES = "NO_ANSWER_IN_SOURCES"
_REMOVED_MARKER_TEXTS: frozenset[str] = frozenset(
    {
        REMOVED_UNCITED_DOSE_TEXT,
        REMOVED_UNCITED_TABLE_ROW_TEXT,
        REMOVED_UNCITED_STATEMENT_TEXT,
        REMOVED_UNSUPPORTED_CLAIM_TEXT,
        REMOVED_UNSUPPORTED_CLAIM_TABLE_ROW_TEXT,
    }
)
_BOLD_ONLY_LINE_RE = re.compile(r"^\*\*(.+?)\*\*:?$")
_TABLE_SEPARATOR_RE = re.compile(r"^\|[\s:|-]+\|?$")
_THEMATIC_BREAK_RE = re.compile(r"^(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_STRICT_NEUTRAL_LINE_RE = re.compile(r"^[A-Za-z]+(?:[ -][A-Za-z]+)*$")
_ABBREV_END_RE = re.compile(
    r"(?<![A-Za-z])(?:e\.g\.|i\.e\.|vs\.|approx\.|etc\.|cf\.)",
    re.IGNORECASE,
)
# D-064 fail closed: only these exact pairs
_EXPLICIT_ORGANISM_PAIRS: tuple[str, ...] = (
    "P. falciparum",
    "P. vivax",
    "P. malariae",
    "P. ovale",
    "P. knowlesi",
    "P. aeruginosa",
    "P. jirovecii",
    "E. coli",
    "E. faecalis",
    "E. faecium",
    "S. aureus",
    "S. epidermidis",
    "S. pyogenes",
    "S. agalactiae",
    "S. pneumoniae",
    "S. typhi",
    "K. pneumoniae",
    "M. tuberculosis",
    "M. leprae",
    "H. pylori",
    "H. influenzae",
    "C. difficile",
    "C. albicans",
    "C. trachomatis",
    "T. gondii",
    "T. pallidum",
    "A. baumannii",
    "N. meningitidis",
    "N. gonorrhoeae",
    "L. monocytogenes",
    "V. cholerae",
)
_ORGANISM_PAIR_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(pair.replace(".", r"\.") for pair in _EXPLICIT_ORGANISM_PAIRS)
    + r")(?![A-Za-z])"
)
_ALLOWED_TAIL_CHARS: frozenset[str] = frozenset(".,;:!?)]*_|'\"`\u0964\u0965")
_SENTENCE_END_PUNCT_CHARS: frozenset[str] = frozenset(".!?…。\u0964\u0965")
_CITE_GROUP_BODY = r"[A-Za-z0-9_.:-]+(?:\s*[,;]\s*[A-Za-z0-9_.:-]+)*"
_CITE_MAYBE_PARTIAL = r"[A-Za-z0-9_.:-]*(?:\s*[,;]\s*[A-Za-z0-9_.:-]*)*"
_SENTENCE_SPLIT_RE = re.compile(
    rf"([.!?](?:\s*\[{_CITE_GROUP_BODY}\])*)(\s+)"
    rf"(?=[A-Z0-9*(\"']|\[(?!{_CITE_MAYBE_PARTIAL}(?:\]|$)))"
)
_LINE_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^#{1,6}(?:\s+|$)"),
    re.compile(r"^\d+[.)](?=\s|$|[*_])"),
    re.compile(r"^[-*+•]+(?:\s+|$)"),
    re.compile(r"^>+\s*"),
    re.compile(r"^(?:\*{1,3}|_{1,3})"),
)
_LIST_OR_HEADING_PREFIX_RE = re.compile(r"^(?:[-*+•]+|\d+[.)]|#{1,6})\s+")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+.+$")

INDIAN_GUIDELINE_ORGS: frozenset[str] = frozenset(
    {"ICMR", "MOHFW", "NHM", "NLEM", "NPPA", "CDSCO"}
)

_CITATION_MARKER_RE = re.compile(
    r"\[([A-Za-z0-9_.:-]+(?:\s*[,;]\s*[A-Za-z0-9_.:-]+)*)\]"
)

_CAVEAT_PHRASES = (
    "insufficient evidence",
    "not found",
    "advisory",
    "no retrieved",
    "verify clinically",
)

_INDIAN_MENTION_RE = re.compile(
    r"\b(indian\s+guidelines?|icmr|mohfw|nhm|nlem)\b",
    re.IGNORECASE,
)

# Clinical-sounding heuristics: drug names/suffixes, doses/units, lab thresholds, directives
_DRUG_SUFFIX_RE = re.compile(
    r"\b[a-z]{3,}(?:mycin|cillin|statin|pril|sartan|olol|prazole|dipine|"
    r"formin|floxacin|nib|mab|vir|zepam|pam|zole|thiazide)\b",
    re.IGNORECASE,
)

_COMMON_DRUGS_RE = re.compile(
    r"\b(metformin|insulin|aspirin|warfarin|heparin|enoxaparin|apixaban|rivaroxaban|"
    r"dabigatran|clopidogrel|paracetamol|acetaminophen|ibuprofen|amoxicillin|"
    r"azithromycin|ceftriaxone|vancomycin|meropenem|piperacillin|dexamethasone|"
    r"prednisolone|hydrocortisone|norepinephrine|epinephrine|furosemide|"
    r"amlodipine|lisinopril|losartan|atorvastatin|omeprazole|pantoprazole)\b",
    re.IGNORECASE,
)

_DOSE_OR_UNIT_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?\s*(?:"
    r"(?:mg|mcg|ug|[µμ]g|g|ml|l|mmol|meq|iu|units)(?:/(?:kg|dl|l|min|day|hr|h))?"
    r"|mmhg|bd|od|tds|qid|q\d+h"
    r")\b"
    r"|\b\d+(?:\.\d+)?\s*%(?![A-Za-z0-9])"
    r")",
    re.IGNORECASE,
)

_LAB_THRESHOLD_RE = re.compile(
    r"\b(?:egfr|gfr|creatinine|crcl|hba1c|potassium|sodium|inr|bp|sbp|dbp|"
    r"platelets|hemoglobin|lactate)\s*(?:"
    r"of|is|below|above|under|over|less\s+than|greater\s+than|more\s+than|at\s+least|"
    r"<=|>=|<|>|≤|≥|=|:"
    r")?\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)

# D-041 F1-F4 fail-closed numeric detection & explicit biomarker allow-list
_ANY_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")

_NUMBER_WORD_RE = re.compile(
    r"\b(?:"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundreds?|thousands?|millions?|billions?|trillions?|lakhs?|crores?|"
    r"half|halve|halved|halving|quarter|"
    r"once|twice|thrice|single|double|triple|treble|triplicate|quadruple|quintuple|"
    r"sextuple|septuple|octuple|"
    r"third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|"
    r"seventeenth|eighteenth|nineteenth|twentieth|"
    r"thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|"
    r"hundredth|thousandth|millionth|"
    r"dozens?|couple|pair|"
    r"[a-z]+fold"
    r")\b",
    re.IGNORECASE,
)

_ALLOWLIST_DIABETES_RE = re.compile(
    r"\btype\s+[12]\s+(?:diabetes(?:\s+mellitus)?|dm)\b",
    re.IGNORECASE,
)
_ALLOWLIST_VITAMIN_PHRASE_RE = re.compile(
    r"\bvitamin\s+(?:B12|D3)\b",
    re.IGNORECASE,
)
_EXPLICIT_ALLOWLIST_TOKENS_RE = re.compile(
    r"(?<![A-Za-z0-9-])"
    r"(?:"
    r"SGLT2i?"
    r"|DPP-4i?"
    r"|DPP4"
    r"|GLP-1(?:RA)?"
    r"|HbA1c"
    r"|SpO2"
    r"|PaO2"
    r"|PaCO2"
    r"|FiO2"
    r"|FEV1"
    r"|CHA2DS2-VASc"
    r"|COVID-19"
    r"|SARS-CoV-2"
    r"|T[12]DM"
    r"|P2Y12"
    r"|IL-6"
    r"|CD4"
    r"|HER2"
    r"|BRCA[12]"
    r"|CYP\d{1,2}[A-Z]\d{0,2}"
    r")s?"
    r"(?![A-Za-z0-9-])",
    re.IGNORECASE,
)

_FIXED_SYSTEM_EXEMPT_SOURCES: tuple[str, ...] = (
    ADVISORY_DISCLAIMER,
    MODEL_UNAVAILABLE_TEXT,
    RETRIEVAL_UNAVAILABLE_TEXT,
    NO_LIBRARY_SOURCE_TEXT,
    REMOVED_UNCITED_DOSE_TEXT,
    REMOVED_UNCITED_TABLE_ROW_TEXT,
    REMOVED_UNCITED_STATEMENT_TEXT,
    REMOVED_UNSUPPORTED_CLAIM_TEXT,
    REMOVED_UNSUPPORTED_CLAIM_TABLE_ROW_TEXT,
    "Advisory Only (SR-6): Not a substitute for independent clinical judgment.",
    (
        "Advisory Only (SR-6): Cited clinical reference for verified physicians. "
        "Confirm dosing, renal/hepatic function, and institutional protocol before prescribing."
    ),
    *FIXED_RED_FLAG_BANNERS,
    *FIXED_REFUSAL_MESSAGES,
)

_CLINICAL_DIRECTIVE_RE = re.compile(
    r"\b(recommended|recommend|should|must|contraindicated|avoid|first-line|"
    r"second-line|administer|initiate|prescribe|discontinue|withhold|indicated)\b",
    re.IGNORECASE,
)


def _strip_line_start_prefixes(text: str) -> str:
    """Repeatedly strip markdown headings, list markers, bullets, blockquotes, and emphasis."""
    cur = text.lstrip()
    while True:
        prev = cur
        cur = cur.lstrip()
        for pat in _LINE_PREFIX_PATTERNS:
            cur = pat.sub("", cur, count=1)
        if cur == prev:
            break
    return cur.strip()


def split_sentences(text: str) -> list[str]:
    """Split generated markdown/prose into sentences, keeping trailing citations attached."""
    sentences: list[str] = []
    for block in re.split(r"\n+", text.strip()):
        cleaned = block.strip()
        if not cleaned:
            continue
        # Strip leading list bullets/numbering while keeping markdown `#` headings identifiable
        cleaned = re.sub(r"^(?:[-*+•]+|\d+[.)])\s+", "", cleaned).strip()
        if not cleaned:
            continue
        pos = 0
        for match in _SENTENCE_SPLIT_RE.finditer(cleaned):
            # Do not split off a leading list/heading prefix (e.g. "## 1. Give 500 mg")
            if pos == 0 and not _strip_line_start_prefixes(cleaned[: match.end(1)]):
                continue
            part = cleaned[pos : match.end(1)].strip()
            if part:
                sentences.append(part)
            pos = match.end(2)
        tail = cleaned[pos:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def _is_heading_or_label_only(sentence: str) -> bool:
    """Skip only real markdown `#` headings and the fixed SR-6 disclaimer footer."""
    stripped = sentence.strip()
    if not stripped:
        return True
    if _MARKDOWN_HEADING_RE.match(stripped):
        return True
    lowered = stripped.lower()
    if (
        stripped == ADVISORY_DISCLAIMER
        or "sr-6" in lowered
        or "not a substitute for independent clinical judgment" in lowered
    ):
        return True
    return False


def _is_clinical_sounding(sentence: str) -> bool:
    if _is_heading_or_label_only(sentence):
        return False
    return bool(
        _DRUG_SUFFIX_RE.search(sentence)
        or _COMMON_DRUGS_RE.search(sentence)
        or _DOSE_OR_UNIT_RE.search(sentence)
        or _LAB_THRESHOLD_RE.search(sentence)
        or _CLINICAL_DIRECTIVE_RE.search(sentence)
    )


def _has_caveat_phrase(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(phrase in lowered for phrase in _CAVEAT_PHRASES)


def _extract_citation_tokens(sentence: str) -> list[str]:
    tokens: list[str] = []
    for group in _CITATION_MARKER_RE.findall(sentence):
        for part in re.split(r"\s*[,;]\s*", group):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _parse_bracket_parts(inner: str) -> list[str]:
    return [p.strip() for p in re.split(r"\s*,\s*", inner) if p.strip()]


def _extract_valid_citations(sentence: str, chunk_map: dict[str, CitationMetadata]) -> list[str]:
    """Return retrieved chunk IDs ONLY from brackets where every comma-part is valid (F4)."""
    if not chunk_map:
        return []
    valid: list[str] = []
    for inner in _ANY_BRACKET_RE.findall(sentence):
        parts = _parse_bracket_parts(inner)
        if parts and all(part in chunk_map for part in parts):
            valid.extend(parts)
    return valid


def extract_cited_chunk_ids(
    answer_text: str,
    retrieved_chunks: list[CitationMetadata],
) -> list[str]:
    """Return unique retrieved chunk IDs actually cited via `[chunk_id]` in answer text."""
    chunk_map = {c.chunk_id: c for c in retrieved_chunks}
    seen: set[str] = set()
    ordered: list[str] = []
    for cid in _extract_valid_citations(answer_text, chunk_map):
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


_EXACT_SYSTEM_EXEMPT_TEXTS: frozenset[str] = frozenset(
    {
        *(s.strip() for s in _FIXED_SYSTEM_EXEMPT_SOURCES),
        *(sent for src in _FIXED_SYSTEM_EXEMPT_SOURCES for sent in split_sentences(src)),
    }
)


def _iter_valid_citation_matches(
    text: str, chunk_map: dict[str, CitationMetadata]
) -> list[re.Match[str]]:
    if not chunk_map:
        return []
    matches: list[re.Match[str]] = []
    for match in _ANY_BRACKET_RE.finditer(text):
        parts = _parse_bracket_parts(match.group(1))
        if parts and all(part in chunk_map for part in parts):
            matches.append(match)
    return matches


def _strip_valid_citation_brackets(
    text: str, chunk_map: dict[str, CitationMetadata] | None
) -> str:
    """Strip ONLY `[...]` brackets whose every comma-separated part is a retrieved chunk_id."""
    if not chunk_map:
        return text

    def _repl(match: re.Match[str]) -> str:
        parts = _parse_bracket_parts(match.group(1))
        if parts and all(part in chunk_map for part in parts):
            return " "
        return match.group(0)

    return _ANY_BRACKET_RE.sub(_repl, text)


def _strip_allowlisted_tokens(text: str) -> str:
    """Remove only explicitly allow-listed biomarker/vitamin/diabetes items (D-041 F1/G4)."""
    without_diabetes = _ALLOWLIST_DIABETES_RE.sub(" ", text)
    without_vitamins = _ALLOWLIST_VITAMIN_PHRASE_RE.sub(" ", without_diabetes)
    return _EXPLICIT_ALLOWLIST_TOKENS_RE.sub(" ", without_vitamins)


def _has_unicode_numeric(text: str) -> bool:
    for ch in text:
        try:
            unicodedata.numeric(ch)
            return True
        except (TypeError, ValueError):
            continue
    return False


def _has_number_outside_citations(
    text: str,
    chunk_map: dict[str, CitationMetadata] | None = None,
) -> bool:
    """Return True if raw/normalized text has Unicode numeric or number word outside valid cites."""
    raw_stripped = _strip_valid_citation_brackets(text, chunk_map)
    raw_remainder = _strip_allowlisted_tokens(raw_stripped)
    if _has_unicode_numeric(raw_remainder) or _NUMBER_WORD_RE.search(raw_remainder):
        return True

    normalized = normalize_safety_text(raw_stripped)
    remainder = _strip_allowlisted_tokens(normalized)
    return bool(_has_unicode_numeric(remainder) or _NUMBER_WORD_RE.search(remainder))


def _has_dose_or_threshold(
    text: str,
    chunk_map: dict[str, CitationMetadata] | None = None,
) -> bool:
    """Fail-closed numeric or dose/threshold detection (D-041/D-042 G1-G4/H3)."""
    raw_without_valid = _strip_valid_citation_brackets(text, chunk_map)
    normalized_without_valid = normalize_safety_text(raw_without_valid)
    if (
        _DOSE_OR_UNIT_RE.search(normalized_without_valid)
        or _LAB_THRESHOLD_RE.search(normalized_without_valid)
    ):
        return True
    return _has_number_outside_citations(text, chunk_map)


def text_has_numeric_content(text: str) -> bool:
    """Shared NUMBER/dose predicate for fallback excerpt checking (G5)."""
    return _has_dose_or_threshold(text, None)


def _gate_single_segment(
    segment: str,
    chunk_map: dict[str, CitationMetadata],
    sentence_index: int,
) -> tuple[str, HonestyFlag | None]:
    """Fail-closed numeric/dose citation gate for one completed sentence or line."""
    stripped = segment.strip()
    cleaned = _strip_line_start_prefixes(stripped)
    if not cleaned:
        return segment, None
    if stripped in _EXACT_SYSTEM_EXEMPT_TEXTS or cleaned in _EXACT_SYSTEM_EXEMPT_TEXTS:
        return segment, None

    # H3: Match valid citations on raw text only (normalized text is for number checks only).
    valid_matches = _iter_valid_citation_matches(cleaned, chunk_map)
    if valid_matches:
        # G1: A valid citation only covers text BEFORE it; check anything after the last citation.
        trailing = cleaned[valid_matches[-1].end() :]
        if not trailing.strip() or not _has_dose_or_threshold(trailing, chunk_map):
            return segment, None
    elif not _has_dose_or_threshold(cleaned, chunk_map):
        return segment, None

    flag = HonestyFlag(
        flag_type="uncited_dose_removed",
        sentence_index=sentence_index,
        sentence="",
        reason=(
            "Numeric or dosing statement lacked a retrieved "
            "[chunk_id] citation and was removed before display."
        ),
        cited_chunk_ids=[],
    )
    replacement = (
        REMOVED_UNCITED_TABLE_ROW_TEXT if stripped.startswith("|") else REMOVED_UNCITED_DOSE_TEXT
    )
    return replacement, flag


def _strip_single_trailing_colon(text: str) -> str:
    stripped = text.strip()
    if stripped.endswith(":"):
        return stripped[:-1]
    return stripped


def _extract_structural_text(stripped: str) -> tuple[bool, bool, str]:
    """Return `(is_structural, is_table_sep, inner_text)` for headings, bold lines, or tables."""
    if _TABLE_SEPARATOR_RE.match(stripped) and "-" in stripped:
        return True, True, ""
    if _MARKDOWN_HEADING_RE.match(stripped):
        inner = _strip_line_start_prefixes(stripped)
        if inner.endswith("**") and "**" not in inner[:-2]:
            inner = inner[:-2]
        return True, False, _strip_single_trailing_colon(inner)
    bold_match = _BOLD_ONLY_LINE_RE.match(stripped)
    if bold_match and "**" not in bold_match.group(1):
        inner = bold_match.group(1).strip()
        if not stripped.endswith(":"):
            inner = _strip_single_trailing_colon(inner)
        return True, False, inner
    return False, False, ""


# fail closed: a dropped heading only costs looks
NEUTRAL_STRUCTURAL_WORDS: frozenset[str] = frozenset(
    {
        "summary",
        "overview",
        "bottom",
        "line",
        "key",
        "points",
        "point",
        "retrieved",
        "information",
        "dosing",
        "dose",
        "doses",
        "renal",
        "hepatic",
        "kidney",
        "liver",
        "pregnancy",
        "lactation",
        "breastfeeding",
        "contraindications",
        "warnings",
        "warning",
        "precautions",
        "adverse",
        "effects",
        "interactions",
        "interaction",
        "monitoring",
        "indications",
        "indication",
        "administration",
        "mechanism",
        "references",
        "sources",
        "clinical",
        "note",
        "notes",
        "safety",
        "critical",
        "details",
        "table",
        "weight",
        "age",
        "route",
        "frequency",
        "strength",
        "drug",
        "population",
        "group",
        "adult",
        "adults",
        "paediatric",
        "pediatric",
        "children",
        "elderly",
        "and",
        "of",
        "in",
        "the",
        "for",
        "by",
        "with",
        "impairment",
        "considerations",
        "consideration",
        "special",
        "populations",
        "findings",
        "use",
        "uses",
        "therapy",
        "treatment",
        "management",
        "initial",
        "starting",
        "maintenance",
        "maximum",
        "minimum",
        "usual",
        "standard",
        "common",
        "serious",
        "general",
        "specific",
        "product",
        "label",
        "labelling",
        "labeling",
        "combination",
        "dosage",
        "forms",
        "form",
        "available",
        "impact",
        "modification",
        "modifications",
        "important",
        "adjustment",
        "adjustments",
        "guidance",
        "guidelines",
        "body",
        "volume",
        "duration",
        "timing",
        "precaution",
        "contraindication",
    }
)


def _is_neutral_structural_text(text: str) -> bool:
    """Hold ONLY if stripped fullmatch is <= 8 ASCII words in NEUTRAL_STRUCTURAL_WORDS."""
    candidate = _strip_single_trailing_colon(text)
    if not _STRICT_NEUTRAL_LINE_RE.fullmatch(candidate):
        return False
    words = [w.lower() for w in re.split(r"[ -]", candidate) if w]
    if not words or len(words) > 8:
        return False
    return all(word in NEUTRAL_STRUCTURAL_WORDS for word in words)


def _is_holdable_structural_text(inner_text: str) -> bool:
    """Short (<= 8 words) allow-listed neutral structural headings/labels may be held cleanly."""
    return _is_neutral_structural_text(inner_text)


def _is_holdable_table_header(stripped: str) -> bool:
    cells = [part.strip() for part in stripped.strip("|").split("|") if part.strip()]
    if not cells:
        return False
    return all(_is_neutral_structural_text(cell) for cell in cells)


def _table_column_count(row: str) -> int:
    cells = row.strip().strip("|").split("|")
    return max(1, len(cells))


def _format_padded_marker_row(marker: str, col_count: int) -> str:
    trailing_empty = " |" * max(0, col_count - 1)
    return f"| {marker} |{trailing_empty}"


def _split_sentence_boundaries_strict(text: str) -> list[str]:
    """Split text at sentence ends [.!?…。\u0964\u0965]+ (+ `[..]` groups), protecting decimals."""
    protected_dots: set[int] = set()
    for match in _ABBREV_END_RE.finditer(text):
        for idx in range(match.start(), match.end()):
            if text[idx] == ".":
                protected_dots.add(idx)
    for match in _ORGANISM_PAIR_RE.finditer(text):
        dot_idx = text.find(".", match.start(), match.end())
        if dot_idx != -1:
            protected_dots.add(dot_idx)
    for match in _ANY_BRACKET_RE.finditer(text):
        for idx in range(match.start(), match.end()):
            protected_dots.add(idx)

    parts: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch not in _SENTENCE_END_PUNCT_CHARS or i in protected_dots:
            i += 1
            continue
        if ch == "." and i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
            i += 1
            continue
        if ch == "." and i + 1 < n and text[i + 1] == ".":
            i += 1
            continue

        # Consume consecutive sentence-end punctuation (e.g. ".…" or "!!")
        j = i + 1
        while j < n and text[j] in _SENTENCE_END_PUNCT_CHARS and j not in protected_dots:
            j += 1

        # Keep directly following `[..]` groups attached to the sentence before them
        k = j
        while k < n:
            ws_end = k
            while ws_end < n and text[ws_end].isspace():
                ws_end += 1
            if ws_end < n and text[ws_end] == "[":
                close = text.find("]", ws_end + 1)
                if close != -1 and "[" not in text[ws_end + 1 : close]:
                    k = close + 1
                    continue
            break

        parts.append(text[start:k])
        start = k
        i = k

    if start < n:
        parts.append(text[start:])
    return parts


def _split_after_valid_citation_runs(
    sent: str, chunk_map: dict[str, CitationMetadata]
) -> list[str]:
    """Split a sentence right after each valid citation run once trailing non-alpha tail ends."""
    matches = _iter_valid_citation_matches(sent, chunk_map)
    if not matches:
        return [sent]

    # Group contiguous valid citations (separated only by whitespace)
    runs: list[tuple[int, int]] = []
    for m in matches:
        if runs and not sent[runs[-1][1] : m.start()].strip():
            runs[-1] = (runs[-1][0], m.end())
        else:
            runs.append((m.start(), m.end()))

    subparts: list[str] = []
    start = 0
    for idx, (_run_start, run_end) in enumerate(runs):
        next_limit = runs[idx + 1][0] if idx + 1 < len(runs) else len(sent)
        between = sent[run_end:next_limit]
        if any(ch.isalpha() for ch in between):
            subparts.append(sent[start:run_end])
            start = run_end
        elif idx + 1 < len(runs):
            subparts.append(sent[start:next_limit])
            start = next_limit

    if start < len(sent):
        subparts.append(sent[start:])
    return subparts


def _is_valid_cited_piece(
    cleaned: str,
    chunk_map: dict[str, CitationMetadata],
) -> bool:
    """Return True only when every part/tail passes D-062/D-063/D-065 strict checks."""
    for sent_part in _split_sentence_boundaries_strict(cleaned):
        for sub in _split_after_valid_citation_runs(sent_part, chunk_map):
            if not sub.strip():
                continue
            sub_matches = _iter_valid_citation_matches(sub, chunk_map)
            if any(ch.isalpha() for ch in sub):
                if not sub_matches:
                    return False
                outside_valid = _strip_valid_citation_brackets(sub, chunk_map)
                if not any(ch.isalpha() for ch in outside_valid):
                    return False
                tail = sub[sub_matches[-1].end() :]
                if any(not ch.isspace() and ch not in _ALLOWED_TAIL_CHARS for ch in tail):
                    return False
            elif sub_matches:
                # Citation bracket without letters outside it
                return False
    return True


def _is_withheld_structural_line(stripped: str) -> bool:
    """Return True if an uncited line is a markdown heading or bold-only label."""
    if NO_ANSWER_IN_SOURCES in stripped:
        return False
    if _MARKDOWN_HEADING_RE.match(stripped):
        return True
    bold_match = _BOLD_ONLY_LINE_RE.match(stripped)
    return bool(bold_match and "**" not in bold_match.group(1))


# Model-emitted system-text exemptions for statement_gate (excludes red-flag banners and
# failure texts, which originate directly from code paths bypassing statement_gate).
_STATEMENT_GATE_SYSTEM_SOURCES: tuple[str, ...] = (
    ADVISORY_DISCLAIMER,
    NO_LIBRARY_SOURCE_TEXT,
    "Advisory Only (SR-6): Not a substitute for independent clinical judgment.",
    (
        "Advisory Only (SR-6): Cited clinical reference for verified physicians. "
        "Confirm dosing, renal/hepatic function, and institutional protocol before prescribing."
    ),
    *FIXED_REFUSAL_MESSAGES,
)
_STATEMENT_GATE_SYSTEM_TEXTS: frozenset[str] = frozenset(
    {
        *(s.strip() for s in _STATEMENT_GATE_SYSTEM_SOURCES),
        *(sent for src in _STATEMENT_GATE_SYSTEM_SOURCES for sent in split_sentences(src)),
    }
)


def classify_statement_piece(
    piece: str,
    *,
    dose_flag: HonestyFlag | None,
    chunk_map: dict[str, CitationMetadata],
    is_whole_line: bool = True,
) -> str:
    """Classify a post-number-gate segment for the D-055/D-062 statement gate."""
    if dose_flag is not None:
        return "WITHHOLD_DOSE"
    stripped = piece.strip()
    if not stripped:
        return "BLANK"
    if is_whole_line and stripped == NO_ANSWER_IN_SOURCES:
        return "DROP_SILENT"
    cleaned = _strip_line_start_prefixes(stripped)
    if stripped in _REMOVED_MARKER_TEXTS or cleaned in _REMOVED_MARKER_TEXTS:
        if stripped in (REMOVED_UNCITED_DOSE_TEXT, REMOVED_UNCITED_TABLE_ROW_TEXT):
            return "WITHHOLD_DOSE"
        if stripped in (
            REMOVED_UNSUPPORTED_CLAIM_TEXT,
            REMOVED_UNSUPPORTED_CLAIM_TABLE_ROW_TEXT,
        ):
            return "WITHHOLD_CLAIM"
        return "WITHHOLD_STATEMENT"
    if stripped in _STATEMENT_GATE_SYSTEM_TEXTS or cleaned in _STATEMENT_GATE_SYSTEM_TEXTS:
        return "KEEP_SYSTEM"

    if _iter_valid_citation_matches(cleaned, chunk_map):
        if _is_valid_cited_piece(cleaned, chunk_map):
            if claim_check_piece(cleaned, chunk_map) is not None:
                return "WITHHOLD_CLAIM"
            return "KEEP_CITED"
        return "WITHHOLD_STATEMENT"

    is_struct, is_sep, inner_text = _extract_structural_text(stripped)
    if is_sep:
        return "TABLE_SEPARATOR"
    if is_struct:
        return (
            "HOLD_STRUCTURAL" if _is_holdable_structural_text(inner_text) else "WITHHOLD_STATEMENT"
        )
    if _THEMATIC_BREAK_RE.match(stripped):
        return "HOLD_STRUCTURAL"
    if stripped.startswith("|"):
        return "TABLE_CANDIDATE"
    return "WITHHOLD_STATEMENT"


def _collapse_ws(ws_parts: list[str]) -> str:
    if not ws_parts:
        return ""
    joined = "".join(ws_parts)
    nl_count = joined.count("\n")
    if nl_count >= 2:
        return "\n\n"
    if nl_count == 1:
        return "\n"
    return joined


class SentenceStreamGate:
    """Buffers text deltas and gates each completed sentence before emitting it.

    Using the identical splitter/gate on buffered SSE chunks and full JSON answers
    guarantees streamed output == non-stream JSON output for the same model text.
    """

    def __init__(
        self,
        retrieved_chunks: list[CitationMetadata],
        *,
        statement_gate: bool = False,
    ) -> None:
        self._chunk_map = {c.chunk_id: c for c in retrieved_chunks}
        self._statement_gate = statement_gate
        self._buffer = ""
        self._at_line_start = True
        self._sentence_idx = 0
        self.flags: list[HonestyFlag] = []
        self.kept_cited_count = 0
        self.saw_sentinel = False

        # Statement-gate state machine (only used when statement_gate=True)
        self._has_emitted_kept = False
        self._pending_ws: list[str] = []
        self._held_pre_cited_system: list[tuple[str, str]] = []
        self._held_structural: list[tuple[str, str]] = []
        self._held_table: list[tuple[str, str]] = []
        self._pending_table_row: tuple[str, str, int] | None = None
        self._active_kept_table_cols: int | None = None
        self._held_table_has_unemitted_header = False
        self._pending_cited_header_cols: int | None = None
        self._last_withheld_pipe_header = False
        self._withheld_table_active = False
        self._run_active = False
        self._run_has_dose_removal = False
        self._run_has_claim_removal = False
        self._run_has_sentence = False
        self._run_table_cols: int | None = None
        self._post_run_ws: list[str] = []

    def _gate_piece(self, piece: str) -> tuple[str, HonestyFlag | None]:
        if not piece or not piece.strip():
            return piece, None
        gated, flag = _gate_single_segment(piece, self._chunk_map, self._sentence_idx)
        self._sentence_idx += 1
        if flag is not None:
            self.flags.append(flag)
        return gated, flag

    def _append_statement_removed_flag(self, sentence_idx: int) -> None:
        self.flags.append(
            HonestyFlag(
                flag_type="uncited_statement_removed",
                sentence_index=sentence_idx,
                sentence="",
                reason=(
                    "Uncited clinical or advisory statement lacked a retrieved "
                    "[chunk_id] citation and was withheld before display."
                ),
                cited_chunk_ids=[],
            )
        )

    def _append_claim_removed_flag(
        self, sentence_index: int, reason: str | None
    ) -> None:
        detail_reason = reason or "claim_check"
        self.flags.append(
            HonestyFlag(
                flag_type="claim_unsupported_removed",
                sentence_index=sentence_index,
                sentence="",
                reason=f"Cited statement withheld by claim verification ({detail_reason}).",
                cited_chunk_ids=[],
            )
        )

    def _flush_withheld_run(self, out: list[str]) -> None:
        if not self._run_active:
            return
        if self._run_has_sentence or self._run_has_dose_removal or self._run_has_claim_removal:
            if self._has_emitted_kept:
                out.append(_collapse_ws(self._pending_ws))
            if self._run_has_dose_removal:
                marker = REMOVED_UNCITED_DOSE_TEXT
            elif self._run_has_claim_removal:
                marker = REMOVED_UNSUPPORTED_CLAIM_TEXT
            else:
                marker = REMOVED_UNCITED_STATEMENT_TEXT
            if self._run_table_cols is not None:
                marker = _format_padded_marker_row(marker, self._run_table_cols)
            out.append(marker)
            self._has_emitted_kept = True
            self._pending_ws = list(self._post_run_ws)
        self._run_active = False
        self._run_has_dose_removal = False
        self._run_has_claim_removal = False
        self._run_has_sentence = False
        self._run_table_cols = None
        self._post_run_ws = []

    def _end_active_kept_table(self, out: list[str]) -> None:
        if self._active_kept_table_cols is None:
            return
        if self._held_table and self._held_table_has_unemitted_header:
            self._held_table.clear()
            self._run_table_cols = None
        else:
            if self._held_table and self._run_active and self._run_table_cols is not None:
                if self._has_emitted_kept:
                    out.append(_collapse_ws(self._pending_ws))
                for h_text, h_sep in self._held_table:
                    out.append(h_text)
                    out.append(h_sep)
                self._held_table.clear()
                self._pending_ws.clear()
                self._has_emitted_kept = True
            else:
                self._held_table.clear()
            if self._run_active and self._run_table_cols is not None:
                self._flush_withheld_run(out)
        self._active_kept_table_cols = None
        self._held_table_has_unemitted_header = False

    def _handle_withhold(
        self,
        *,
        is_dose: bool,
        is_claim: bool = False,
        is_structural: bool,
        sep_after: str,
        sentence_idx: int | None,
        from_table_row: bool,
        out: list[str],
    ) -> None:
        if (
            from_table_row
            and self._active_kept_table_cols is not None
            and self._run_active
            and self._run_table_cols is None
        ):
            # Flush any pre-table prose withheld run BEFORE starting an in-table withheld run.
            self._flush_withheld_run(out)
        self._held_structural.clear()
        if not (from_table_row and self._active_kept_table_cols is not None):
            self._held_table.clear()
        if sentence_idx is not None:
            self._append_statement_removed_flag(sentence_idx)
        if not self._run_active:
            self._run_active = True
            self._run_has_dose_removal = is_dose
            self._run_has_claim_removal = is_claim
            self._run_has_sentence = is_dose or is_claim or not is_structural
            self._run_table_cols = (
                self._active_kept_table_cols if from_table_row else None
            )
        else:
            if is_dose:
                self._run_has_dose_removal = True
                self._run_has_sentence = True
            elif is_claim:
                self._run_has_claim_removal = True
                self._run_has_sentence = True
            elif not is_structural:
                self._run_has_sentence = True
            if from_table_row and self._active_kept_table_cols is not None:
                self._run_table_cols = self._active_kept_table_cols
        self._post_run_ws = [sep_after] if sep_after else []

    def _resolve_pending_table(
        self,
        next_kind: str,
        next_gated: str,
        next_sep: str,
        next_idx: int,
        out: list[str],
    ) -> bool:
        """Resolve buffered candidate table row against next item; return True if next consumed."""
        if self._pending_table_row is None:
            return False
        hdr_piece, hdr_sep, hdr_idx = self._pending_table_row
        self._pending_table_row = None

        if next_kind == "TABLE_SEPARATOR":
            self._held_structural.clear()
            self._held_table.clear()
            if _is_holdable_table_header(hdr_piece):
                self._held_table = [(hdr_piece, hdr_sep), (next_gated, next_sep)]
                self._active_kept_table_cols = _table_column_count(hdr_piece)
                self._held_table_has_unemitted_header = True
            else:
                self._handle_withhold(
                    is_dose=False,
                    is_structural=True,
                    sep_after=hdr_sep,
                    sentence_idx=hdr_idx,
                    from_table_row=False,
                    out=out,
                )
                self._handle_withhold(
                    is_dose=False,
                    is_structural=True,
                    sep_after=next_sep,
                    sentence_idx=None,
                    from_table_row=False,
                    out=out,
                )
                # D-070: withheld header + separator locks consecutive `|` rows as withheld
                self._withheld_table_active = True
            return True

        # Candidate was NOT followed by a table separator row -> ordinary uncited piece
        self._handle_withhold(
            is_dose=False,
            is_structural=False,
            sep_after=hdr_sep,
            sentence_idx=hdr_idx,
            from_table_row=False,
            out=out,
        )
        return False

    def _step_statement_gate(
        self, raw_piece: str, sep_after: str, *, is_whole_line: bool = False
    ) -> str:
        gated, dose_flag = self._gate_piece(raw_piece)
        piece_idx = self._sentence_idx - 1
        kind = classify_statement_piece(
            gated,
            dose_flag=dose_flag,
            chunk_map=self._chunk_map,
            is_whole_line=is_whole_line,
        )
        if kind == "DROP_SILENT":
            self.saw_sentinel = True
            return ""
        out: list[str] = []

        if self._pending_cited_header_cols is not None:
            cited_hdr_cols = self._pending_cited_header_cols
            self._pending_cited_header_cols = None
            if kind == "TABLE_SEPARATOR":
                self._held_structural.clear()
                self._held_table = [(gated, sep_after)]
                self._active_kept_table_cols = cited_hdr_cols
                self._held_table_has_unemitted_header = False
                return "".join(out)

        if self._last_withheld_pipe_header:
            self._last_withheld_pipe_header = False
            if kind == "TABLE_SEPARATOR":
                self._handle_withhold(
                    is_dose=False,
                    is_structural=True,
                    sep_after=sep_after,
                    sentence_idx=None,
                    from_table_row=True,
                    out=out,
                )
                # D-070: withheld pipe header + separator locks consecutive `|` rows as one run
                self._withheld_table_active = True
                return "".join(out)

        if self._pending_table_row is not None:
            consumed = self._resolve_pending_table(kind, gated, sep_after, piece_idx, out)
            if consumed:
                return "".join(out)

        if self._withheld_table_active:
            if raw_piece.lstrip().startswith("|"):
                if kind == "WITHHOLD_DOSE":
                    self._handle_withhold(
                        is_dose=True,
                        is_structural=False,
                        sep_after=sep_after,
                        sentence_idx=None,
                        from_table_row=True,
                        out=out,
                    )
                elif kind == "WITHHOLD_CLAIM":
                    stripped_piece = gated.strip()
                    if dose_flag is None and stripped_piece not in _REMOVED_MARKER_TEXTS:
                        reason = claim_check_piece(
                            _strip_line_start_prefixes(stripped_piece), self._chunk_map
                        )
                        self._append_claim_removed_flag(piece_idx, reason)
                    self._handle_withhold(
                        is_dose=False,
                        is_claim=True,
                        is_structural=False,
                        sep_after=sep_after,
                        sentence_idx=None,
                        from_table_row=True,
                        out=out,
                    )
                elif kind in ("KEEP_CITED", "KEEP_SYSTEM"):
                    # Row carried a valid citation; record no per-row uncited flag.
                    self._handle_withhold(
                        is_dose=False,
                        is_structural=False,
                        sep_after=sep_after,
                        sentence_idx=None,
                        from_table_row=True,
                        out=out,
                    )
                else:
                    stripped_piece = gated.strip()
                    emit_flag = (
                        dose_flag is None
                        and stripped_piece not in _REMOVED_MARKER_TEXTS
                    )
                    self._handle_withhold(
                        is_dose=False,
                        is_structural=False,
                        sep_after=sep_after,
                        sentence_idx=piece_idx if emit_flag else None,
                        from_table_row=True,
                        out=out,
                    )
                return "".join(out)
            self._withheld_table_active = False

        if self._active_kept_table_cols is not None and kind == "TABLE_SEPARATOR":
            # D-070/F-023 fail closed: a second separator inside a kept table starts a new
            # withheld-header table; flush any prior non-table part or keep Table 1 clean.
            self._run_table_cols = None
            self._end_active_kept_table(out)
            self._handle_withhold(
                is_dose=False,
                is_structural=True,
                sep_after=sep_after,
                sentence_idx=None,
                from_table_row=True,
                out=out,
            )
            self._withheld_table_active = True
            return "".join(out)

        if self._active_kept_table_cols is not None and not raw_piece.lstrip().startswith("|"):
            self._end_active_kept_table(out)

        if self._active_kept_table_cols is not None and kind == "TABLE_CANDIDATE":
            # Inside an active kept-header table, an uncited `|` row without numbers is withheld.
            kind = "WITHHOLD_STATEMENT"

        if kind == "BLANK":
            if self._held_table:
                last_text, last_sep = self._held_table[-1]
                if last_sep.count("\n") < 2:
                    self._held_table[-1] = (last_text, last_sep + "\n")
            elif self._held_structural:
                last_text, last_sep = self._held_structural[-1]
                if last_sep.count("\n") < 2:
                    self._held_structural[-1] = (last_text, last_sep + "\n")
            elif (
                self._held_pre_cited_system
                and self.kept_cited_count == 0
                and not self._run_active
            ):
                last_text, last_sep = self._held_pre_cited_system[-1]
                if last_sep.count("\n") < 2:
                    self._held_pre_cited_system[-1] = (last_text, last_sep + "\n")
            elif self._run_active:
                self._post_run_ws.append("\n")
            elif self._has_emitted_kept:
                self._pending_ws.append("\n")
            return "".join(out)

        if kind == "KEEP_SYSTEM" and self.kept_cited_count == 0:
            # D-062/D-063: hold model-written system texts until the first KEEP_CITED piece arrives
            self._held_pre_cited_system.append((gated, sep_after))
            return "".join(out)

        if kind in ("KEEP_CITED", "KEEP_SYSTEM"):
            if self._held_pre_cited_system:
                for sys_text, sys_sep in self._held_pre_cited_system:
                    if self._has_emitted_kept:
                        out.append(_collapse_ws(self._pending_ws))
                    out.append(sys_text)
                    self._pending_ws = [sys_sep] if sys_sep else []
                    self._has_emitted_kept = True
                self._held_pre_cited_system.clear()
            if self._held_table and gated.lstrip().startswith("|"):
                if self._run_active and self._run_table_cols is None:
                    self._flush_withheld_run(out)
                if self._has_emitted_kept:
                    out.append(_collapse_ws(self._pending_ws))
                for h_text, h_sep in self._held_table:
                    out.append(h_text)
                    out.append(h_sep)
                self._held_table.clear()
                self._held_table_has_unemitted_header = False
                self._pending_ws.clear()
                self._has_emitted_kept = True
            self._flush_withheld_run(out)
            if self._held_table:
                self._held_table.clear()
                self._active_kept_table_cols = None
                self._held_table_has_unemitted_header = False
            if self._held_structural:
                if self._has_emitted_kept:
                    out.append(_collapse_ws(self._pending_ws))
                for s_text, s_sep in self._held_structural:
                    out.append(s_text)
                    out.append(s_sep)
                self._held_structural.clear()
                self._pending_ws.clear()
                self._has_emitted_kept = True

            if self._has_emitted_kept:
                out.append(_collapse_ws(self._pending_ws))
            self._pending_ws.clear()
            out.append(gated)
            self._has_emitted_kept = True
            if sep_after:
                self._pending_ws.append(sep_after)
            if kind == "KEEP_CITED":
                self.kept_cited_count += 1
                if self._active_kept_table_cols is None and raw_piece.lstrip().startswith("|"):
                    self._pending_cited_header_cols = _table_column_count(gated)
            return "".join(out)

        if kind == "HOLD_STRUCTURAL":
            self._held_table.clear()
            self._held_structural = [(gated, sep_after)]
            return "".join(out)

        if kind == "TABLE_CANDIDATE":
            self._held_structural.clear()
            self._held_table.clear()
            self._pending_table_row = (gated, sep_after, piece_idx)
            return "".join(out)

        if kind == "TABLE_SEPARATOR":
            self._held_table.clear()
            self._held_structural = [(gated, sep_after)]
            return "".join(out)

        if kind == "WITHHOLD_DOSE":
            from_table = raw_piece.lstrip().startswith("|")
            if from_table and self._active_kept_table_cols is None:
                self._last_withheld_pipe_header = True
            self._handle_withhold(
                is_dose=True,
                is_structural=False,
                sep_after=sep_after,
                sentence_idx=None,
                from_table_row=from_table,
                out=out,
            )
            return "".join(out)

        if kind == "WITHHOLD_CLAIM":
            stripped_piece = gated.strip()
            from_table = raw_piece.lstrip().startswith("|")
            if from_table and self._active_kept_table_cols is None:
                self._last_withheld_pipe_header = True
            if dose_flag is None and stripped_piece not in _REMOVED_MARKER_TEXTS:
                reason = claim_check_piece(
                    _strip_line_start_prefixes(stripped_piece), self._chunk_map
                )
                self._append_claim_removed_flag(piece_idx, reason)
            self._handle_withhold(
                is_dose=False,
                is_claim=True,
                is_structural=False,
                sep_after=sep_after,
                sentence_idx=None,
                from_table_row=from_table,
                out=out,
            )
            return "".join(out)

        if kind == "WITHHOLD_STATEMENT":
            stripped_piece = gated.strip()
            from_table = raw_piece.lstrip().startswith("|")
            if from_table and self._active_kept_table_cols is None:
                self._last_withheld_pipe_header = True
            emit_flag = (
                dose_flag is None
                and stripped_piece not in _REMOVED_MARKER_TEXTS
            )
            self._handle_withhold(
                is_dose=False,
                is_structural=_is_withheld_structural_line(stripped_piece),
                sep_after=sep_after,
                sentence_idx=piece_idx if emit_flag else None,
                from_table_row=from_table,
                out=out,
            )
            return "".join(out)

        return "".join(out)

    def _emit_ready_from_line(
        self, line: str, *, include_newline_on_tail: bool = False
    ) -> tuple[str, str, bool]:
        """Emit complete sentences within a line; return `(emitted, tail, advanced)`."""
        if self._statement_gate and line.lstrip().startswith("|") and not include_newline_on_tail:
            # Keep markdown table rows intact until newline or flush for table-header lookahead.
            return "", line, False

        out: list[str] = []
        pos = 0
        if not (self._statement_gate and line.lstrip().startswith("|")):
            for match in _SENTENCE_SPLIT_RE.finditer(line):
                # Keep leading list/heading markers (e.g. "## 1. Give 500 mg") only at line start
                if (
                    pos == 0
                    and self._at_line_start
                    and not _strip_line_start_prefixes(line[: match.end(1)])
                ):
                    continue
                piece = line[pos : match.end(1)]
                sep = match.group(2)
                if self._statement_gate:
                    emitted = self._step_statement_gate(piece, sep, is_whole_line=False)
                    if emitted:
                        out.append(emitted)
                else:
                    gated, _ = self._gate_piece(piece)
                    out.append(gated)
                    out.append(sep)
                pos = match.end(2)
                self._at_line_start = False

        tail = line[pos:]
        if include_newline_on_tail:
            if self._statement_gate:
                emitted = self._step_statement_gate(
                    tail, "\n", is_whole_line=self._at_line_start
                )
                if emitted:
                    out.append(emitted)
            else:
                gated, _ = self._gate_piece(tail)
                out.append(gated)
                out.append("\n")
            self._at_line_start = True
            return "".join(out), "", True
        return "".join(out), tail, pos > 0

    def feed(self, delta: str) -> str:
        """Consume a delta chunk and return gated text for completed sentences only."""
        if not delta:
            return ""
        self._buffer += delta
        emitted: list[str] = []

        while "\n" in self._buffer:
            line, rest = self._buffer.split("\n", 1)
            done_line, _, _ = self._emit_ready_from_line(line, include_newline_on_tail=True)
            if done_line:
                emitted.append(done_line)
            self._buffer = rest
            self._at_line_start = True

        done_prefix, tail, advanced = self._emit_ready_from_line(self._buffer)
        if advanced:
            if done_prefix:
                emitted.append(done_prefix)
            self._buffer = tail

        return "".join(emitted)

    def flush(self) -> str:
        """Flush and gate any remaining text at end-of-stream."""
        out: list[str] = []
        if self._buffer:
            done_prefix, tail, _ = self._emit_ready_from_line(self._buffer)
            if done_prefix:
                out.append(done_prefix)
            if self._statement_gate:
                if tail:
                    tail_out = self._step_statement_gate(
                        tail, "", is_whole_line=self._at_line_start
                    )
                    if tail_out:
                        out.append(tail_out)
            else:
                gated, _ = self._gate_piece(tail)
                out.append(gated)
            self._buffer = ""
        self._at_line_start = True

        if self._statement_gate:
            self._pending_cited_header_cols = None
            self._last_withheld_pipe_header = False
            self._withheld_table_active = False
            if self._pending_table_row is not None:
                self._resolve_pending_table("EOF", "", "", self._sentence_idx, out)
            if self._active_kept_table_cols is not None:
                self._end_active_kept_table(out)
            self._held_pre_cited_system.clear()
            self._held_structural.clear()
            self._held_table.clear()
            if self._run_active:
                if self._has_emitted_kept:
                    self._flush_withheld_run(out)
                else:
                    self._run_active = False
                    self._run_has_dose_removal = False
                    self._run_has_claim_removal = False
                    self._run_has_sentence = False
                    self._post_run_ws.clear()
            self._pending_ws.clear()
            if self.saw_sentinel and self.kept_cited_count == 0:
                self.flags = [
                    flag
                    for flag in self.flags
                    if flag.flag_type
                    not in (
                        "uncited_statement_removed",
                        "uncited_dose_removed",
                        "claim_unsupported_removed",
                    )
                ]
        return "".join(out)


def gate_answer_text(
    answer_text: str,
    retrieved_chunks: list[CitationMetadata],
    *,
    statement_gate: bool = False,
) -> tuple[str, list[HonestyFlag]]:
    """Apply the identical sentence dose/threshold (and optional statement) gate."""
    gate = SentenceStreamGate(retrieved_chunks, statement_gate=statement_gate)
    gated = gate.feed(answer_text) + gate.flush()
    return gated, gate.flags


def check_honesty_flags(
    answer_text: str,
    retrieved_chunks: list[CitationMetadata],
) -> list[HonestyFlag]:
    """Run all 3 deterministic post-generation honesty checks."""
    flags: list[HonestyFlag] = []
    chunk_map = {c.chunk_id: c for c in retrieved_chunks}
    sentences = split_sentences(answer_text)
    answer_lower = answer_text.lower()

    # 1. Evidence-conflict checker (tracked first so unsupported_claim never shares a sentence)
    conflict_sentence_indices: set[int] = set()
    by_topic: dict[str, list[CitationMetadata]] = defaultdict(list)
    for chunk in retrieved_chunks:
        if chunk.topic_key:
            by_topic[chunk.topic_key.strip().lower()].append(chunk)

    for topic_key, group in by_topic.items():
        directions = {c.direction.strip().lower() for c in group if c.direction}
        regions = sorted({c.region.strip() for c in group if c.region})
        sources = sorted({c.source_org.strip() for c in group if c.source_org})

        if len(directions) >= 2 and len(regions) >= 2:
            missing_regions = [r for r in regions if r.lower() not in answer_lower]
            missing_sources = [s for s in sources if s.lower() not in answer_lower]

            # Find best matching sentence mentioning any conflicting chunk, region, or source
            matched_idx: int | None = None
            group_ids = {c.chunk_id for c in group}
            for idx, sent in enumerate(sentences):
                sent_lower = sent.lower()
                if (
                    any(cid in group_ids for cid in _extract_citation_tokens(sent))
                    or any(r.lower() in sent_lower for r in regions)
                    or any(s.lower() in sent_lower for s in sources)
                    or topic_key.replace("_", " ") in sent_lower
                ):
                    matched_idx = idx
                    conflict_sentence_indices.add(idx)
                    break

            if missing_regions and missing_sources:
                detail = (
                    f"Retrieved evidence conflicts on '{topic_key}' across regions "
                    f"{', '.join(regions)} ({', '.join(sources)}); answer omitted: "
                    f"{', '.join(missing_regions)}."
                )
            elif missing_regions:
                detail = (
                    f"Retrieved evidence conflicts on '{topic_key}' across regions "
                    f"{', '.join(regions)}; answer omitted region(s): "
                    f"{', '.join(missing_regions)}."
                )
            else:
                detail = (
                    f"Evidence conflict noted on '{topic_key}' between "
                    f"{', '.join(regions)} ({', '.join(sources)}); clinician review advised."
                )

            flags.append(
                HonestyFlag(
                    flag_type="evidence_conflict",
                    sentence_index=matched_idx,
                    sentence=sentences[matched_idx] if matched_idx is not None else "",
                    reason=detail,
                    cited_chunk_ids=[c.chunk_id for c in group],
                    conflicting_regions=regions,
                    conflicting_sources=sources,
                )
            )

    # 2. Unsupported-claim & 3. Guideline-origin checkers per sentence
    for idx, sentence in enumerate(sentences):
        if sentence.strip() in _EXACT_SYSTEM_EXEMPT_TEXTS:
            continue
        valid_cids = _extract_valid_citations(sentence, chunk_map)

        # Unsupported-claim checker (NEVER on a sentence flagged with evidence_conflict)
        if idx not in conflict_sentence_indices and _is_clinical_sounding(sentence):
            if not valid_cids and not _has_caveat_phrase(sentence):
                flags.append(
                    HonestyFlag(
                        flag_type="unsupported_claim",
                        sentence_index=idx,
                        sentence=sentence,
                        reason=(
                            "Clinical-sounding statement lacks both a retrieved [chunk_id] "
                            "citation and an explicit uncertainty caveat."
                        ),
                        cited_chunk_ids=[],
                    )
                )

        # Guideline-origin checker
        if _INDIAN_MENTION_RE.search(sentence):
            cited_orgs = [chunk_map[cid].source_org.strip() for cid in valid_cids]
            has_indian_org = any(org.upper() in INDIAN_GUIDELINE_ORGS for org in cited_orgs)
            if not valid_cids or not has_indian_org:
                flags.append(
                    HonestyFlag(
                        flag_type="guideline_origin_mismatch",
                        sentence_index=idx,
                        sentence=sentence,
                        reason=(
                            "Sentence references Indian guidelines/ICMR/MoHFW/NHM/NLEM, but "
                            "no attached citation originates from the verified Indian allow-list "
                            f"({', '.join(sorted(INDIAN_GUIDELINE_ORGS))}); "
                            f"cited orgs={cited_orgs or ['none']}."
                        ),
                        cited_chunk_ids=valid_cids,
                    )
                )

    return flags
