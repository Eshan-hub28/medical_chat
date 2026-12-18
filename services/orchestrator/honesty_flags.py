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

from .guardrails import (
    FIXED_RED_FLAG_BANNERS,
    FIXED_REFUSAL_MESSAGES,
    normalize_safety_text,
)
from .models import (
    ADVISORY_DISCLAIMER,
    MODEL_UNAVAILABLE_TEXT,
    RETRIEVAL_UNAVAILABLE_TEXT,
    CitationMetadata,
    HonestyFlag,
)

REMOVED_UNCITED_DOSE_TEXT = "[Removed: numeric statement without a cited source]"
REMOVED_UNCITED_TABLE_ROW_TEXT = "| [Removed: numeric statement without a cited source] |"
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
    "Advisory Only (SR-6): Not a substitute for independent clinical judgment.",
    (
        "Advisory Only (SR-6): Cited clinical reference for verified physicians. "
        "Confirm dosing, renal/hepatic function, and institutional protocol before prescribing."
    ),
    (
        "Insufficient evidence in retrieved sources to answer this clinical query. "
        "Verify clinically against primary guidelines."
    ),
    (
        "Insufficient evidence in retrieved sources to answer this clinical query. "
        "Verify clinically against primary guidelines or ensure the corpus database "
        "is populated."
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


class SentenceStreamGate:
    """Buffers text deltas and gates each completed sentence before emitting it.

    Using the identical splitter/gate on buffered SSE chunks and full JSON answers
    guarantees streamed output == non-stream JSON output for the same model text.
    """

    def __init__(self, retrieved_chunks: list[CitationMetadata]) -> None:
        self._chunk_map = {c.chunk_id: c for c in retrieved_chunks}
        self._buffer = ""
        self._sentence_idx = 0
        self.flags: list[HonestyFlag] = []

    def _gate_piece(self, piece: str) -> str:
        if not piece or not piece.strip():
            return piece
        gated, flag = _gate_single_segment(piece, self._chunk_map, self._sentence_idx)
        self._sentence_idx += 1
        if flag is not None:
            self.flags.append(flag)
        return gated

    def _emit_ready_from_line(self, line: str) -> tuple[str, str]:
        """Emit complete sentences within a single line while keeping incomplete tail."""
        out: list[str] = []
        pos = 0
        for match in _SENTENCE_SPLIT_RE.finditer(line):
            # Keep leading list/heading markers (e.g. "## 1. Give 500 mg") attached to the item
            if pos == 0 and not _strip_line_start_prefixes(line[: match.end(1)]):
                continue
            piece = line[pos : match.end(1)]
            out.append(self._gate_piece(piece))
            out.append(match.group(2))
            pos = match.end(2)
        return "".join(out), line[pos:]

    def feed(self, delta: str) -> str:
        """Consume a delta chunk and return gated text for completed sentences only."""
        if not delta:
            return ""
        self._buffer += delta
        emitted: list[str] = []

        while "\n" in self._buffer:
            line, rest = self._buffer.split("\n", 1)
            done_prefix, tail = self._emit_ready_from_line(line)
            emitted.append(done_prefix)
            emitted.append(self._gate_piece(tail))
            emitted.append("\n")
            self._buffer = rest

        done_prefix, tail = self._emit_ready_from_line(self._buffer)
        if done_prefix:
            emitted.append(done_prefix)
            self._buffer = tail

        return "".join(emitted)

    def flush(self) -> str:
        """Flush and gate any remaining text at end-of-stream."""
        if not self._buffer:
            return ""
        done_prefix, tail = self._emit_ready_from_line(self._buffer)
        out = done_prefix + self._gate_piece(tail)
        self._buffer = ""
        return out


def gate_answer_text(
    answer_text: str,
    retrieved_chunks: list[CitationMetadata],
) -> tuple[str, list[HonestyFlag]]:
    """Apply the identical sentence dose/threshold citation gate to a full answer."""
    gate = SentenceStreamGate(retrieved_chunks)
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
