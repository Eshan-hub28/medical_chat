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
from collections import defaultdict

from .guardrails import FIXED_RED_FLAG_BANNERS, FIXED_REFUSAL_MESSAGES
from .models import ADVISORY_DISCLAIMER, CitationMetadata, HonestyFlag

REMOVED_UNCITED_DOSE_TEXT = "[Removed: dose statement without a cited source]"
_CITE_GROUP_BODY = r"[A-Za-z0-9_.:-]+(?:\s*[,;]\s*[A-Za-z0-9_.:-]+)*"
_CITE_MAYBE_PARTIAL = r"[A-Za-z0-9_.:-]*(?:\s*[,;]\s*[A-Za-z0-9_.:-]*)*"
_SENTENCE_SPLIT_RE = re.compile(
    rf"([.!?](?:\s*\[{_CITE_GROUP_BODY}\])*)(\s+)"
    rf"(?=[A-Z0-9*(\"']|\[(?!{_CITE_MAYBE_PARTIAL}(?:\]|$)))"
)
_LIST_OR_HEADING_PREFIX_RE = re.compile(r"^(?:[-*•]+|\d+[.)]|#{1,6})\s+")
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

# G1 (D-034): Number + Cue widened dose/threshold detection (outside [citation] markers)
_BRACKET_CITATION_STRIP_RE = re.compile(r"\[[^\]]*\]")

_NUMBER_WORD_RE = re.compile(
    r"\b(?:"
    r"half|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"fifteen|twenty|thirty|fifty|hundred|thousand|once|twice|thrice"
    r")\b",
    re.IGNORECASE,
)

_UNIT_AFTER_NUM_OR_BOUNDARY = (
    r"(?:\b|(?<=\d))(?:"
    r"mg/dl|mg|mcg|[µμ]g|micrograms?|milligrams?|grams?|g|ng|kg|ml|l|"
    r"iu|u|units?|meq|mmol|ms|bpm|mmhg|cm"
    r")\b"
)

_CUE_RE = re.compile(
    r"(?:"
    # Dose forms
    r"\b(?:tablets?|tabs?|capsules?|caps?|puffs?|drops?|sachets?|amps?|ampoules?|"
    r"vials?|sprays?|patch(?:es)?|doses?)\b"
    # Units (including compact 500mg / 10U forms and temperature/percent symbols)
    rf"|{_UNIT_AFTER_NUM_OR_BOUNDARY}"
    r"|(?<!\w)°\s*[cf]\b"
    r"|(?:\d\s*%|(?<!\w)%(?!\w))"
    # Frequency / route
    r"|\b(?:daily|nightly|at\s+night|once|twice|thrice|bd|bid|tid|tds|qid|od|hs|sos|prn|stat|"
    r"q\d+h|every\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(?:hours?|days?)|per\s+day|iv|im|sc|po|infusion|bolus|titrate|taper)\b"
    # Comparators (word and symbol forms)
    r"|\b(?:below|above|under|over|less\s+than|greater\s+than|more\s+than|at\s+least|"
    r"up\s+to|maximum|max|minimum|target|cut-off|cutoff|threshold|or\s+more|or\s+less)\b"
    r"|<=|>=|≤|≥|[><=]"
    # Vitals / labs
    r"|\b(?:glucose|fpg|ppg|rbs|hba1c|ldl|hdl|cholesterol|triglycerides|tsh|qtc|spo2|"
    r"saturation|temperature|heart\s+rate|hr|rr|alt|ast|bilirubin|albumin|calcium|"
    r"magnesium|troponin|cd4|viral\s+load|bmi|weight|"
    r"egfr|gfr|creatinine|crcl|potassium|sodium|inr|bp|sbp|dbp|platelets|hemoglobin|lactate)\b"
    r")",
    re.IGNORECASE,
)

_FIXED_SYSTEM_EXEMPT_SOURCES: tuple[str, ...] = (
    ADVISORY_DISCLAIMER,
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


def split_sentences(text: str) -> list[str]:
    """Split generated markdown/prose into sentences, keeping trailing citations attached."""
    sentences: list[str] = []
    for block in re.split(r"\n+", text.strip()):
        cleaned = block.strip()
        if not cleaned:
            continue
        # Strip leading list bullets/numbering while keeping markdown `#` headings identifiable
        cleaned = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", cleaned).strip()
        if not cleaned:
            continue
        pos = 0
        for match in _SENTENCE_SPLIT_RE.finditer(cleaned):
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


def _extract_valid_citations(sentence: str, chunk_map: dict[str, CitationMetadata]) -> list[str]:
    if not chunk_map:
        return []
    return [cid for cid in _extract_citation_tokens(sentence) if cid in chunk_map]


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


def _has_number_outside_citations(text: str) -> bool:
    """Return True if text contains a digit or number word outside ``[...]`` markers."""
    stripped = _BRACKET_CITATION_STRIP_RE.sub(" ", text)
    return bool(re.search(r"\d", stripped) or _NUMBER_WORD_RE.search(stripped))


def _has_dose_or_threshold(text: str) -> bool:
    """Detect doses, strengths, units, or thresholds via strict patterns OR number+cue."""
    if _DOSE_OR_UNIT_RE.search(text) or _LAB_THRESHOLD_RE.search(text):
        return True
    stripped = _BRACKET_CITATION_STRIP_RE.sub(" ", text)
    return bool(_has_number_outside_citations(text) and _CUE_RE.search(stripped))


def _gate_single_segment(
    segment: str,
    chunk_map: dict[str, CitationMetadata],
    sentence_index: int,
) -> tuple[str, HonestyFlag | None]:
    """Deterministic dose/threshold citation gate for one completed sentence."""
    stripped = segment.strip()
    cleaned = _LIST_OR_HEADING_PREFIX_RE.sub("", stripped).strip()
    if not cleaned:
        return segment, None
    if stripped in _EXACT_SYSTEM_EXEMPT_TEXTS or cleaned in _EXACT_SYSTEM_EXEMPT_TEXTS:
        return segment, None

    if not _has_dose_or_threshold(cleaned):
        return segment, None

    valid_cids = _extract_valid_citations(cleaned, chunk_map)
    if valid_cids:
        return segment, None

    flag = HonestyFlag(
        flag_type="uncited_dose_removed",
        sentence_index=sentence_index,
        sentence="",
        reason=(
            "Dose, strength, unit, or threshold statement lacked a retrieved "
            "[chunk_id] citation and was removed before display."
        ),
        cited_chunk_ids=[],
    )
    return REMOVED_UNCITED_DOSE_TEXT, flag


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
