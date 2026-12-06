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

from .models import CitationMetadata, HonestyFlag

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
    r"\b\d+(?:\.\d+)?\s*(?:mg/kg|mg/dl|g/dl|mcg|ug|mg|meq/l|mmol/l|ml/min|mmhg|iu|"
    r"units/kg|units|bd|od|tds|qid|q\d+h)\b",
    re.IGNORECASE,
)

_LAB_THRESHOLD_RE = re.compile(
    r"\b(?:egfr|gfr|creatinine|crcl|hba1c|potassium|sodium|inr|bp|sbp|dbp|"
    r"platelets|hemoglobin|lactate)\s*(?:of|is|<|<=|>|>=|=|:)?\s*\d+(?:\.\d+)?",
    re.IGNORECASE,
)

_CLINICAL_DIRECTIVE_RE = re.compile(
    r"\b(recommended|recommend|should|must|contraindicated|avoid|first-line|"
    r"second-line|administer|initiate|prescribe|discontinue|withhold|indicated)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split generated markdown/prose into sentences without breaking decimals."""
    sentences: list[str] = []
    for block in re.split(r"\n+", text.strip()):
        cleaned = block.strip()
        if not cleaned:
            continue
        # Strip leading markdown list bullets / headings
        cleaned = re.sub(r"^(?:[-*•]+|\d+[.)]|#{1,6})\s+", "", cleaned).strip()
        if not cleaned:
            continue
        # Split on sentence punctuation followed by whitespace and uppercase/bracket/digit
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", cleaned)
        for part in parts:
            s = part.strip()
            if s:
                sentences.append(s)
    return sentences


def _is_heading_or_label_only(sentence: str) -> bool:
    """Skip pure markdown headings or bold section headers (e.g. '**Boxed Warning**')."""
    stripped = sentence.strip()
    if not stripped:
        return True
    if _DOSE_OR_UNIT_RE.search(stripped) or _LAB_THRESHOLD_RE.search(stripped):
        return False
    if _CLINICAL_DIRECTIVE_RE.search(stripped):
        return False
    return bool(
        re.match(r"^(?:#{1,6}\s+.+|\*\*[^*]+\*\*:?|[A-Za-z0-9][^*\n.!?]{0,80}:)$", stripped)
    )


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
