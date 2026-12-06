"""Section-aware chunker preserving atomic dosing tables and rich freshness metadata."""

from __future__ import annotations

import hashlib
import re
from datetime import date

from ingestion.models import ChunkRecord, SilverDocument

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _content_hash(source_id: str, parent_section: str, text: str) -> str:
    payload = f"{source_id}|{parent_section}|{' '.join(text.split())}".encode()
    return hashlib.sha256(payload).hexdigest()


def _split_narrative(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = _SENTENCE_SPLIT_RE.split(cleaned)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            # Flush existing buffer, then slice oversized sentence on word boundaries
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            start = 0
            while start < len(sentence):
                end = min(start + max_chars, len(sentence))
                if end < len(sentence):
                    space_idx = sentence.rfind(" ", start, end)
                    if space_idx > start + max_chars // 2:
                        end = space_idx
                part = sentence[start:end].strip()
                if part:
                    chunks.append(part)
                start = (
                    max(end - overlap_chars, start + 1) if end < len(sentence) else len(sentence)
                )
            continue

        added_len = len(sentence) + (1 if current else 0)
        if current_len + added_len > max_chars and current:
            chunks.append(" ".join(current))
            # Retain trailing context up to overlap_chars
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) + 1 > overlap_chars:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current = tail
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

        current.append(sentence)
        current_len += len(sentence) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_silver_document(
    silver_doc: SilverDocument,
    *,
    max_chars: int = 2000,
    overlap_chars: int = 200,
    as_of_date: date | None = None,
) -> list[ChunkRecord]:
    """Chunk a SilverDocument into Gold ChunkRecords with full metadata and atomic tables."""
    today = as_of_date or date.today()
    src = silver_doc.source
    is_expired = today > src.review_by_date
    needs_freshness_review = is_expired or ((today.year - src.year) >= 5)

    topic_key = src.topic_key or src.source_id
    direction = src.direction or "reference"

    chunks: list[ChunkRecord] = []
    chunk_counter = 0

    for block in silver_doc.blocks:
        if block.is_atomic_table:
            # Never split an atomic dosing/reference table in half
            parts = [block.text.strip()]
        else:
            parts = _split_narrative(
                block.text,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )

        for part in parts:
            if not part:
                continue
            chunk_counter += 1
            full_text = f"[{block.parent_section}] {part}"
            c_hash = _content_hash(src.source_id, block.parent_section, full_text)
            chunk_id = f"{src.source_id}--c{chunk_counter:04d}-{c_hash[:8]}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    content_hash=c_hash,
                    source_id=src.source_id,
                    source_org=src.source_org,
                    title=src.title,
                    specialty=src.specialty,
                    region=src.region,
                    year=src.year,
                    evidence_tier=src.evidence_tier,
                    evidence_grade=src.evidence_grade,
                    topic_key=topic_key,
                    direction=direction,
                    license=src.license,
                    commercial_use=src.commercial_use,
                    source_url=src.source_url,
                    parent_section=block.parent_section,
                    section_type=block.section_type,
                    review_by_date=src.review_by_date.isoformat(),
                    needs_freshness_review=needs_freshness_review,
                    is_expired=is_expired,
                    index_version=silver_doc.index_version,
                    text=full_text,
                )
            )

    return chunks
