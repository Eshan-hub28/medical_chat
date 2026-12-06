"""Quality gates for Gold chunks: deduplication, broken-text, licence, and expiry checks."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ingestion.manifest import IngestionMode
from ingestion.models import ChunkRecord


class QualityGateRejection(BaseModel):
    """Details for a single chunk rejected by quality gates."""

    chunk_id: str
    source_id: str
    reason: str


class QualityReport(BaseModel):
    """Structured report emitted by ingestion quality gates."""

    mode: IngestionMode
    total_input_chunks: int
    accepted_chunks: int
    duplicates_removed: int
    broken_text_rejected: int
    license_blocked: int
    expired_chunks_flagged: int
    freshness_review_flagged: int
    rejections: list[QualityGateRejection] = Field(default_factory=list)


def _is_broken_text(text: str, *, section_type: str) -> str | None:
    stripped = text.strip()
    if len(stripped) < 40:
        return "Chunk text shorter than 40 characters"
    replacement_chars = stripped.count("\ufffd")
    if replacement_chars / max(1, len(stripped)) > 0.02:
        return "Excessive Unicode replacement characters (broken PDF encoding)"
    if section_type not in ("table", "dosing_table"):
        alpha_count = sum(1 for ch in stripped if ch.isalpha())
        if alpha_count / max(1, len(stripped)) < 0.35:
            return "Low alphabetic density (corrupted or non-prose OCR block)"
    return None


def apply_quality_gates(
    chunks: list[ChunkRecord],
    *,
    mode: IngestionMode = "commercial",
) -> tuple[list[ChunkRecord], QualityReport]:
    """Run deduplication, broken-text, licence, and expiry checks on Gold chunks."""
    seen_hashes: set[str] = set()
    accepted: list[ChunkRecord] = []
    rejections: list[QualityGateRejection] = []

    duplicates_removed = 0
    broken_text_rejected = 0
    license_blocked = 0
    expired_flagged = 0
    freshness_flagged = 0

    for chunk in chunks:
        if not chunk.license.strip():
            license_blocked += 1
            rejections.append(
                QualityGateRejection(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    reason="Missing license metadata",
                )
            )
            continue

        if mode == "commercial" and not chunk.commercial_use:
            license_blocked += 1
            rejections.append(
                QualityGateRejection(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    reason="commercial_use=False blocked in commercial mode",
                )
            )
            continue

        broken_reason = _is_broken_text(chunk.text, section_type=chunk.section_type)
        if broken_reason is not None:
            broken_text_rejected += 1
            rejections.append(
                QualityGateRejection(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    reason=broken_reason,
                )
            )
            continue

        if chunk.content_hash in seen_hashes:
            duplicates_removed += 1
            rejections.append(
                QualityGateRejection(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    reason="Duplicate content_hash",
                )
            )
            continue

        seen_hashes.add(chunk.content_hash)
        if chunk.is_expired:
            expired_flagged += 1
        if chunk.needs_freshness_review:
            freshness_flagged += 1
        accepted.append(chunk)

    report = QualityReport(
        mode=mode,
        total_input_chunks=len(chunks),
        accepted_chunks=len(accepted),
        duplicates_removed=duplicates_removed,
        broken_text_rejected=broken_text_rejected,
        license_blocked=license_blocked,
        expired_chunks_flagged=expired_flagged,
        freshness_review_flagged=freshness_flagged,
        rejections=rejections,
    )
    return accepted, report
