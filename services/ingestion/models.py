"""Intermediate Silver and Gold chunk models for DocPedia ingestion."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ingestion.manifest import ManifestSource

SectionType = Literal[
    "narrative",
    "dosing_table",
    "table",
    "boxed_warning",
    "contraindications",
    "warnings",
    "indications",
    "interactions",
    "renal_impairment",
    "hepatic_impairment",
    "pregnancy",
    "pediatric_use",
    "abstract",
]


class ParsedBlock(BaseModel):
    """Structured Silver block produced by a source parser."""

    source_id: str
    parent_section: str
    section_type: SectionType = "narrative"
    is_atomic_table: bool = False
    page_number: int | None = None
    text: str


class SilverDocument(BaseModel):
    """Clean Silver representation of a parsed source."""

    source: ManifestSource
    index_version: str
    checksum_verified: bool
    stripped_pages: list[int] = Field(default_factory=list)
    blocks: list[ParsedBlock] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    """Gold chunk record ready for embedding and pgvector + tsvector storage."""

    chunk_id: str
    content_hash: str
    source_id: str
    source_org: str
    title: str
    specialty: str
    region: str
    year: int
    evidence_tier: int = Field(ge=1, le=6)
    evidence_grade: str
    topic_key: str
    direction: str
    license: str
    commercial_use: bool
    source_url: str
    parent_section: str
    section_type: str
    review_by_date: str
    needs_freshness_review: bool
    is_expired: bool
    index_version: str
    text: str
