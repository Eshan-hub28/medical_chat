"""Pydantic data models for DocPedia clinical orchestration."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

UUID_V4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

ADVISORY_DISCLAIMER = (
    "DocPedia provides cited clinical reference information for verified clinicians only. "
    "It is an advisory aid — not a substitute for independent clinical judgment, physical "
    "examination, or institutional protocols."
)


class CitationMetadata(BaseModel):
    chunk_id: str
    source_id: str = ""
    source_org: str
    title: str
    year: int | None = None
    evidence_tier: int = Field(default=6, ge=1, le=6)
    source_url: str = ""
    parent_section: str = ""
    needs_freshness_review: bool = False
    is_expired: bool = False
    text: str
    license: str = ""
    commercial_use: bool | None = None
    topic_key: str | None = None
    direction: str | None = None
    region: str | None = None
    score: float = 0.0


class HonestyFlag(BaseModel):
    flag_type: Literal[
        "unsupported_claim",
        "evidence_conflict",
        "guideline_origin_mismatch",
        "uncited_dose_removed",
    ]
    sentence_index: int | None = None
    sentence: str
    reason: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    conflicting_regions: list[str] = Field(default_factory=list)
    conflicting_sources: list[str] = Field(default_factory=list)


class RedFlagAlert(BaseModel):
    detected: bool = False
    category: str | None = None
    banner: str | None = None
    matched_terms: list[str] = Field(default_factory=list)


class InputGuardrailResult(BaseModel):
    allowed: bool = True
    reason: str | None = None
    refusal_message: str | None = None


class QueryClassification(BaseModel):
    intent: Literal["clinical_qa", "drug_info", "calculator", "out_of_scope"] = "clinical_qa"
    specialty: str = "general_medicine"
    entities: list[str] = Field(default_factory=list)
    calculator_hint: str | None = None
    diagnosis_cds_blocked: bool = False


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class OrchestratorRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    specialty: str | None = None
    conv_id: str | None = None
    session_history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    stream: bool = True

    @field_validator("conv_id")
    @classmethod
    def _validate_conv_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not UUID_V4_RE.match(cleaned):
            raise ValueError("conv_id must be a valid UUID v4")
        return cleaned.lower()


class OrchestratorResponse(BaseModel):
    answer: str
    red_flag: RedFlagAlert = Field(default_factory=RedFlagAlert)
    citations: list[CitationMetadata] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    honesty_flags: list[HonestyFlag] = Field(default_factory=list)
    classification: QueryClassification = Field(default_factory=QueryClassification)
    index_version: str = "pgvector-v1"
    latency_ms: int = 0
    fallback_used: bool = False
    conv_id: str | None = None
    history_saved: bool = False
    disclaimer: str = ADVISORY_DISCLAIMER
