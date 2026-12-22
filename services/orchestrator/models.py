"""Pydantic data models for DocPedia clinical orchestration."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

UUID_V4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def diagnosis_cds_enabled(value: object) -> bool:
    """Strict parser: enabled ONLY when value is literally `'true'` (after strip)."""
    return value is not None and str(value).strip() == "true"

ADVISORY_DISCLAIMER = (
    "DocPedia provides cited clinical reference information for verified clinicians only. "
    "It is an advisory aid — not a substitute for independent clinical judgment, physical "
    "examination, or institutional protocols."
)
MODEL_UNAVAILABLE_TEXT = (
    "DocPedia could not write an answer right now because of a technical problem. "
    "No clinical information is shown for this question. Please try again in a minute."
)
RETRIEVAL_UNAVAILABLE_TEXT = (
    "DocPedia could not search its library right now because of a technical problem. "
    "This does not mean that no evidence exists. Please try again in a minute."
)
NO_LIBRARY_SOURCE_TEXT = (
    "DocPedia's library has no source that answers this question, so no clinical "
    "information is shown. DocPedia answers clinical reference questions from its "
    "approved library only. The absence of a warning here does NOT mean that a drug "
    "or treatment is safe for this use."
)

AnswerKind = Literal["cited", "no_library_source", "technical_failure"]

DegradedReason = Literal[
    "model_unavailable",
    "model_interrupted",
    "retrieval_unavailable",
]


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
        "uncited_statement_removed",
        "claim_unsupported_removed",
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


class PatientContext(BaseModel):
    """Strict optional non-identifying clinical context (only used when enabled)."""

    model_config = ConfigDict(extra="forbid")

    age_years: int | None = Field(default=None, ge=0, le=120)
    sex: Literal["female", "male", "other"] | None = None
    weight_kg: float | None = Field(default=None, ge=0.5, le=400.0)
    pregnancy: Literal["not_pregnant", "pregnant", "breastfeeding"] | None = None
    allergies: list[Annotated[str, Field(min_length=1, max_length=60)]] | None = Field(
        default=None,
        max_length=20,
    )
    egfr: float | None = Field(default=None, ge=0.0, le=200.0)
    medications: list[Annotated[str, Field(min_length=1, max_length=80)]] | None = Field(
        default=None,
        max_length=30,
    )

    @field_validator("allergies", "medications", mode="before")
    @classmethod
    def _strip_list_items(cls, value: Any) -> Any:
        if value is None or not isinstance(value, list):
            return value
        return [item.strip() if isinstance(item, str) else item for item in value]

    def is_empty(self) -> bool:
        return (
            self.age_years is None
            and self.sex is None
            and self.weight_kg is None
            and self.pregnancy is None
            and not self.allergies
            and self.egfr is None
            and not self.medications
        )


class OrchestratorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    specialty: str | None = None
    conv_id: str | None = None
    session_history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    patient_context: PatientContext | None = None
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
    degraded_reason: DegradedReason | None = None
    answer_kind: AnswerKind | None = None
    conv_id: str | None = None
    history_saved: bool = False
    disclaimer: str = ADVISORY_DISCLAIMER
