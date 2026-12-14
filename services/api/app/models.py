"""Pydantic models for doctor identity, credential verification, and audit logs."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

VerificationStatus = Literal["UNVERIFIED", "PENDING", "VERIFIED", "REJECTED"]
AdminDecision = Literal["VERIFIED", "REJECTED", "REVOKE"]

_NMC_REG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9/\-\s]{2,30}[A-Za-z0-9]$")


class DoctorIdentity(BaseModel):
    """Authenticated user claims extracted from Cognito JWT."""

    sub: str
    email: str
    full_name: str | None = None
    groups: list[str] = Field(default_factory=list)


class DoctorProfile(BaseModel):
    """Doctor registration and credential verification state."""

    sub: str
    email: str
    full_name: str = ""
    nmc_registration_no: str | None = None
    state_medical_council: str | None = None
    specialty: str | None = None
    verification_status: VerificationStatus = "UNVERIFIED"
    verified_at: str | None = None
    annual_reverify_due: str | None = None
    decision_reason: str | None = None
    reviewed_by: str | None = None
    updated_at: str | None = None


class MeResponse(BaseModel):
    """Response payload for GET /me."""

    sub: str
    email: str
    groups: list[str]
    profile: DoctorProfile


class VerificationSubmissionRequest(BaseModel):
    """Request payload for POST /me/verification (NMC / State Medical Council)."""

    full_name: str = Field(min_length=2, max_length=120)
    nmc_registration_no: str = Field(min_length=4, max_length=32)
    state_medical_council: str = Field(min_length=2, max_length=120)
    specialty: str = Field(min_length=2, max_length=80)

    @field_validator("full_name", "state_medical_council", "specialty")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("Must be at least 2 non-whitespace characters")
        return cleaned

    @field_validator("nmc_registration_no")
    @classmethod
    def _validate_nmc_registration_no(cls, value: str) -> str:
        normalized = " ".join(value.split()).upper()
        if not _NMC_REG_PATTERN.match(normalized):
            raise ValueError(
                "Registration number must be 4-32 characters using letters, digits, '/', or '-'"
            )
        alnum_count = sum(1 for ch in normalized if ch.isalnum())
        if alnum_count < 4 or not any(ch.isdigit() for ch in normalized):
            raise ValueError(
                "Registration number must contain at least 4 alphanumeric characters and a digit"
            )
        return normalized


class VerificationDecisionRequest(BaseModel):
    """Request payload for POST /admin/doctors/{sub}/decision."""

    decision: AdminDecision
    reason: str | None = Field(default=None, max_length=300)


class AuthAuditEvent(BaseModel):
    """Immutable audit entry for verification and review actions (no PII / free text)."""

    sub: str
    event_sk: str
    event_type: str
    actor_sub: str
    old_status: str | None = None
    new_status: str | None = None
    verification_status: VerificationStatus | None = None
    result: str = "success"
    deleted_count: int | None = None
    state_medical_council: str | None = None
    reason: str | None = None
    created_at: str


ClinicalAuditEventType = Literal[
    "CLINICAL_QUERY",
    "CALCULATOR_EXECUTION",
    "CLINICAL_REQUEST_REFUSED",
    "CLINICAL_STREAM_ABORTED",
]

ClinicalAuditReasonCode = Literal[
    "not_verified",
    "group_missing",
    "patient_context",
    "validation",
    "db_waking",
    "other",
    "client_disconnect",
    "model_error",
    "timeout",
]

ClinicalAuditRouteCode = Literal[
    "clinical_status",
    "clinical_chat",
    "clinical_calculators",
    "clinical_calculator_exec",
    "chat_stream",
    "clinical",
]


class ClinicalAuditEvent(BaseModel):
    """Non-PHI audit entry for clinical chat and calculator invocations."""

    sub: str
    event_sk: str
    event_type: ClinicalAuditEventType
    actor_sub: str
    index_version: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    honesty_flags: list[str] = Field(default_factory=list)
    latency_ms: int
    reason_code: ClinicalAuditReasonCode | None = None
    route_code: ClinicalAuditRouteCode | None = None
    created_at: str


class HistoryCitationMetadata(BaseModel):
    """Metadata-only citation stored with persisted turns (never passage text)."""

    chunk_id: str
    title: str = ""
    source_org: str = ""
    year: int | None = None
    section: str = ""
    source_url: str = ""
    evidence_tier: int = 6
    license: str = ""
    commercial_use: bool | None = None
    needs_freshness_review: bool = False


class HistoryConversationHeader(BaseModel):
    """Conversation summary stored as `CONV#<conv_id>` in ChatHistoryTable."""

    conv_id: str
    title: str
    specialty: str
    created_at: str
    updated_at: str
    turn_count: int
    expires_at: int


class HistoryTurn(BaseModel):
    """Single Q&A turn stored as `TURN#<conv_id>#<iso_utc_ts>#<seq4>`."""

    conv_id: str
    turn_id: str
    question_text: str
    answer_text: str
    citations: list[HistoryCitationMetadata] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    honesty_flag_codes: list[str] = Field(default_factory=list)
    red_flag_category: str | None = None
    index_version: str
    truncated: bool = False
    fallback_used: bool = False
    created_at: str
    expires_at: int


class HistoryListResponse(BaseModel):
    """Paginated response for `GET /history`."""

    conversations: list[HistoryConversationHeader]
    next_token: str | None = None


class HistoryConversationDetailResponse(BaseModel):
    """Response for `GET /history/{conv_id}`."""

    conversation: HistoryConversationHeader
    turns: list[HistoryTurn]


class HistoryDeleteResponse(BaseModel):
    """Response for `DELETE /history` and `DELETE /history/{conv_id}`."""

    deleted_count: int
