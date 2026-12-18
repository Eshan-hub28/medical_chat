"""Clinical chat & deterministic calculator endpoints (SR-11 verified-doctor gated)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from app.auth import (
    ApiJsonError,
    StreamAuditState,
    build_audited_sse_response,
    get_repository,
    get_verified_profile,
    require_verified_doctor,
    safe_record_clinical_audit,
    sanitize_validation_errors,
)
from app.config import Settings
from app.history_routes import get_history_store
from app.history_store import (
    ChatHistoryStore,
    clean_and_check_patient_context,
    filter_cited_citations,
    has_patient_context_marker,
    persist_completed_turn,
)
from app.models import (
    ClinicalAuditReasonCode,
    ClinicalAuditRouteCode,
    DoctorProfile,
)
from app.repository import DoctorAuthRepository

# Ensure sibling workspace packages (services/tools, services/orchestrator) resolve even
# when invoked outside editable installs.
_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import (  # noqa: E402
    ADVISORY_DISCLAIMER,
    AnswerKind,
    ChatTurn,
    CitationMetadata,
    DegradedReason,
    HonestyFlag,
    OrchestratorRequest,
    RedFlagAlert,
)
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402
from orchestrator.retrieval import KnowledgeBaseWaking  # noqa: E402
from orchestrator.retriever import HybridRetriever  # noqa: E402
from tools.calculators import (  # noqa: E402
    CALCULATOR_REGISTRY,
    CalculatorInfo,
    CalculatorOutput,
    list_calculators,
    run_calculator,
)


def _get_orchestrator(request: Request) -> ClinicalOrchestrator:
    return request.app.state.clinical_orchestrator


def build_default_orchestrator(settings: Settings) -> ClinicalOrchestrator:
    retriever = HybridRetriever(
        database_url=settings.database_url,
        aws_region=settings.aws_region,
        embedding_model_id=settings.bedrock_embedding_model_id,
    )
    return ClinicalOrchestrator(
        retriever=retriever,
        aws_region=settings.aws_region,
        fast_model_id=settings.bedrock_fast_model_id,
        answer_model_id=settings.bedrock_answer_model_id,
        enable_diagnosis_cds=settings.enable_diagnosis_cds,
    )


def _format_sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _kb_waking_response(exc: KnowledgeBaseWaking) -> JSONResponse:
    retry_after = exc.retry_after_s
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": "knowledge_base_waking", "retry_after_s": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


class ClinicalChatResponse(BaseModel):
    """HTTP JSON response for `/clinical/chat` omitting unchecked classifier entities/specialty."""

    answer: str
    red_flag: RedFlagAlert = Field(default_factory=RedFlagAlert)
    citations: list[CitationMetadata] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    honesty_flags: list[HonestyFlag] = Field(default_factory=list)
    intent: Literal["clinical_qa", "drug_info", "calculator", "out_of_scope"] = "clinical_qa"
    index_version: str = "pgvector-v1"
    latency_ms: int = 0
    fallback_used: bool = False
    degraded_reason: DegradedReason | None = None
    answer_kind: AnswerKind | None = None
    conv_id: str | None = None
    history_saved: bool = False
    disclaimer: str = ADVISORY_DISCLAIMER


def prepare_clinical_request(
    payload: OrchestratorRequest,
    orchestrator: ClinicalOrchestrator,
    *,
    repo: DoctorAuthRepository | None = None,
    sub: str | None = None,
    route_code: ClinicalAuditRouteCode = "clinical_chat",
) -> OrchestratorRequest:
    """Enforce D-041/D-044 entry rules before classification, retrieval, or persistence."""

    def _refuse(
        reason_code: ClinicalAuditReasonCode,
        error_payload: dict[str, Any],
    ) -> ApiJsonError:
        if repo is not None and sub:
            safe_record_clinical_audit(
                repo,
                sub=sub,
                event_type="CLINICAL_REQUEST_REFUSED",
                reason_code=reason_code,
                route_code=route_code,
            )
        return ApiJsonError(status.HTTP_422_UNPROCESSABLE_CONTENT, error_payload)

    if (
        payload.patient_context is not None
        and not payload.patient_context.is_empty()
        and not bool(getattr(orchestrator, "enable_diagnosis_cds", False))
    ):
        raise _refuse("patient_context", {"error": "patient_context_disabled"})

    cleaned_query = clean_and_check_patient_context(payload.query)
    if cleaned_query is None:
        raise _refuse("patient_context", {"error": "patient_context_in_query"})
    if not cleaned_query:
        raise _refuse("validation", {"error": "empty_query"})

    cleaned_history: list[ChatTurn] = []
    for turn in payload.session_history:
        if turn.role == "user":
            cleaned_turn = clean_and_check_patient_context(turn.content)
            if cleaned_turn is None:
                raise _refuse("patient_context", {"error": "patient_context_in_query"})
            if not cleaned_turn:
                raise _refuse("validation", {"error": "invalid_history"})
            cleaned_history.append(turn.model_copy(update={"content": cleaned_turn}))
        elif has_patient_context_marker(turn.content):
            continue
        else:
            cleaned_history.append(turn)

    return payload.model_copy(
        update={"query": cleaned_query, "session_history": cleaned_history}
    )


class ClinicalAccessStatusResponse(BaseModel):
    """Response payload for verified-only clinical workspace gate check."""

    access: str = "granted"
    sub: str
    verification_status: str
    specialty: str | None = None
    annual_reverify_due: str | None = None


def create_clinical_router() -> APIRouter:
    router = APIRouter(
        prefix="/clinical",
        tags=["clinical"],
        dependencies=[Depends(require_verified_doctor)],
    )

    @router.get(
        "/status",
        response_model=ClinicalAccessStatusResponse,
        summary="Verify doctor credential gate status (SR-11: verified doctors only)",
    )
    def clinical_access_status(
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
    ) -> ClinicalAccessStatusResponse:
        return ClinicalAccessStatusResponse(
            access="granted",
            sub=verified_profile.sub,
            verification_status=verified_profile.verification_status,
            specialty=verified_profile.specialty,
            annual_reverify_due=verified_profile.annual_reverify_due,
        )

    @router.get(
        "/calculators",
        response_model=list[CalculatorInfo],
        summary="List all 14 deterministic P1 clinical calculators (verified doctors only)",
    )
    def get_calculators() -> list[CalculatorInfo]:
        return list_calculators()

    @router.post(
        "/calculators/{calculator_id}",
        response_model=CalculatorOutput,
        summary="Execute a deterministic clinical calculator (verified doctors only)",
    )
    def execute_calculator(
        calculator_id: str,
        payload: Annotated[dict[str, Any], Body(...)],
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
    ) -> CalculatorOutput:
        started = time.perf_counter()
        try:
            result = run_calculator(calculator_id, payload)
        except KeyError as exc:
            raise ApiJsonError(
                status.HTTP_404_NOT_FOUND,
                {"error": "unknown_calculator"},
            ) from exc
        except ValidationError as exc:
            safe_record_clinical_audit(
                repo,
                sub=verified_profile.sub,
                event_type="CLINICAL_REQUEST_REFUSED",
                reason_code="validation",
                route_code="clinical_calculator_exec",
            )
            spec = CALCULATOR_REGISTRY.get(calculator_id.strip().lower())
            allowed = frozenset(
                {"body", *(spec.input_model.model_fields.keys() if spec else ())}
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=sanitize_validation_errors(
                    exc.errors(
                        include_url=False,
                        include_input=False,
                        include_context=False,
                    ),
                    allowed_loc_names=allowed,
                ),
            ) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        safe_record_clinical_audit(
            repo,
            sub=verified_profile.sub,
            event_type="CALCULATOR_EXECUTION",
            index_version=f"calculator:{calculator_id}",
            cited_chunk_ids=[],
            honesty_flags=[],
            latency_ms=latency_ms,
            route_code="clinical_calculator_exec",
        )
        return result

    @router.post(
        "/chat",
        response_model=ClinicalChatResponse,
        summary="Clinical reference chat via Bedrock + pgvector (SSE or JSON)",
    )
    def clinical_chat(
        payload: OrchestratorRequest,
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
        history_store: Annotated[ChatHistoryStore, Depends(get_history_store)],
        orchestrator: Annotated[ClinicalOrchestrator, Depends(_get_orchestrator)],
    ) -> Any:
        effective_payload = prepare_clinical_request(
            payload,
            orchestrator,
            repo=repo,
            sub=verified_profile.sub,
            route_code="clinical_chat",
        )
        conv_id = effective_payload.conv_id or str(uuid4())
        if not effective_payload.stream:
            try:
                response = orchestrator.run(effective_payload)
            except KnowledgeBaseWaking as exc:
                safe_record_clinical_audit(
                    repo,
                    sub=verified_profile.sub,
                    event_type="CLINICAL_REQUEST_REFUSED",
                    reason_code="db_waking",
                    route_code="clinical_chat",
                )
                return _kb_waking_response(exc)
            flag_types = [f.flag_type for f in response.honesty_flags]
            safe_record_clinical_audit(
                repo,
                sub=verified_profile.sub,
                event_type="CLINICAL_QUERY",
                index_version=response.index_version,
                cited_chunk_ids=response.cited_chunk_ids,
                honesty_flags=flag_types,
                latency_ms=response.latency_ms,
                route_code="clinical_chat",
            )
            cited_citations = filter_cited_citations(
                response.citations, response.cited_chunk_ids
            )
            history_saved = persist_completed_turn(
                history_store,
                sub=verified_profile.sub,
                conv_id=conv_id,
                question_text=effective_payload.query,
                answer_text=response.answer,
                specialty=effective_payload.specialty or "General / Internal Medicine",
                citations=cited_citations,
                cited_chunk_ids=response.cited_chunk_ids,
                honesty_flag_codes=flag_types,
                red_flag_category=(
                    response.red_flag.category if response.red_flag.detected else None
                ),
                index_version=response.index_version,
                truncated=False,
                fallback_used=response.fallback_used,
            )
            return ClinicalChatResponse(
                answer=response.answer,
                red_flag=response.red_flag,
                citations=cited_citations,
                cited_chunk_ids=response.cited_chunk_ids,
                retrieved_chunk_ids=response.retrieved_chunk_ids,
                honesty_flags=response.honesty_flags,
                intent=response.classification.intent,
                index_version=response.index_version,
                latency_ms=response.latency_ms,
                fallback_used=response.fallback_used,
                degraded_reason=response.degraded_reason,
                answer_kind=response.answer_kind,
                conv_id=conv_id,
                history_saved=history_saved,
                disclaimer=response.disclaimer,
            )

        started_ms = time.perf_counter()
        stream_iter: Iterator[dict[str, Any]] | None = None
        buffered_events: list[dict[str, Any]] = []
        try:
            stream_iter = iter(orchestrator.stream_chat(effective_payload))
            for item in stream_iter:
                buffered_events.append(item)
                if item.get("event") in {"token", "citations", "honesty_flags", "done"}:
                    break
        except KnowledgeBaseWaking as exc:
            safe_record_clinical_audit(
                repo,
                sub=verified_profile.sub,
                event_type="CLINICAL_REQUEST_REFUSED",
                reason_code="db_waking",
                route_code="clinical_chat",
            )
            return _kb_waking_response(exc)
        except Exception:
            if stream_iter is not None:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    close_fn()
            safe_record_clinical_audit(
                repo,
                sub=verified_profile.sub,
                event_type="CLINICAL_STREAM_ABORTED",
                latency_ms=int((time.perf_counter() - started_ms) * 1000),
                reason_code="model_error",
                route_code="clinical_chat",
            )
            raise

        state = StreamAuditState()

        def _event_stream() -> Iterator[str]:
            gated_tokens: list[str] = []
            red_flag_category: str | None = None
            citations_meta: list[Any] = []

            def _handle(item: dict[str, Any]) -> str:
                nonlocal red_flag_category, citations_meta
                event_name = item["event"]
                data = item["data"]
                if event_name == "red_flag" and isinstance(data, dict):
                    red_flag_category = data.get("category")
                elif event_name == "token" and isinstance(data, dict):
                    chunk_text = data.get("text")
                    if isinstance(chunk_text, str):
                        gated_tokens.append(chunk_text)
                elif event_name == "citations" and isinstance(data, list):
                    citations_meta = data
                elif event_name == "error" and isinstance(data, dict):
                    state.abort_reason = (
                        "timeout"
                        if data.get("error") == "knowledge_base_waking"
                        else "model_error"
                    )
                elif event_name == "done" and isinstance(data, dict):
                    flag_types = [
                        str(f.get("flag_type", ""))
                        for f in data.get("honesty_flags", [])
                        if isinstance(f, dict) and f.get("flag_type")
                    ]
                    cited_chunk_ids = [str(cid) for cid in data.get("cited_chunk_ids", [])]
                    index_version = str(data.get("index_version", "unknown"))
                    state.audited = True
                    safe_record_clinical_audit(
                        repo,
                        sub=verified_profile.sub,
                        event_type="CLINICAL_QUERY",
                        index_version=index_version,
                        cited_chunk_ids=cited_chunk_ids,
                        honesty_flags=flag_types,
                        latency_ms=int(data.get("latency_ms", 0)),
                        route_code="clinical_chat",
                    )
                    cited_citations_meta = filter_cited_citations(
                        citations_meta, cited_chunk_ids
                    )
                    history_saved = persist_completed_turn(
                        history_store,
                        sub=verified_profile.sub,
                        conv_id=conv_id,
                        question_text=effective_payload.query,
                        answer_text="".join(gated_tokens),
                        specialty=effective_payload.specialty or "General / Internal Medicine",
                        citations=cited_citations_meta,
                        cited_chunk_ids=cited_chunk_ids,
                        honesty_flag_codes=flag_types,
                        red_flag_category=red_flag_category,
                        index_version=index_version,
                        truncated=bool(data.get("truncated", False)),
                        fallback_used=bool(data.get("fallback_used", False)),
                    )
                    data = {**data, "conv_id": conv_id, "history_saved": history_saved}
                return _format_sse(event_name, data)

            try:
                for item in buffered_events:
                    yield _handle(item)
                for item in stream_iter:
                    yield _handle(item)
            finally:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    close_fn()

        return build_audited_sse_response(
            gen=_event_stream(),
            state=state,
            repo=repo,
            sub=verified_profile.sub,
            started_ms=started_ms,
            route_code="clinical_chat",
        )

    return router
