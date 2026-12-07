"""Clinical chat & deterministic calculator endpoints (SR-11 verified-doctor gated)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError

from app.auth import get_repository, get_verified_profile, require_verified_doctor
from app.config import Settings
from app.models import DoctorProfile
from app.repository import DoctorAuthRepository

# Ensure sibling workspace packages (services/tools, services/orchestrator) resolve even
# when invoked outside editable installs.
_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import OrchestratorRequest, OrchestratorResponse  # noqa: E402
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402
from orchestrator.retrieval import KnowledgeBaseWaking  # noqa: E402
from orchestrator.retriever import HybridRetriever  # noqa: E402
from tools.calculators import (  # noqa: E402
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
    retry_after = int(exc.retry_after_s)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": "knowledge_base_waking", "retry_after_s": retry_after},
        headers={"Retry-After": str(retry_after)},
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
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown calculator_id: {calculator_id}",
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors(include_url=False),
            ) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        repo.record_clinical_audit(
            sub=verified_profile.sub,
            event_type="CALCULATOR_EXECUTION",
            index_version=f"calculator:{calculator_id}",
            cited_chunk_ids=[],
            honesty_flags=[],
            latency_ms=latency_ms,
        )
        return result

    @router.post(
        "/chat",
        response_model=OrchestratorResponse,
        summary="Clinical reference chat via Bedrock + pgvector (SSE or JSON)",
    )
    def clinical_chat(
        payload: OrchestratorRequest,
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
        orchestrator: Annotated[ClinicalOrchestrator, Depends(_get_orchestrator)],
    ) -> Any:
        if not payload.stream:
            try:
                response = orchestrator.run(payload)
            except KnowledgeBaseWaking as exc:
                return _kb_waking_response(exc)
            repo.record_clinical_audit(
                sub=verified_profile.sub,
                event_type="CLINICAL_QUERY",
                index_version=response.index_version,
                cited_chunk_ids=[c.chunk_id for c in response.citations],
                honesty_flags=[f.flag_type for f in response.honesty_flags],
                latency_ms=response.latency_ms,
            )
            return response

        stream_iter = iter(orchestrator.stream_chat(payload))
        buffered_events: list[dict[str, Any]] = []
        try:
            for item in stream_iter:
                buffered_events.append(item)
                if item.get("event") in {"token", "citations", "honesty_flags", "done"}:
                    break
        except KnowledgeBaseWaking as exc:
            return _kb_waking_response(exc)

        def _event_stream() -> Iterator[str]:
            def _handle(item: dict[str, Any]) -> str:
                event_name = item["event"]
                data = item["data"]
                if event_name == "done":
                    flag_types = [
                        str(f.get("flag_type", ""))
                        for f in data.get("honesty_flags", [])
                        if isinstance(f, dict) and f.get("flag_type")
                    ]
                    repo.record_clinical_audit(
                        sub=verified_profile.sub,
                        event_type="CLINICAL_QUERY",
                        index_version=str(data.get("index_version", "unknown")),
                        cited_chunk_ids=[str(cid) for cid in data.get("cited_chunk_ids", [])],
                        honesty_flags=flag_types,
                        latency_ms=int(data.get("latency_ms", 0)),
                    )
                return _format_sse(event_name, data)

            for item in buffered_events:
                yield _handle(item)
            for item in stream_iter:
                yield _handle(item)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
