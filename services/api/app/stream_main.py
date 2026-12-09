"""Standalone FastAPI app for AWS Lambda Web Adapter response-streaming Function URL."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import (
    ApiJsonError,
    get_repository,
    get_verified_profile,
    require_verified_doctor,
)
from app.clinical_routes import build_default_orchestrator
from app.config import Settings, get_settings
from app.models import DoctorProfile
from app.repository import DoctorAuthRepository, build_repository

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import OrchestratorRequest  # noqa: E402
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402


def _get_orchestrator(request: Request) -> ClinicalOrchestrator:
    return request.app.state.clinical_orchestrator


def create_stream_app(
    settings: Settings | None = None,
    repository: DoctorAuthRepository | None = None,
    orchestrator: Any = None,
    *,
    auth_token_header: str = "X-DocPedia-Id-Token",
) -> FastAPI:
    """Create FastAPI app for /api/chat/stream (Lambda Web Adapter RESPONSE_STREAM)."""
    resolved_settings = settings or get_settings()

    application = FastAPI(
        title=f"{resolved_settings.app_name} (Chat Stream)",
        version=resolved_settings.app_version,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    @application.exception_handler(ApiJsonError)
    def _handle_api_json_error(_request: Request, exc: ApiJsonError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)

    application.state.auth_token_header = auth_token_header
    application.state.auth_repository = repository or build_repository(resolved_settings)
    application.state.clinical_orchestrator = orchestrator or build_default_orchestrator(
        resolved_settings
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: resolved_settings

    @application.get(
        "/api/chat/health",
        tags=["system"],
        summary="Public readiness / health probe for Lambda Web Adapter and CloudFront",
    )
    def stream_health() -> dict[str, str]:
        return {"status": "ok"}

    stream_router = APIRouter(
        prefix="/api/chat",
        tags=["clinical-stream"],
        dependencies=[Depends(require_verified_doctor)],
    )

    @stream_router.post(
        "/stream",
        summary="SSE clinical chat stream with sentence-level safety gate",
    )
    def stream_chat_endpoint(
        payload: OrchestratorRequest,
        verified_profile: Annotated[DoctorProfile, Depends(get_verified_profile)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
        chat_orchestrator: Annotated[ClinicalOrchestrator, Depends(_get_orchestrator)],
    ) -> StreamingResponse:
        def _event_stream() -> Iterator[str]:
            for item in chat_orchestrator.stream_chat(
                payload,
                wait_for_waking=True,
                waking_max_wait_s=60.0,
                waking_interval_s=5.0,
            ):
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
                yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    application.include_router(stream_router)
    return application


app = create_stream_app()
