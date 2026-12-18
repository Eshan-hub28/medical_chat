"""Standalone FastAPI app for AWS Lambda Web Adapter response-streaming Function URL."""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import (
    ApiJsonError,
    StreamAuditState,
    build_audited_sse_response,
    get_repository,
    get_verified_profile,
    install_safe_validation_handler,
    require_verified_doctor,
    safe_record_clinical_audit,
)
from app.clinical_routes import build_default_orchestrator, prepare_clinical_request
from app.config import Settings, get_settings
from app.history_routes import get_history_store
from app.history_store import (
    ChatHistoryStore,
    build_history_store,
    filter_cited_citations,
    persist_completed_turn,
)
from app.models import DoctorProfile
from app.repository import DoctorAuthRepository, build_repository

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import OrchestratorRequest  # noqa: E402
from orchestrator.pipeline import ClinicalOrchestrator  # noqa: E402


def _configure_root_warning_logging() -> None:
    """Attach a stderr WARNING handler when Lambda Web Adapter / uvicorn leaves root empty."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        root_logger.addHandler(handler)
        if root_logger.level == logging.NOTSET or root_logger.level > logging.WARNING:
            root_logger.setLevel(logging.WARNING)


_configure_root_warning_logging()


def _get_orchestrator(request: Request) -> ClinicalOrchestrator:
    return request.app.state.clinical_orchestrator


def create_stream_app(
    settings: Settings | None = None,
    repository: DoctorAuthRepository | None = None,
    orchestrator: Any = None,
    history_store: ChatHistoryStore | None = None,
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

    install_safe_validation_handler(application)

    application.state.auth_token_header = auth_token_header
    application.state.auth_repository = repository or build_repository(resolved_settings)
    application.state.chat_history_store = history_store or build_history_store(resolved_settings)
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
        history_store_dep: Annotated[ChatHistoryStore, Depends(get_history_store)],
        chat_orchestrator: Annotated[ClinicalOrchestrator, Depends(_get_orchestrator)],
    ) -> StreamingResponse:
        effective_payload = prepare_clinical_request(
            payload,
            chat_orchestrator,
            repo=repo,
            sub=verified_profile.sub,
            route_code="chat_stream",
        )
        conv_id = effective_payload.conv_id or str(uuid4())

        started_ms = time.perf_counter()
        state = StreamAuditState()

        def _event_stream() -> Iterator[str]:
            gated_tokens: list[str] = []
            red_flag_category: str | None = None
            citations_meta: list[Any] = []
            stream_iter = iter(
                chat_orchestrator.stream_chat(
                    effective_payload,
                    wait_for_waking=True,
                    waking_max_wait_s=60.0,
                    waking_interval_s=5.0,
                )
            )

            try:
                for item in stream_iter:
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
                        cited_citations_meta = filter_cited_citations(
                            citations_meta, cited_chunk_ids
                        )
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
                            route_code="chat_stream",
                        )
                        history_saved = persist_completed_turn(
                            history_store_dep,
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
                    yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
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
            route_code="chat_stream",
        )

    application.include_router(stream_router)
    return application


app = create_stream_app()
