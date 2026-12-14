"""FastAPI entrypoint, health check, and doctor authentication/verification routes."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.auth import (
    ApiJsonError,
    CognitoGroupSync,
    build_group_sync,
    get_current_doctor,
    get_group_sync,
    get_platform_admin,
    get_repository,
    install_safe_validation_handler,
    require_platform_admin,
)
from app.clinical_routes import build_default_orchestrator, create_clinical_router
from app.config import Settings, get_settings
from app.history_routes import create_history_router
from app.history_store import ChatHistoryStore, build_history_store
from app.models import (
    DoctorIdentity,
    DoctorProfile,
    MeResponse,
    VerificationDecisionRequest,
    VerificationStatus,
    VerificationSubmissionRequest,
)
from app.repository import (
    AlreadyVerifiedError,
    DoctorAuthRepository,
    InvalidTransitionError,
    build_repository,
)


class BedrockModelsConfig(BaseModel):
    """Configured Amazon Bedrock model identifiers (India ap-south-1 residency)."""

    fast_model: str = Field(description="Fast routing / query-understanding model ID")
    answer_model: str = Field(description="Primary clinical answer generation model ID")
    embedding_model: str = Field(description="Text embedding model ID")


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str = Field(examples=["ok"])
    service: str = Field(examples=["docpedia-api"])
    version: str = Field(examples=["0.1.0"])
    environment: str = Field(examples=["local"])
    aws_region: str = Field(examples=["ap-south-1"])
    models: BedrockModelsConfig
    advisory_only: bool = True
    disclaimer: str


def create_app(
    settings: Settings | None = None,
    repository: DoctorAuthRepository | None = None,
    orchestrator: Any = None,
    group_sync: CognitoGroupSync | None = None,
    history_store: ChatHistoryStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "DocPedia Clinical Decision Support & Reference API. "
            "Advisory-only outputs grounded in verified clinical evidence."
        ),
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        # Disable FastAPI native OTel ASGI wrapper until explicit OTel SDK setup is added
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    @application.exception_handler(ApiJsonError)
    def _handle_api_json_error(_request: Request, exc: ApiJsonError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.payload)

    install_safe_validation_handler(application)

    application.state.auth_token_header = "Authorization"
    application.state.auth_repository = repository or build_repository(resolved_settings)
    application.state.chat_history_store = history_store or build_history_store(resolved_settings)
    application.state.cognito_group_sync = group_sync or build_group_sync(resolved_settings)
    application.state.clinical_orchestrator = orchestrator or build_default_orchestrator(
        resolved_settings
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: resolved_settings

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Service health and Bedrock model configuration",
    )
    def health_check(
        cfg: Annotated[Settings, Depends(get_settings)],
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="docpedia-api",
            version=cfg.app_version,
            environment=cfg.environment,
            aws_region=cfg.aws_region,
            models=BedrockModelsConfig(
                fast_model=cfg.bedrock_fast_model_id,
                answer_model=cfg.bedrock_answer_model_id,
                embedding_model=cfg.bedrock_embedding_model_id,
            ),
            advisory_only=True,
            disclaimer=cfg.clinical_disclaimer,
        )

    @application.get(
        "/me",
        response_model=MeResponse,
        tags=["auth"],
        summary="Return authenticated doctor claims and NMC/SMC verification profile",
    )
    def get_me(
        doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
    ) -> MeResponse:
        profile = repo.get_profile(doctor.sub, consistent_read=True)
        if profile is None:
            profile = DoctorProfile(
                sub=doctor.sub,
                email=doctor.email,
                full_name=doctor.full_name or "",
                verification_status="UNVERIFIED",
            )
        else:
            # Redact admin free-text decision_reason and reviewer identity from /me (B5).
            profile = profile.model_copy(update={"decision_reason": None, "reviewed_by": None})
        return MeResponse(
            sub=doctor.sub,
            email=doctor.email,
            groups=doctor.groups,
            profile=profile,
        )

    @application.post(
        "/me/verification",
        response_model=DoctorProfile,
        status_code=status.HTTP_200_OK,
        tags=["auth"],
        summary="Submit NMC or State Medical Council credentials for clinical review",
    )
    def submit_verification(
        payload: VerificationSubmissionRequest,
        doctor: Annotated[DoctorIdentity, Depends(get_current_doctor)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
    ) -> DoctorProfile:
        try:
            return repo.submit_verification(
                sub=doctor.sub,
                email=doctor.email,
                full_name=payload.full_name,
                nmc_registration_no=payload.nmc_registration_no,
                state_medical_council=payload.state_medical_council,
                specialty=payload.specialty,
            )
        except AlreadyVerifiedError as exc:
            raise ApiJsonError(
                status.HTTP_409_CONFLICT,
                {"error": "already_verified"},
            ) from exc

    admin_router = APIRouter(
        prefix="/admin",
        tags=["admin"],
        dependencies=[Depends(require_platform_admin)],
    )

    @admin_router.get(
        "/doctors",
        response_model=list[DoctorProfile],
        summary="List doctor credential verification requests (PlatformAdmin only)",
    )
    def list_doctor_verifications(
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
        status_filter: Annotated[VerificationStatus | None, Query(alias="status")] = None,
    ) -> list[DoctorProfile]:
        return repo.list_profiles(status=status_filter)

    @admin_router.post(
        "/doctors/{target_sub}/decision",
        response_model=DoctorProfile,
        summary="Approve, reject, or revoke a doctor credential request (PlatformAdmin only)",
    )
    def decide_doctor_verification(
        target_sub: str,
        payload: VerificationDecisionRequest,
        admin: Annotated[DoctorIdentity, Depends(get_platform_admin)],
        repo: Annotated[DoctorAuthRepository, Depends(get_repository)],
        cognito_sync: Annotated[CognitoGroupSync, Depends(get_group_sync)],
    ) -> DoctorProfile:
        if target_sub == admin.sub:
            raise ApiJsonError(
                status.HTTP_403_FORBIDDEN,
                {"error": "self_decision_forbidden"},
            )
        if payload.decision in {"REJECTED", "REVOKE"} and (
            payload.reason is None or not payload.reason.strip()
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Reason is required when rejecting or revoking verification",
            )
        try:
            updated = repo.apply_decision(
                target_sub=target_sub,
                reviewer_sub=admin.sub,
                decision=payload.decision,
                reason=payload.reason.strip() if payload.reason else None,
            )
        except InvalidTransitionError as exc:
            raise ApiJsonError(
                status.HTTP_409_CONFLICT,
                {"error": "invalid_transition"},
            ) from exc

        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Doctor verification submission not found",
            )

        try:
            if payload.decision == "VERIFIED":
                cognito_sync.add_verified_doctor(target_sub)
            elif payload.decision == "REJECTED":
                cognito_sync.remove_verified_doctor(target_sub, global_sign_out=False)
            else:
                cognito_sync.remove_verified_doctor(target_sub, global_sign_out=True)
        except Exception as exc:
            repo.record_auth_audit(
                target_sub=target_sub,
                event_type="VERIFICATION_GROUP_SYNC",
                actor_sub=admin.sub,
                old_status=updated.verification_status,
                new_status=updated.verification_status,
                result="group_sync_failed",
            )
            raise ApiJsonError(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                {"error": "group_sync_failed"},
            ) from exc

        return updated

    application.include_router(admin_router)
    application.include_router(create_clinical_router())
    application.include_router(create_history_router())

    return application


app = create_app()
