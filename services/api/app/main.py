"""FastAPI entrypoint and health check endpoint for DocPedia API."""

from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import Settings, get_settings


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


def create_app(settings: Settings | None = None) -> FastAPI:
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

    return application


app = create_app()
