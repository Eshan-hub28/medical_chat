"""Application configuration via Pydantic v2 settings."""

import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_SERVICES_ROOT = Path(__file__).resolve().parents[2]
if str(_SERVICES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICES_ROOT))

from orchestrator.models import diagnosis_cds_enabled  # noqa: E402


def _default_local_auth_db_path() -> str:
    return os.path.join(tempfile.gettempdir(), "docpedia_local_auth.db")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="DocPedia API", alias="API_APP_NAME")
    app_version: str = Field(default="0.1.0", alias="API_APP_VERSION")
    environment: str = Field(default="local", alias="ENVIRONMENT")

    cors_origins: Annotated[list[str], NoDecode] = Field(
        default=["http://localhost:3000"],
        alias="CORS_ORIGINS",
    )

    # India data residency (Rule 5): ap-south-1 + in.anthropic.* profiles
    aws_region: str = Field(default="ap-south-1", alias="AWS_REGION")
    bedrock_fast_model_id: str = Field(
        default="in.anthropic.claude-haiku-4-5-20251001-v1:0",
        alias="BEDROCK_FAST_MODEL_ID",
    )
    bedrock_answer_model_id: str = Field(
        default="in.anthropic.claude-haiku-4-5-20251001-v1:0",
        alias="BEDROCK_ANSWER_MODEL_ID",
    )
    bedrock_embedding_model_id: str = Field(
        default="amazon.titan-embed-text-v2:0",
        alias="BEDROCK_EMBEDDING_MODEL_ID",
    )

    # Cognito & DynamoDB configuration (empty in local dev -> SQLite fallback)
    cognito_user_pool_id: str = Field(default="", alias="COGNITO_USER_POOL_ID")
    cognito_client_id: str = Field(default="", alias="COGNITO_CLIENT_ID")
    doctor_profiles_table: str = Field(default="", alias="DOCTOR_PROFILES_TABLE")
    auth_audit_table: str = Field(default="", alias="AUTH_AUDIT_TABLE")
    chat_history_table: str = Field(default="", alias="CHAT_HISTORY_TABLE")
    local_auth_db_path: str = Field(
        default_factory=_default_local_auth_db_path,
        alias="LOCAL_AUTH_DB_PATH",
    )
    database_url: str = Field(
        default="postgresql://docpedia:docpedia_local_dev@localhost:5433/docpedia",
        alias="DATABASE_URL",
    )
    enable_diagnosis_cds: bool = Field(
        default=False,
        alias="ENABLE_DIAGNOSIS_CDS",
    )

    @field_validator("enable_diagnosis_cds", mode="before")
    @classmethod
    def _parse_enable_diagnosis_cds(cls, value: object) -> bool:
        return diagnosis_cds_enabled(value)

    clinical_disclaimer: str = (
        "Advisory only (SR-6): DocPedia is a clinical decision-support and reference "
        "tool for verified medical professionals. It does not replace clinical judgment, "
        "and the treating physician remains responsible for all clinical decisions."
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("CORS_ORIGINS must be a comma-separated string or list of origins")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
