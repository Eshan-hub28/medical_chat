"""Application configuration via Pydantic v2 settings."""

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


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
