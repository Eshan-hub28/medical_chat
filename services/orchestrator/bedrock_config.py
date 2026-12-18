"""Shared Bedrock botocore configuration and non-PHI retry/degradation logging helpers."""

from __future__ import annotations

import logging
from typing import Any

from botocore.config import Config

ANSWER_BEDROCK_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 3},
    connect_timeout=5,
    read_timeout=30,
)

FAST_BEDROCK_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 2},
    connect_timeout=5,
    read_timeout=10,
)


def build_answer_bedrock_client(region_name: str) -> Any:
    """Create a bedrock-runtime client for clinical answer generation (30s read, 3 attempts)."""
    import boto3  # type: ignore[import-not-found, import-untyped]

    return boto3.client("bedrock-runtime", region_name=region_name, config=ANSWER_BEDROCK_CONFIG)


def build_fast_bedrock_client(region_name: str) -> Any:
    """Create a bedrock-runtime client for query classification & embeddings (10s, 2 attempts)."""
    import boto3  # type: ignore[import-not-found, import-untyped]

    return boto3.client("bedrock-runtime", region_name=region_name, config=FAST_BEDROCK_CONFIG)


def extract_bedrock_error_metadata(exc: BaseException | None) -> tuple[str, str]:
    """Extract `(error_code, retry_attempts)` from botocore exceptions without exception text."""
    if exc is None:
        return "none", "none"
    resp = getattr(exc, "response", None)
    if not isinstance(resp, dict):
        return "none", "none"
    err = resp.get("Error")
    error_code = str(err.get("Code")) if isinstance(err, dict) and err.get("Code") else "none"
    meta = resp.get("ResponseMetadata")
    retries = meta.get("RetryAttempts") if isinstance(meta, dict) else None
    retry_attempts = str(retries) if retries else "none"
    return error_code, retry_attempts


def response_retry_attempts(response: Any) -> str:
    """Return RetryAttempts string when positive, else 'none'."""
    if not isinstance(response, dict):
        return "none"
    meta = response.get("ResponseMetadata")
    retries = meta.get("RetryAttempts") if isinstance(meta, dict) else None
    return str(retries) if retries else "none"


def log_pipeline_degraded(
    logger: logging.Logger,
    *,
    stage: str,
    error_class: str,
    exc: BaseException | None = None,
    error_code: str | None = None,
    retry_attempts: str | int | None = None,
) -> None:
    """Emit a single non-PHI WARNING line describing a pipeline degradation event."""
    extracted_code, extracted_retries = extract_bedrock_error_metadata(exc)
    resolved_code = error_code if error_code is not None else extracted_code
    if retry_attempts is not None:
        resolved_retries = str(retry_attempts) if retry_attempts else "none"
    else:
        resolved_retries = extracted_retries
    logger.warning(
        "pipeline_degraded stage=%s error_class=%s error_code=%s retry_attempts=%s",
        stage,
        error_class,
        resolved_code,
        resolved_retries,
    )


def log_bedrock_retried_if_any(
    logger: logging.Logger,
    *,
    stage: str,
    response: Any,
) -> str:
    """Log a WARNING when a successful Bedrock call needed botocore retries; return attempts."""
    attempts_str = response_retry_attempts(response)
    if attempts_str != "none":
        try:
            if int(attempts_str) > 0:
                logger.warning(
                    "bedrock_retried stage=%s retry_attempts=%s",
                    stage,
                    attempts_str,
                )
        except ValueError:
            pass
    return attempts_str
