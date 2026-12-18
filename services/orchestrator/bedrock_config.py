"""Shared Bedrock botocore configuration and non-PHI retry/degradation logging helpers."""

from __future__ import annotations

import logging
import re
from typing import Any

from botocore.config import Config

# Timeout budgets vs AWS limits:
# - Stream path (CloudFront OriginReadTimeout = 60 s, ChatStreamFunction timeout = 120 s):
#   classifier and embedding calls run sequentially, each using FAST (connect 5 s + read 10 s,
#   up to 2 attempts per call; ~30 s worst case per call before Aurora wake status heartbeats
#   begin), and converse_stream uses STREAM_ANSWER (connect 5 s + read 20 s, up to 2 attempts;
#   ~45 s worst-case recovery gap < 60 s idle limit).
# - JSON path (applies only to stream=false on ApiHandlerFunction + HTTP API timeout = 30 s):
#   JSON_ANSWER uses max_attempts=1 + connect 5 s + read 25 s (~25-30 s single attempt) so slow
#   Bedrock generation fails inside the handler rather than exhausting the 30 s Lambda budget
#   with silent retries (warm classifier + embedding + retrieval are <3 s; full worst-case sum
#   with sequential FAST retries exceeds 30 s, so interactive callers use CloudFront
#   /api/chat/stream).
STREAM_ANSWER_BEDROCK_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 2},
    connect_timeout=5,
    read_timeout=20,
)

JSON_ANSWER_BEDROCK_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 1},
    connect_timeout=5,
    read_timeout=25,
)

FAST_BEDROCK_CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 2},
    connect_timeout=5,
    read_timeout=10,
)

_SAFE_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def build_stream_answer_bedrock_client(region_name: str) -> Any:
    """Create a bedrock-runtime client for streaming answers (20s read, 2 attempts)."""
    import boto3  # type: ignore[import-not-found, import-untyped]

    return boto3.client(
        "bedrock-runtime", region_name=region_name, config=STREAM_ANSWER_BEDROCK_CONFIG
    )


def build_json_answer_bedrock_client(region_name: str) -> Any:
    """Create a bedrock-runtime client for JSON /clinical/chat answers (25s read, 1 attempt)."""
    import boto3  # type: ignore[import-not-found, import-untyped]

    return boto3.client(
        "bedrock-runtime", region_name=region_name, config=JSON_ANSWER_BEDROCK_CONFIG
    )


def build_fast_bedrock_client(region_name: str) -> Any:
    """Create a bedrock-runtime client for query classification & embeddings (10s, 2 attempts)."""
    import boto3  # type: ignore[import-not-found, import-untyped]

    return boto3.client("bedrock-runtime", region_name=region_name, config=FAST_BEDROCK_CONFIG)


def extract_bedrock_error_metadata(exc: BaseException | None) -> tuple[str, str]:
    """Extract safe `(error_code, retry_attempts)` from botocore exceptions without text."""
    if exc is None:
        return "none", "none"
    resp = getattr(exc, "response", None)
    if not isinstance(resp, dict):
        return "none", "none"
    err = resp.get("Error")
    raw_code = err.get("Code") if isinstance(err, dict) else None
    if raw_code is None or str(raw_code) == "":
        error_code = "none"
    else:
        code_str = str(raw_code)
        error_code = code_str if _SAFE_ERROR_CODE_RE.fullmatch(code_str) else "other"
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
